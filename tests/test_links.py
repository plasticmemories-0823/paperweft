"""Synthetic directed, undirected and shared-boundary relation tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from paperweft.corpus import NER, validate
from paperweft.links import (
    Links,
    fit,
    keep_linked,
    key_for,
    possible,
    select,
    support,
    weight_confidence,
)
from paperweft.links_features import BITS, design
from study.links_probe import match_count, noisy, records


def fixture():
    return {
        "sentences": [["Model", "uses", "recipe"], [], ["graph", "writer"]],
        "ner": [
            [[0, 0, "MLModel"], [2, 2, "Method"]],
            [],
            [[3, 4, "ModelArchitecture"], [3, 4, "MLModelGeneric"]],
        ],
        "relations": [[[2, 2, 0, 0, "usedFor"]], [], [[3, 4, 3, 4, "architecture"]]],
    }


class Geometry(unittest.TestCase):
    def test_jitter_projects_edges_without_mutation(self):
        from paperweft.links import jitter

        d = fixture()
        selected = list(jitter([d] * 50, 1.0))
        self.assertEqual(selected, list(jitter([d] * 50, 1.0)))
        self.assertEqual(d, fixture())
        for copy in selected:
            design(copy["sentences"], copy["ner"])
            for entities, graph in zip(copy["ner"], copy["relations"], strict=True):
                records(entities, graph)
        with self.assertRaises(ValueError):
            list(jitter([d], 1.2))

    def test_directed_and_shared(self):
        d = fixture()
        pairs, x = design(d["sentences"], d["ner"], rich=True)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[1].left, (3, 4))
        self.assertEqual(pairs[1].left, pairs[1].right)
        self.assertEqual(
            pairs[1].a_types, BITS["ModelArchitecture"] | BITS["MLModelGeneric"]
        )
        self.assertEqual(len(x), len(pairs))
        self.assertTrue(np.isfinite(x).all())
        pred = select(
            [
                (pairs[0], key_for((2, 2), (0, 0), "usedFor"), 0.8),
                (pairs[1], key_for((3, 4), (3, 4), "architecture"), 0.6),
            ],
            3,
        )
        self.assertEqual(d["relations"], pred)

    def test_symmetric_orientation(self):
        left = (0, 1)
        right = (3, 4)
        for label in ("coreference", "isComparedTo"):
            self.assertEqual(key_for(left, right, label), key_for(right, left, label))
        self.assertEqual(
            key_for(left, right, "trainedOn"), -key_for(right, left, "trainedOn")
        )
        with self.assertRaises(ValueError):
            key_for(left, right, "invented")

    def test_order_deduplication(self):
        doc = fixture()
        a = design(doc["sentences"], doc["ner"])
        altered = [list(reversed(s * 2)) for s in doc["ner"]]
        b = design(doc["sentences"], altered)
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_local_offsets_rejected(self):
        d = fixture()
        with self.assertRaises(ValueError):
            design(d["sentences"], [d["ner"][0], [], [[0, 1, "Method"]]])
        with self.assertRaises(ValueError):
            design(d["sentences"], [[]])

    def test_type_support(self):
        allowed = support([1, 2], [4, 8])
        keep = possible(np.array([1, 3, 4]), np.array([8, 8, 4]), allowed)
        np.testing.assert_array_equal(keep, [False, True, False])

    def test_confidence_needs_both_types(self):
        mentions = [[[0, 0, "ModelArchitecture"], [0, 0, "MLModelGeneric"]]]
        pairs, _ = design([["encoder"]], mentions)
        matrix = np.zeros((1, 20))
        matrix[0, NER.index("ModelArchitecture")] = 0.9
        matrix[0, NER.index("MLModelGeneric")] = 0.3
        weighted = weight_confidence(mentions, [matrix], [(pairs[0], 2, 0.8)])
        self.assertAlmostEqual(weighted[0][2], 0.9 * 0.3 * 0.8)

    def test_preserve_linked_entities(self):
        seed = [[[0, 0, "Method"], [5, 6, "MLModel"], [8, 8, "Dataset"]]]
        wide = [[[0, 1, "Method"], [5, 6, "MLModel"], [9, 9, "Task"]]]
        rel = [[[0, 1, 5, 6, "usedFor"]]]
        gold = [[[0, 1, "Method"], [5, 6, "MLModel"], [8, 8, "Dataset"]]]
        self.assertEqual(keep_linked(seed, wide, rel), gold)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            select([], 1, -0.1)


class Fitting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_reload_and_clean_prediction(self):
        d = fixture()
        fit([d], self.directory, noise=0)
        model = Links(self.directory)
        pred = model.predict(d["sentences"], d["ner"])
        self.assertEqual(d["relations"], pred)
        self.assertEqual(model.predict(d["sentences"], [[], [], []]), [[], [], []])
        self.assertEqual(model.predict(d["sentences"], d["ner"]), pred)
        self.assertEqual(Links(self.directory).predict(d["sentences"], d["ner"]), pred)
        with self.assertRaises(FileExistsError):
            fit([d], self.directory, noise=0)

    def test_empty_corpus_without_candidates(self):
        fit([{"sentences": [["name"]], "ner": [[]], "relations": [[]]}], self.directory)
        self.assertEqual(Links(self.directory).predict([["name"]], [[]]), [[]])

    def test_joint_arrays(self):
        d = fixture()
        fit([d], self.directory, noise=0)
        model = Links(self.directory)
        tables = []
        n = 0
        for tokens, entities in zip(d["sentences"], d["ner"], strict=True):
            scores = np.zeros((len(tokens), 20), dtype=np.float32)
            for a, b, k in entities:
                scores[a - n : b - n + 1, NER.index(k)] = 0.9
                scores[a - n, 10 + NER.index(k)] = 0.99
            tables.append(scores)
            n += len(tokens)
        ents, rels = model.joint(d["sentences"], tables)
        self.assertEqual(rels, d["relations"])
        validate(
            {"doc_id": "fixture", "sentences": d["sentences"]},
            {
                "doc_id": "fixture",
                "sentences": d["sentences"],
                "predicted_ner": ents,
                "predicted_rel": rels,
            },
        )
        with self.assertRaises(ValueError):
            model.joint(d["sentences"], tables[:-1])
        tables[0][0, 2] = np.nan
        with self.assertRaises(ValueError):
            model.joint(d["sentences"], tables)

    def test_learning_and_tamper(self):
        docs = []
        for i in range(60):
            positive = i % 2 == 0
            docs.append(
                {
                    "sentences": [
                        ["model", "trained" if positive else "versus", "data"]
                    ],
                    "ner": [[[0, 0, "MLModel"], [2, 2, "Dataset"]]],
                    "relations": [[[0, 0, 2, 2, "trainedOn"]] if positive else []],
                }
            )
        meta = fit(docs, self.directory, noise=0)
        self.assertEqual(meta["pairs"], 60)
        model = Links(self.directory)
        pos = model.candidates(docs[0]["sentences"], docs[0]["ner"])
        neg = model.candidates(docs[1]["sentences"], docs[1]["ner"])
        self.assertGreater(pos[0][2], neg[0][2])
        weight = self.directory / "weight_000.txt"
        weight.write_bytes(weight.read_bytes() + b"!")
        with self.assertRaises(ValueError):
            Links(self.directory)


class Matching(unittest.TestCase):
    def test_overlap_is_one_to_one(self):
        entity = [((0, 4, 2), (5, 5, 4)), ((0, 1, 2), (5, 5, 4))]
        ref = [((0, 0, 2), (5, 5, 4)), ((3, 3, 2), (5, 5, 4))]
        self.assertEqual(match_count(entity, ref, False, True), 2)
        self.assertEqual(match_count(entity[:1], ref, False, True), 1)
        self.assertEqual(match_count(entity, ref, False, False), 0)

    def test_record_integrity(self):
        with self.assertRaises(ValueError):
            records([[0, 0, "MLModel"]], [[0, 0, 1, 1, "trainedOn"]])

    def test_noise_repeatable(self):
        d = fixture()
        x = noisy(d["sentences"], d["ner"], 12)
        self.assertEqual(x, noisy(d["sentences"], d["ner"], 12))
