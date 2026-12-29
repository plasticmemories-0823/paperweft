"""Projection, fold provenance and deterministic graph scheduling on synthetic data."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from paperweft.corpus import NER, digest
from paperweft.spans import CODES
from scientific.anchor import folds

from . import graph, prepare
from .alignment import labels, pair_boundaries


class Projection(unittest.TestCase):
    def one(self, proposed, actual, links):
        frozen = copy.deepcopy([proposed, actual, links])
        gold = {"ner": [actual], "relations": [links]}
        y, counts = labels([proposed], gold)
        self.assertEqual([proposed, actual, links], frozen)
        self.assertEqual(counts["pairs"], len(y))
        self.assertEqual(counts["positives"] + counts["negatives"] + counts["ignored"], len(y))
        return [None if v < 0 else CODES[v] for v in y]

    def test_positive_negative_and_reverse(self):
        proposed = [(0, 1, "Dataset"), (4, 6, "MLModel"), (10, 11, "Task")]
        gold = [(1, 2, "Dataset"), (5, 5, "MLModel"), (10, 11, "Task")]
        truth = [(5, 5, 1, 2, "trainedOn"), (5, 5, 10, 11, "appliedTo")]
        self.assertEqual(self.one(proposed, gold, truth), [-16, 0, 1])

    def test_projection_can_flip_direction(self):
        p = [(2, 10, "Dataset"), (6, 7, "MLModel")]
        g = [(1, 8, "MLModel"), (8, 9, "Dataset")]
        self.assertEqual(self.one(p, g, [(1, 8, 8, 9, "trainedOn")]), [-16])

    def test_exact_first_then_unique(self):
        p = [(1, 3, "Task"), (2, 5, "Task")]
        g = [(1, 3, "Task"), (4, 6, "Task")]
        self.assertEqual(pair_boundaries(p, g)[0], {(1, 3): (1, 3), (2, 5): (4, 6)})
        self.assertEqual(self.one(p, g, []), [0])

    def test_no_greedy_tie_breaking(self):
        p = [(1, 3, "Task"), (3, 5, "Task")]
        g = [(3, 3, "Task"), (4, 5, "Task")]
        self.assertEqual(pair_boundaries(p, g)[0], {})
        self.assertEqual(self.one(p, g, []), [None])
        self.assertEqual(pair_boundaries(g, p)[0], {})

    def test_wrong_type_and_missing(self):
        p = [(0, 0, "MLModel"), (1, 1, "Task"), (5, 5, "Dataset")]
        g = [(0, 0, "Method"), (1, 1, "Task")]
        self.assertEqual(self.one(p, g, []), [None] * 3)

    def test_symmetric_duplicates_and_conflicts(self):
        p = [(0, 1, "Task"), (5, 6, "Task")]
        rel = [(0, 1, 5, 6, "isComparedTo"), (5, 6, 0, 1, "isComparedTo")]
        self.assertEqual(self.one(p, p, rel), [10])
        self.assertEqual(self.one(p, p, rel + [(0, 1, 5, 6, "coreference")]), [None])
        self.assertEqual(self.one(p, p, [(0, 1, 5, 6, "size"), (5, 6, 0, 1, "size")]), [None])

    def test_shared_roles(self):
        p = [(2, 2, "MLModel"), (2, 2, "ModelArchitecture")]
        rel = [(2, 2, 2, 2, "architecture")]
        self.assertEqual(self.one(p, p, rel), [2])
        self.assertEqual(self.one(p, p, []), [0])
        self.assertEqual(self.one(p, p[:1], rel), [None])
        self.assertEqual(self.one(p[:1], p, rel), [])

    def test_mismatched_sentence_counts(self):
        with self.assertRaises(ValueError):
            labels([[]], {"ner": [], "relations": [[]]})
        with self.assertRaises(ValueError):
            pair_boundaries([(3, 2, "Task")], [])


class HeldOut(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.docs = [{"doc_id": str(i), "sentences": [["data", "model"]]} for i in range(3)]
        self.values = np.zeros((2, 2 * len(NER)), dtype=np.float32)
        self.values[0, NER.index("Dataset")] = 1
        self.values[1, NER.index("MLModel")] = 1

    def test_held_inputs_before_supervision(self):
        for f in range(3):
            for name, recipe in folds.RECIPES.items():
                dest = self.cache / f"f{f}-{name}"
                dest.mkdir()
                path = dest / "omitted.npy"
                np.save(path, self.values, allow_pickle=False)
                record = {
                    "fold": f,
                    "reader": name,
                    "recipe": recipe,
                    "source": "reader",
                    "training": "training",
                    "held_indices": [f],
                    "held_lengths": [2],
                    "total": 6,
                    "n_train": 4,
                    "n_held": 2,
                    "omitted_sha256": digest(path),
                }
                (dest / "receipt.json").write_text(json.dumps(record), encoding="utf8")

        def held():
            return prepare.held_mentions(self.docs, self.cache, "training", "reader", lambda: None)

        with patch.object(folds, "split", return_value=[0, 1, 2]), patch.object(folds, "COUNT", 6):
            predictions, receipts = held()
            self.assertEqual(len(receipts), 9)
            self.assertEqual(predictions, [[[[0, 0, "Dataset"], [1, 1, "MLModel"]]]] * 3)
            record["held_indices"] = [0]
            (dest / "receipt.json").write_text(json.dumps(record), encoding="utf8")
            with self.assertRaises(ValueError):
                held()
            record["held_indices"] = [2]
            (dest / "receipt.json").write_text(json.dumps(record), encoding="utf8")
            np.save(path, self.values[::-1], allow_pickle=False)
            with self.assertRaises(ValueError):
                held()

    def test_reject_labelled_or_damaged_views(self):
        with self.assertRaises(ValueError):
            prepare.proposals(dict(self.docs[0], ner=[]), [self.values] * 3)
        for bad in (
            self.values[:1],
            self.values.astype(np.float64),
            np.full_like(self.values, np.nan),
            self.values + 1,
        ):
            with self.assertRaises(ValueError):
                prepare.proposals(self.docs[0], [self.values, bad, self.values])

    def test_planned_epoch_coverage_and_order(self):
        d = self.docs[0]
        nodes = [[[0, 0, "Dataset"], [1, 1, "MLModel"]]]
        groups, _ = graph.article(d, [[(201,), (202,)]], nodes, labels=[0])
        views = {"gold": groups * 65, "held": groups * 40}
        queue, schedule = prepare.plan(views)
        self.assertEqual(prepare.plan(views), (queue, schedule))
        self.assertEqual([e["steps"] for e in schedule], [3, 2, 3, 2])
        self.assertEqual(prepare.EPOCHS, ("gold", "held", "gold", "held"))
        for e, kind in enumerate(prepare.EPOCHS):
            self.assertEqual(
                sorted(i for k, b in queue if e == k for i in b), list(range(len(views[kind])))
            )
        self.assertNotEqual(schedule[0]["sequence"], schedule[2]["sequence"])
        before = prepare.fingerprint(groups)
        groups[0].labels[0] = -1
        self.assertNotEqual(prepare.fingerprint(groups), before)
