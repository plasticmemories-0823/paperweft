"""Synthetic checks for all three decision stages and the preparation path."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from paperweft.corpus import NER, REL
from paperweft.joint import cuts
from paperweft.links_features import design
from paperweft.spans import CODES, COLUMN
from paperweft.stack import Context, ballots, decode
from study.assets import files, prepare
from study.check_pairnet import choose_oof, f1, stats
from study.predict_pairnet import operating_points, validate_assets


class Fixture:
    heads = ((REL.index("usedFor") + 1, None, None),)

    def score_matrix(self, sentences, entities):
        pairs, _ = design(sentences, entities)
        return pairs, np.full((len(pairs), 1), 0.8)


def toy():
    doc = {"doc_id": "f", "sentences": [["Analysis", "used", "BERT"], []]}
    table = np.zeros((3, 20), dtype=np.float32)
    table[0, NER.index("Task")] = 0.95
    table[2, NER.index("MLModel")] = 0.98
    state = np.zeros((3, 160), dtype=np.float32)
    return doc, table, state


def params():
    return {
        "tag_weight": 0.25,
        "alpha": 0.75,
        "threshold": 0.18,
        "retain": 0.35,
        "cut": 0.15,
        "begin": 0.8,
        "exponent": 1.0,
    }


class Bundle(unittest.TestCase):
    def test_typed_inverse_votes(self):
        doc, table, state = toy()
        net = Context(None, table, (state, state))
        votes = np.zeros((1, len(CODES)), dtype=np.float32)
        votes[0, COLUMN[-1 - REL.index("usedFor")]] = 0.91
        first, last = operating_points({"limits": params()})
        with patch("paperweft.stack.estimate", return_value=votes) as head:
            rows = list(ballots([doc], table, Fixture(), [net], **first))
            self.assertEqual(head.call_count, 2)
        record = decode(rows[0], **last)
        self.assertEqual(record["predicted_rel"], [[[2, 2, 0, 0, "usedFor"]], []])
        self.assertEqual(
            record["predicted_ner"], [[[0, 0, "Task"], [2, 2, "MLModel"]], []]
        )
        last["alpha"] = 0
        self.assertEqual(
            decode(rows[0], **last)["predicted_rel"], [[[0, 0, 2, 2, "usedFor"]], []]
        )

    def test_failing_shapes(self):
        doc, table, state = toy()
        first, _ = operating_points({"limits": params()})
        np.testing.assert_array_equal(cuts([doc, doc]), [0, 3, 6])
        for context in [
            [],
            [Context(None, table, (state[:1],))],
            [Context(None, table[:2], (state,))],
        ]:
            with self.assertRaises(ValueError):
                list(ballots([doc], table, Fixture(), context, **first))
        for change in [
            {"begin": 1.1},
            {"threshold": float("nan")},
            {"typo": 0},
            {"retain": 0.12},
        ]:
            with self.assertRaises(ValueError):
                operating_points({"limits": {**params(), **change}})

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            expected = hashlib.sha256(b"snapshot").hexdigest()
            for p in ("relations.json", "reader.safetensors", "pairnet.safetensors"):
                (d / p).write_bytes(b"snapshot")
            cfg = {"relations": expected, "taggers": [expected], "encoders": [expected]}
            validate_assets(cfg, [d], [d], d)
            (d / "pairnet.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                validate_assets(cfg, [d], [d], d)

    def test_paper_split_is_not_a_token_split(self):
        scores = np.array(
            [[[[2, 2, 2]] * 4, [[1, 2, 2]] * 4], [[[0, 2, 2]] * 4, [[2, 2, 2]] * 4]]
        )
        out, choices = choose_oof(scores)
        self.assertEqual(choices, [1, 0])
        self.assertAlmostEqual(f1(out.sum(0))[0], 0.25)
        report = stats(scores[1], scores[0])
        self.assertEqual(report["wins"]["ner"], 1)
        self.assertEqual(report["counts"]["re_plus"], [2, 4, 4])
        json.dumps(report, allow_nan=False)


class Setup(unittest.TestCase):
    def test_limited_inputs(self):
        listed = list(files(Path("data"), Path("model")))
        self.assertEqual(
            [p.name for p, *_ in listed[:3]],
            ["train.jsonl", "dev.jsonl", "vocabulary.json"],
        )
        self.assertTrue(all("test.jsonl" not in u for _, u, _, _ in listed))
        self.assertEqual(len(listed), 6)

    def test_existing_asset_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "x"
            key = hashlib.sha256(b"incomplete").hexdigest()
            with self.assertRaises(FileNotFoundError):
                prepare(p, "", key, 9)
            p.write_bytes(b"incomplete")
            prepare(p, "", key, 99)
            with self.assertRaises(ValueError):
                prepare(p, "", "no", 9, fetch=True)
            self.assertEqual(p.read_bytes(), b"incomplete")
