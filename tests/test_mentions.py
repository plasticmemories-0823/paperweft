"""Document-local phrase decisions, including nested and coextensive types."""

import unittest

import numpy as np

from paperweft.corpus import NER
from paperweft.mentions import NER_LIMITS, entities, peak_mentions, pool_repeats
from paperweft.tag import TARGETS, decode
from study.predict_pairnet import operating_points


class PhraseSelection(unittest.TestCase):
    def test_ner_upload_is_isolated_by_document(self):
        docs = [
            {"doc_id": "i", "sentences": [["Atlas"], [], ["x", "Y"]]},
            {"doc_id": "j", "sentences": [["Atlas"]]},
        ]
        scores = np.zeros((4, TARGETS))
        scores[:, NER.index("MLModel")] = [0.34, 0.65, 0.22, 1.0]
        first, second = list(entities(docs, scores, NER_LIMITS))
        self.assertEqual(first["predicted_ner"], [[], [], [[1, 2, "MLModel"]]])
        self.assertEqual(second["predicted_ner"], [[[0, 0, "MLModel"]]])
        self.assertEqual(first["predicted_rel"], [[], [], []])
        with self.assertRaises(ValueError):
            list(entities(docs[:1], scores, NER_LIMITS))

    def test_weak_boundaries_with_an_interior_peak(self):
        scores = np.zeros((5, TARGETS))
        scores[:, NER.index("Method")] = [0.22, 0.52, 0.23, 0.0, 0.33]
        scores[:3, NER.index("Dataset")] = [0.30, 0.29, 0.33]
        proposed = decode([scores], 0.21, 0.8)
        self.assertEqual(len(proposed[0]), 3)
        self.assertEqual(peak_mentions(proposed, [scores], 0.36), [[[0, 2, "Method"]]])

    def test_sharp_boundary_and_empty_sentence(self):
        x = np.zeros((4, TARGETS))
        x[:, NER.index("Task")] = [0.50, 0.28, 0.38, 0.22]
        x[2, NER.index("Task") + len(NER)] = 0.9
        parts = [x[:1], x[:0], x]
        proposals = decode(parts, 0.21, 0.80)
        self.assertEqual(
            peak_mentions(proposals, parts, 0.36),
            [[[0, 0, "Task"]], [], [[1, 2, "Task"], [3, 4, "Task"]]],
        )
        with self.assertRaises(ValueError):
            peak_mentions([[[0, 1, "Task"]]], parts[:1], 0.36)

    def test_context_is_local_and_preserves_case_and_start_positions(self):
        x = np.zeros((7, TARGETS))
        x[0, :] = 1
        saved = x.copy()
        tokens = [["LSTM", "lstm", "!!!", "A"], ["A", "LSTM", "!!!"]]
        pooled = pool_repeats(tokens, x, 0.20)
        np.testing.assert_array_equal(x, saved)
        np.testing.assert_allclose(pooled[:, 0], [0.90, 0, 0, 0, 0, 0.10, 0])
        np.testing.assert_array_equal(pooled[:, len(NER) :], x[:, len(NER) :])
        np.testing.assert_array_equal(pool_repeats(tokens[1:], x[4:], 0.20), x[4:])
        with self.assertRaises(ValueError):
            pool_repeats(tokens, x[:2], 0.20)
        with self.assertRaises(ValueError):
            pool_repeats(tokens, x, 2)

    def test_backward_compatible_recipe(self):
        cfg = {
            "limits": {
                "cut": 0.15,
                "begin": 0.8,
                "retain": 0.35,
                "tag_weight": 0.5,
                "threshold": 0.18,
                "exponent": 1.0,
                "alpha": 0.8,
            }
        }
        first, last = operating_points(cfg)
        self.assertNotIn("consistency", first)
        self.assertNotIn("peak", last)
        cfg["mentions"] = {"peak": True, "consistency": 0.15}
        first, last = operating_points(cfg)
        self.assertEqual(first["consistency"], 0.15)
        self.assertIs(last["peak"], True)
        for invalid in (
            {"peak": True, "consistency": float("nan")},
            {"peak": "no", "consistency": 0},
            {"peak": 1, "consistency": 0.1},
            {"gate": 0.35},
        ):
            with self.assertRaises(ValueError):
                operating_points({**cfg, "mentions": invalid})
