"""Check the fixed admission criteria and the two relation scorers."""

from __future__ import annotations

import unittest

import numpy as np

from paperweft.corpus import NER

from . import audit


def synthetic_counts():
    # Ten papers, pooled partial F1 gain .004 and exact F1 drop .002 exactly.
    old = np.tile(
        np.array([[7, 10, 10], [5, 10, 10], [400, 1000, 1000], [350, 1000, 1000]]), (10, 1, 1)
    )
    new = old.copy()
    new[:6, 2, 0] += [5, 5, 5, 5, 10, 10]
    new[:, 3, 0] -= 2
    return new, old


class Admission(unittest.TestCase):
    def test_exact_thresholds_counts_and_bootstrap(self):
        new, old = synthetic_counts()
        self.assertTrue(all(audit.gates(new, old).values()))
        for k, j, gate in ((0, 2, "gain"), (0, 3, "exact_relation")):
            z = new.copy()
            z[k, j, 0] -= 1
            self.assertFalse(audit.gates(z, old)[gate])
        z = old.copy()
        z[0, 2, 0] += 40
        self.assertFalse(audit.gates(z, old)["omissions"])
        self.assertFalse(audit.gates(z, old)["majority"])
        z[0, 2, 2] += 1
        with self.assertRaises(ValueError):
            audit.gates(z, old)

        history = {"original": old, "residual": old}
        counts = dict(**history, tether_wide=new, tether=new)
        record = audit.compare(counts, history)
        self.assertTrue(record["accepted"])
        row = record["records"]["tether"]
        self.assertEqual(row["wins"][2], 6)
        self.assertEqual(row["ties"][2], 4)
        self.assertEqual(len(row["omissions"]), 10)
        self.assertEqual(np.shape(row["interval"]), (2, 4))
        self.assertAlmostEqual(row["delta"][2], 0.004)
        self.assertAlmostEqual(row["delta"][3], -0.002)
        changed = old.copy()
        changed[0, 0, 0] -= 1
        mismatch = audit.compare(counts, {**history, "original": changed})
        self.assertTrue(all(mismatch["gates"].values()))
        self.assertFalse(mismatch["accepted"])

    def test_reject_malformed_counts(self):
        new, old = synthetic_counts()
        for bad in (new.astype(float), new[:9], -new, new + [2000, 0, 0]):
            with self.assertRaises(ValueError):
                audit.gates(bad, old)
        with self.assertRaises(ValueError):
            audit.compare({}, {})

    def test_archived_result(self):
        report = audit.reference()
        self.assertTrue(report["historical_controls_match"] and report["accepted"])
        trial = report["records"]["tether"]
        self.assertEqual(trial["counts"][2:], [[1715, 3128, 3811], [1476, 3128, 3811]])
        self.assertEqual(trial["wins"][2:], [9, 7])
        self.assertAlmostEqual(trial["interval"][0][2], 0.005761742715433706)
        self.assertAlmostEqual(trial["interval"][1][2], 0.015088193355283268)

    def test_two_independent_matchers(self):
        from residual.replay import checked_counts

        d = {"doc_id": "sample", "sentences": [["m", "n", "o", "p"]]}
        truth = dict(
            d,
            ner=[[[0, 1, NER[1]], [3, 3, NER[3]]]],
            relations=[[[0, 1, 3, 3, "coreference"], [0, 1, 3, 3, "trainedOn"]]],
        )
        pred = dict(
            d,
            predicted_ner=[[[0, 0, NER[1]], [1, 1, NER[1]], [3, 3, NER[3]]]],
            predicted_rel=[
                [
                    [3, 3, 0, 0, "coreference"],
                    [1, 1, 3, 3, "coreference"],
                    [3, 3, 0, 0, "trainedOn"],
                ]
            ],
        )
        self.assertEqual(checked_counts(truth, pred)[2:], [[1, 3, 2], [0, 3, 2]])
        pred["predicted_ner"][0][-1][-1] = NER[4]
        self.assertEqual(checked_counts(truth, pred)[2][0], 0)
