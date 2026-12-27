"""Interface tests for the frozen three-reader NER comparison."""

import unittest
from copy import deepcopy

from paperweft.corpus import NER
from scientific.anchor_ner import BATCH, CHUNK, assess, review, summarize
from study.assets import TRAIN


def example():
    records, baseline, candidate = [], [], []
    for i in range(CHUNK):
        doc = {"doc_id": str(i), "sentences": [["River", "corpus", "appeared"]]}
        target = [[[0, 1, NER[0]]]]
        records.append(dict(doc, ner=target, relations=[[]]))
        noisy = [[[0, 0, NER[0]], [2, 2, NER[0]]]]
        baseline.append(dict(doc, predicted_ner=noisy, predicted_rel=[[]]))
        candidate.append(dict(doc, predicted_ner=target, predicted_rel=[[]]))
    return records, baseline, candidate


def receipt():
    return {
        "phase": "validation",
        "task": "NER",
        "documents": CHUNK,
        "input_sha256": TRAIN["dev.jsonl"],
        "identity": {"lock": "A"},
        "manifest": "B",
        "device": "cuda",
        "batch": BATCH,
        "chunk": CHUNK,
        "metrics": assess(*example()),
    }


def check(data):
    review(data, {"lock": "A"}, "B", "cuda", 2 / 3)


class TestAnchorRelease(unittest.TestCase):
    def test_paired_replay(self):
        result = receipt()
        check(result)
        metrics = result["metrics"]
        self.assertEqual(metrics["f1"], [[2 / 3, 0.0], [1.0, 1.0]])
        self.assertEqual(metrics["wins"], 10)
        self.assertGreater(metrics["minimum_leave_one_out"], 0.3)
        self.assertEqual(metrics["paired_interval"][0], metrics["paired_interval"][1])

    def test_wrong_source_or_run(self):
        data = receipt()
        for field in (
            "input_sha256",
            "identity",
            "manifest",
            "task",
            "phase",
            "device",
            "batch",
            "chunk",
            "documents",
        ):
            with self.subTest(field=field):
                changed = data.copy()
                del changed[field]
                with self.assertRaises(ValueError):
                    check(changed)
                changed[field] = "unexpected"
                with self.assertRaises(ValueError):
                    check(changed)

    def test_no_gain_even_with_stale_approval(self):
        data = receipt()
        docs, left, _ = example()
        data["metrics"] = assess(docs, left, left)
        self.assertFalse(data["metrics"]["eligible"])
        data["metrics"]["eligible"] = True
        data["metrics"]["gates"] = dict.fromkeys(data["metrics"]["gates"], True)
        with self.assertRaises(ValueError):
            check(data)

    def test_counts_bound_by_gold_and_proposals(self):
        pairs = receipt()["metrics"]["per_paper"]
        for values in ([2, 2, 1], [2, 1, 2], [0, -1, 1], [0.5, 1, 1]):
            bad = deepcopy(pairs)
            bad[0][0][0] = values
            with self.assertRaises(ValueError):
                summarize(bad)
        bad = deepcopy(pairs)
        bad[1][0][0][0] = 0
        bad[1][0][1][0] = 1
        with self.assertRaises(ValueError):
            summarize(bad)

    def test_unpaired_and_misaligned(self):
        docs, before, after = example()
        with self.assertRaises(ValueError):
            assess(docs, before, after[:-1])
        with self.assertRaises(ValueError):
            assess(docs, before, list(reversed(after)))
        with self.assertRaises(ValueError):
            assess(docs[:1], before[:1], after[:1])

    def test_one_article_cannot_carry_the_gain(self):
        docs, before, after = example()
        stats = assess(docs, before, after[:1] + before[1:])
        self.assertGreater(stats["delta"], 0.002)
        self.assertEqual(stats["minimum_leave_one_out"], 0)
        self.assertFalse(stats["eligible"])


if __name__ == "__main__":
    unittest.main()
