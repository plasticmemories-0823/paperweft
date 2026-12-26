import unittest

from study.context_report import compare


def record(encoders, values):
    return {
        "recipe": {
            "protocol": "fixed",
            "taggers": ["reader_a", "reader_b"],
            "relations": "trees",
            "mentions": {"peak": True, "consistency": 0.15},
            "encoders": encoders,
        },
        "review": {
            "documents": 10,
            "choices": [{"tag_weight": x} for x in [0.0, 0.0, 0.5]],
            "metrics": ["ner", "re_plus"],
            "base": {"f1": {"re_plus": 0.39}},
            "grid_scores": [[0.7, v] for v in values],
            "selected_stats": {
                "f1": {"re_plus": max(values)},
                "wins": {"re_plus": 8},
                "paired_delta_q025": {},
                "paired_delta_q975": {},
            },
            "leave_one_out": {"f1": {}},
        },
        "recipe_sha256": "synthetic",
    }


def samples():
    return {
        "plain": record(["p"], [0.44, 0.45, 0.42]),
        "gap": record(["g"], [0.46, 0.45, 0.43]),
        "both": record(["p", "g"], [0.45, 0.46, 0.41]),
    }


class SameCandidates(unittest.TestCase):
    def test_counts_keep_fixed_decisions_separate(self):
        result = compare(samples())["variants"]
        gap = result["gap"]
        self.assertEqual(gap["fixed_entities_vs_plain"]["wins"], 1)
        self.assertEqual(gap["fixed_entities_vs_plain"]["ties"], 1)
        self.assertEqual(gap["all_profiles_vs_plain"]["wins"], 2)
        both = result["both"]
        self.assertGreater(both["fixed_entities_vs_plain"]["minimum"], 0)
        self.assertLess(both["all_profiles_vs_plain"]["minimum"], 0)

    def test_refuses_a_changed_experiment(self):
        for field, key, value in (
            ("recipe", "taggers", ["another_reader"]),
            ("recipe", "encoders", ["p"]),
            ("review", "documents", 11),
            ("review", "choices", []),
        ):
            rows = samples()
            rows["gap"][field][key] = value
            with self.assertRaises(ValueError):
                compare(rows)
