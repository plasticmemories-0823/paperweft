"""Compare plain, gap and averaged relation heads on the same validation grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperweft.corpus import digest


def read(folder):
    review = json.loads((folder / "review.json").read_bytes())
    recipe = json.loads((folder / "recipe.json").read_bytes())
    if (
        not review["checked_decoder"]
        or recipe["limits"] != review["choices"][review["selected"]]
        or review["mentions"] != recipe["mentions"]
        or len(review["choices"]) != len(review["grid_scores"])
    ):
        raise ValueError("Inconsistent recipe and scorecard")
    return {
        "review": review,
        "recipe": recipe,
        "recipe_sha256": digest(folder / "recipe.json"),
    }


def changes(left, right):
    delta = right - left
    return {
        "configurations": len(delta),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "minimum": float(delta.min()),
        "median": float(np.median(delta)),
        "maximum": float(delta.max()),
    }


def compare(inputs):
    first = inputs["plain"]
    for row in inputs.values():
        for key in ("protocol", "taggers", "relations", "mentions"):
            if row["recipe"][key] != first["recipe"][key]:
                raise ValueError("Unmatched upstream models or settings")
        for key in ("documents", "choices", "metrics", "base"):
            if row["review"][key] != first["review"][key]:
                raise ValueError("Unmatched validation documents or grid")
    plain, gap, both = (
        inputs[k]["recipe"]["encoders"] for k in ("plain", "gap", "both")
    )
    if len(plain) != 1 or len(gap) != 1 or plain == gap or both != plain + gap:
        raise ValueError("Expected two individual encoders followed by their mixture")
    fixed = np.array([r["tag_weight"] == 0 for r in first["review"]["choices"]])
    if not fixed.any():
        raise ValueError("No controlled comparisons with frozen entity proposals")
    k = first["review"]["metrics"].index("re_plus")
    reference = np.array(first["review"]["grid_scores"])[:, k]
    output = {}
    for name, row in inputs.items():
        review = row["review"]
        values = np.array(review["grid_scores"])[:, k]
        record = {
            "recipe_sha256": row["recipe_sha256"],
            "selected": review["selected_stats"]["f1"],
            "decision_leave_one_out": review["leave_one_out"]["f1"],
            "wins_over_tree": review["selected_stats"]["wins"],
            "paired_delta_q025": review["selected_stats"]["paired_delta_q025"],
            "paired_delta_q975": review["selected_stats"]["paired_delta_q975"],
        }
        if name != "plain":
            record["fixed_entities_vs_plain"] = changes(reference[fixed], values[fixed])
            record["all_profiles_vs_plain"] = changes(reference, values)
        output[name] = record
    return {
        "split": "GSAP-ERE labelled validation",
        "documents": first["review"]["documents"],
        "baseline": first["review"]["base"]["f1"],
        "variants": output,
        "scope": "All grid comparisons share the same papers.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plain", "gap", "both", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = compare({k: read(getattr(args, k)) for k in ("plain", "gap", "both")})
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for name, row in report["variants"].items():
        print(name, row["selected"], row.get("fixed_entities_vs_plain", {}))
