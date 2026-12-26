"""A paired diagnostic on labelled validation papers with both taggers frozen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperweft.corpus import digest, source_docs
from paperweft.joint import cuts, local
from paperweft.measure import Counts, overlap
from paperweft.mentions import NER_LIMITS, phrases
from paperweft.tag import decode


def measure(docs, emissions, *, peak, consistency):
    rows = []
    offsets = cuts(docs)
    for d, start, stop in zip(docs, offsets[:-1], offsets[1:], strict=True):
        values = emissions[start:stop]
        if peak:
            spans = phrases(d, values, **{**NER_LIMITS, "consistency": consistency})
        else:
            spans = decode(local(d, values), 0.35, 0.80)
        loose, exact = Counts(), Counts()
        for pred, gold in zip(spans, d["ner"], strict=True):
            loose.add(pred, gold, overlap)
            exact.add(pred, gold, lambda x, y: x == y)
        rows.append([loose.hits, exact.hits, loose.proposed, loose.gold])
    return np.asarray(rows)


def scores(rows):
    return 2 * rows[..., :2] / np.maximum(1, rows[..., 2:].sum(axis=-1, keepdims=True))


def report(docs, emissions):
    baseline = measure(docs, emissions, peak=False, consistency=0.0)
    result = {}
    for name, peak, weight in (
        ("single_threshold", False, 0.0),
        ("phrase_peaks", True, 0.0),
        ("phrase_peaks_with_repeats", True, NER_LIMITS["consistency"]),
    ):
        values = measure(docs, emissions, peak=peak, consistency=weight)
        delta = scores(values.sum(0) - values) - scores(baseline.sum(0) - baseline)
        partial, exact = scores(values.sum(0))
        wins = scores(values) > scores(baseline)
        result[name] = {
            "partial": float(partial),
            "exact": float(exact),
            "papers_won_partial": int(wins[:, 0].sum()),
            "papers_won_exact": int(wins[:, 1].sum()),
            "omit_one_partial_delta_min": float(delta[:, 0].min()),
            "omit_one_partial_delta_max": float(delta[:, 0].max()),
            "counts_by_paper": values.tolist(),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("taggers", type=Path, nargs="+")
    p.add_argument("--recipe", type=Path)
    args = p.parse_args()
    files = [folder / "validation-f32.npy" for folder in args.taggers]
    reference = list(source_docs(args.data, "dev"))
    matrix = np.mean([np.load(f, allow_pickle=False) for f in files], axis=0)
    results = report(reference, matrix)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(
            {
                "split": "GSAP-ERE labelled validation",
                "count_order": ["partial", "exact", "proposed", "gold"],
                "emissions": [digest(path) for path in files],
                "metrics": results,
                "caveat": "Thresholds explored on these papers. Descriptive only.",
            },
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    for key, row in results.items():
        print(key, "partial", row["partial"], "exact", row["exact"], flush=True)
    if args.recipe:
        bundle = {
            "task": "NER",
            "protocol": "IE4ML phrase peaks 1",
            "taggers": [digest(d / "reader.safetensors") for d in args.taggers],
            "limits": NER_LIMITS,
            "mentions": {"peak": True, "consistency": NER_LIMITS["consistency"]},
        }
        args.recipe.parent.mkdir(parents=True, exist_ok=True)
        with args.recipe.open("x", encoding="utf8", newline="\n") as f:
            json.dump(bundle, f, indent=2, allow_nan=False)
            f.write("\n")
