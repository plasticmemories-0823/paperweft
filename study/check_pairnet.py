"""Calibrate a declared grid on the ten labelled validation papers.

This is a validation comparison. All checkpoints have seen aggregate validation
metrics for early stopping. Leaving out one paper below tests only the final
mix and decision rules, not the complete training pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from paperweft.corpus import digest, source_docs
from paperweft.joint import anchors as make_anchors
from paperweft.links import Links, keep_linked, select
from paperweft.measure import evaluate
from paperweft.spans import CODES
from paperweft.stack import ballots, cache_views, check_weights, decode
from study.links_joint import infer
from study.predict_pairnet import operating_points
from study.threshold import unpack

METRICS = ("ner", "re_plus", "ner_exact", "re_plus_exact")
PROFILES = (
    (0.00, 0.15, 0.80, 0.35),
    (0.33, 0.15, 0.80, 0.35),
    (0.33, 0.22, 0.70, 0.40),
    (0.33, 0.12, 0.80, 0.39),
    (0.55, 0.15, 0.70, 0.40),
)
PEAK_PROFILES = (
    (0.00, 0.21, 0.80, 0.36),
    (0.33, 0.21, 0.80, 0.36),
    (0.33, 0.15, 0.80, 0.36),
    (0.50, 0.21, 0.80, 0.36),
    (0.50, 0.15, 0.80, 0.36),
)
ALPHAS = (0.38, 0.68, 0.91)
LEVELS = (0.14, 0.18, 0.225, 0.265)
EXPONENTS = (0.80, 1.1)


def counts(docs, pred):
    return np.array(
        [
            [[report[k][t] for t in ("tp", "proposed", "gold")] for k in METRICS]
            for report in (evaluate([x], [y]) for x, y in zip(docs, pred, strict=True))
        ],
        dtype=np.int64,
    )


def f1(result):
    c = np.asarray(result)
    return 2 * c[..., 0] / np.maximum(1, c[..., 1] + c[..., 2])


def objective(by_paper):
    # Pooling is the ranking rule. Also keep a paper-balanced term so
    # that one large article cannot decide the entire blend.
    pool = f1(by_paper.sum(axis=-3))
    avg = f1(by_paper).mean(axis=-2)
    combined = 0.70 * pool + 0.30 * avg
    return combined[..., 1] + 0.55 * combined[..., 0]


def rank_choices(entries):
    scores = objective(entries)
    return int(np.argmax(scores))


def choose_oof(entries):
    result = []
    which = []
    for i in range(entries.shape[1]):
        j = rank_choices(np.delete(entries, i, axis=1))
        result.append(entries[j, i])
        which.append(j)
    return np.asarray(result), which


def stats(values, base):
    rng = np.random.default_rng(23117)
    samples = rng.integers(0, len(base), size=(4096, len(base)))
    delta = f1(values[samples].sum(1)) - f1(base[samples].sum(1))
    leave = f1(values.sum(0) - values) - f1(base.sum(0) - base)
    totals = values.sum(0)

    def numbers(a):
        return dict(zip(METRICS, np.asarray(a).tolist(), strict=True))

    return {
        "f1": numbers(f1(totals)),
        "counts": numbers(totals),
        "wins": numbers((f1(values) > f1(base)).sum(0)),
        "leave_one_out_min": numbers(leave.min(0)),
        "leave_one_out_max": numbers(leave.max(0)),
        "paired_delta_q025": numbers(np.quantile(delta, 0.025, axis=0)),
        "paired_delta_q975": numbers(np.quantile(delta, 0.975, axis=0)),
        "by_document": numbers(values.transpose(1, 0, 2)),
    }


def classify(doc, table, anchor, winning, threshold):
    edges = select(winning, len(doc["sentences"]), threshold)
    return {
        "doc_id": doc["doc_id"],
        "sentences": doc["sentences"],
        "predicted_ner": keep_linked(anchor, table.proposals, edges),
        "predicted_rel": edges,
    }


def run(args):
    start = time.monotonic()
    root = args.out
    root.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    docs = list(source_docs(args.data, "dev"))
    tree = Links(args.links)
    readers = [check_weights(p, "reader.safetensors")["weights"] for p in args.taggers]
    joint = [check_weights(p, "pairnet.safetensors")["weights"] for p in args.encoders]
    words = np.mean(
        [np.load(p / "validation-f32.npy", allow_pickle=False) for p in args.taggers],
        axis=0,
        dtype=np.float32,
    )
    contexts = [cache_views(p) for p in args.encoders]
    anchors = list(
        infer(
            tree,
            docs,
            unpack(docs, words),
            meta=True,
            cut=0.15,
            begin=0.8,
            retain=0.35,
            threshold=0.18,
        )
    )
    baseline = counts(docs, anchors)
    print("baseline", f1(baseline.sum(0)), flush=True)
    results = []
    config = []
    profiles = PEAK_PROFILES if args.peak else PROFILES
    mentions = {"peak": args.peak, "consistency": args.consistency}
    for profile in profiles:
        w, cut, begin, retain = profile
        choices = list(
            ballots(
                docs,
                words,
                tree,
                contexts,
                tag_weight=w,
                cut=cut,
                begin=begin,
                consistency=args.consistency,
            )
        )
        anchor = [
            make_anchors(r.document, r.graph, r.probabilities, retain, begin, args.peak)
            for r in choices
        ]
        for alpha in ALPHAS:
            best = []
            for row in choices:
                score = (1 - alpha) * row.graph.trees + alpha * row.neural
                labels = score[:, 1:].argmax(axis=1) + 1
                confidence = score[np.arange(len(labels)), labels]
                best.append((labels, confidence))
            for exponent in EXPONENTS:
                selected = []
                for row, (labels, probs) in zip(choices, best, strict=True):
                    values = probs * (row.graph.weights**exponent)
                    selected.append(
                        [
                            (pair, CODES[label], float(prob))
                            for pair, label, prob in zip(
                                row.graph.pairs, labels, values, strict=True
                            )
                            if prob >= min(LEVELS)
                        ]
                    )
                for threshold in LEVELS:
                    pred = [
                        classify(row.document, row.graph, anc, win, threshold)
                        for row, anc, win in zip(choices, anchor, selected, strict=True)
                    ]
                    results.append(counts(docs, pred))
                    config.append(
                        {
                            "tag_weight": w,
                            "cut": cut,
                            "begin": begin,
                            "retain": retain,
                            "threshold": threshold,
                            "alpha": alpha,
                            "exponent": exponent,
                        }
                    )
        matrix = np.array(results)
        idx = rank_choices(matrix)
        print(
            "grid",
            profile,
            len(results),
            "best",
            idx,
            f1(matrix[idx].sum(0)),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    idx = rank_choices(matrix)
    leave, which = choose_oof(matrix)
    recipe = {
        "taggers": readers,
        "encoders": joint,
        "relations": digest(args.links / "relations.json"),
        "protocol": "IE4ML validation grid 2"
        if args.peak
        else "IE4ML validation grid 1",
        "limits": config[idx],
        "mentions": mentions,
    }
    # Check the chosen row through the same decoder as an actual submission.
    first, last = operating_points(recipe)
    outputs = (
        decode(row, **last) for row in ballots(docs, words, tree, contexts, **first)
    )
    if not np.array_equal(counts(docs, outputs), matrix[idx]):
        raise RuntimeError("Selected recipe does not reproduce the validation scores")
    report = {
        "metrics": METRICS,
        "documents": len(docs),
        "profiles": list(profiles),
        "mentions": mentions,
        "checked_decoder": True,
        "choices": config,
        "selected": idx,
        "holdout_choices": which,
        "base": stats(baseline, baseline),
        "selected_stats": stats(matrix[idx], baseline),
        "leave_one_out": stats(leave, baseline),
        "grid_scores": f1(matrix.sum(axis=1)).tolist(),
        "limits": recipe["limits"],
        "warning": "Validation only. Leave-one-out applies to operating points, not early stopping.",
        "elapsed": round(time.monotonic() - start, 2),
    }
    for name, record in [("recipe", recipe), ("review", report)]:
        with (root / (name + ".json")).open("x", encoding="utf8", newline="\n") as fh:
            json.dump(record, fh, indent=2, allow_nan=False)
            fh.write("\n")
    print("selected", recipe["limits"], report["selected_stats"]["f1"], flush=True)
    print("leave one out", report["leave_one_out"]["f1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "links", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--taggers", type=Path, nargs="+", required=True)
    p.add_argument("--encoders", type=Path, nargs="+", required=True)
    p.add_argument("--peak", action="store_true", help="retain complete phrases")
    p.add_argument("--consistency", type=float, default=0.0)
    run(p.parse_args())
