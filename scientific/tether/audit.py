"""Audit paired per-paper counts and the predeclared ERE acceptance rules."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from residual.audit import FINGERPRINTS, ORDER, checked, fraction, total

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
SYSTEMS = ("original", "residual", "tether_wide", "tether")
REFERENCE = "037d09459b932e16a521c653f637d4a04fc1a30175abc394ed0a2699b13d75e4"
READER = "c7d176899afc0e5e51a2662bf0106afb54ea5383860d21a1bd838e1f3986f1cf"


def verify_counts(values):
    counts = np.asarray(values)
    if (
        counts.shape != (10, 4, 3)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts > 10_000_000).any()
        or (counts[..., 0] > counts[..., 1:].min(axis=2)).any()
    ):
        raise ValueError("Expected valid integer triples for ten articles and four metrics")
    return counts.astype(np.int64, copy=False)


def f1(counts):
    x = np.asarray(counts)
    return 2 * x[..., 0] / np.maximum(1, x[..., 1] + x[..., 2])


def pairing(new, old, bootstrap=False):
    new = np.asarray(new, dtype=np.int64)
    old = np.asarray(old, dtype=np.int64)
    if (
        new.shape != old.shape
        or new.ndim != 3
        or new.shape[1:] != (4, 3)
        or not np.array_equal(new[:, :, 2], old[:, :, 2])
    ):
        raise ValueError("Incompatible samples")
    nt, ot = new.sum(axis=0), old.sum(axis=0)
    delta = f1(new) - f1(old)
    leave = f1(nt - new) - f1(ot - old)
    result = dict(
        counts=nt.tolist(),
        by_paper=new.tolist(),
        f1=f1(nt).tolist(),
        delta=(f1(nt) - f1(ot)).tolist(),
        wins=(delta > 0).sum(axis=0).tolist(),
        losses=(delta < 0).sum(axis=0).tolist(),
        ties=(delta == 0).sum(axis=0).tolist(),
        omit_one_min=leave.min(axis=0).tolist(),
        omit_one_max=leave.max(axis=0).tolist(),
        omissions=leave.tolist(),
        paper_delta=delta.tolist(),
    )
    if bootstrap:
        sampling = np.random.default_rng(7121).integers(0, len(new), (4096, len(new)))
        diff = f1(new[sampling].sum(axis=1)) - f1(old[sampling].sum(axis=1))
        result["interval"] = np.quantile(diff, [0.025, 0.975], axis=0).tolist()
    return result


def gates(new, old):
    """Use integer fractions at both inclusive limits and for all ten omissions."""
    a, b = verify_counts(new), verify_counts(old)
    if not np.array_equal(a[:, :, 2], b[:, :, 2]):
        raise ValueError("Unpaired articles")
    candidate = a[:, 2].tolist()
    original = b[:, 2].tolist()
    gain = fraction(total(candidate)) - fraction(total(original))
    exact = fraction(total(a[:, 3].tolist())) - fraction(total(b[:, 3].tolist()))
    wins = sum(fraction(r) > fraction(s) for r, s in zip(candidate, original, strict=True))
    positive = all(
        fraction(total(candidate[:i] + candidate[i + 1 :]))
        > fraction(total(original[:i] + original[i + 1 :]))
        for i in range(10)
    )
    return {
        "gain": gain >= Fraction(4, 1000),
        "majority": wins >= 6,
        "omissions": positive,
        "exact_relation": exact >= Fraction(-2, 1000),
    }


def baseline(evidence=EVIDENCE):
    earlier = checked(evidence / "residual/fresh.json", FINGERPRINTS["fresh.json"])
    if earlier["metrics"] != ORDER:
        raise ValueError("Unexpected control metrics")
    return {k: earlier["records"][k]["by_paper"] for k in ("original", "residual")}


def compare(counts, history):
    if set(counts) != set(SYSTEMS):
        raise ValueError("Expected both wide graphs and their residual predictions")
    rows = {k: verify_counts(counts[k]) for k in SYSTEMS}
    prior = rows["residual"]
    rules = gates(rows["tether"], prior)
    if set(history) != {"original", "residual"}:
        raise ValueError("Missing matched control")
    matched = all(np.array_equal(rows[k], verify_counts(history[k])) for k in history)
    records = {k: pairing(v, prior, bootstrap=k == "tether") for k, v in rows.items()}
    return {
        "metrics": ORDER,
        "records": records,
        "wide_comparison": pairing(rows["tether_wide"], rows["original"]),
        "gates": rules,
        "historical_controls_match": matched,
        "accepted": matched and all(rules.values()),
    }


def reference(evidence=EVIDENCE):
    record = checked(HERE / "reference.json", REFERENCE)
    if (
        record["metric_order"] != ORDER
        or record["reader"] != READER
        or record["steps"] != sum(record["training_steps"])
        or record["steps"] != 1612
        or record["coverage"]["pairs"] != record["coverage"]["voted"]
    ):
        raise ValueError("Unexpected reader or coverage")
    report = compare(record["counts"], baseline(evidence))
    if not report["accepted"]:
        raise ValueError("The archived comparison did not pass every criterion")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    row = reference(args.evidence)["records"]["tether"]
    print(
        "Archived validation passed. Overlap and exact RE+",
        row["f1"][2:],
        "gains",
        row["delta"][2:],
        "wins",
        row["wins"][2:],
    )


if __name__ == "__main__":
    main()
