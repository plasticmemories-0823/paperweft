"""Run calibrated NER with a matched three-reader control on the same articles."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scibranch.assets import digest
from scibranch.provenance import DEFAULTS, corpus, read, unlabelled, write

from paperweft.measure import evaluate
from paperweft.mentions import NER_LIMITS, entities
from paperweft.submit import package, read_input, read_models
from scientific.anchor import apply, load
from study.assets import TRAIN

METRICS = ("ner", "ner_exact")
FIELDS = ("tp", "proposed", "gold")
BATCH = 6
CHUNK = 10


def f1(counts):
    hits, proposed, gold = counts
    return float(2 * hits / max(1, proposed + gold))


def assess(labels, before, after):
    """Paired comparison on ten labelled GSAP-ERE articles, pooled by mention."""
    if len(labels) != CHUNK:
        raise ValueError("Expected ten validation articles")
    pairs = []
    for label, left, right in zip(labels, before, after, strict=True):
        rows = [evaluate([label], [prediction]) for prediction in (left, right)]
        pairs.append([[[row[m][f] for f in FIELDS] for m in METRICS] for row in rows])
    result = summarize(pairs)
    for i, outputs in enumerate((before, after)):
        pooled = evaluate(labels, outputs)
        if [[pooled[m][f] for f in FIELDS] for m in METRICS] != result["totals"][i]:
            raise ValueError("Per-paper and pooled metrics disagree")

    return result


def summarize(pairs):
    """Recompute paired gates from integer counts with papers as sampling units."""
    counts = np.asarray(pairs)
    if (
        counts.shape != (CHUNK, 2, 2, 3)
        or counts.dtype.kind not in "iu"
        or counts.max() > 100_000_000
        or counts.min() < 0
        or np.any(counts[..., :1] > counts[..., 1:])
        or np.any(counts[:, :, 0, 1:] != counts[:, :, 1, 1:])
        or np.any(counts[:, 0, :, 2] != counts[:, 1, :, 2])
        or np.any(counts[:, :, 0, 0] < counts[:, :, 1, 0])
    ):
        raise ValueError("Invalid per-article counts")
    counts = counts.astype(np.int64)
    totals = counts.sum(axis=0)
    scores = [[f1(group) for group in side] for side in totals]

    def gain(pair):
        return f1(pair[1, 0]) - f1(pair[0, 0])

    wins = sum(gain(article) > 0 for article in counts)
    worst = min(gain(totals - article) for article in counts)
    gates = {
        "micro": gain(totals) >= 0.002,
        "wins": wins >= 6,
        "omit": worst > 0,
        "exact": scores[1][1] >= scores[0][1],
    }
    draws = np.random.default_rng(27027).integers(CHUNK, size=(4096, CHUNK))
    samples = counts[draws].sum(axis=1)
    values = 2 * samples[..., 0] / np.maximum(1, samples[..., 1:].sum(axis=-1))
    interval = np.quantile(values[:, 1] - values[:, 0], [0.025, 0.975], axis=0)
    return {
        "per_paper": counts.tolist(),
        "paired_interval": interval.tolist(),
        "totals": totals.tolist(),
        "f1": scores,
        "wins": wins,
        "minimum_leave_one_out": worst,
        "delta": gain(totals),
        "gates": gates,
        "eligible": all(gates.values()),
    }


def encode(args, docs, monitor):
    """Keep the readers separate to measure disagreement inside each span."""
    from scibranch.assessment import watch_modern
    from scibranch.reader import predict

    with watch_modern(monitor):
        scores = [
            read_models(args.modern, [folder], docs, args.device, BATCH, monitor=monitor)
            for folder in args.taggers
        ]
    scores.append(predict(args.base, args.trained, docs, args.device, monitor=monitor))
    return scores


def paired(docs, scores, model):
    """Confirm that the embedded control equals the original production decoder."""
    from scibranch.reader import vote

    old = np.mean(np.stack(scores[:2]), axis=0, dtype=np.float32)
    pooled = vote(old, scores[2], DEFAULTS["candidate_weight"])
    original = entities(docs, pooled, NER_LIMITS)
    results = apply(docs, scores, model)
    for expected, (control, _, _) in zip(original, results, strict=True):
        if expected != control:
            raise ValueError("Three-reader replay mismatch")
    return results


def review(receipt, identity, manifest, device, expected):
    """Require a passing local validation with the same model and runtime settings."""
    if (
        receipt.get("phase") != "validation"
        or receipt.get("task") != "NER"
        or receipt.get("input_sha256") != TRAIN["dev.jsonl"]
        or receipt.get("documents") != CHUNK
        or receipt.get("identity") != identity
        or receipt.get("device") != device
        or receipt.get("batch") != BATCH
        or receipt.get("chunk") != CHUNK
        or receipt.get("manifest") != manifest
    ):
        raise ValueError("Validation does not match this inference")
    result = receipt["metrics"]
    actual = summarize(result["per_paper"])
    if (
        result != actual
        or result["eligible"] is not True
        or not all(value is True for value in result["gates"].values())
        or (device == "cuda" and result["f1"][0][0] != expected)
    ):
        raise ValueError("Anchor validation failed")


def run(args):
    import torch
    from scibranch.ner import eligible, verify_identity
    from scibranch.safety import Watch

    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    identity = verify_identity(args)
    eligible(args.audit, identity)
    expected = read(args.audit)["replay"]["ner"]["f1_after"]
    validation = args.phase == "validation"
    source = args.source / "dev.jsonl" if validation else args.source
    src = digest(source)
    if validation:
        labels = corpus(args.source, "dev")
        docs = unlabelled(labels)
    else:
        if args.validation is None:
            raise ValueError("Supply the calibration validation receipt")
        review(read(args.validation), identity, args.manifest, args.device, expected)
        docs = read_input(args.source, args.phase)

    model = load(args.calibrator, args.manifest)
    monitor = Watch(args.device)
    monitor(starting=True)
    edits = Counter()
    before, after = [], []
    for start in range(0, len(docs), CHUNK):
        chunk = docs[start : start + CHUNK]
        scores = encode(args, chunk, monitor)
        for control, proposal, stats in paired(chunk, scores, model):
            before.append(control)
            after.append(proposal)
            edits.update(stats)
        del scores
    if digest(source) != src or verify_identity(args) != identity:
        raise RuntimeError("Input or checkpoint changed while running")
    result = {
        "phase": args.phase,
        "task": "NER",
        "documents": len(docs),
        "input_sha256": src,
        "identity": identity,
        "manifest": args.manifest,
        "device": args.device,
        "batch": BATCH,
        "chunk": CHUNK,
        "edits": dict(edits),
        "monitor": monitor.stats(),
    }
    if validation:
        result["metrics"] = assess(labels, before, after)
        if args.device == "cuda" and result["metrics"]["f1"][0][0] != expected:
            raise ValueError("CUDA control differs from the matched SciBERT audit")
        print("Control and calibrated F1", result["metrics"]["f1"])
    args.out.mkdir(parents=True)
    if not validation:
        result.update(package(args.out, docs, after))
    write(args.out / "receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "modern", "base", "trained", "recipe", "lock", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--taggers", type=Path, nargs=2, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument(
        "--phase", choices=("validation", "development", "evaluation"), required=True
    )
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--calibrator", type=Path, required=True)
    parser.add_argument("--manifest", required=True, help="Trusted model manifest SHA-256")
    parser.add_argument("--validation", type=Path, help="Matched validation receipt")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
