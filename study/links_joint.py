"""Compare fixed entity spans and confidence-weighted proposals on validation only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from paperweft.corpus import digest, source_docs
from paperweft.links import Links
from paperweft.measure import evaluate
from paperweft.tag import decode
from study.threshold import unpack


def infer(
    model, docs, parts, *, meta=False, cut=0.15, begin=0.8, retain=0.35, threshold=0.10
):
    outputs = []
    pos = 0
    for doc in docs:
        tokens = doc["sentences"]
        inputs = parts[pos : pos + len(tokens)]
        pos += len(tokens)
        if meta:
            entities, links = model.joint(
                tokens, inputs, cut=cut, begin=begin, retain=retain, threshold=threshold
            )
        else:
            entities = decode(inputs, retain, begin)
            links = model.predict(tokens, entities)
        outputs.append(
            {
                "doc_id": doc["doc_id"],
                "sentences": tokens,
                "predicted_ner": entities,
                "predicted_rel": links,
            }
        )
    if pos != len(parts):
        raise ValueError("trailing probability tables")
    return outputs


def contrast(truth, x, y):
    evidence = []
    for d, left, right in zip(truth, x, y, strict=True):
        a, b = (evaluate([d], [g])["re_plus"] for g in (left, right))
        evidence.append([[k["tp"], k["proposed"], k["gold"]] for k in (a, b)])
    packed = np.asarray(evidence)
    index = np.random.default_rng(712).integers(0, len(evidence), (4096, len(evidence)))
    stats = packed[index].sum(axis=1)
    score = 2 * stats[:, :, 0] / np.maximum(1, stats[:, :, 1:].sum(axis=-1))
    delta = score[:, 1] - score[:, 0]
    diff = []
    for i in range(len(truth)):
        a = np.delete(packed, i, axis=0).sum(0)
        f = 2 * a[:, 0] / np.maximum(1, a[:, 1:].sum(axis=1))
        diff.append(float(f[1] - f[0]))
    return {
        "per_document_counts": evidence,
        "paper_resampling_delta_95": np.quantile(delta, [0.025, 0.975]).tolist(),
        "leave_one_document_out_deltas": diff,
        "notes": "Validation operating points were explored on these ten documents. Descriptive variation only.",
    }


def check(data, weights, emissions):
    docs = list(source_docs(data, "dev"))
    parts = unpack(docs, np.load(emissions, allow_pickle=False))
    model = Links(weights)
    report = {
        "input": "labelled GSAP-ERE validation split",
        "documents": len(docs),
        "emissions": digest(emissions),
        "parameters": digest(weights / "relations.json"),
    }
    predictions = []
    for key, meta in (("fixed", False), ("joint", True)):
        start = time.monotonic()
        pred = infer(model, docs, parts, meta=meta)
        elapsed = time.monotonic() - start
        predictions.append(pred)
        report[key] = evaluate(docs, pred)
        print(
            key,
            {k: round(v["f1"], 6) for k, v in report[key].items()},
            round(elapsed, 2),
            "s",
            flush=True,
        )
        report[key]["seconds"] = elapsed
    report["diagnostics"] = contrast(docs, *predictions)
    print(
        "resampled difference",
        report["diagnostics"]["paper_resampling_delta_95"],
        flush=True,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "emissions", "report"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.report.exists():
        raise FileExistsError("choose an unused report path")
    result = check(a.data, a.model, a.emissions)
    a.report.parent.mkdir(exist_ok=True, parents=True)
    with a.report.open("x", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
