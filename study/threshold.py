"""Select a CPU operating point on the ten labelled validation articles."""

import argparse
import json
from pathlib import Path

import numpy as np

from paperweft.corpus import save, source_docs
from paperweft.measure import Counts, overlap
from paperweft.tag import TARGETS, decode


def unpack(documents, matrix):
    counts = [len(s) for d in documents for s in d["sentences"]]
    if matrix.shape != (sum(counts), TARGETS) or not np.isfinite(matrix).all():
        raise ValueError("validation shape mismatch")
    return np.split(matrix, np.cumsum(counts[:-1]))


def predict(docs, parts, cut, begin):
    i = 0
    for doc in docs:
        k = len(doc["sentences"])
        yield {
            "doc_id": doc["doc_id"],
            "sentences": doc["sentences"],
            "predicted_ner": decode(parts[i : i + k], cut, begin),
            "predicted_rel": [[] for _ in range(k)],
        }
        i += k


def run(folder, output, tag):
    docs = list(source_docs(folder, "dev"))
    part = unpack(docs, np.load(output / (tag + "-f32.npy"), allow_pickle=False))
    all_scores = []
    for cut in (0.19, 0.27, 0.35, 0.43, 0.51):
        for begin in (0.55, 0.8):
            acc = Counts()
            for doc, y in zip(docs, predict(docs, part, cut, begin), strict=True):
                for a, b in zip(y["predicted_ner"], doc["ner"], strict=True):
                    acc.add(a, b, overlap)
            stats = acc.result()
            all_scores.append({"cut": cut, "begin": begin, **stats})
            print(cut, begin, round(stats["f1"], 5), stats["proposed"], flush=True)
    best = max(all_scores, key=lambda s: s["f1"])
    (output / (tag + "-scores.json")).write_text(
        json.dumps(all_scores, indent=2) + "\n"
    )
    save(
        output / ("dev-" + tag + ".jsonl"),
        docs,
        predict(docs, part, best["cut"], best["begin"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("lab", type=Path)
    cli.add_argument("tag")
    args = cli.parse_args()
    run(args.lab / "training", args.lab / "ner", args.tag)
