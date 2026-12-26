"""Fit only operating points on GSAP-ERE's ten labelled validation articles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperweft.corpus import digest, source_docs
from paperweft.links import Links, keep_linked, select, weight_confidence
from paperweft.measure import evaluate
from paperweft.tag import decode
from study.threshold import unpack


def tables(model, docs, parts, *, cut, begin, retain):
    at = 0
    for d in docs:
        sentences = d["sentences"]
        probs = parts[at : at + len(sentences)]
        at += len(sentences)
        proposals = decode(probs, cut, begin)
        anchors = decode(probs, retain, begin)
        result = weight_confidence(
            proposals, probs, model.candidates(sentences, proposals)
        )
        yield (proposals, anchors, result)
    if at != len(parts):
        raise ValueError("Unconsumed passages")


def resolve(docs, choices, threshold):
    for doc, (proposals, anchors, edges) in zip(docs, choices, strict=True):
        links = select(edges, len(doc["sentences"]), threshold)
        yield {
            "doc_id": doc["doc_id"],
            "sentences": doc["sentences"],
            "predicted_ner": keep_linked(anchors, proposals, links),
            "predicted_rel": links,
        }


def score(training, link, readers, out):
    docs = list(source_docs(training, "dev"))
    model = Links(link)
    matrix = [np.load(p / "validation-f32.npy", allow_pickle=False) for p in readers]
    preds = np.mean(np.stack(matrix), axis=0, dtype=np.float32)
    parts = unpack(docs, preds)
    trials = []
    for cut, begin, retain in [
        (0.15, 0.8, 0.35),
        (0.14, 0.55, 0.38),
        (0.23, 0.75, 0.40),
        (0.30, 0.8, 0.47),
        (0.12, 0.75, 0.46),
    ]:
        options = {"cut": cut, "begin": begin, "retain": retain}
        possible = list(tables(model, docs, parts, **options))
        for t in [0.06, 0.10, 0.14, 0.18, 0.22, 0.3]:
            outputs = list(resolve(docs, possible, t))
            result = evaluate(docs, outputs)
            trials.append({"params": {**options, "threshold": t}, "metrics": result})
        print(
            options,
            [round(k["metrics"]["re_plus"]["f1"], 4) for k in trials[-6:]],
            flush=True,
        )

    # Require a material relation gain to justify giving up entity consistency.
    def reward(trial):
        result = trial["metrics"]
        return result["re_plus"]["f1"] + 0.55 * result["ner"]["f1"]

    pick = max(trials, key=reward)
    params = {
        "description": "Two shifted views per encoder. Operating point selected on labelled validation only.",
        "reader_sha256": [digest(p / "reader.safetensors") for p in readers],
        "relations_sha256": digest(link / "relations.json"),
        "objective": "partial RE+ F1 plus 0.55 times partial NER F1",
        "recommended": pick,
        "grid": trials,
    }
    with out.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(params, indent=2) + "\n")
    print(
        "picked",
        pick["params"],
        {k: round(v["f1"], 6) for k, v in pick["metrics"].items()},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("training", "links", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("readers", nargs="+", type=Path)
    a = p.parse_args()
    score(a.training, a.links, a.readers, a.out)
