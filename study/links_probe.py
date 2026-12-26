"""Local relation check on the 80/10 GSAP-ERE training/validation split only."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from paperweft.corpus import digest
from paperweft.corpus import source_docs as documents
from paperweft.links import Links, fit, select
from paperweft.links_features import BITS, ENTITY_TYPES, SYMMETRIC


def noisy(sentences, entities, seed):
    """Drop, mistype and move some proposed spans without consulting any edges."""
    rng = random.Random(seed)
    result = []
    offset = 0
    for sent, ents in zip(sentences, entities, strict=True):
        guessed = set()
        for a, b, t in ents:
            if rng.random() < 0.18:
                continue
            if rng.random() < 0.11:
                t = rng.choice([label for label in ENTITY_TYPES if label != t])
            if rng.random() < 0.2:
                a = max(offset, min(b, a + rng.choice((-1, 1))))
                b = max(a, min(offset + len(sent) - 1, b + rng.choice((-1, 1))))
            guessed.add((a, b, t))
            if rng.random() < 0.17:
                k = rng.randrange(len(sent))
                guessed.add(
                    (
                        k + offset,
                        min(offset + len(sent) - 1, k + offset + rng.randrange(3)),
                        rng.choice(ENTITY_TYPES),
                    )
                )
        result.append([list(e) for e in sorted(guessed)])
        offset += len(sent)
    return result


def records(entities, relations):
    by_span = defaultdict(int)
    for a, b, label in entities:
        by_span[(a, b)] |= BITS[label]
    grouped = defaultdict(set)
    for a, b, c, d, rel in relations:
        left, right = (a, b), (c, d)
        if left not in by_span or right not in by_span:
            raise ValueError("relation missing an endpoint")
        if rel in SYMMETRIC and left > right:
            left, right = right, left
        grouped[rel].add(((*left, by_span[left]), (*right, by_span[right])))
    return grouped


def match_count(proposed, gold, symmetric, partial):
    """Maximum one-to-one overlap with intersecting endpoint types."""

    def same(p, g):
        limits = (p[0] <= g[1] and g[0] <= p[1]) if partial else p[:2] == g[:2]
        return limits and bool(p[2] & g[2])

    compatible = []
    for a, b in proposed:
        compatible.append(
            [
                j
                for j, (c, d) in enumerate(gold)
                if (same(a, c) and same(b, d))
                or (symmetric and same(a, d) and same(b, c))
            ]
        )
    assignments = {}

    def claim(i, seen):
        for j in compatible[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assignments or claim(assignments[j], seen):
                assignments[j] = i
                return True
        return False

    return sum(claim(i, set()) for i in range(len(compatible)))


def rates(stats):
    tp, denom, needed = stats
    return {
        "tp": tp,
        "predicted": denom,
        "gold": needed,
        "precision": tp / max(1, denom),
        "recall": tp / max(1, needed),
        "f1": 2 * tp / max(1, denom + needed),
    }


def score(decisions, threshold, partial=True):
    totals = defaultdict(lambda: [0, 0, 0])
    doc_counts = []
    for gold, entities, guesses in decisions:
        proposed = select(guesses, len(entities), threshold)
        own = [0, 0, 0]
        for known, spans, pred in zip(gold, entities, proposed, strict=True):
            grouped = records(spans, pred)
            for label in known.keys() | grouped.keys():
                a = grouped.get(label, ())
                b = known.get(label, ())
                found = match_count(a, b, label in SYMMETRIC, partial)
                for j, item in enumerate([found, len(a), len(b)]):
                    totals[label][j] += item
                    own[j] += item
        doc_counts.append(own)
    return {
        **rates([sum(col) for col in zip(*doc_counts, strict=True)]),
        "per_label": {k: rates(v) for k, v in sorted(totals.items())},
        "per_paper": [rates(v) for v in doc_counts],
    }


def measure(model, docs, entity_file=None):
    if entity_file is not None:
        with Path(entity_file).open(encoding="utf8") as source:
            external = [json.loads(line) for line in source]
        lookup = {obj["doc_id"]: obj for obj in external}
        if len(lookup) != len(external) or lookup.keys() != {d["doc_id"] for d in docs}:
            raise ValueError("unexpected validation documents")
        cases = ("supplied",)
    else:
        lookup = {}
        cases = ("gold_entities", "corrupted_entities")
    report = {}
    for mode in cases:
        start = time.monotonic()
        decisions = []
        for i, doc in enumerate(docs):
            text = doc["sentences"]
            if mode == "supplied":
                record = lookup[doc["doc_id"]]
                if "sentences" in record and record["sentences"] != text:
                    raise ValueError("token mismatch")
                spans = record["predicted_ner"]
            else:
                spans = (
                    doc["ner"]
                    if mode == "gold_entities"
                    else noisy(text, doc["ner"], 701 + i)
                )
            guesses = model.candidates(text, spans)
            gold = [
                records(ent, rel)
                for ent, rel in zip(doc["ner"], doc["relations"], strict=True)
            ]
            decisions.append((gold, spans, guesses))
        seconds = time.monotonic() - start
        values = {}
        for threshold in (
            0.16,
            0.20,
            0.24,
            0.27,
            0.29,
            0.31,
            0.34,
            0.37,
            0.4,
            0.43,
            0.46,
            0.50,
            0.55,
        ):
            stats = score(decisions, threshold)
            values[str(threshold)] = round(stats["f1"], 6)
        partial = score(decisions, model.threshold, True)
        exact = score(decisions, model.threshold, False)
        report[mode] = {
            "partial": partial,
            "exact": exact,
            "sweep": values,
            "seconds": seconds,
        }
        print(
            mode,
            round(seconds, 2),
            {k: round(partial[k], 6) for k in ("precision", "recall", "f1")},
            round(exact["f1"], 6),
            values,
            flush=True,
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--entities", type=Path)
    p.add_argument("--train", action="store_true")
    args = p.parse_args()
    if args.report.exists():
        raise FileExistsError("choose an unused report path")
    report = {
        "split": "GSAP-ERE validation (dev.jsonl)",
        "data": {
            f: digest(args.data / f)
            for f in ("train.jsonl", "dev.jsonl", "vocabulary.json")
        },
    }
    if args.train:
        start = time.monotonic()
        spec = fit(documents(args.data, "train"), args.model)
        report["training_seconds"] = time.monotonic() - start
        print(
            "trained",
            spec["pairs"],
            "candidate pairs",
            len(spec["heads"]),
            "heads",
            round(report["training_seconds"], 2),
            "s",
            flush=True,
        )
    model = Links(args.model)
    report["threshold"] = model.threshold
    report["model_digest"] = digest(args.model / "relations.json")
    report["weights_bytes"] = sum(p.stat().st_size for p in args.model.iterdir())
    if args.entities is not None:
        report["entities_digest"] = digest(args.entities)
    report["scores"] = measure(model, list(documents(args.data, "dev")), args.entities)
    args.report.parent.mkdir(exist_ok=True, parents=True)
    with args.report.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
