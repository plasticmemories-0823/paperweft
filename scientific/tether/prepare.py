"""Rebuild gold and out-of-fold sentence graphs from the 80 training articles."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scibranch.provenance import corpus, original, unlabelled, write
from scibranch.wordpiece import vocabulary

from paperweft.corpus import digest
from paperweft.joint import local
from paperweft.mentions import pool_repeats
from paperweft.spans import CODES, describe
from paperweft.tag import TARGETS, decode
from scientific.anchor import folds
from scientific.anchor.train import fold_arrays

from . import graph
from .alignment import labels

SEED = 5149
# Train the last epoch on reader errors. An unaligned edge can still send messages.
EPOCHS = ("gold", "held", "gold", "held")


def proposals(doc, views):
    """Decode the three held-out tag streams before accessing annotations."""
    if set(doc) != {"doc_id", "sentences"} or len(views) != 3:
        raise ValueError("Expected an unlabelled article and three reader streams")
    shape = (folds.token_count(doc), TARGETS)
    for a in views:
        if (
            a.dtype != np.float32
            or a.shape != shape
            or not np.isfinite(a).all()
            or (a < 0).any()
            or (a > 1).any()
        ):
            raise ValueError("Invalid held-out emissions")
    regular = np.mean(views[:2], axis=0, dtype=np.float32)
    scores = pool_repeats(doc["sentences"], regular * (1 - 1 / 3) + views[2] * (1 / 3), 0.15)
    return decode(local(doc, scores), 0.15, 0.80)


def held_mentions(docs, cache, train_hash, reader_hash, monitor):
    if tuple(folds.RECIPES) != ("m1", "m2", "s"):
        raise ValueError("Unexpected held-out reader order")
    split = folds.split(docs)
    by_article = [None] * len(docs)
    receipts = {}
    for f in range(folds.K):
        monitor()
        indices = [i for i, n in enumerate(split) if n == f]
        for i, views in fold_arrays(cache, docs, indices, f, train_hash, reader_hash, receipts):
            if i not in indices or by_article[i] is not None:
                raise ValueError("Repeated or in-fold article")
            by_article[i] = proposals(docs[i], views)
    if None in by_article or len(receipts) != 3 * folds.K:
        raise ValueError("Incomplete held-out predictions")
    return by_article, receipts


def fingerprint(rows):
    """Hash shape, content and positions in a portable order without saving graphs."""
    h = hashlib.sha256()
    for g in rows:
        for v in (g.ids, g.nodes, g.edges, g.labels):
            h.update(np.asarray([v.ndim, *v.shape], dtype="<i4").tobytes())
            h.update(v.astype("<i4", copy=False).tobytes())
        h.update(np.asarray([g.offset, g.reduced], dtype="<i4").tobytes())
    return h.hexdigest()


def plan(graphs):
    """Keep the exact shuffle state across epochs and cover every group once."""
    random = np.random.default_rng(SEED)
    sequence, epochs = [], []
    for epoch, kind in enumerate(EPOCHS):
        groups = graphs[kind]
        batches = graph.schedule(groups, random=random)
        if not groups or sorted(i for b in batches for i in b) != list(range(len(groups))):
            raise ValueError("Incomplete epoch")
        epochs.append(
            {
                "steps": len(batches),
                "sequence": hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
            }
        )
        sequence.extend((epoch, batch) for batch in batches)
    return sequence, epochs


def pack(data, cache, base, reader_hash=None, *, monitor=lambda: None):
    """Rebuild every graph in corpus order. Only fingerprints go to disk."""
    monitor()
    gold = corpus(data, "train")
    docs = unlabelled(gold)
    train_hash = digest(data / "train.jsonl")
    if reader_hash is None:
        reader_hash = digest(Path(folds.__file__))
    original(base, "config.json")
    held, receipts = held_mentions(docs, cache, train_hash, reader_hash, monitor)
    lookup = vocabulary(docs, base)
    graphs = {"gold": [], "held": []}
    counts = {k: Counter() for k in graphs}
    for i, (doc, truth, mentions) in enumerate(zip(docs, gold, held, strict=True)):
        if i % 4 == 0:
            monitor()
        words = graph.tokenized(doc, lookup)
        targets = describe(truth["ner"], relations=truth["relations"])[2]
        projected, _ = labels(mentions, truth)
        for k, nodes, y in (("gold", truth["ner"], targets), ("held", mentions, projected)):
            items, stats = graph.article(doc, words, nodes, y)
            if stats["pairs"] != len(y):
                raise ValueError("Inconsistent training pair count")
            for g in items:
                if (g.labels >= 0).any():
                    graphs[k].append(g)
                else:
                    stats.update(without_target=1)
            counts[k].update(stats)
    sequence, epochs = plan(graphs)
    summary = {
        "articles": len(docs),
        "training": train_hash,
        "seed": SEED,
        "codes": list(CODES),
        "reader_source": reader_hash,
        "receipts": receipts,
        "epochs": epochs,
        "counts": {k: dict(v) for k, v in counts.items()},
        "groups": {k: len(v) for k, v in graphs.items()},
        "fingerprints": {k: fingerprint(v) for k, v in graphs.items()},
    }
    return graphs, sequence, summary


def inputs(parser):
    for name in ("data", "cache", "base"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reader-source-sha256", help="Pin an older compatible fold trainer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.manifest.exists():
        raise FileExistsError(args.manifest)
    _, sequence, summary = pack(args.data, args.cache, args.base, args.reader_source_sha256)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    write(args.manifest, summary)
    print("Graphs", summary["groups"], "updates", len(sequence))


if __name__ == "__main__":
    main()
