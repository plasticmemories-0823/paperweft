"""Fit the two lightweight mention heads on held-out reader emissions."""

from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
import numpy as np

from paperweft.corpus import NER, source_docs
from paperweft.measure import Counts, overlap
from paperweft.tag import TARGETS

from . import folds
from .features import candidates, export, require
from .model import HEADS, ROUNDS, Calibrator, check_schema, contract, load
from .policy import decode, options

PARAMS = {
    "objective": "binary",
    "verbosity": -1,
    "num_leaves": 13,
    "learning_rate": 0.058,
    "min_data_in_leaf": 96,
    "max_bin": 127,
    "min_gain_to_split": 0.12,
    "lambda_l2": 5.0,
    "max_depth": 5,
    "feature_fraction": 0.83,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 1,
    "seed": 7812,
    "feature_fraction_seed": 55833,
}


def targets(spans, pooled, gold):
    """Two training labels, never called by inference."""
    anchors = defaultdict(set)
    truth = set()
    for s, mentions in enumerate(gold):
        for a, b, kind in mentions:
            k = NER.index(kind)
            pivot = a + int(pooled[a : b + 1, k].argmax())
            anchors[s, k].add(pivot)
            truth.add((s, a, b, k))
    y = np.array(
        [(any(a <= p <= b for p in anchors[s, k]), (s, a, b, k) in truth) for s, a, b, k in spans],
        dtype=np.int8,
    )
    require((y[:, 0] >= y[:, 1]).all(), "Missing anchor for exact match")
    return y


def fold_arrays(cache, docs, indices, fold, corpus_hash, source_hash, receipts):
    lengths = [folds.token_count(docs[j]) for j in indices]
    size = sum(lengths)
    arrays = []
    for reader, recipe in folds.RECIPES.items():
        name = f"f{fold}-{reader}"
        directory = cache / name
        file = directory / "omitted.npy"
        packet = (directory / "receipt.json").read_bytes()
        meta = json.loads(packet)
        require(
            meta["reader"] == reader
            and meta["fold"] == fold
            and tuple(meta["recipe"]) == recipe
            and meta["source"] == source_hash
            and meta["training"] == corpus_hash
            and meta["held_indices"] == indices
            and meta["held_lengths"] == lengths
            and meta["n_train"] + size == meta["total"] == folds.COUNT
            and meta["n_held"] == size
            and meta["omitted_sha256"] == folds.sha(file),
            "Reader provenance mismatch",
        )
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        require(
            data.shape == (size, TARGETS) and data.dtype == np.float32, "Bad held-out reader shape"
        )
        receipts[name] = sha256(packet).hexdigest()
        arrays.append(data)
    off = 0
    for j, n in zip(indices, lengths, strict=True):
        yield j, [a[off : off + n] for a in arrays]
        off += n
    require(off == size, "Unconsumed reader rows")


def fit_heads(x, y, weights):
    """Train one presence tree ensemble and one exact-match ensemble."""
    require(
        y.shape == (len(x), 2)
        and weights.shape == (len(x),)
        and np.isfinite(weights).all()
        and (weights > 0).all(),
        "Misaligned calibration table",
    )
    weights = weights / weights.mean()
    trees = []
    for column in y.T:
        require(np.array_equal(np.unique(column), [0, 1]), "Degenerate binary labels")
        data = lgb.Dataset(x, label=column, weight=weights)
        model = lgb.train(PARAMS, data, num_boost_round=ROUNDS)
        require(model.num_trees() == ROUNDS, "Unexpected early stopping")
        trees.append(model)
    return Calibrator(tuple(trees))


def counts(doc, spans):
    loose, strict = Counts(), Counts()
    for proposed, reference in zip(spans, doc["ner"], strict=True):
        loose.add(proposed, reference, overlap)
        strict.add(proposed, reference, lambda x, y: x == y)
    return [loose.hits, loose.proposed, loose.gold, strict.hits]


def article_blocks(docs, indices):
    """Split only among articles omitted by the very same reader models."""

    def key(j):
        return sha256(("paperweft/margin/27/" + docs[j]["doc_id"]).encode()).digest()

    ordered = sorted(indices, key=key)
    return [ordered[i::3] for i in range(3)]


def crosscheck(docs, items, x, y, weights, report):
    ids = [j for j, _, _ in items]
    owners = np.repeat(ids, [len(t.spans) for _, t, _ in items])
    for block, held in enumerate(article_blocks(docs, ids)):
        train = ~np.isin(owners, held)
        require(train.any() and not set(owners[train]).intersection(held), "Invalid inner holdout")
        model = fit_heads(x[train], y[train], weights[train])
        for j, table, info in items:
            if j not in held:
                continue
            require(report[j] is None, "Article scored twice")
            doc = docs[j]
            keep, _ = decode(info, model.probabilities(table))

            def grade(flag, doc=doc, table=table):
                return counts(doc, export(len(doc["sentences"]), table, flag))

            report[j] = {
                "block": block,
                "baseline": grade(table.baseline),
                "prediction": grade(keep),
            }
        del model
        gc.collect()


def fit_fold(cache, docs, indices, k, corpus_hash, source_hash, receipts, report):
    items = []
    y = []
    weights = []
    for j, readers in fold_arrays(cache, docs, indices, k, corpus_hash, source_hash, receipts):
        doc = docs[j]
        table, pooled = candidates(folds.mask([doc])[0], readers)
        check_schema(table)
        info = options(table, pooled) if report is not None else None
        items.append((j, table, info))
        y.append(targets(table.spans, pooled, doc["ner"]))
        weights.append(1.0 / np.sqrt(table.multiplicity.astype(float)))
    x = np.concatenate([table.features for _, table, _ in items])
    labels = np.concatenate(y)
    w = np.concatenate(weights)
    if report is not None:
        crosscheck(docs, items, x, labels, w, report)
    return x, labels, w


def save(model, directory, receipt):
    """Write a fresh directory and supply its manifest digest to the caller."""
    directory.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, tree in zip(HEADS, model.heads, strict=True):
        payload = tree.model_to_string().encode("utf8")
        digests[name] = sha256(payload).hexdigest()
        with (directory / (name + ".model")).open("xb") as stream:
            stream.write(payload)
    manifest = directory / "manifest.json"
    folds.write(
        manifest,
        {
            "contract": contract(),
            "heads": digests,
            "lightgbm": lgb.__version__,
            "training": receipt,
        },
    )
    return folds.sha(manifest)


def train(data, cache, output, *, check_folds=False, reader_source_sha256=None):
    require(not output.exists(), "Choose a fresh output directory")
    source_hash = (
        reader_source_sha256 if reader_source_sha256 is not None else folds.sha(folds.__file__)
    )
    require(
        len(source_hash) == 64 and all(c in "0123456789abcdef" for c in source_hash),
        "Pass the lowercase SHA-256 of the reader training script",
    )
    docs = list(source_docs(data, "train"))
    corpus_hash = folds.sha(data / "train.jsonl")
    assignment = folds.split(docs)
    report = [None] * len(docs) if check_folds else None
    receipts = {}
    blocks = []
    for k in range(folds.K):
        indices = [j for j, f in enumerate(assignment) if k == f]
        blocks.append(fit_fold(cache, docs, indices, k, corpus_hash, source_hash, receipts, report))
        print(
            "Verified fold", k, "papers", len(indices), "proposals", len(blocks[-1][0]), flush=True
        )
        gc.collect()
    if check_folds:
        require(all(row is not None for row in report), "Missing article score")
    del docs
    x, y, w = (np.concatenate(columns) for columns in zip(*blocks, strict=True))
    del blocks
    gc.collect()
    model = fit_heads(x, y, w)
    receipt = {
        "reader_receipts": receipts,
        "reader_source": source_hash,
        "training": corpus_hash,
        "articles": len(assignment),
        "proposals": len(x),
        "params": PARAMS,
    }
    digest = save(model, output, receipt)
    restored = load(output, digest)
    for left, right in zip(model.heads, restored.heads, strict=True):
        require(
            np.array_equal(left.predict(x, num_threads=1), right.predict(x, num_threads=1)),
            "Reloaded calibration scores changed",
        )
    if check_folds:
        folds.write(
            output / "held-counts.json",
            {
                "outer": assignment,
                "articles": report,
                "columns": ["matches", "predicted", "gold", "exact_matches"],
            },
        )
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--check-folds",
        action="store_true",
        help="Also perform nine held-article calibration checks",
    )
    parser.add_argument(
        "--reader-source-sha256",
        help="Expected digest of the script producing an archived reader cache",
    )
    args = parser.parse_args()
    digest = train(
        args.data,
        args.cache,
        args.output,
        check_folds=args.check_folds,
        reader_source_sha256=args.reader_source_sha256,
    )
    print("Manifest SHA-256", digest)


if __name__ == "__main__":
    main()
