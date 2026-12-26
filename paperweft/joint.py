"""Ensemble sparse directed relation votes with the earlier tree model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .links import keep_linked, select, weight_confidence
from .mentions import peak_mentions
from .spans import CODES, COLUMN, describe
from .tag import decode


@dataclass
class Chart:
    proposals: list
    pairs: list
    features: np.ndarray
    trees: np.ndarray
    weights: np.ndarray


def cuts(docs):
    return np.cumsum([0] + [sum(map(len, d["sentences"])) for d in docs])


def local(d, matrix):
    lengths = [len(s) for s in d["sentences"]]
    if sum(lengths) != len(matrix):
        raise ValueError("Article length mismatch")
    return np.split(matrix, np.cumsum(lengths[:-1]))


def chart(doc, scores, links, cut, begin):
    parts = local(doc, scores)
    proposals = decode(parts, cut, begin)
    pairs, features, _ = describe(proposals)
    rows, raw = links.score_matrix(doc["sentences"], proposals)
    if rows != pairs:
        raise RuntimeError("The two readers do not agree on the candidate order")
    trees = np.zeros((len(rows), len(CODES)), dtype=np.float32)
    for j, (label, _, _) in enumerate(links.heads):
        trees[:, COLUMN[label]] = raw[:, j]
    weights = weight_confidence(proposals, parts, [(p, 1, 1.0) for p in pairs])
    return Chart(
        proposals,
        pairs,
        features,
        trees,
        np.array([x[2] for x in weights], dtype=np.float64),
    )


def anchors(doc, table, scores, retain, begin, peak):
    parts = local(doc, scores)
    if peak:
        return peak_mentions(table.proposals, parts, retain)
    return decode(parts, retain, begin)


def finish(
    doc,
    table,
    scores,
    neural,
    *,
    alpha,
    threshold,
    retain,
    begin,
    exponent=1.0,
    peak=False,
):
    if not (
        0 <= alpha <= 1
        and 0 <= threshold <= 1
        and 0 <= retain <= 1
        and 0 <= begin <= 1
        and 0 <= exponent <= 3
    ):
        raise ValueError("Invalid cutoff or mixing weight")
    votes = (1 - alpha) * table.trees
    if alpha:
        if neural.shape != votes.shape or not np.isfinite(neural).all():
            raise ValueError("Bad neural votes")
        votes += alpha * neural
    if len(votes):
        winners = votes[:, 1:].argmax(axis=1) + 1
        confidence = votes[np.arange(len(winners)), winners] * (table.weights**exponent)
        chosen = [
            (p, CODES[k], float(s))
            for p, k, s in zip(table.pairs, winners, confidence, strict=True)
            if s > 0
        ]
    else:
        chosen = []
    links = select(chosen, len(doc["sentences"]), threshold)
    anchor = anchors(doc, table, scores, retain, begin, peak)
    return {
        "doc_id": doc["doc_id"],
        "sentences": doc["sentences"],
        "predicted_ner": keep_linked(anchor, table.proposals, links),
        "predicted_rel": links,
    }
