"""Map typed, directed edges onto word windows without leaking validation labels."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .corpus import BIDIRECTIONAL, REL
from .links import key_for
from .links_features import BITS, MAX_NEIGHBORS, Pair

CODES = (0,) + tuple(
    i
    for i in range(-len(REL), len(REL) + 1)
    if i and (i > 0 or REL[-i - 1] not in BIDIRECTIONAL)
)
COLUMN = {k: i for i, k in enumerate(CODES)}
PAIR_COLS = 8


def pairs_in(mentions):
    for index, sentence in enumerate(mentions):
        spans = defaultdict(int)
        for start, end, tag in sentence:
            spans[(start, end)] |= BITS[tag]
        nodes = sorted(spans.items())
        for i, (u, a) in enumerate(nodes):
            first = i if a.bit_count() > 1 else i + 1
            for j in range(first, min(len(nodes), i + 1 + MAX_NEIGHBORS)):
                v, b = nodes[j]
                yield Pair(index, u, v, a, b), j - i, len(nodes)


def describe(mentions, *, relations=None):
    """Rows contain four token offsets, two type masks and two counts."""
    labels = {}
    if relations is not None:
        if len(relations) != len(mentions):
            raise ValueError("Mismatched labels")
        for i, sentence in enumerate(relations):
            for a, b, c, d, tag in sentence:
                u, v = (a, b), (c, d)
                k = (i, *sorted((u, v)))
                labels.setdefault(k, COLUMN[key_for(u, v, tag)])
    pairs = []
    rows = []
    targets = []
    for pair, gap, count in pairs_in(mentions):
        pairs.append(pair)
        rows.append((*pair.left, *pair.right, pair.a_types, pair.b_types, gap, count))
        if relations is not None:
            targets.append(labels.get((pair.sentence, pair.left, pair.right), 0))
    return (
        pairs,
        np.asarray(rows, dtype=np.int64).reshape(-1, PAIR_COLS),
        np.asarray(targets, dtype=np.int64),
    )


def training_rows(docs, pack):
    """Place a training pair only when both spans fit inside the supervised core."""
    used = pack.position >= 0
    owner = np.repeat(np.arange(len(pack.position)), used.sum(axis=1))
    offsets = pack.position[:, 0]
    base = 0
    blocks = []
    for doc in docs:
        _, rows, target = describe(doc["ner"], relations=doc["relations"])
        n = sum(map(len, doc["sentences"]))
        if base + n > len(owner):
            raise ValueError("Too many input tokens for the window table")
        if (rows[:, :4] < 0).any() or (rows[:, :4] >= n).any():
            raise ValueError("Entity outside the article")
        rows[:, :4] += base
        which = owner[rows[:, :4]]
        keep = np.all(which == which[:, :1], axis=1)
        window = which[keep, 0]
        rows = rows[keep]
        rows[:, :4] -= offsets[window, None]
        blocks.append(np.column_stack((window, rows, target[keep])))
        base += n
    if not blocks or base != pack.size:
        raise ValueError("Inputs are misaligned")
    rows = np.concatenate(blocks)
    selector = np.argsort(rows[:, 0], kind="stable")
    bounds = np.bincount(rows[:, 0], minlength=len(pack.ids)).cumsum()
    parts = np.split(rows[selector, 1:], bounds[:-1])
    return parts


def gather(rows, selected):
    parts = []
    for k, n in enumerate(selected):
        part = rows[n]
        batch = np.full((len(part), 1), k, dtype=np.int64)
        parts.append(np.hstack([batch, part]))
    return np.concatenate(parts)
