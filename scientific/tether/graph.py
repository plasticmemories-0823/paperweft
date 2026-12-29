"""Encode a complete sentence graph at a time, keeping global pair order."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np
from scibranch.wordpiece import B_CLS as CLS
from scibranch.wordpiece import B_PAD as PAD
from scibranch.wordpiece import B_SEP as SEP
from scibranch.wordpiece import V

from paperweft.corpus import NER
from paperweft.spans import CODES, describe

WIDTH = 512
MARGIN = 16
TYPES = len(NER)
if TYPES != 10 or len(CODES) != 39:
    raise ValueError("Expected the released entity and signed relation inventories")


@dataclass(slots=True)
class Graph:
    ids: np.ndarray  # CLS, context, marked sentence, context, SEP
    nodes: np.ndarray  # open, close, first subword, last subword, type bits, length
    edges: np.ndarray  # left, right, intervening words, steps, count, same start, same end
    labels: np.ndarray  # -1 denotes an unaligned pair, 0 denotes no relation
    offset: int  # position in the unchanged describe() order, local to this article
    reduced: bool


def tokenized(doc, lookup):
    """Map a text-only article to pieces without adding gold boundaries."""
    if set(doc) != {"doc_id", "sentences"}:
        raise ValueError("annotation in input")
    return [[lookup[w] for w in s] for s in doc["sentences"]]


def context_rows(rows, start):
    return list(chain.from_iterable(rows[start])) if 0 <= start < len(rows) else []


def marker(bits, closing):
    if not 0 < bits < 1 << TYPES:
        raise ValueError("invalid mention mask")
    k = bits.bit_length() - 1 if bits.bit_count() == 1 else TYPES
    return 1 + 2 * k + int(closing)


def select(seq, need, dimension):
    # Endpoints and markers are mandatory. Fill available context symmetrically
    # by distance to the nearest mandatory position. Never alter graph topology.
    if len(seq) <= dimension:
        return list(range(len(seq)))
    if len(need) > dimension:
        return None
    d = np.full(len(seq), len(seq), dtype=np.int64)
    d[list(need)] = 0
    n = np.arange(len(seq), dtype=np.int64)
    near = np.minimum(
        np.minimum.accumulate(d - n) + n, (np.minimum.accumulate((d + n)[::-1])[::-1] - n)
    )
    order = np.argsort(near, kind="stable")[:dimension]
    return sorted(map(int, order))


def graph(rows, s, base, features, labels, offset):
    # Only the feature columns from the inference candidate builder enter here.
    lookup = {}
    for x, y, z, w, b, c, _, _ in features.tolist():
        for a, m in (((x, y), b), ((z, w), c)):
            if a in lookup and lookup[a] != m:
                raise ValueError("inconsistent proposed type mask")
            if not base <= a[0] <= a[1] < base + len(rows[s]):
                raise ValueError("cross-sentence edge")
            lookup[a] = m
    by_index = sorted(lookup)
    if not by_index:
        raise ValueError("empty graph")
    index = {u: k for k, u in enumerate(by_index)}
    if 2 * len(index) + 2 > WIDTH or len(features) > 7000:
        return None
    opens = defaultdict(list)
    ends = defaultdict(list)
    marks = np.empty((len(by_index), 6), np.int32)
    for k, u in enumerate(by_index):
        a, b = u
        opens[a - base].append(k)
        ends[b - base].append(k)
        marks[k, 4:] = [lookup[u], b - a + 1]
    seq = []
    for j, parts in enumerate(rows[s]):
        # Outer spans open first. Closures with a common endpoint are reversed.
        for k in reversed(opens.get(j, ())):
            marks[k, 0] = len(seq)
            seq.append(marker(int(marks[k, 4]), False))
        for k in opens.get(j, ()):
            marks[k, 2] = len(seq)
        if not parts:
            raise ValueError("missing lexical anchor")
        seq.extend(parts)
        for k in ends.get(j, ()):
            marks[k, 3] = len(seq) - 1
        for k in reversed(ends.get(j, ())):
            marks[k, 1] = len(seq)
            seq.append(marker(int(marks[k, 4]), True))
    keep = select(seq, set(marks[:, :4].ravel().tolist()), WIDTH - 2)
    if keep is None:
        return None
    reduced = len(keep) != len(seq)
    room = WIDTH - 2 - len(keep)
    left = min(MARGIN, room // 2)
    before = context_rows(rows, s - 1)[-left:] if left else []
    after = context_rows(rows, s + 1)[: min(MARGIN, room - len(before))]
    # Context uses only published words from this same document.
    ids = [CLS] + before + [seq[j] for j in keep] + after + [SEP]
    remap = np.full(len(seq), -1, np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32) + 1 + len(before)
    marks[:, :4] = remap[marks[:, :4]]
    if (marks[:, :4] < 1).any() or len(ids) > WIDTH:
        raise AssertionError("missing marker")
    edge = np.asarray(
        [
            [index[(a, b)], index[(c, e)], c - b - 1, gap, count, int(a == c), int(b == e)]
            for a, b, c, e, _, _, gap, count in features.tolist()
        ],
        np.int32,
    )
    if min(ids) <= PAD or max(ids) >= V:
        raise ValueError("bad piece ID")
    return Graph(np.asarray(ids, np.int32), marks, edge, labels.copy(), offset, reduced)


def article(doc, rows, mentions, labels=None, expected=None):
    if (
        set(doc) != {"doc_id", "sentences"}
        or len(rows) != len(mentions)
        or len(rows) != len(doc["sentences"])
    ):
        raise ValueError("article mismatch")
    if any(
        len(pieces) != len(tokens) for pieces, tokens in zip(rows, doc["sentences"], strict=True)
    ):
        raise ValueError("Mismatched word and subword rows")
    pairs, features, _ = describe(mentions)
    if expected is not None and not np.array_equal(expected, features):
        raise ValueError("baseline pair order changed")
    if labels is None:
        labels = np.full(len(pairs), -1, np.int32)
    else:
        raw = np.asarray(labels)
        if raw.shape != (len(pairs),) or (
            len(pairs)
            and (raw.dtype.kind not in "iu" or (raw < -1).any() or (raw >= len(CODES)).any())
        ):
            raise ValueError("bad labels")
        labels = raw.astype(np.int32)
    i = base = 0
    out = []
    report = Counter(pairs=len(pairs))
    for s, words in enumerate(rows):
        start = i
        while i < len(pairs) and pairs[i].sentence == s:
            i += 1
        if start < i:
            part = graph(rows, s, base, features[start:i], labels[start:i], start)
            if part is None:
                report.update(overflow=1, uncovered=i - start)
            else:
                out.append(part)
                report.update(
                    graphs=1,
                    shortened=int(part.reduced),
                    marks=len(part.nodes),
                    pieces=len(part.ids),
                    edges=len(part.edges),
                    eligible=int((part.labels >= 0).sum()),
                    positive=int((part.labels > 0).sum()),
                )
        base += len(words)
    if i != len(pairs) or report["edges"] + report["uncovered"] != i:
        raise AssertionError("unaccounted pair")
    return out, report


def schedule(graphs, *, random=None, slots=32, pieces=2304, edges=1600):
    """Length bucket then shuffle whole batches. An edge never leaves its peers."""
    order = list(range(len(graphs)))
    if random is not None:
        random.shuffle(order)
    order.sort(key=lambda k: (len(graphs[k].ids) + 7) // 8)
    batches = []
    current = []
    n = 0
    for k in order:
        g = graphs[k]
        width = 8 * math.ceil(len(g.ids) / 8)
        if current and (
            len(current) >= slots or (len(current) + 1) * width > pieces or n + len(g.edges) > edges
        ):
            batches.append(current)
            current = []
            n = 0
        current.append(k)
        n += len(g.edges)
    if current:
        batches.append(current)
    if random is not None:
        random.shuffle(batches)
    return batches


def arrays(graphs, batch):
    chunk = [graphs[i] for i in batch]
    width = 8 * math.ceil(max(len(x.ids) for x in chunk) / 8)
    ids = np.full((len(chunk), width), PAD, np.int64)
    nodes = np.empty((sum(len(x.nodes) for x in chunk), 7), np.int64)
    edges = np.empty((sum(len(x.edges) for x in chunk), 7), np.int64)
    labels = np.empty(len(edges), np.int64)
    a = b = 0
    for j, g in enumerate(chunk):
        ids[j, : len(g.ids)] = g.ids
        u, v = a + len(g.nodes), b + len(g.edges)
        nodes[a:u, 0] = j
        nodes[a:u, 1:] = g.nodes
        edges[b:v] = g.edges
        edges[b:v, :2] += a
        labels[b:v] = g.labels
        a, b = u, v
    return ids, nodes, edges, labels
