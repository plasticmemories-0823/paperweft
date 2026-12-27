"""Merge connected spans proposed by three readers without looking at annotations."""

from __future__ import annotations

import unicodedata
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from paperweft.corpus import NER
from paperweft.mentions import NER_LIMITS, pool_repeats
from paperweft.tag import TARGETS


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def surface(words):
    return tuple(unicodedata.normalize("NFKC", w).casefold() for w in words)


def checked(doc, scores):
    if set(doc) != {"doc_id", "sentences"}:
        raise ValueError("Expected an unlabelled article")
    if len(scores) != 3:
        raise ValueError("Expected two ModernBERT readers and SciBERT")
    if not isinstance(doc["sentences"], list) or not all(
        isinstance(s, list) and all(isinstance(t, str) for t in s) for s in doc["sentences"]
    ):
        raise ValueError("Expected an ordered list of token lists")
    n = sum(map(len, doc["sentences"]))
    for matrix in scores:
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.shape != (n, TARGETS)
            or matrix.dtype != np.float32
        ):
            raise ValueError("Incompatible word positions or type")
        if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
            raise ValueError("Invalid membership probability")
    return n


def pool(doc, scores):
    checked(doc, scores)
    modern = (scores[0] + scores[1]) * 0.5
    total = (modern * (1 - 1 / 3)) + scores[2] * (1 / 3)
    return pool_repeats(doc["sentences"], total, NER_LIMITS["consistency"])


def index_occurrences(sentences, features):
    """Find phrase occurrences without crossing an article or sentence boundary."""
    required = defaultdict(set)
    for expr in features:
        if expr and len(expr) <= 12:
            required[expr[0]].add(len(expr))
    hits = defaultdict(list)
    offset = 0
    for sent in sentences:
        terms = surface(sent)
        for index, word in enumerate(terms):
            for length in required.get(word, ()):
                if index + length <= len(sent):
                    expr = terms[index : index + length]
                    if expr in features:
                        hits[expr].append(offset + index)
        offset += len(sent)
    return hits


N = len(NER)
POOLED = ((0.21, 0.80, 0.21), (0.118, 0.73, 0.16), (0.39, 0.52, 0.39), (0.19, 0.38, 0.22))
RAW = (0.285, 0.56, 0.40)


def proposals(data, sid, settings):
    """All starts and ends must balance within the same sentence and type."""
    cut, begin, retain = settings
    active = data[:, :N] >= cut
    boundary = data[:, N:] >= begin
    boundary[1:] |= (sid[1:] != sid[:-1])[:, None]
    starts = active.copy()
    starts[1:] &= ~active[:-1] | boundary[1:]
    ends = active.copy()
    ends[:-1] &= ~active[1:] | boundary[1:]
    for typ in range(N):
        for x, y in zip(
            np.flatnonzero(starts[:, typ]).tolist(),
            np.flatnonzero(ends[:, typ]).tolist(),
            strict=True,
        ):
            require(sid[x] == sid[y] and x <= y, "Bad reader boundaries")
            if retain == cut or float(data[x : y + 1, typ].max()) >= retain:
                yield (int(sid[x]), x, y, typ)


def groups(spans):
    idx = defaultdict(list)
    for j, (s, a, b, k) in enumerate(spans):
        idx[s, k].append(j)
    return idx


def neighborhoods(spans):
    """Find intersecting offers by sweeping each sentence and type.

    At most seven disjoint reader partitions contribute intervals.
    The active set therefore contains at most seven offers.
    """
    for group in groups(spans).values():
        hits = {i: [i] for i in group}
        active = []
        for i in sorted(group, key=lambda j: spans[j][1:3]):
            active = [j for j in active if spans[j][2] >= spans[i][1]]
            for j in active:
                hits[j].append(i)
                hits[i].append(j)
            active.append(i)
        yield from hits.items()


def intervals(spans):
    """Each group is solved independently in increasing order of inclusive end."""
    out = []
    for group in groups(spans).values():
        order = sorted(group, key=lambda j: (spans[j][2], spans[j][1], j))
        ends = [spans[j][2] for j in order]
        before = [bisect_left(ends, spans[j][1], 0, i) for i, j in enumerate(order)]
        out.append((order, before))
    return out


@dataclass
class Table:
    spans: list
    ordering: list
    baseline: np.ndarray
    peak: np.ndarray
    multiplicity: np.ndarray
    features: np.ndarray
    names: tuple


def candidates(doc, readers):
    """Generate and featurize offers without access to annotations."""
    require(set(doc) == {"sentences", "doc_id"}, "Expected unlabelled article")
    sentences = doc["sentences"]
    words = [w for sent in sentences for w in sent]
    n = len(words)
    sid = np.repeat(np.arange(len(sentences)), list(map(len, sentences)))
    stops = np.cumsum([0] + list(map(len, sentences))).tolist()
    p = pool(doc, readers)
    votes = defaultdict(int)
    for v, (arr, params) in enumerate([(p, k) for k in POOLED] + [(a, RAW) for a in readers]):
        for span in proposals(arr, sid, params):
            votes[span] |= 1 << v
    spans = sorted(votes)
    if not spans:
        return Table(
            [],
            [],
            np.zeros(0, dtype=bool),
            np.zeros(0),
            np.zeros(0, dtype=np.int32),
            np.empty((0, 0), dtype=np.float32),
            (),
        ), p
    sides = {}
    for i, alt in neighborhoods(spans):
        _, a, b, _ = spans[i]
        sides[i] = (
            len(alt),
            sum(votes[spans[j]].bit_count() for j in alt if spans[j][1] == a),
            sum(votes[spans[j]].bit_count() for j in alt if spans[j][2] == b),
            max(votes[spans[j]].bit_count() if j != i else 0 for j in alt),
            sum(spans[j][1] > a for j in alt),
            sum(spans[j][2] < b for j in alt),
            min(spans[j][1] for j in alt),
            max(spans[j][2] for j in alt),
        )
    phrase_keys = [surface(words[a : b + 1]) for _, a, b, _ in spans]
    dictionary = set(phrase_keys)
    dictionary.update((w,) for expr in phrase_keys for w in expr)
    occurrences = index_occurrences(sentences, dictionary)

    @lru_cache(maxsize=10000)
    def repeated(expr, k):
        locs = occurrences.get(expr, [])
        if not locs:
            return None
        width = len(expr)
        levels = np.asarray([p[t : t + width, k].max() for t in locs], dtype=np.float64)
        begins = p[locs, N + k].astype(np.float64)
        second = np.partition(levels, -2)[-2] if len(locs) > 1 else 0.0
        return (
            len(locs),
            levels.sum(),
            begins.sum(),
            levels.max(),
            second,
            np.sum(levels >= 0.5),
            np.sum(levels >= 0.8),
        )

    def elsewhere(expr, k, peak, begin):
        v = repeated(expr, k)
        if v is None or v[0] < 2:
            return (0,) * 6
        num, total, start, top, second, half, certain = v
        d = num - 1
        return (
            d,
            (total - peak) / d,
            (start - begin) / d,
            second if top == peak else top,
            (half - int(peak >= 0.5)) / d,
            (certain - int(peak >= 0.8)) / d,
        )

    all_scores = np.stack([p] + list(readers))
    stats, old, peaks, count = [], [], [], []
    names = None
    generic = frozenset(
        [
            "task",
            "tasks",
            "model",
            "models",
            "data",
            "dataset",
            "datasets",
            "system",
            "systems",
            "method",
            "methods",
            "technique",
            "techniques",
            "algorithm",
            "algorithms",
            "network",
            "networks",
            "approach",
            "approaches",
            "benchmark",
            "benchmarks",
            "framework",
            "training",
        ]
    )
    cue = frozenset(
        [
            "we",
            "a",
            "an",
            "the",
            "our",
            "previously",
            "via",
            "for",
            "to",
            "using",
            "based",
            "by",
            "use",
            "evaluate",
            "train",
            "evaluated",
            "trained",
            "on",
            "from",
            "of",
            "with",
            "that",
            "called",
        ]
    )
    for i, (s, a, b, k) in enumerate(spans):
        v = votes[spans[i]]
        d = b - a + 1
        cur = all_scores[:, a : b + 1, k]
        starts = all_scores[:, a : b + 1, N + k]
        peak_ix = int(cur[0].argmax()) + a
        peak = float(p[peak_ix, k])
        old.append(bool(v & 1) and peak >= NER_LIMITS["retain"])
        peaks.append(peak)
        has_left = a > stops[s]
        has_right = b + 1 < stops[s + 1]
        row = {}
        for c, name in enumerate(NER):
            row["t_" + name] = c == k
            row["r_" + name] = p[peak_ix, c] if c != k else 0.0
        for j in range(7):
            row["vote" + str(j)] = bool(v & (1 << j))
        overlap, left, right, rival, later, earlier, minimum, maximum = sides[i]
        count.append(overlap)
        row.update(
            size=d,
            vote_count=v.bit_count(),
            reader_count=(v >> 4).bit_count(),
            overlap=overlap,
            left_support=left,
            right_support=right,
            top_alternative=rival,
            later=later,
            earlier=earlier,
            left_gap=a - minimum,
            right_gap=maximum - b,
            leading=a - stops[s],
            trailing=stops[s + 1] - b - 1,
            offset=a / max(1, n),
            inside=peak_ix - a,
            remaining=b - peak_ix,
        )
        for j, who in enumerate(("pool", "first", "second", "sci")):
            before = float(all_scores[j, a - 1, k]) if has_left else 0.0
            after = float(all_scores[j, b + 1, k]) if has_right else 0.0
            post = float(all_scores[j, b + 1, k + N]) if has_right else 0.0
            x = cur[j]
            at = starts[j]
            values = (
                x[0],
                x[-1],
                x.max(),
                x.min(),
                x.mean(),
                x[peak_ix - a],
                at[0],
                at[1:].max(initial=0),
                before,
                after,
                post,
                x[0] - before,
                x[-1] - after,
            )
            for key, value in zip(
                (
                    "first",
                    "last",
                    "peak",
                    "min",
                    "mean",
                    "pivot",
                    "begin",
                    "second_begin",
                    "left",
                    "right",
                    "after_begin",
                    "entry",
                    "exit",
                ),
                values,
                strict=True,
            ):
                row[who + "_" + key] = value
        other = p[a : b + 1, :N].copy()
        other[:, k] = 0.0
        rivals = other.max(axis=1)
        raw = cur[1:].max(axis=1)
        rivalix = int(other[peak_ix - a].argmax())
        row.update(
            type_margin=peak - rivals[peak_ix - a],
            worst_margin=(cur[0] - rivals).min(),
            competitor=rivals.max(),
            competing_start=p[a, N + rivalix],
            floor=raw.min(),
            ceiling=raw.max(),
            range_scores=np.ptp(raw),
            domain=raw[-1] - raw[:2].mean(),
            quorum=np.sum(raw >= 0.36),
            start_floor=starts[1:, 0].min(),
            start_ceiling=starts[1:, 0].max(),
            split_votes=np.sum(starts[1:, 1:].max(axis=1, initial=0.0) >= 0.56),
        )
        joined = "".join(words[a : b + 1])
        word = words[peak_ix]
        for group, tokens, expr, x in (
            ("span", joined, phrase_keys[i], a),
            ("pivot", word, surface([word]), peak_ix),
        ):
            for key, stat in zip(
                ("chars", "upper", "title", "digit", "punct", "lower", "special"),
                (
                    len(tokens),
                    sum(c.isupper() for c in tokens),
                    tokens.istitle(),
                    sum(c.isdigit() for c in tokens),
                    sum(not c.isalnum() for c in tokens),
                    tokens.islower(),
                    any(c in tokens for c in "$^_{}="),
                ),
                strict=True,
            ):
                row[group + "_" + key] = stat
            values = elsewhere(expr, k, peak, float(p[x, k + N]))
            for key, value in zip(
                ("count", "mean", "start", "max", "likely", "strong"), values, strict=True
            ):
                row[group + "_elsewhere_" + key] = value
        row["web_link"] = "://" in joined or ".org" in joined or ".com" in joined
        for name, tok in (
            ("prev", words[a - 1] if has_left else ""),
            ("next", words[b + 1] if has_right else ""),
            ("left", words[a]),
            ("right", words[b]),
        ):
            row[name + "_generic"] = tok.casefold() in generic
            row[name + "_cue"] = tok.casefold() in cue
            row[name + "_punct"] = len(tok) > 0 and not any(ch.isalnum() for ch in tok)
        if names is None:
            names = tuple(row)
        require(names == tuple(row), "Feature order changed")
        stats.append(list(row.values()))
    repeated.cache_clear()
    mat = np.asarray(stats, dtype=np.float32)
    require(np.isfinite(mat).all(), "Non-finite features")
    return Table(
        spans,
        intervals(spans),
        np.asarray(old, bool),
        np.asarray(peaks),
        np.asarray(count, np.int32),
        mat,
        names,
    ), p


def export(n_sentences, table, mask):
    require(mask.dtype == np.bool_ and len(mask) == len(table.spans), "Invalid mask")
    out = [[] for _ in range(n_sentences)]
    for i in np.flatnonzero(mask):
        s, a, b, k = table.spans[i]
        out[s].append([a, b, NER[k]])
    return [sorted(x) for x in out]
