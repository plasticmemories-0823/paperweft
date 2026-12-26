"""A compact CPU entity tagger with concurrent token and boundary targets."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from paperweft.corpus import NER

DIM = 1 << 19
SLOTS = 48
TAILS = len(NER)
TARGETS = TAILS * 2


def shape(token):
    return re.sub(
        r"(.)\1{2,}",
        r"\1\1",
        "".join(
            "A" if x.isupper() else "a" if x.islower() else "0" if x.isdigit() else x
            for x in token
        ),
    )[:18]


def bucket(k):
    return min(8, int(k).bit_length())


def features(sentences):
    """Sentence-local lexical cues with article-local occurrence counts."""
    histogram = Counter(word.casefold() for s in sentences for word in s)
    for sent in sentences:
        n = len(sent)
        clean = [w.casefold() for w in sent]
        shape_list = [shape(w) for w in sent]
        words = ["^^"] * 3 + clean + ["$$"] * 3
        cases = ["^^"] * 3 + shape_list + ["$$"] * 3
        matrix = np.zeros((n, SLOTS), dtype="<u4")
        for pos, token in enumerate(sent):
            a, b, l, w, r, s, t = words[pos : pos + 7]
            am, bl, ls, m, rs, sr, tm = cases[pos : pos + 7]
            affixes = [w[:i] for i in range(1, 6)] + [w[-i:] for i in range(1, 6)]
            freq = str(bucket(histogram[w]))
            size = str(bucket(len(w)))
            fields = [
                "*",
                w,
                token,
                m,
                size,
                m + size,
                freq,
                m + freq,  # 0..7
                str(min(pos, 3)),
                str(min(n - pos - 1, 3)),  # 8..9
                *affixes,  # 10..19
                a,
                b,
                l,
                r,
                s,
                t,
                am,
                bl,
                ls,
                rs,
                sr,
                tm,  # 20..31
                l + " " + w,
                w + " " + r,
                l + " " + r,
                l + " " + m,
                m + " " + r,
                ls + " " + m,
                m + " " + rs,
                ls + " " + rs,
                b + " " + l,
                r + " " + s,
                bl + " " + ls,
                sr + " " + rs,
                l + " " + w + " " + r,
                ls + " " + m + " " + rs,
                ls + " " + w + " " + rs,
                str(int(token.istitle())) + size + freq,
            ]
            matrix[pos] = [
                (zlib.crc32(f.encode("utf8"), (j + 1) * 12345671) & (DIM - 1))
                for j, f in enumerate(fields)
            ]
        yield matrix


def target(n, mentions, offset):
    """One bit per label and another for the first token of each mention."""
    y = np.zeros(n, dtype="<u4")
    for left, right, name in mentions:
        if not offset <= left <= right < offset + n:
            raise ValueError("cross-sentence training target")
        y[left - offset : right - offset + 1] |= 1 << NER.index(name)
        y[left - offset] |= 1 << (TAILS + NER.index(name))
    return y


def emit_training(docs, path):
    count = 0
    with Path(path).open("xb") as f:
        for doc in docs:
            base = 0
            for x, spans in zip(features(doc["sentences"]), doc["ner"], strict=True):
                n = len(x)
                labels = target(n, spans, base)
                np.column_stack([labels, x]).astype("<u4", copy=False).tofile(f)
                base += n
                count += n
    return count


class Linear:
    def __init__(self, file):
        if Path(file).stat().st_size != DIM * TARGETS * 4:
            raise ValueError("invalid numeric table")
        self.weights = np.memmap(file, dtype="<f4", mode="r", shape=(DIM, TARGETS))

    def scores(self, sentences):
        parts = []
        for x in features(sentences):
            z = self.weights[x].sum(axis=1)
            parts.append(1 / (1 + np.exp(-np.clip(z, -30, 30))))
        return parts


def decode(scores, threshold=0.35, begin=0.60):
    offset = 0
    result = []
    for table in scores:
        mentions = []
        if table.shape != (len(table), TARGETS) or not np.isfinite(table).all():
            raise ValueError("bad emissions")
        n = len(table)
        for j, label in enumerate(NER):
            active = table[:, j] >= threshold
            boundary = table[:, j + TAILS] >= begin
            starts = np.flatnonzero(
                active
                & (np.logical_not(np.roll(active, 1)) | boundary | (np.arange(n) == 0))
            )
            for left in starts:
                end = int(left)
                while end + 1 < n and active[end + 1] and not boundary[end + 1]:
                    end += 1
                mentions.append([offset + int(left), offset + end, label])
        result.append(sorted(mentions))
        offset += n
    return result
