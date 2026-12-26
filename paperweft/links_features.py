"""Sentence-local candidate enumeration and contextual features for IE4ML.

All features are computed from the input text and the proposed entity spans.
There is no lookup by document ID, global token offset or source collection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import corpus

ENTITY_TYPES = corpus.NER
LABELS = corpus.REL
SYMMETRIC = corpus.BIDIRECTIONAL
BITS = {name: 1 << i for i, name in enumerate(ENTITY_TYPES)}
MAX_NEIGHBORS = 56

# The fixed vocabulary groups inflections. Unknown words carry no lexical code
# but still participate in overlap, acronym, shape and position features.
_GROUPS = (
    ",",
    ". ! ?",
    "; :",
    "( [ {",
    ") ] }",
    "- – — /",
    "%",
    "+ = &",
    "a an",
    "the",
    "we our ours us",
    "this these that those such its their it",
    "both each every some other another same all different several few more multiple many",
    "in",
    "on",
    "with",
    "for",
    "to",
    "of",
    "from",
    "by",
    "at",
    "as",
    "and",
    "or",
    "but while whereas however although rather unlike instead",
    "such e.g. e.g including includes include like namely specifically especially",
    "is are be were have has was had being do can will would could provides provide",
    "which whose where who when",
    "also additionally further then",
    "between among",
    "train trained training trains pretraining fine-tuning pretrained pre-trained learning",
    "pre fine tune tuned tuning finetuned fine-tuned learn learns learned",
    "evaluate evaluation evaluated assessing assess experiment experiments testing test validation tested",
    "perform performs performed performance achieved achieve obtains obtain accuracy result results score scores state art",
    "than compared compare compares comparing comparison outperform outperforms outperformed better higher improve improves best versus vs over baseline baselines",
    "used use uses using utilize utilized employs employ employed adopt adopts via",
    "based built builds proposed propose introduced introduce presents present developed develop",
    "consists contains consisting comprising total sizes size contain containing comprise composed",
    "generated generate generating produced produce create created synthetic augmented augment",
    "collected collect obtained extracted extract downloaded gathered sourced drawn derived",
    "model models system systems classifier classifiers network networks method methods approach approaches",
    "transformer transformers neural encoder decoder layers layer attention architecture architectures deep",
    "data datasets dataset corpus corpora set sets sample samples image images instances examples",
    "task tasks problem problems classification translation recognition detection prediction regression",
    "available public publicly source open released release code",
    "version versions type types variants variant part subset components component",
    "called known named referred denotes i.e. i.e",
    "al et",
)
_CUE = {token: i for i, group in enumerate(_GROUPS, 1) for token in group.split()}
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "our",
        "their",
        "is",
        "at",
        "of",
        "and",
        "in",
        "to",
        "on",
        "that",
        "it",
        "these",
        "as",
        "with",
    ]
)


def _cue(word: str) -> int:
    if word in _CUE:
        return _CUE[word]
    if word.isnumeric():
        return len(_GROUPS) + 1
    return 0


class Pair(NamedTuple):
    """The subject/object order is assigned by the relation model."""

    sentence: int
    left: tuple[int, int]
    right: tuple[int, int]
    a_types: int
    b_types: int


@dataclass(frozen=True)
class _Node:
    start: int
    end: int
    kinds: int
    words: tuple[str, ...]
    content: frozenset[str]
    initials: str
    compact: str
    features: tuple[int, ...]


def _bits(kinds):
    return [int(bool(kinds & (1 << i))) for i in range(len(ENTITY_TYPES))]


def _flag(value):
    return int(bool(value))


def _entity_set(entities, offset, width):
    unique = {}
    for start, end, label in entities:
        if not (
            isinstance(start, (int, np.integer))
            and isinstance(end, (int, np.integer))
            and offset <= start <= end < offset + width
            and label in BITS
        ):
            raise ValueError("invalid entity label or document-level span")
        key = int(start) - offset, int(end) - offset
        unique[key] = unique.get(key, 0) | BITS[label]
    return sorted(unique.items())


def _cue_flags(cues):
    found = set(cues)
    return [int(i in found) for i in range(1, len(_GROUPS) + 2)]


class _Sentence:
    def __init__(self, tokens, spans, frequency):
        self.tokens = tokens
        self.words = tuple(t.casefold() for t in tokens)
        self.codes = tuple(_cue(s) for s in self.words)
        self.size = len(tokens)
        self.freq = frequency
        self.spans = spans
        self.starts = Counter(a for (a, _), _ in spans)
        self.ends = Counter(b for (_, b), _ in spans)
        self.types = Counter(
            t for _, kinds in spans for t in BITS.values() if kinds & t
        )
        self.nodes = [self._mention(i) for i in range(len(spans))]
        self.header = [
            len(tokens),
            len(spans),
            *_cue_flags(self.codes),
            *(self.types[t] for t in BITS.values()),
        ]

    def code(self, i):
        return self.codes[i] if 0 <= i < self.size else len(_GROUPS) + 2

    def _mention(self, i):
        (a, b), kinds = self.spans[i]
        words = self.words[a : b + 1]
        text = self.tokens[a : b + 1]
        initials = "".join(w[:1] for w in words if w and w[0].isalnum())
        compact = "".join(c for w in words for c in w if c.isalnum())
        content = frozenset(w for w in words if w not in _STOP and len(w) > 1)
        before = self.spans[i - 1] if i else None
        after = self.spans[i + 1] if i + 1 < len(self.spans) else None
        vector = (
            *_bits(kinds),
            kinds.bit_count(),
            b - a + 1,
            a,
            self.size - b - 1,
            self.starts[a],
            self.ends[b],
            self.freq[words],
            len(compact),
            sum(t.isupper() for t in text),
            sum(t[:1].isupper() for t in text),
            sum(any(c.isnumeric() for c in w) for w in words),
            sum(len(w) for w in words),
            sum(w in _STOP for w in words),
            len(words[0]),
            len(words[-1]),
            self.code(a),
            self.code(b),
            self.code(a - 2),
            self.code(a - 1),
            self.code(b + 1),
            self.code(b + 2),
            0 if not before else before[1],
            0 if not after else after[1],
            -1 if not before else a - before[0][1] - 1,
            -1 if not after else after[0][0] - b - 1,
        )
        return _Node(a, b, kinds, words, content, initials, compact, vector)

    def pair(self, i, j):
        left, right = self.nodes[i], self.nodes[j]
        a, b, c, d = left.start, left.end, right.start, right.end
        start = min(b + 1, c)
        between = self.codes[start:c]
        others = self.nodes[i + 1 : j]
        masks = 0
        same_left = same_right = middle = 0
        for node in others:
            masks |= node.kinds
            same_left += _flag(node.kinds & left.kinds)
            same_right += _flag(node.kinds & right.kinds)
            middle += int(node.start > b and node.end < c)
        count = len(left.content & right.content)
        return (
            *self.header,
            *left.features,
            *right.features,
            int(left.kinds == right.kinds),
            _flag(left.kinds & right.kinds),
            int(i == j),
            j - i,
            c - b - 1,
            d - b,
            c - a,
            d - a + 1,
            int(a == c),
            int(b == d),
            int(a <= c and d <= b),
            int(a == c and b <= d),
            int(c <= b),
            int(b + 1 == c),
            len(others),
            middle,
            same_left,
            same_right,
            *_bits(masks),
            count,
            int(left.words == right.words),
            int(left.words[-1] == right.words[-1]),
            int(left.words[0] == right.words[0]),
            int(len(left.compact) > 1 and left.compact == right.initials),
            int(len(right.compact) > 1 and right.compact == left.initials),
            int(len(left.compact) > 2 and left.compact in right.compact),
            int(len(right.compact) > 2 and right.compact in left.compact),
            min(len(left.content), len(right.content)) - count,
            sum(x == 1 for x in between),
            sum(x == 4 for x in between),
            sum(x == 5 for x in between),
            *_cue_flags(between),
            *(
                _flag(k in self.codes[max(0, a - 5) : a])
                for k in range(34, len(_GROUPS) + 1)
            ),
            *(
                _flag(k in self.codes[max(b, d) + 1 : max(b, d) + 6])
                for k in range(34, len(_GROUPS) + 1)
            ),
        )


def design(sentences, entities, *, rich=False):
    """Build each unordered pair once and retain every type at each boundary."""
    if len(sentences) != len(entities):
        raise ValueError("one prediction list required per sentence")
    offset = 0
    prepared = []
    frequency = Counter()
    for tokens, labels in zip(sentences, entities, strict=True):
        spans = _entity_set(labels, offset, len(tokens))
        for (a, b), _ in spans:
            frequency[tuple(w.casefold() for w in tokens[a : b + 1])] += 1
        prepared.append((offset, tokens, spans))
        offset += len(tokens)
    pairs = []
    records = []
    for k, (offset, tokens, spans) in enumerate(prepared):
        if not spans:
            continue
        sent = _Sentence(tokens, spans, frequency)
        if rich:
            from .links_cues import Roles

            context = Roles(sent)
        for i, ((a, b), left) in enumerate(spans):
            begin = i if left.bit_count() > 1 else i + 1
            for j in range(begin, min(len(spans), i + 1 + MAX_NEIGHBORS)):
                (c, d), right = spans[j]
                pairs.append(
                    Pair(
                        k,
                        (a + offset, b + offset),
                        (c + offset, d + offset),
                        left,
                        right,
                    )
                )
                values = sent.pair(i, j)
                if rich:
                    values += context.pair(i, j)
                records.append(values)
    if not records:
        return [], np.empty((0, 0), dtype=np.float32)
    return pairs, np.clip(np.asarray(records, dtype=np.int32), -32767, 32767).astype(
        np.int16
    )
