"""Lexical roles and coordination structure that generalize across article titles."""

from __future__ import annotations

from .links_features import BITS

_ORDINALS = "one first two second three third four fourth five fifth six seven eight nine ten hundred million thousand billion"
_WORDS = (
    "training train trained pre-training pretraining pretrain pre-trained language-modeling",
    "test evaluation validation dev evaluate evaluated evaluating experiments testing development held-out",
    "learn learning fine tuned tuning fine-tuning fine-tune finetune adapted adapt adaptation transfer",
    "performance results improvements experiment experiments metrics score scores accuracy compared best achieve dataset benchmark",
    "generate generated generating produced synthesis synthetic simulated artificial augmented augmentation augment sampled samples",
    "uses used using utilize utilized employs applying applied apply adopted incorporate",
    "derive derived extracted transformed obtained converted convert construct constructed created build built",
    "contains consists include includes composed including containing comprise comprising has have",
    "set sets subset subsets portion split splits collections collection sample samples part parts partition",
    "size number contains consists total around approx approximately comprises per about over more than each examples instance instances",
    "small smaller large larger natural source target original additional labeled annotated unlabelled unlabeled gold clean noisy human real",
    "data dataset corpora datasets corpus set sets document documents sentences images features",
    "system systems model models method methods approaches architecture approach any base previous existing baseline baselines proposed",
    "main novel new proposed propose introduce introduced paper present presented demonstrates share named call called referred",
    "named called known refers referred namely denotes stands alias abbreviation acronym",
    "based on from of as by",
    "similar comparison comparing compared than better superior performance over versus vs outperforms outperform contrast rather other unlike",
    "and or but yet while however although such like whereas all both",
    "on in using with to for from",
    "of for on from part based via versus",
    "the their this that it these those such another new same which",
    "our we us",
    "a an",
    _ORDINALS,
)
_SWITCH = {w: 0 for group in _WORDS for w in group.split()}
for j, group in enumerate(_WORDS):
    for w in group.split():
        _SWITCH[w] |= 1 << j
_BITS = tuple(1 << i for i in range(len(_WORDS) + 2))
_PAIR_MEMBERS = {
    "and",
    "or",
    ",",
    ";",
    "/",
    ":",
    "+",
    "-",
    "(",
    ")",
    "[",
    "]",
    "as",
    "well",
    "including",
    "e.g.",
    "like",
    "respectively",
    "also",
    "either",
    "both",
}
_MULTIPLY = {"both", "each", "respectively", "either", "and", "or", ",", ";"}
_CLAUSE = {
    "such",
    ":",
    "like",
    "where",
    "when",
    "which",
    "that",
    "while",
    "but",
    "as",
    "whereas",
    "though",
    "because",
    ";",
    ",",
    ".",
}
_REFERENCE = BITS["ReferenceLink"]
_GENERIC = BITS["DatasetGeneric"] | BITS["MLModelGeneric"]


def _mask(token):
    flag = _SWITCH.get(token, 0)
    if any(c.isdigit() for c in token):
        flag |= _BITS[-2]
    if token.endswith(("ed", "ing")):
        flag |= _BITS[-1]
    return flag


def _flags(codes):
    u = 0
    for c in codes:
        u |= c
    return tuple(int(bool(m & u)) for m in _BITS)


class Roles:
    """Local structure outside, within and between the endpoints of an edge."""

    def __init__(self, sentence):
        self.words = sentence.words
        self.nodes = sentence.nodes
        self.codes = [_mask(t) for t in self.words]
        self.members = [
            _flags(self.codes[node.start : node.end + 1]) for node in self.nodes
        ]
        self.edges = []
        self.lexical = []
        hidden = [False] * len(self.words)
        refs = [False] * len(self.words)
        for node in self.nodes:
            for pos in range(node.start, node.end + 1):
                hidden[pos] = True
                if node.kinds & _REFERENCE:
                    refs[pos] = True
        self.covered = hidden
        self.brackets = refs
        for i, node in enumerate(self.nodes):
            a, b = node.start, node.end
            self.lexical.append(
                (
                    int(node.compact.isdecimal()),
                    sum(w in _CLAUSE for w in node.words),
                    sum(w in _MULTIPLY for w in node.words),
                    sum(refs[a : b + 1]),
                    sum(u.start < a <= b <= u.end for u in self.nodes),
                    sum(u.start <= a <= b < u.end for u in self.nodes),
                    sum(a <= u.start <= u.end <= b for u in self.nodes) - 1,
                    int(self.words[b].endswith("s")),
                    int(self.words[b].endswith("ing")),
                    int(self.words[b].endswith("ed")),
                    sum(1 for u in self.nodes[:i] if node.kinds & u.kinds),
                    sum(1 for u in self.nodes[i + 1 :] if node.kinds & u.kinds),
                )
            )
            self.edges.append(
                (
                    _flags(self.codes[max(0, a - 4) : a]),
                    _flags(self.codes[b + 1 : b + 5]),
                )
            )

    def pair(self, i, j):
        left, right = self.nodes[i], self.nodes[j]
        a, b, c, d = left.start, left.end, right.start, right.end
        peers = self.nodes[i + 1 : j]
        bridge = self.words[b + 1 : c]
        outside = [k for k in range(b + 1, c) if not self.covered[k]]
        lexical = [self.words[k] for k in outside]
        codes = [self.codes[k] for k in outside]
        count_matches = sum(
            1 for u in peers if left.kinds & u.kinds or right.kinds & u.kinds
        )
        punct = sum(not any(c.isalnum() for c in self.words[k]) for k in outside)
        return (
            *self.lexical[i],
            *self.lexical[j],
            *self.members[i],
            *self.members[j],
            *self.edges[i][0],
            *self.edges[j][1],
            *_flags(codes),
            len(lexical),
            len(lexical) - punct,
            punct,
            sum(self.brackets[b + 1 : c]),
            sum(w in _CLAUSE for w in lexical),
            sum(w in _MULTIPLY for w in lexical),
            sum(w not in _PAIR_MEMBERS for w in lexical),
            sum(w not in _PAIR_MEMBERS for w in bridge),
            int(all(w in _PAIR_MEMBERS for w in lexical) and bool(lexical)),
            int(any(w in _MULTIPLY for w in lexical)),
            sum(int(bool(u.kinds & _GENERIC)) for u in peers),
            count_matches,
            len(peers) - count_matches,
            int(0 <= c - b - 1 <= 2 and right.kinds == left.kinds),
            int(c == b + 1 or a == d + 1),
            int(left.words == right.words[: len(left.words)]),
            int(right.words == left.words[: len(right.words)]),
            int(left.words == right.words[-len(left.words) :]),
            int(right.words == left.words[-len(right.words) :]),
            int(left.content <= right.content),
            int(right.content <= left.content),
            int(len(left.compact) > 1 and left.compact == right.initials.lstrip("at")),
            int(len(right.compact) > 1 and right.compact == left.initials.lstrip("at")),
        )
