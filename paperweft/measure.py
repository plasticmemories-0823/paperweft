"""Local micro metrics using maximum one-to-one overlap matching."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from paperweft.corpus import BIDIRECTIONAL, validate


def matching(edges):
    """Maximum bipartite cardinality, without depending on prediction order."""
    assigned = {}

    def extend(i, seen):
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in assigned or extend(assigned[j], seen):
                    assigned[j] = i
                    return True
        return False

    return sum(
        extend(i, set())
        for i in sorted(range(len(edges)), key=lambda index: len(edges[index]))
    )


def overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass
class Counts:
    hits: int = 0
    proposed: int = 0
    gold: int = 0

    def add(self, pred, truth, compatible):
        left = sorted(set(map(tuple, pred)))
        right = sorted(set(map(tuple, truth)))
        self.hits += matching(
            [
                [j for j, y in enumerate(right) if x[-1] == y[-1] and compatible(x, y)]
                for x in left
            ]
        )
        self.proposed += len(left)
        self.gold += len(right)

    def result(self):
        return {
            "tp": self.hits,
            "proposed": self.proposed,
            "gold": self.gold,
            "precision": self.hits / max(1, self.proposed),
            "recall": self.hits / max(1, self.gold),
            "f1": 2 * self.hits / max(1, self.proposed + self.gold),
        }


def types(entities):
    result = defaultdict(set)
    for a, b, k in entities:
        result[(a, b)].add(k)
    return result


def undirect(rows):
    for a, b, c, d, label in rows:
        if label in BIDIRECTIONAL and (a, b) > (c, d):
            yield c, d, a, b, label
        else:
            yield a, b, c, d, label


def evaluate(truth, guesses):
    loose, strict, links, exact = Counts(), Counts(), Counts(), Counts()
    for doc, output in zip(truth, guesses, strict=True):
        validate(doc, output)
        for gold, reference, proposed, pred in zip(
            doc["ner"],
            doc["relations"],
            output["predicted_ner"],
            output["predicted_rel"],
            strict=True,
        ):
            loose.add(proposed, gold, overlap)
            strict.add(proposed, gold, lambda a, b: a == b)
            a, b = types(proposed), types(gold)

            def compatible(x, y, *, exact_match=False, a=a, b=b):
                def match(l, r):
                    return (l == r if exact_match else overlap(l, r)) and bool(
                        a[l] & b[r]
                    )

                if match(x[:2], y[:2]) and match(x[2:4], y[2:4]):
                    return True
                return (
                    x[4] in BIDIRECTIONAL
                    and match(x[:2], y[2:4])
                    and match(x[2:4], y[:2])
                )

            links.add(undirect(pred), undirect(reference), compatible)
            exact.add(
                undirect(pred),
                undirect(reference),
                lambda x, y, fn=compatible: fn(x, y, exact_match=True),
            )
    return {
        "ner": loose.result(),
        "ner_exact": strict.result(),
        "re_plus": links.result(),
        "re_plus_exact": exact.result(),
    }
