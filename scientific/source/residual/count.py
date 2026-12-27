"""Recount typed entities and relations by independent maximum-weight assignment."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from paperweft.corpus import BIDIRECTIONAL, validate


def assignment(a, b, compatible):
    if not a or not b:
        return 0
    matrix = np.asarray([[int(compatible(x, y)) for y in b] for x in a], dtype=np.int8)
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    return int(matrix[rows, cols].sum())


def typed(mentions):
    labels = defaultdict(set)
    for lo, hi, tag in mentions:
        labels[(lo, hi)].add(tag)
    return labels


def ordered(edges):
    result = set()
    for a, b, c, d, label in edges:
        x, y = (a,b), (c,d)
        if label in BIDIRECTIONAL:
            x, y = sorted((x,y))
        result.add((label,x,y))
    return sorted(result)


def matches(x, y, exact):
    return x == y if exact else max(x[0],y[0]) <= min(x[1],y[1])


def tally(doc, output):
    """Triples are matches, predictions and references. A row covers one document."""
    validate(doc,output)
    result = np.zeros((4,3),dtype=np.int64)
    for entities, links, guesses, found in zip(
        doc["ner"],doc["relations"],output["predicted_ner"],output["predicted_rel"],strict=True
    ):
        ref = sorted(set(map(tuple,entities)))
        hyp = sorted(set(map(tuple,guesses)))
        observed, actual = typed(hyp),typed(ref)
        src,tgt = ordered(found),ordered(links)
        for idx,exact in enumerate((False,True)):
            def compatible(a,b):
                return a[2] == b[2] and matches(a[:2],b[:2],exact)

            def edges(a,b):
                if a[0]!=b[0]:
                    return False
                def same(x,y):
                    return matches(x,y,exact) and bool(observed[x] & actual[y])
                if same(a[1],b[1]) and same(a[2],b[2]):
                    return True
                return (a[0] in BIDIRECTIONAL and same(a[1],b[2]) and same(a[2],b[1]))

            result[idx] += (assignment(hyp,ref,compatible),len(hyp),len(ref))
            result[idx+2] += (assignment(src,tgt,edges),len(src),len(tgt))
    return result
