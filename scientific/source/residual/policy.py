"""Score a graph of confirmed standalone mentions and recover nonconflicting edges."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paperweft.corpus import NER, validate
from paperweft.joint import Chart, local
from paperweft.links import decode, keep_linked, weight_confidence
from paperweft.measure import overlap, types
from paperweft.mentions import NER_LIMITS, peak_mentions, pool_repeats
from paperweft.spans import CODES, COLUMN, describe
from paperweft.tag import decode as mentions


@dataclass
class Alternate:
    chart: Chart
    scores: np.ndarray


def confirmed(scores, doc):
    """Use the exact frozen standalone NER decision, omitting joint tagger votes."""
    config = NER_LIMITS
    matrix = pool_repeats(doc["sentences"], scores, config["consistency"])
    parts = local(doc, matrix)
    candidates = mentions(parts, config["cut"], config["begin"])
    return peak_mentions(candidates, parts, config["retain"]), matrix


def build(doc, regular, scientific, links):
    if set(doc) != {"doc_id", "sentences"}:
        raise ValueError("Pass only the supplied tokens and article ID")
    if regular.shape != scientific.shape or regular.shape[1] != 2 * len(NER):
        raise ValueError("Reader alignment mismatch")
    for matrix in (regular, scientific):
        if not np.isfinite(matrix).all() or np.any(matrix < 0) or np.any(matrix > 1):
            raise ValueError("Invalid token scores")
    support = 1 / 3
    spans, scores = confirmed(regular * (1 - support) + scientific * support, doc)
    pairs, features, _ = describe(spans)
    tree_pairs, values = links.score_matrix(doc["sentences"], spans)
    if pairs != tree_pairs:
        raise ValueError("Relation heads disagree on the graph")
    trees = np.zeros((len(pairs), len(CODES)), dtype=np.float32)
    for j, (code, _, _) in enumerate(links.heads):
        trees[:, COLUMN[code]] = values[:, j]
    weighted = weight_confidence(
        spans, local(doc, scores), [(p, 1, 1.0) for p in pairs]
    )
    weights = np.asarray([x[2] for x in weighted], dtype=np.float64)
    return Alternate(Chart(spans, pairs, features, trees, weights), scores)


def ranked(graph, heads, limits):
    """Use the original edge scoring rule, preserving each head's vote separately."""
    if len(heads) != 2 or any(
        v.shape != graph.trees.shape or not np.isfinite(v).all() for v in heads
    ):
        raise ValueError("Expected exactly two contextual scores per pair")
    alpha = limits["alpha"]
    scores = (1 - alpha) * graph.trees
    scores += alpha * np.mean(heads, axis=0, dtype=np.float32)
    if not len(scores):
        return []
    winner = np.argmax(scores[:, 1:], axis=1) + 1
    values = scores[np.arange(len(winner)), winner] * (graph.weights**limits["exponent"])
    votes = np.zeros(len(winner), dtype=np.int32)
    for table in (graph.trees, *heads):
        best = np.argmax(table[:, 1:], axis=1) + 1
        votes += (best == winner) & (table[np.arange(len(winner)), best] > 0)
    result = []
    for j in np.argsort(-values, kind="stable"):
        if values[j] < limits["threshold"]:
            break
        pair = graph.pairs[j]
        code = CODES[int(winner[j])]
        u, v = pair.left, pair.right
        if code < 0:
            u, v = v, u
        result.append((pair.sentence, u, v, decode(code), int(votes[j])))
    return result


def connected(entries, typemap):
    """Require real endpoints and two distinct types on every self-edge."""
    attached = {}
    for a, b, c, d, _ in entries:
        for key in ((a, b), (c, d)):
            if not typemap.get(key):
                raise ValueError("Missing linked endpoint")
            attached[key] = set(typemap[key])
        if (a, b) == (c, d) and len(attached[a, b]) < 2:
            raise ValueError("A self-edge needs two distinct types at its boundary")
    return attached


def compatible(a, b, roles, held):
    return overlap(a, b) and bool(roles[a] & held[b])


def canonical(x, roles, held):
    def strength(y):
        common = min(x[1], y[1]) - max(x[0], y[0]) + 1
        width = max(x[1], y[1]) - min(x[0], y[0]) + 1
        return (x == y, common / width, -y[0], -y[1])

    return max((y for y in held if compatible(x, y, roles, held)),
               key=strength, default=x)


def fuse_sentence(mentions, old, anchors, options, *, require_consensus=True):
    """An old linked span keeps its original types and its old incident edges."""
    roles = types(anchors)
    pinned = connected(old, types(mentions))
    edges = [list(e) for e in old]
    for a, b, tag, votes in options:
        if require_consensus and votes < 2:
            continue
        if not roles.get(a) or not roles.get(b):
            raise ValueError("Missing proposed endpoint")
        if a == b and len(roles[a]) < 2:
            continue
        # Reject both orientations, including aliases that overlap two possible anchors.
        if any(
            (compatible(a, (u,v), roles, pinned) and compatible(b, (x,y), roles, pinned))
            or (compatible(a, (x,y), roles, pinned) and compatible(b, (u,v), roles, pinned))
            for u, v, x, y, _ in edges
        ):
            continue
        x, y = canonical(a, roles, pinned), canonical(b, roles, pinned)
        if x == y and a != b:
            continue
        if a == b and x != a and not roles[a].issubset(pinned[x]):
            # The alias does not support the proposed type pair. Keep the
            # original position for both roles, without widening either.
            x = y = a
        if any({(i,j),(k,l)} == {x,y} for i,j,k,l,_ in edges):
            continue
        for candidate, linked in ((a, x), (b, y)):
            if candidate == linked:
                pinned.setdefault(linked, set()).update(roles[candidate])
        edges.append([*x, *y, tag])
    endpoints = [[a, b, role] for (a, b), kinds in pinned.items() for role in sorted(kinds)]
    # Keep one unlinked prediction per original standalone NER span.
    final = keep_linked([anchors], [endpoints], [edges])[0]
    connected(edges, types(final))
    return final, edges


def add_residual(original, spans, options, *, require_consensus=True):
    n = len(original["sentences"])
    if len(spans) != n:
        raise ValueError("Sentence count changed")
    by_sentence = [[] for _ in range(n)]
    for sentence, a, b, label, votes in options:
        if not 0 <= sentence < n:
            raise ValueError("Sentence outside the article")
        by_sentence[sentence].append((a,b,label,votes))
    additions, names = [], []
    for mentions, old, anchors, proposals in zip(
        original["predicted_ner"], original["predicted_rel"], spans, by_sentence, strict=True
    ):
        labels, edges = fuse_sentence(
            mentions, old, anchors, proposals, require_consensus=require_consensus
        )
        additions.append(edges)
        names.append(labels)
    result = {**original, "predicted_ner": names, "predicted_rel": additions}
    validate(original, result)
    return result


def extra_only(doc, spans, ranked_edges):
    edges = [[] for _ in doc["sentences"]]
    for sentence,a,b,label,_ in ranked_edges:
        edges[sentence].append([*a,*b,label])
    result = {**doc, "predicted_ner": spans, "predicted_rel": edges}
    validate(doc,result)
    for mentions, group in zip(spans, edges, strict=True):
        connected(group, types(mentions))
    return result
