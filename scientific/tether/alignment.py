"""Align a relation training target to each predicted pair. No model I/O."""

from collections import Counter, defaultdict

from paperweft.corpus import BIDIRECTIONAL, REL
from paperweft.links_features import BITS
from paperweft.spans import COLUMN, describe

SKIP = -1
ID = {key: j for j, key in enumerate(REL, start=1)}


def boundaries(mentions):
    """Group types on each physical interval using their bit union."""
    result = defaultdict(int)
    for start, end, label in mentions:
        if start < 0 or start > end:
            raise ValueError("Invalid token interval")
        result[start, end] |= BITS[label]
    return dict(result)


def pair_boundaries(proposals, gold):
    """Match equal endpoints first, then isolated typed overlap edges."""
    pred = boundaries(proposals)
    actual = boundaries(gold)
    exact = {p for p, mask in pred.items() if mask & actual.get(p, 0)}
    matched = {p: p for p in exact}
    # Keep the full residual graph until all degrees are known. Breaking
    # ties or removing a matched neighbor mid-scan changes the training set.
    adjacency = defaultdict(list)
    users = Counter()
    others = {g: m for g, m in actual.items() if g not in exact}
    for p, mask in pred.items():
        if p in exact:
            continue
        for g, other in others.items():
            if mask & other and max(p[0], g[0]) <= min(p[1], g[1]):
                adjacency[p].append(g)
                users[g] += 1
    for p, neighbors in adjacency.items():
        if len(neighbors) == 1 and users[neighbors[0]] == 1:
            matched[p] = neighbors[0]
    if len(set(matched.values())) != len(matched):
        raise ValueError("Gold boundary was reused")
    common = {p: pred[p] & actual[g] for p, g in matched.items()}
    return matched, common


def project_sentence(offers, gold, relations, stats):
    """Project both roles to proposed coordinates before encoding direction."""
    matched, common = pair_boundaries(offers, gold)
    inverse = {g: p for p, g in matched.items()}
    stats.update(
        offered=len(offers),
        boundaries=len(boundaries(offers)),
        mapped=len(matched),
        exact=sum(p == g for p, g in matched.items()),
    )
    targets = defaultdict(set)
    for a, b, c, d, name in relations:
        u = inverse.get((a, b))
        v = inverse.get((c, d))
        if u is None or v is None:
            continue
        index = ID[name]
        if u > v:
            if name not in BIDIRECTIONAL:
                index = -index
            u, v = v, u
        targets[u, v].add(COLUMN[index])
    return common, targets


def labels(mentions, gold):
    """Return column IDs and counters. The pair list comes solely from proposals."""
    pairs, rows, _ = describe(mentions)
    stats = Counter(sentences=len(mentions), pairs=len(rows))
    chart = [
        project_sentence(*parts, stats)
        for parts in zip(mentions, gold["ner"], gold["relations"], strict=True)
    ]
    out = []
    for pair in pairs:
        common, targets = chart[pair.sentence]
        a, b = pair.left, pair.right
        choices = targets.get((a, b), ())
        if a not in common or b not in common:
            reason, value = "unmatched", SKIP
        elif a == b and common[a].bit_count() < 2:
            reason, value = "self_without_roles", SKIP
        elif len(choices) > 1:
            reason, value = "multi_label", SKIP
        elif choices:
            reason, value = "positives", next(iter(choices))
        else:
            reason, value = "negatives", 0
        stats[reason] += 1
        out.append(value)
    stats["ignored"] = out.count(SKIP)
    stats["eligible"] = len(out) - stats["ignored"]
    return out, stats
