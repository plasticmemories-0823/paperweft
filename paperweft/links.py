"""Learn sentence-local relations between predicted machine-learning entities.

Public entry points are fit(documents, directory) and Links(directory).predict(
sentences, entities). A single directory holds the threshold, feature schema and
plain LightGBM trees. A prediction never uses a document ID or a gold edge.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .links_features import ENTITY_TYPES, LABELS, SYMMETRIC, design

FORMAT = "paperweft-relations-1"
DEFAULT_THRESHOLD = 0.23
WIDTH = len(ENTITY_TYPES)


def key_for(left, right, tag):
    if tag not in LABELS:
        raise ValueError("unknown relation type")
    index = 1 + LABELS.index(tag)
    return -index if left > right and tag not in SYMMETRIC else index


def decode(code):
    if not 1 <= abs(code) <= len(LABELS):
        raise ValueError("unexpected class")
    return LABELS[abs(code) - 1]


def _targets(gold, pairs):
    match = defaultdict(set)
    for sentence, group in enumerate(gold):
        for a, b, c, d, label in group:
            u, v = (a, b), (c, d)
            left, right = sorted((u, v))
            match[sentence, left, right].add(key_for(u, v, label))
    return [match.get((p.sentence, p.left, p.right), ()) for p in pairs]


def jitter(documents, rate=0.38, *, seed=1001):
    """Teach the reader to tolerate imperfect mentions using training data only.

    Corruption replaces a subset of sentence annotations. Every type on a
    multiply-labelled mention shares the same movement and survival decision.
    Relations never point to an absent endpoint. Added distractors have no
    supervision as correct edges.
    """
    if not 0 <= rate <= 1:
        raise ValueError("expected a sentence replacement probability")
    rng = random.Random(seed)
    for doc in documents:
        offset = 0
        nodes = []
        edges = []
        for tokens, entities, graph in zip(
            doc["sentences"], doc["ner"], doc["relations"], strict=True
        ):
            start = offset
            end = start + len(tokens) - 1
            offset = end + 1
            if not entities or rate == 0 or rng.random() >= rate:
                nodes.append(entities)
                edges.append(graph)
                continue
            mapping = {}
            new = []
            for a, b, role in entities:
                if not start <= a <= b <= end or role not in ENTITY_TYPES:
                    raise ValueError("unexpected training mention")
                if (a, b) not in mapping:
                    span = None
                    if rng.random() >= 0.16:
                        left = min(
                            b, max(start, a + rng.choice((-1, 0, 0, 0, 0, 0, 0, 1)))
                        )
                        right = max(
                            left, min(end, b + rng.choice((-1, 0, 0, 0, 0, 0, 0, 1)))
                        )
                        span = (left, right)
                    mapping[a, b] = span
                if mapping[a, b] is not None:
                    new.append([*mapping[a, b], role])
                if rng.random() < 0.29:
                    pos = rng.randint(start, end)
                    new.append(
                        [
                            pos,
                            min(end, pos + rng.choice((0, 0, 1, 2))),
                            rng.choice(ENTITY_TYPES),
                        ]
                    )
            aligned = []
            for a, b, c, d, name in graph:
                first, second = mapping[a, b], mapping[c, d]
                if first is not None and second is not None:
                    aligned.append([*first, *second, name])
            nodes.append(new)
            edges.append(aligned)
        yield {"sentences": doc["sentences"], "ner": nodes, "relations": edges}


def _tensors(documents, rich):
    features = []
    left_types = []
    right_types = []
    by_class = defaultdict(list)
    for doc in documents:
        sentences = doc["sentences"]
        if not len(sentences) == len(doc["ner"]) == len(doc["relations"]):
            raise ValueError("misaligned document")
        pairs, x = design(sentences, doc["ner"], rich=rich)
        if not pairs:
            continue
        targets = _targets(doc["relations"], pairs)
        for pair, codes in zip(pairs, targets, strict=True):
            for code in codes:
                by_class[code].append(len(left_types))
            left_types.append(pair.a_types)
            right_types.append(pair.b_types)
        features.append(x)
    if not features:
        return None
    matrix = np.concatenate(features, axis=0)
    return matrix, np.asarray(left_types), np.asarray(right_types), by_class


def support(left, right):
    # Expand one type pair into a row of bits for each possible left-side type.
    # A second type at a given boundary may support a different relation.
    rows = [0] * WIDTH
    for a, b in zip(left, right, strict=True):
        for j in range(WIDTH):
            if a & (1 << j):
                rows[j] |= int(b)
    return rows


def possible(left, right, rows):
    allowed = np.zeros(left.shape, dtype=np.int32)
    for j, bits in enumerate(rows):
        if bits:
            allowed[(left & (1 << j)) != 0] |= bits
    return (allowed & right) != 0


def _booster(x, y, seed):
    import lightgbm as lgb

    positives = int(y.sum())
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_threads": 1,
        "deterministic": True,
        "force_col_wise": True,
        "learning_rate": 0.06,
        "num_leaves": 19,
        "max_bin": 63,
        "max_depth": 6,
        "feature_fraction": 0.73,
        "bagging_fraction": 0.91,
        "bagging_freq": 1,
        "min_data_in_leaf": max(6, min(28, int(positives**0.45))),
        "lambda_l2": 1.9,
        "lambda_l1": 0.08,
        "seed": seed,
        "verbosity": -1,
    }
    data = lgb.Dataset(x, label=y)
    return lgb.train(params, data, num_boost_round=135)


def fit(documents, output, *, rich=True, noise=0.38):
    """Fit on annotated training documents and save a fresh directory."""
    root = Path(output)
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError("choose an empty output directory")
    metadata = {
        "format": FORMAT,
        "labels": list(LABELS),
        "feature_count": 0,
        "heads": [],
        "threshold": DEFAULT_THRESHOLD,
        "pairs": 0,
        "edges": 0,
        "rich": rich,
        "noise": noise,
    }
    result = _tensors(jitter(documents, noise), rich)
    if result is not None:
        x, a, b, positive = result
        metadata["feature_count"] = x.shape[1]
        metadata["pairs"] = len(x)
        metadata["edges"] = sum(len(ix) for ix in positive.values())
        for num, code in enumerate(sorted(positive)):
            idx = np.array(positive[code], dtype=np.int32)
            allowed = support(a[idx], b[idx])
            live = possible(a, b, allowed)
            y = np.zeros(len(x), dtype=np.int8)
            y[idx] = 1
            y = y[live]
            if int(y.sum()) != len(idx):
                raise RuntimeError("lost positive training cases")
            spec = {
                "code": code,
                "support": allowed,
                "positives": len(idx),
                "population": len(y),
            }
            if len(idx) < 4 or len(y) - len(idx) < 4:
                spec["constant"] = (len(idx) + 0.5) / (len(y) + 1.0)
            else:
                tree = _booster(x[live].astype(np.float32), y, seed=1309 + code)
                content = tree.model_to_string().encode()
                (root / f"weight_{num:03}.txt").write_bytes(content)
                spec["sha256"] = hashlib.sha256(content).hexdigest()
                del tree
            metadata["heads"].append(spec)
    with (root / "relations.json").open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


class Links:
    """Score each span pair with every compatible directed head."""

    def __init__(self, directory):
        import lightgbm as lgb

        root = Path(directory)
        self.spec = json.loads((root / "relations.json").read_bytes())
        if self.spec["format"] != FORMAT or self.spec["labels"] != list(LABELS):
            raise ValueError("unknown relation format")
        self.threshold = self.spec["threshold"]
        self.heads = []
        for i, spec in enumerate(self.spec["heads"]):
            if "constant" in spec:
                value = spec["constant"]
            else:
                content = (root / f"weight_{i:03}.txt").read_bytes()
                if hashlib.sha256(content).hexdigest() != spec["sha256"]:
                    raise ValueError("corrupt weights")
                value = lgb.Booster(model_str=content.decode())
                if value.num_feature() != self.spec["feature_count"]:
                    raise ValueError("wrong feature schema")
            self.heads.append((int(spec["code"]), spec["support"], value))

    def candidates(self, sentences, entities):
        """Return the best label and its confidence for every candidate pair."""
        pairs, scores = self.score_matrix(sentences, entities)
        if not pairs or not self.heads:
            return []
        # Retain the original head order for deterministic tie breaking.
        winning = scores.max(axis=1)
        labels = np.array([code for code, _, _ in self.heads])[scores.argmax(axis=1)]
        return [
            (pair, int(code), float(p))
            for pair, code, p in zip(pairs, labels, winning, strict=True)
            if p > 0
        ]

    def score_matrix(self, sentences, entities):
        """Return all tree votes in the model's stored signed-class order."""
        pairs, x = design(sentences, entities, rich=self.spec.get("rich", False))
        scores = np.zeros((len(pairs), len(self.heads)))
        if not pairs or not self.heads:
            return pairs, scores
        if x.shape[1] != self.spec["feature_count"]:
            raise ValueError("incompatible feature encoder")
        left = np.array([p.a_types for p in pairs])
        right = np.array([p.b_types for p in pairs])
        for j, (_, support_bits, model) in enumerate(self.heads):
            live = np.flatnonzero(possible(left, right, support_bits))
            if len(live) == 0:
                continue
            if isinstance(model, (float, int)):
                results = np.full(len(live), model)
            else:
                results = model.predict(x[live].astype(np.float32), num_threads=1)
            if not np.isfinite(results).all():
                raise ValueError("invalid probability")
            scores[live, j] = results
        return pairs, scores

    def predict(self, sentences, entities):
        return select(
            self.candidates(sentences, entities), len(sentences), self.threshold
        )

    def joint(
        self, sentences, scores, *, cut=0.15, begin=0.8, threshold=0.10, retain=0.35
    ):
        """Use wider entity proposals for relations and keep every selected endpoint.

        scores is one probability table per sentence. The first ten columns
        give the probability of an entity token. The next ten propose starts.
        Only the supplied document is needed. Call predict() instead when
        the upstream tagger only provides already-decoded spans.
        """
        from .tag import decode as decode_entities

        if len(scores) != len(sentences) or not all(
            0 <= v <= 1 for v in (cut, begin, threshold, retain)
        ):
            raise ValueError("invalid operating point or document length")
        for sent, values in zip(sentences, scores, strict=True):
            if (
                values.shape != (len(sent), 2 * WIDTH)
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values > 1)
            ):
                raise ValueError("one probability row per token is required")
        proposals = decode_entities(scores, cut, begin)
        edges = self.candidates(sentences, proposals)
        weighted = weight_confidence(proposals, scores, edges)
        links = select(weighted, len(sentences), threshold)
        if retain <= cut:
            return proposals, links
        primary = decode_entities(scores, retain, begin)
        return keep_linked(primary, proposals, links), links


def weight_confidence(proposals, scores, edges):
    """Multiply each edge probability by the confidence of its two endpoints."""
    support = defaultdict(list)
    offset = 0
    for ents, table in zip(proposals, scores, strict=True):
        for a, b, name in ents:
            values = table[a - offset : b - offset + 1, ENTITY_TYPES.index(name)]
            support[(a, b)].append(float(values.max()))
        offset += len(table)
    result = []
    for pair, code, p in edges:
        first = support[pair.left]
        if pair.left == pair.right:
            # Count the two different types on a shared span once each.
            left, right = sorted(first)[-2:]
        else:
            left, right = max(first), max(support[pair.right])
        result.append((pair, code, p * left * right))
    return result


def keep_linked(primary, proposals, links):
    """Merge in wider proposals only where an edge requires an endpoint."""
    result = []
    for anchors, wide, edges in zip(primary, proposals, links, strict=True):
        needed = {(a, b) for a, b, _, _, _ in edges} | {
            (c, d) for _, _, c, d, _ in edges
        }
        ends = [item for item in wide if tuple(item[:2]) in needed]
        selected = list(ends)
        for a, b, label in anchors:
            if not any(
                label == kind and start <= b and a <= end for start, end, kind in ends
            ):
                selected.append([a, b, label])
        result.append(sorted(selected))
    return result


def select(candidates, n_sentences, threshold=DEFAULT_THRESHOLD):
    if not 0 <= threshold <= 1:
        raise ValueError("expected probability threshold")
    result = [[] for _ in range(n_sentences)]
    for pair, code, prob in candidates:
        if prob < threshold:
            continue
        a, b = pair.left, pair.right
        if code < 0:
            a, b = b, a
        result[pair.sentence].append([*a, *b, decode(code)])
    return result
