"""Select connected phrases from weak token evidence and strong interior peaks."""

from __future__ import annotations

from collections import defaultdict

from .corpus import NER
from .tag import TARGETS, decode

NER_LIMITS = {"cut": 0.21, "begin": 0.80, "retain": 0.36, "consistency": 0.15}


def pool_repeats(sentences, scores, weight):
    """Mix membership probabilities at repeated tokens within one article.

    Keep surface case, match whole words and leave sharp start scores alone.
    No token or prediction is carried from one paper to the next.
    """
    if not 0 <= weight <= 1 or scores.shape != (sum(map(len, sentences)), TARGETS):
        raise ValueError("Invalid article size or pooling weight")
    if weight == 0:
        return scores
    occurrences = defaultdict(list)
    for i, token in enumerate(w for s in sentences for w in s):
        if len(token) >= 3 and any(c.isalpha() for c in token):
            occurrences[token].append(i)
    pooled = scores.copy()
    for indices in occurrences.values():
        if len(indices) >= 2:
            raw = scores[indices, : len(NER)]
            pooled[indices, : len(NER)] = (1 - weight) * raw + weight * raw.mean(axis=0)
    return pooled


def peak_mentions(proposals, scores, retain):
    """Keep the complete low-threshold phrase if one word clears the high bar.

    The membership evidence must belong to the proposed type. Two types on the
    same span therefore make separate decisions, even for nested phrases.
    """
    if not 0 <= retain <= 1:
        raise ValueError("Invalid peak threshold")
    chosen = []
    offset = 0
    for sentence, values in zip(proposals, scores, strict=True):
        kept = []
        stop = offset + len(values)
        for start, end, label in sentence:
            if not offset <= start <= end < stop:
                raise ValueError("Proposal extends outside its sentence")
            portion = values[start - offset : end - offset + 1, NER.index(label)]
            if float(portion.max()) >= retain:
                kept.append([start, end, label])
        chosen.append(kept)
        offset = stop
    return chosen


def phrases(doc, values, *, cut, begin, retain, consistency):
    """NER uses no relation model and accepts no external lexicon."""
    if not (0 < cut <= retain <= 1 and 0 <= begin <= 1):
        raise ValueError("Bad phrase thresholds")
    scores = pool_repeats(doc["sentences"], values, consistency)
    parts = []
    start = 0
    for sentence in doc["sentences"]:
        parts.append(scores[start : start + len(sentence)])
        start += len(sentence)
    return peak_mentions(decode(parts, cut, begin), parts, retain)


def entities(docs, matrix, limits):
    """Preserve the document interface and explicitly leave every edge list empty."""
    start = 0
    for doc in docs:
        stop = start + sum(map(len, doc["sentences"]))
        yield {
            "doc_id": doc["doc_id"],
            "sentences": doc["sentences"],
            "predicted_ner": phrases(doc, matrix[start:stop], **limits),
            "predicted_rel": [[] for _ in doc["sentences"]],
        }
        start = stop
    if start != len(matrix):
        raise ValueError("Token count mismatch")
