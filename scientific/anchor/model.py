"""A two-head mention calibrator and an article-local prediction API."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from paperweft.corpus import NER, validate
from paperweft.mentions import NER_LIMITS, phrases
from paperweft.tag import TARGETS

from .features import candidates, export, require
from .policy import ADD, VETO, decode, options

HEADS = ("anchor", "exact")
ROUNDS = 116
WIDTH = 146
SCHEMA = "f0236e62b5e283556de3d758021f617c92cbabf5a1e34f1aca422382b7563ed3"
FORMAT = "paperweft-anchor-v1"


def contract():
    return {
        "format": FORMAT,
        "readers": ["m1", "m2", "s"],
        "labels": list(NER),
        "features": WIDTH,
        "schema": SCHEMA,
        "rounds": ROUNDS,
        "limits": NER_LIMITS.copy(),
        "veto": VETO,
        "addition": ADD,
    }


def check_schema(table):
    require(
        table.features.shape == (len(table.spans), WIDTH)
        and sha256("\n".join(table.names).encode()).hexdigest() == SCHEMA,
        "Wrong span feature layout",
    )


@dataclass(frozen=True)
class Calibrator:
    heads: tuple

    def probabilities(self, table):
        check_schema(table)
        return np.column_stack([tree.predict(table.features, num_threads=1) for tree in self.heads])


def read_checked(path, expected):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == expected, "Model digest mismatch")
    return raw


def load(directory, manifest_sha256):
    """Only load LightGBM payloads bound to a caller-supplied trusted digest."""
    import lightgbm as lgb

    root = Path(directory)
    info = json.loads(read_checked(root / "manifest.json", manifest_sha256))
    require(
        info["contract"] == contract()
        and set(info["heads"]) == set(HEADS)
        and info["lightgbm"] == lgb.__version__,
        "Incompatible calibrator",
    )
    texts = [read_checked(root / (k + ".model"), info["heads"][k]).decode("utf8") for k in HEADS]
    heads = tuple(lgb.Booster(model_str=text) for text in texts)
    require(
        all(x.num_trees() == ROUNDS and x.num_feature() == WIDTH for x in heads),
        "Bad tree count or feature width",
    )
    return Calibrator(heads)


def emit(doc, spans):
    output = dict(doc, predicted_ner=spans, predicted_rel=[[] for _ in doc["sentences"]])
    validate(doc, output)
    return output


def decide(doc, scores, model):
    """A prediction never sees another article's repeated terms or token offsets."""
    table, pool = candidates(doc, scores)
    sentences = len(doc["sentences"])
    control = export(sentences, table, table.baseline)
    a, b, s = scores
    old = phrases(doc, (a + b) * 0.5 * (1 - 1 / 3) + s * (1 / 3), **NER_LIMITS)
    require(control == old, "Three-reader control changed")
    if table.spans:
        mask, stats = decode(options(table, pool), model.probabilities(table))
    else:
        mask = table.baseline
        stats = {"protected": 0, "suppressible": 0, "deleted": 0, "substituted": 0, "added": 0}
    trial = export(sentences, table, mask)
    stats.update(
        proposals=len(table.spans), baseline=int(table.baseline.sum()), final=int(mask.sum())
    )
    return emit(doc, control), emit(doc, trial), stats


def apply(docs, matrices, model):
    """Return (control, prediction, edit counts) per article for up to ten inputs.

    Matrices must be separate float32 probabilities for ModernBERT seeds 291,
    1457 and SciBERT seed 3671 in that order. Rows concatenate the articles'
    original words. The last ten columns of each matrix are start probabilities.
    """
    require(
        1 <= len(docs) <= 10 and len(matrices) == 3,
        "Expected 1 to 10 articles and three vote arrays",
    )
    require(
        all(isinstance(d, dict) and set(d) == {"doc_id", "sentences"} for d in docs),
        "Only unlabelled input is accepted",
    )
    sizes = [sum(map(len, d["sentences"])) for d in docs]
    require(
        all(
            isinstance(x, np.ndarray) and x.shape == (sum(sizes), TARGETS) and x.dtype == np.float32
            for x in matrices
        ),
        "Misaligned reader outputs",
    )
    result = []
    start = 0
    for doc, n in zip(docs, sizes, strict=True):
        stop = start + n
        result.append(decide(doc, [m[start:stop] for m in matrices], model))
        start = stop
    return result
