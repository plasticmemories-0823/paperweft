"""Combine article-level probabilities and context vectors for both IE4ML tracks."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .corpus import digest
from .joint import chart, cuts, finish
from .mentions import pool_repeats
from .pairnet import SIZE, estimate, read, restore, restore_head
from .tag import TARGETS
from .windows import REVISION, pack, vocabulary


@dataclass
class Context:
    head: object
    tokens: np.ndarray
    latent: tuple


def check_weights(folder, name):
    meta = json.loads((folder / "checkpoint.json").read_bytes())
    if meta["revision"] != REVISION or digest(folder / name) != meta["weights"]:
        raise ValueError("Model does not match the frozen checkpoint")
    return meta


def cache_views(folder):
    tokens = [np.load(folder / f"words-{j}.npy", allow_pickle=False) for j in range(2)]
    latent = tuple(
        np.load(folder / f"latent-{j}.npy", allow_pickle=False, mmap_mode="r")
        for j in range(2)
    )
    return Context(
        restore_head(folder / "pairnet.safetensors"),
        np.mean(tokens, axis=0, dtype=np.float32),
        latent,
    )


def infer_views(model, folder, docs, device, size, *, monitor=None):
    import torch

    name = "pairnet.safetensors"
    meta = check_weights(folder, name)
    net = restore(model, folder / name).to(device)
    words = vocabulary(docs, model)
    length, margin = meta["length"], meta["margin"]
    estimates = []
    latent = []
    for shift in [0, (length - 2 - 2 * margin) // 2]:
        view = pack(docs, words, length=length, margin=margin, shift=shift)
        tags, state = read(net, view, size, monitor=monitor)
        estimates.append(tags)
        latent.append(state)
    del net
    if device == "cuda":
        torch.cuda.empty_cache()
    return Context(
        restore_head(folder / name),
        np.mean(estimates, axis=0, dtype=np.float32),
        tuple(latent),
    )


@dataclass
class Ballot:
    document: dict
    probabilities: np.ndarray
    graph: object
    neural: np.ndarray


def ballots(docs, base, links, contexts, *, tag_weight, cut, begin, consistency=0.0):
    if not 0 <= tag_weight <= 1 or not contexts:
        raise ValueError("Expected at least one context network and a valid tag weight")
    bounds = cuts(docs)
    if base.shape != (bounds[-1], TARGETS):
        raise ValueError("Token count mismatch")
    for ctx in contexts:
        if (
            ctx.tokens.shape != base.shape
            or not ctx.latent
            or not all(layer.shape == (len(base), SIZE) for layer in ctx.latent)
        ):
            raise ValueError("Misaligned token vectors")
    votes = np.mean([c.tokens for c in contexts], axis=0, dtype=np.float32)
    matrix = (1 - tag_weight) * base + tag_weight * votes
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
        raise ValueError("Unusable entity probabilities")
    for doc, lo, hi in zip(docs, bounds[:-1], bounds[1:], strict=True):
        scores = pool_repeats(doc["sentences"], matrix[lo:hi], consistency)
        graph = chart(doc, scores, links, cut, begin)
        models = [
            np.mean(
                [
                    estimate(c.head, np.asarray(v[lo:hi]).copy(), graph.features)
                    for v in c.latent
                ],
                axis=0,
                dtype=np.float32,
            )
            for c in contexts
        ]
        yield Ballot(doc, scores, graph, np.mean(models, axis=0, dtype=np.float32))


def decode(row, *, alpha, threshold, retain, begin, exponent=1.0, peak=False):
    return finish(
        row.document,
        row.graph,
        row.probabilities,
        row.neural,
        alpha=alpha,
        threshold=threshold,
        retain=retain,
        begin=begin,
        exponent=exponent,
        peak=peak,
    )
