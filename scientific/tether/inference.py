"""Mix one extra probability into the wide ERE ballot. Keep the narrow graph fixed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from residual.policy import add_residual, build, ranked
from scibranch.wordpiece import vocabulary

from paperweft.joint import cuts
from paperweft.pairnet import estimate
from paperweft.spans import CODES
from paperweft.stack import ballots, decode
from study.predict_pairnet import operating_points

from . import graph


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_vote(values, mask, n):
    check(
        values.dtype == np.float32
        and values.shape == (n, len(CODES))
        and mask.dtype == np.bool_
        and mask.shape == (n,),
        "Wrong vote shape",
    )
    check(
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values <= 1).all()
        and not values[~mask].any()
        and np.allclose(values[mask].sum(axis=1), 1.0, atol=3e-6, rtol=0),
        "Invalid or unaccounted probability rows",
    )


def scatter(graphs, n, callback):
    """Unscramble the batch schedule and reject missing or repeated graph rows."""
    values = np.zeros((n, len(CODES)), np.float32)
    supported = np.zeros(n, np.bool_)
    seen = set()
    for batch in graph.schedule(graphs):
        ids, nodes, edges, labels = graph.arrays(graphs, batch)
        check((labels == -1).all(), "Supervision inside an inference batch")
        votes = callback(ids, nodes, edges)
        check(
            votes.dtype == np.float32 and votes.shape == (len(edges), len(CODES)),
            "Unexpected batch prediction",
        )
        start = 0
        for k in batch:
            g = graphs[k]
            end = start + len(g.edges)
            where = slice(g.offset, g.offset + len(g.edges))
            check(
                k not in seen and 0 <= where.start < where.stop <= n and not supported[where].any(),
                "Invalid graph offsets",
            )
            seen.add(k)
            values[where] = votes[start:end]
            supported[where] = True
            start = end
        check(start == len(votes), "Unconsumed batch vote")
    check(len(seen) == len(graphs), "A graph was skipped")
    validate_vote(values, supported, n)
    return values, supported


def coverage(pairs, mask):
    """Identify the exact overlength sentences whose baseline vote is retained."""
    check(len(mask) == len(pairs), "Coverage length")
    missing = []
    a = 0
    while a < len(pairs):
        b = a + 1
        while b < len(pairs) and pairs[b].sentence == pairs[a].sentence:
            b += 1
        if not mask[a:b].all():
            check(not mask[a:b].any(), "Partial graph fallback")
            missing.append(dict(sentence=int(pairs[a].sentence), first=a, pairs=b - a))
        a = b
    return missing


def mix_wide(old, vote, mask):
    """Retain both contextual votes on overflow, never touch the tree or narrow graph."""
    validate_vote(old, np.ones(len(old), dtype=np.bool_), len(old))
    validate_vote(vote, mask, len(old))
    adjusted = old.copy()
    adjusted[mask] = (2 * old[mask] + vote[mask]) / 3
    return adjusted


class Predictor:
    """Infer in FP32. Only the word IDs, nodes and edges reach the model."""

    def __init__(self, net, device, monitor):
        self.net = net.eval()
        self.monitor = monitor
        self.device = device

    def __call__(self, ids, nodes, edges):
        import torch

        self.monitor()
        tensors = [
            torch.as_tensor(x, dtype=torch.long, device=self.device) for x in (ids, nodes, edges)
        ]
        with torch.inference_mode():
            logits, _ = self.net(*tensors)
            return logits.float().softmax(dim=1).cpu().numpy()


def vote(doc, wide, base, predict):
    """Use every original pair in its original position, or keep its old score."""
    if set(doc) != {"doc_id", "sentences"}:
        raise ValueError("Labels in reader input")
    words = graph.tokenized(doc, vocabulary([doc], base))
    graphs, info = graph.article(doc, words, wide.proposals, expected=wide.features)
    values, mask = scatter(graphs, len(wide.pairs), predict)
    missing = coverage(wide.pairs, mask)
    check(
        info["eligible"] == 0
        and info["positive"] == 0
        and info["edges"] == int(mask.sum())
        and info["overflow"] == len(missing)
        and info["uncovered"] == int((~mask).sum()),
        "Incomplete reader coverage",
    )
    return values, mask, missing


def narrow_options(narrow, contexts, lo, hi, limits, monitor):
    """Each original head still has two shifted views and its own consensus vote."""
    heads = []
    for ctx in contexts:
        values = []
        for latent in ctx.latent:
            monitor()
            values.append(estimate(ctx.head, np.asarray(latent[lo:hi]).copy(), narrow.features))
        heads.append(np.mean(values, axis=0, dtype=np.float32))
    return ranked(narrow, heads, limits)


def decode_block(docs, regular, scientific, links, contexts, recipe, voter, monitor):
    """Decode matched controls and the candidate from the same original encodings."""
    from residual.run import verify_result

    if (
        not docs
        or any(set(d) != {"doc_id", "sentences"} for d in docs)
        or len(contexts) != 2
        or any(len(c.latent) != 2 for c in contexts)
        or regular.shape != scientific.shape
    ):
        raise ValueError("Expected two aligned context readers and stripped articles")
    first, last = operating_points(recipe)
    bounds = cuts(docs)
    for i, row in enumerate(ballots(docs, regular, links, contexts, **first)):
        monitor()
        doc = docs[i]
        wide = row.graph
        original = decode(row, **last)
        values, mask, missing = voter(doc, wide)
        check(coverage(wide.pairs, mask) == missing, "Reader coverage mismatch")
        neural = mix_wide(row.neural, values, mask)
        updated = decode(replace(row, neural=neural), **last)
        lo, hi = bounds[i : i + 2]
        narrow = build(doc, regular[lo:hi], scientific[lo:hi], links).chart
        options = narrow_options(narrow, contexts, lo, hi, recipe["limits"], monitor)
        control = add_residual(original, narrow.proposals, options)
        result = add_residual(updated, narrow.proposals, options)
        verify_result(doc, original, control)
        verify_result(doc, updated, result)
        stats = {
            "pairs": len(wide.pairs),
            "voted": int(mask.sum()),
            "narrow_pairs": len(narrow.pairs),
            "options": len(options),
            "changed": int((row.neural != neural).any(axis=1).sum()),
            "excluded": missing,
        }
        yield (
            {"original": original, "residual": control, "tether_wide": updated, "tether": result},
            stats,
        )
