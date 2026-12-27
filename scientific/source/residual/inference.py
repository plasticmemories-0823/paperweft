"""Shared inference path for the fixed residual graph and the unmodified control."""
from __future__ import annotations

import numpy as np

from paperweft.joint import cuts
from paperweft.pairnet import estimate
from paperweft.stack import ballots, decode
from study.predict_pairnet import operating_points
from .policy import add_residual, build, extra_only, ranked


def dual_decode(docs, regular, scientific, links, contexts, recipe, *, monitor=None,
                diagnostics=None):
    """Use only token sequences and trained model emissions, one article at a time."""
    if (not docs or any(set(d) != {"doc_id", "sentences"} for d in docs)
            or len(contexts) != 2 or regular.shape != scientific.shape):
        raise ValueError("Expected a pair of aligned encodings and unlabelled articles")
    first, last = operating_points(recipe)
    bounds = cuts(docs)
    for i, old in enumerate(ballots(docs, regular, links, contexts, **first)):
        if monitor:
            monitor()
        control = decode(old, **last)
        lo, hi = bounds[i:i+2]
        extra = build(docs[i], regular[lo:hi], scientific[lo:hi], links)
        new = extra.chart
        heads = []
        for ctx in contexts:
            outputs = []
            if len(ctx.latent) != 2:
                raise ValueError("Expected two views per relation encoder")
            for latent in ctx.latent:
                if monitor:
                    monitor()
                outputs.append(estimate(
                    ctx.head, np.asarray(latent[lo:hi]).copy(), new.features
                ))
            heads.append(np.mean(outputs, axis=0, dtype=np.float32))
        options = ranked(new, heads, recipe["limits"])
        result = add_residual(control, new.proposals, options)
        if diagnostics is not None:
            diagnostics(
                extra_only(docs[i], new.proposals, options),
                add_residual(control, new.proposals, options, require_consensus=False),
            )
        yield control, result
