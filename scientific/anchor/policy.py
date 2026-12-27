"""Conservative mention edits followed by per-type interval scheduling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import neighborhoods, require

# These two cutoffs were selected on training articles only.
VETO = 0.390
ADD = 0.440


def schedule(ordering, gains):
    require(np.isfinite(gains).all(), "Non-finite interval gain")
    pick = np.zeros(len(gains), bool)
    for order, before in ordering:
        if len(order) == 1:
            pick[order[0]] = gains[order[0]] > 0
            continue
        val = [0.0] * (len(order) + 1)
        for i, j in enumerate(order):
            val[i + 1] = max(val[i], val[before[i]] + gains[j])
        j = len(order)
        while j:
            if val[j] == val[j - 1]:
                j -= 1
            else:
                pick[order[j - 1]] = True
                j = before[j - 1]
    return pick


@dataclass(frozen=True)
class Options:
    ordering: list
    original: np.ndarray
    raw: np.ndarray
    raw_boundary: np.ndarray
    pooled_peak: np.ndarray
    owner: np.ndarray


def options(table, pooled):
    """Map candidates to an original index, a fresh gap (-1) or a forbidden edit (-2)."""
    select = table.baseline
    cols = table.names.index
    strength = table.features[:, [cols(k + "_peak") for k in ("first", "second", "sci")]].astype(
        float
    )
    support = (table.features[:, [cols("vote" + str(k)) for k in (4, 5, 6)]] > 0).any(axis=1)
    ownership = np.full(len(select), -1, dtype=np.int32)
    pivots = {}
    for j in np.flatnonzero(select):
        _, a, b, k = table.spans[j]
        pivots[j] = a + int(pooled[a : b + 1, k].argmax())
    for j, neighbors in neighborhoods(table.spans):
        _, a, b, _ = table.spans[j]
        overlap = [i for i in neighbors if select[i]]
        if overlap:
            ownership[j] = -2
            if len(overlap) == 1 and a <= pivots[overlap[0]] <= b:
                ownership[j] = overlap[0]
    require(
        np.array_equal(ownership[select], np.flatnonzero(select)), "Overlapping original mentions"
    )
    return Options(table.ordering, select, strength, support, table.peak, ownership)


def decode(info, post):
    """Return the chosen mask and an accounting of changes from the three-reader baseline."""
    require(
        post.shape == (len(info.original), 2)
        and np.isfinite(post).all()
        and np.min(post) >= 0
        and np.max(post) <= 1,
        "Malformed local policy input",
    )
    old = info.original
    n = len(old)
    owner = info.owner
    h, e = post.T
    d = np.ptp(info.raw, axis=1)
    z = h + (0.35 / 0.65) * (info.pooled_peak - 0.36) + (0.18 / 0.65) * (e - 0.35)
    # A large spread among readers makes deletion and replacement harder.
    drop = (
        old
        & (z < VETO - 0.11 * d)
        & (h < 0.43 - 0.08 * d)
        & (e < 0.37)
        & ((info.raw >= 0.55).sum(axis=1) < 2)
    )
    hard = old & ~drop
    # A legitimate surplus is smaller than 3. All n gains together
    # cannot compensate for losing even one protected anchor. Original
    # intervals are disjoint, so keeping every anchor is always feasible.
    bonus = 8 * n + 1.0
    utility = np.full(n, -1.0)
    utility[hard] = bonus
    extra = z - (ADD + 0.06 * d)
    accepted = (extra > 0.0) & (h >= 0.36) & ((info.raw.max(axis=1) >= 0.36) | (h >= 0.60))
    fresh = (owner == -1) & accepted
    utility[fresh] = extra[fresh]
    rival = np.flatnonzero((owner >= 0) & ~old)
    home = owner[rival]
    gap = np.maximum(d[rival], d[home])
    delta = z[rival] - z[home] - (0.03 + 0.06 * gap)
    qualified = (
        (e[rival] - e[home] >= 0.025 + 0.04 * gap)
        & (h[rival] >= h[home] - 0.06)
        & (info.raw_boundary[rival] | (e[rival] >= 0.48))
        & (delta > 0.0)
    )
    mandatory = qualified & hard[home]
    optional = qualified & drop[home] & accepted[rival]
    utility[rival[mandatory]] = bonus + delta[mandatory]
    utility[rival[optional]] = extra[rival[optional]]
    chosen = schedule(info.ordering, utility)
    occupants = owner[chosen & (owner >= 0)]
    cover = np.bincount(occupants, minlength=n)
    require(
        (cover[hard] == 1).all()
        and not (cover > 1).any()
        and not chosen[owner == -2].any()
        and np.all(utility[chosen] > 0.0),
        "Protected mention dropped or ambiguous replacement",
    )
    replacements = chosen & (owner >= 0) & ~old
    deleted = old & (cover == 0)
    additions = chosen & (owner == -1)
    require(
        not np.any(deleted & ~drop) and chosen.sum() == old.sum() - deleted.sum() + additions.sum(),
        "Edit accounting failed",
    )
    return chosen, {
        "protected": int(hard.sum()),
        "suppressible": int(drop.sum()),
        "deleted": int(deleted.sum()),
        "substituted": int(replacements.sum()),
        "added": int(additions.sum()),
    }
