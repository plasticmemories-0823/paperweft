"""One article encoder with a token reader and a directed span-pair classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .corpus import NER
from .reader import batch, load_tagger, mixed
from .spans import CODES
from .tag import TARGETS
from .windows import PAD

SIZE = 160
CONTEXT = 240
HEADS = 4
CHANNELS = 32


class GapReader(nn.Module):
    """Attend to intervening words independently for each typed pair.

    Overlapping and adjacent spans have no gap, so their context is identically
    zero. Large gaps are sampled evenly with both ends preserved.
    """

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(2 * CONTEXT, HEADS * CHANNELS)
        self.key = nn.Linear(SIZE, HEADS * CHANNELS)
        self.value = nn.Linear(SIZE, HEADS * CHANNELS)
        self.from_left = nn.Embedding(17, HEADS)
        self.from_right = nn.Embedding(17, HEADS)
        self.pool = nn.Sequential(nn.LayerNorm(HEADS * CHANNELS), nn.Dropout(0.10))

    def forward(self, words, ix, e, s, u, v):
        width = 32
        n = (s - e - 1).clamp(min=0)
        step = torch.arange(width, device=e.device)[None, :]
        shift = torch.where(
            n[:, None] > width, step * (n[:, None] - 1) // (width - 1), step
        )
        valid = shift < n[:, None]
        pos = torch.where(valid, e[:, None] + 1 + shift, e[:, None])
        context = words[ix[:, None], pos]
        q = self.query(torch.cat([u, v], dim=1)).view(-1, 1, HEADS, CHANNELS)
        key = self.key(context).view(-1, width, HEADS, CHANNELS)
        val = self.value(context).view(-1, width, HEADS, CHANNELS)
        score = (q * key).float().sum(-1) / (CHANNELS**0.5)
        score += self.from_left(shift.clamp(0, 16))
        score += self.from_right((n[:, None] - 1 - shift).clamp(0, 16))
        weights = score.masked_fill(~valid[..., None], -1e8).softmax(dim=1)
        gathered = (weights[..., None] * val).sum(1).flatten(1)
        return self.pool(gathered) * (n > 0)[:, None]


class PairNet(nn.Module):
    def __init__(self, tagger, *, hidden_size=None, gap=False):
        super().__init__()
        self.tagger = tagger
        dim = tagger.trunk.config.hidden_size if tagger is not None else hidden_size
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("Missing embedding width")
        self.compact = nn.Sequential(
            nn.Dropout(0.12),
            nn.Linear(2 * dim, SIZE),
            nn.LayerNorm(SIZE),
            nn.GELU(),
        )
        # The first and last word vectors localize each span. Both type masks
        # are retained for entities with coincident boundaries.
        self.mention = nn.Sequential(
            nn.Linear(2 * SIZE + len(NER), CONTEXT),
            nn.LayerNorm(CONTEXT),
            nn.GELU(),
            nn.Dropout(0.13),
        )
        self.gap = GapReader() if gap else None
        width = 4 * CONTEXT + 2 * len(NER) + 10
        self.interactions = nn.Sequential(
            nn.Linear(width + (HEADS * CHANNELS if gap else 0), 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(384, len(CODES)),
        )

    def encode(self, ids, first, last):
        states = self.tagger.trunk(
            input_ids=ids, attention_mask=ids.ne(PAD)
        ).last_hidden_state
        order = torch.arange(len(ids), device=ids.device)[:, None]
        words = torch.cat([states[order, first], states[order, last]], dim=-1)
        logits = self.tagger.project(self.tagger.dropout(words)).float()
        return self.compact(words), logits

    def classify(self, compact, pairs):
        """Accept a batch index followed by the eight columns from spans.describe."""
        ix, a, b, c, d, left, right, step, count = pairs.unbind(dim=1)
        bits = torch.arange(len(NER), device=compact.device)
        x = ((left[:, None] >> bits) & 1).float() * 3
        y = ((right[:, None] >> bits) & 1).float() * 3
        u = self.mention(torch.cat([compact[ix, a], compact[ix, b], x], dim=1))
        v = self.mention(torch.cat([compact[ix, c], compact[ix, d], y], dim=1))
        distance = (c - b - 1).float()
        geometry = torch.stack(
            [
                torch.log1p((b - a).float()),
                torch.log1p((d - c).float()),
                torch.log1p(distance.abs()),
                torch.log1p(step.float()),
                torch.log1p(count.float()),
                (a == c).float(),
                (b == d).float(),
                (b >= c).float(),
                (b + 1 == c).float(),
                (step == 1).float(),
            ],
            dim=1,
        )
        z = torch.cat([u, v, u * v, (u - v).abs(), x, y, geometry], dim=1)
        if self.gap is not None:
            z = torch.cat([z, self.gap(compact, ix, b, c, u, v)], dim=1)
        return self.interactions(z).float()

    def loss(self, hidden, logits, pairs, labels, keep, weight):
        tag = self.tagger.objective(logits, labels, keep)
        if len(pairs) == 0:
            return tag
        cls = self.classify(hidden, pairs[:, :-1])
        edge = nn.functional.cross_entropy(cls, pairs[:, -1])
        # Small tail batches with a single candidate should not dominate.
        return tag + weight * min(1.0, len(pairs) / 64.0) * edge

    def save(self, file):
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        path = Path(file)
        tmp = path.with_name("." + path.name + ".pending")
        save_file(state, str(tmp))
        tmp.replace(path)


def restore(folder, weights):
    with safe_open(str(weights), framework="pt", device="cpu") as f:
        names = f.keys()
        gap = "gap.key.weight" in names
    net = PairNet(load_tagger(folder), gap=gap)
    net.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    return net.eval()


def restore_head(weights):
    """Load just the relation head for inference on the saved word vectors."""
    with safe_open(str(weights), framework="pt", device="cpu") as file:
        names = file.keys()
        subset = {k: file.get_tensor(k) for k in names if not k.startswith("tagger.")}
    dim = subset["compact.1.weight"].shape[1] // 2
    model = PairNet(None, hidden_size=dim, gap="gap.key.weight" in subset)
    model.load_state_dict(subset, strict=True)
    return model.eval()


@torch.inference_mode()
def read(net, view, batch_size, *, monitor=None):
    """Each scored word is assigned once. Context never becomes supervision."""
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    n = view.size
    device = next(net.parameters()).device
    compact = np.full((n, SIZE), np.nan, dtype=np.float32)
    values = np.full((n, TARGETS), np.nan, dtype=np.float32)
    net.eval()
    with mixed(device):
        for start in range(0, len(view.ids), batch_size):
            if monitor is not None and (start // batch_size) % 10 == 0:
                monitor()
            inputs, pos = batch(view, slice(start, start + batch_size), device)
            words, raw = net.encode(*inputs)
            valid = pos >= 0
            values[pos[valid]] = net.tagger.probabilities(raw).cpu().numpy()[valid]
            compact[pos[valid]] = words.float().cpu().numpy()[valid]
    if not np.isfinite(compact).all() or not np.isfinite(values).all():
        raise ValueError("Missing token encodings")
    return values, compact


@torch.inference_mode()
def estimate(net, compact, features):
    if len(features) == 0:
        return np.zeros((0, len(CODES)), dtype=np.float32)
    device = next(net.parameters()).device
    net.eval()
    vectors = torch.as_tensor(compact, dtype=torch.float32, device=device)[None, :, :]
    results = []
    chunk = 384 if net.gap is not None else 2048
    for at in range(0, len(features), chunk):
        block = features[at : at + chunk]
        ix = np.zeros((len(block), 1), dtype=np.int64)
        pairs = torch.as_tensor(np.hstack([ix, block]), dtype=torch.long, device=device)
        logits = net.classify(vectors, pairs)
        results.append(logits.softmax(dim=1).cpu().numpy())
    result = np.concatenate(results)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite pair probabilities")
    return result
