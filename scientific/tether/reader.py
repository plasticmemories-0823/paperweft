"""A typed relation vote that shares evidence only between incident edge rows."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from paperweft.spans import CODES

from .graph import PAD, TYPES

W = 192
E = 256
D = 96


def block(a, b, p):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(p))


def neighbors(value, gates, indices, size):
    """Aggregate both directions. Subtract both self-loop contributions at a loop."""
    n, d = value.shape[0], value.shape[-1]
    if value.shape != (n, 2, d) or gates.shape != (n, 2, 1) or indices.shape != (n, 2):
        raise ValueError("incidence shapes")
    weight = gates.float().sigmoid()
    packet = torch.cat([weight * value.float(), weight], dim=-1)
    table = packet.new_zeros(size, d + 1)
    table.index_add_(0, indices.reshape(-1), packet.reshape(-1, d + 1))
    other = table[indices] - packet
    loop = (indices[:, 0] == indices[:, 1])[:, None, None]
    other = other - torch.where(loop, packet.flip(1), 0.0)
    # A denominator floor damps a single uncertain neighbor. Clipping tiny
    # residuals gives exact zeros for isolated vertices, including self-loops.
    span = other[:, :, d:]
    pooled = other[:, :, :d] / (1.0 + span.clamp_min(0))
    return torch.where(span > 1.0e-6, pooled, 0.0).flatten(1)


class Tether(nn.Module):
    """One encoder call per batch, followed by a shared neighborhood update."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.node = block(4 * hidden + TYPES, W, 0.12)
        self.local = block(4 * W + 2 * TYPES + 10, E, 0.15)
        self.early = nn.Linear(E, len(CODES))
        self.message = nn.Linear(E, 2 * (D + 1))
        self.fuse = block(E + 2 * D, E, 0.12)
        self.gain = nn.Linear(2 * E, E)
        self.readout = nn.Sequential(nn.LayerNorm(E), nn.Dropout(0.13), nn.Linear(E, len(CODES)))
        self.register_buffer("type_ids", torch.arange(TYPES), persistent=False)

    def features(self, encoded, nodes, edges):
        batch, a, b, x, y, types, width = nodes.unbind(1)
        u, v, space, hops, n, lsame, rsame = edges.unbind(1)
        masks = ((types[:, None] >> self.type_ids) & 1).float() * 3.0
        raw = torch.cat(
            [encoded[batch, a], encoded[batch, b], encoded[batch, x], encoded[batch, y], masks],
            dim=1,
        )
        states = self.node(raw)
        z = states[u]
        t = states[v]
        geometry = torch.stack(
            [
                width[u].float().log(),
                width[v].float().log(),
                space.abs().float().log1p(),
                hops.float().log1p(),
                n.float().log1p(),
                lsame.float(),
                rsame.float(),
                (space < 0).float(),
                (space == 0).float(),
                (hops == 1).float(),
            ],
            dim=1,
        )
        edge = self.local(
            torch.cat([z, t, z * t, (z - t).abs(), masks[u], masks[v], geometry], dim=1)
        )
        return edge

    def score_edges(self, edge, edges, size, *, message=True):
        first = self.early(edge).float()
        output = self.message(edge).view(-1, 2, D + 1)
        pooled = neighbors(output[:, :, :D], output[:, :, D:], edges[:, :2], size)
        if not message:
            pooled = torch.zeros_like(pooled)
        proposal = self.fuse(torch.cat((edge, pooled), dim=1))
        gate = self.gain(torch.cat((edge, proposal), dim=1)).sigmoid()
        return self.readout(edge + gate * proposal).float(), first

    def forward(self, ids, nodes, edges):
        encoded = self.encoder(input_ids=ids, attention_mask=ids.ne(PAD)).last_hidden_state
        h = self.features(encoded, nodes, edges)
        return self.score_edges(h, edges, len(nodes))

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        save_file(
            {k: v.detach().contiguous().cpu() for k, v in self.state_dict().items()}, str(path)
        )


def objective(pred, gold):
    """Labels of -1 contribute no direct penalty. Keep their graph messages."""
    final, early = pred
    if final.shape != early.shape or final.shape != (len(gold), len(CODES)):
        raise ValueError("label width")
    a = F.cross_entropy(final.float(), gold, ignore_index=-1, reduction="sum")
    b = F.cross_entropy(early.float(), gold, ignore_index=-1, reduction="sum")
    scale = (gold >= 0).sum().clamp_min(64)
    return (a + 0.24 * b) / (1.24 * scale)


def fresh(base, encoder_path):
    from scibranch.reader import make_model

    trunk = make_model(base, encoder=encoder_path).trunk
    return Tether(trunk)


def restore(base, path):
    """The export already includes the fine-tuned encoder. Load only one weight file."""
    from scibranch.provenance import original
    from scibranch.reader import SciEncoder
    from transformers import BertConfig

    cfg = BertConfig.from_json_file(str(original(base, "config.json")))
    cfg._attn_implementation = "sdpa"
    net = Tether(SciEncoder(cfg))
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return net.eval()


def optimizer(net, device):
    parts = []
    for enc, rate in [(True, 3e-5), (False, 6e-4)]:
        for decay in (True, False):
            ps = [
                p
                for k, p in net.named_parameters()
                if p.requires_grad and k.startswith("encoder.") == enc and (p.ndim > 1) == decay
            ]
            if ps:
                parts.append(
                    dict(params=ps, lr=rate, start_rate=rate, weight_decay=0.01 if decay else 0.0)
                )
    if len({id(p) for part in parts for p in part["params"]}) != len(list(net.parameters())):
        raise AssertionError("optimizer coverage")
    return torch.optim.AdamW(parts, betas=(0.9, 0.98), eps=1e-6, fused=device.type == "cuda")
