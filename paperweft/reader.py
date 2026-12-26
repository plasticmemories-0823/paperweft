"""A word-level ModernBERT entity tagger with separate membership and start logits."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import ModernBertConfig, ModernBertModel

from paperweft.tag import TAILS, TARGETS
from paperweft.windows import PAD, asset


class Tagger(nn.Module):
    def __init__(self, trunk, dropout=0.16):
        super().__init__()
        self.trunk = trunk
        self.dropout = nn.Dropout(dropout)
        dim = trunk.config.hidden_size
        self.project = nn.Linear(2 * dim, TARGETS)
        nn.init.normal_(self.project.weight, std=0.012)
        nn.init.constant_(self.project.bias, -2.0)
        self.register_buffer("balance", torch.tensor([2.0] * TAILS + [1.5] * TAILS))

    def forward(self, ids, first, last):
        # Using token endpoints preserves punctuation and model suffixes. Only
        # the core words take a loss. Neighbouring windows carry extra context.
        states = self.trunk(input_ids=ids, attention_mask=ids.ne(PAD)).last_hidden_state
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        words = torch.cat([states[batch, first], states[batch, last]], dim=-1)
        return self.project(self.dropout(words)).float()

    def objective(self, logits, labels, supervised):
        bits = torch.arange(TARGETS, device=labels.device)
        y = ((labels[..., None] >> bits) & 1).float()
        each = nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=self.balance, reduction="none"
        )
        return (each.sum(-1) * supervised).sum() / supervised.sum().clamp(min=1)

    def probabilities(self, logits):
        return torch.sigmoid(logits - self.balance.log())

    def snapshot(self, path):
        path = Path(path)
        tmp = path.with_name("." + path.name + ".tmp")
        # FP32 is retained so that a CPU replay has the exact trained values.
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(tmp))
        tmp.replace(path)


def load_tagger(folder, weights=None):
    cfg = ModernBertConfig.from_json_file(str(asset(folder, "config.json")))
    cfg._attn_implementation = "sdpa"
    net = Tagger(ModernBertModel(cfg))
    if weights is None:
        raw = load_file(str(asset(folder, "model.safetensors")), device="cpu")
        tensors = {k[6:]: v for k, v in raw.items() if k.startswith("model.")}
        net.trunk.load_state_dict(tensors, strict=True)
    else:
        net.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    return net


def mixed(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def batch(table, selected, device):
    rows = table.position[selected]
    k = int((rows >= 0).sum(axis=1).max())
    # Windows are normally full. Trim small document tails to the nearest 16.
    ids = table.ids[selected]
    width = int(np.flatnonzero(np.any(ids != PAD, axis=0))[-1]) + 1
    width = ((width + 15) // 16) * 16
    arrays = [ids[:, :width], table.first[selected, :k], table.last[selected, :k]]
    return [torch.as_tensor(x, dtype=torch.long, device=device) for x in arrays], rows[
        :, :k
    ]


@torch.inference_mode()
def emissions(net, table, size=4, *, monitor=None):
    device = next(net.parameters()).device
    net.eval()
    n = table.size
    result = np.full((n, TARGETS), np.nan, dtype=np.float32)
    with mixed(device):
        for start in range(0, len(table.ids), size):
            if monitor is not None and (start // size) % 10 == 0:
                monitor()
            inputs, pos = batch(table, slice(start, start + size), device)
            values = net.probabilities(net(*inputs)).float().cpu().numpy()
            valid = pos >= 0
            result[pos[valid]] = values[valid]
    if not np.isfinite(result).all():
        raise ValueError("Incomplete or non-finite emission table")
    return result


def predict(net, docs, model, *, length=384, margin=40, passes=2, size=4, monitor=None):
    from paperweft.windows import pack, vocabulary

    if passes not in (1, 2) or size < 1:
        raise ValueError("Unsupported reader settings")
    words = vocabulary(docs, model)
    estimates = []
    for offset in (0, (length - 2 - 2 * margin) // 2)[:passes]:
        view = pack(docs, words, length=length, margin=margin, shift=offset)
        estimates.append(emissions(net, view, size, monitor=monitor))
    return np.mean(estimates, axis=0, dtype=np.float32)
