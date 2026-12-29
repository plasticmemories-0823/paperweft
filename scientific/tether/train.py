"""Train one Tether reader in four fixed epochs, with only a final export."""

from __future__ import annotations

import argparse
import gc
import math
import random
from pathlib import Path

import numpy as np
import torch
from scibranch.provenance import read, require, write
from scibranch.reader import ENCODER_SHA

from paperweft.corpus import digest
from paperweft.reader import mixed

from . import graph, prepare, reader
from .runtime import Monitor, destination


def rate(k, total):
    """Linear warm-up, then a cosine to zero on the last scheduled update."""
    if not 1 <= k <= total:
        raise ValueError("Step outside the schedule")
    warm = math.ceil(0.08 * total)
    if k <= warm:
        return k / warm
    return 0.5 * (1.0 + math.cos(math.pi * (k - warm) / (total - warm)))


def tensors(groups, indices, device):
    return [
        torch.as_tensor(v, dtype=torch.long, device=device) for v in graph.arrays(groups, indices)
    ]


def update(model, opt, batch, step, total):
    x, nodes, edges, y = batch
    for group in opt.param_groups:
        group["lr"] = rate(step, total) * group["start_rate"]
    opt.zero_grad(set_to_none=True)
    with mixed(x.device):
        loss = reader.objective(model(x, nodes, edges), y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
        raise FloatingPointError("Nonfinite update")
    return loss.item()


def learn(net, graphs, queue, device, monitor):
    opt = reader.optimizer(net, device)
    total = len(queue)
    recent = []
    for step, (epoch, indices) in enumerate(queue, start=1):
        if step % 2:
            monitor()
        batch = tensors(graphs[prepare.EPOCHS[epoch]], indices, device)
        recent.append(update(net, opt, batch, step, total))
        if step % 50 == 0 or step == total:
            print(f"Epoch {epoch + 1}, step {step}/{total}, loss {np.mean(recent):.6f}", flush=True)
            recent.clear()


def fit(args, folder, monitor):
    device = torch.device(args.device)
    torch.manual_seed(prepare.SEED)
    random.seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    require(args.encoder / "encoder.safetensors", ENCODER_SHA)
    prepared = digest(args.manifest)
    graphs, queue, summary = prepare.pack(
        args.data, args.cache, args.base, args.reader_source_sha256, monitor=monitor
    )
    if not queue or read(require(args.manifest, prepared)) != summary:
        raise ValueError("Training graph inputs, schedule or reader identities changed")
    monitor()
    net = reader.fresh(args.base, args.encoder).to(device).train()
    learn(net, graphs, queue, device, monitor)
    monitor()
    example = tensors(graphs["gold"], [0, 1, 3], device)[:3]
    net.eval()
    with torch.inference_mode():
        before = net(*example)[0].cpu()
    weights = folder / "reader.safetensors"
    net.save(weights)
    del graphs, net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    monitor()
    restored = reader.restore(args.base, weights).to(device)
    with torch.inference_mode():
        after = restored(*example)[0].cpu()
    torch.testing.assert_close(before, after, rtol=1e-5, atol=2e-5)
    if not torch.isfinite(after).all():
        raise FloatingPointError("Nonfinite exported logits")
    require(args.manifest, prepared)
    require(args.encoder / "encoder.safetensors", ENCODER_SHA)
    result = {
        "steps": len(queue),
        "weights": digest(weights),
        "seed": prepare.SEED,
        "initial": ENCODER_SHA,
        "training_manifest": prepared,
        "epochs": list(prepare.EPOCHS),
        "device": args.device,
        "torch": str(torch.__version__),
        "reload_max": float((before - after).abs().max()),
        **monitor.stats(),
    }
    write(folder / "frozen.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prepare.inputs(parser)
    for key in ("encoder", "manifest", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with destination(args.out) as folder:
        result = fit(args, folder, Monitor(args.device, args.out.parent))
    print("Verified final reader", result["steps"], result["weights"])


if __name__ == "__main__":
    main()
