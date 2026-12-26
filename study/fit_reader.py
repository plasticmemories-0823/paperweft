"""Train on the labelled train split. Select an epoch using only validation entities."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from paperweft.corpus import digest, source_docs
from paperweft.measure import Counts, overlap
from paperweft.reader import batch, emissions, load_tagger, mixed
from paperweft.windows import REVISION, Pack
from study.threshold import predict, unpack


def validate(documents, values, cut=0.35, begin=0.60):
    parts = unpack(documents, values)
    match = Counts()
    exact = Counts()
    for doc, output in zip(
        documents, predict(documents, parts, cut, begin), strict=True
    ):
        for proposed, truth in zip(output["predicted_ner"], doc["ner"], strict=True):
            match.add(proposed, truth, overlap)
            exact.add(proposed, truth, lambda a, b: a == b)
    return {"partial": match.result(), "strict": exact.result()}


def rate(i, total):
    warm = max(1, int(total * 0.08))
    if i < warm:
        return (i + 1) / warm
    return 0.07 + 0.93 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))) / 2


def step(net, opt, view, selected, device, factor):
    inputs, pos = batch(view, selected, device)
    for group in opt.param_groups:
        group["lr"] = group["start_rate"] * factor
    keep = torch.as_tensor(pos >= 0, device=device)
    labels = torch.as_tensor(
        view.target[selected, : pos.shape[1]], dtype=torch.long, device=device
    )
    opt.zero_grad(set_to_none=True)
    with mixed(device):
        logits = net(*inputs)
        loss = net.objective(logits, labels, keep)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.item(), int((pos >= 0).sum())


def temperature(gpu, ceiling):
    if ceiling is None:
        return None
    start = time.monotonic()
    while True:
        r = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=7,
            check=True,
        )
        # Depending on driver version nvidia-smi may return fractional °C.
        current = float(r.stdout.strip())
        if current < ceiling:
            return current
        if time.monotonic() - start > 240:
            raise RuntimeError("GPU did not cool in the allotted time")
        time.sleep(2)


def read_views(root):
    meta = json.loads((root / "meta.json").read_bytes())
    if meta["revision"] != REVISION:
        raise ValueError("wrong base model")
    views = {}
    for name in ("train-0", "train-1", "dev-0", "dev-1"):
        expected = meta[name]
        path = root / (name + ".npz")
        if digest(path) != expected["sha256"]:
            raise ValueError("Window file changed")
        view = Pack.load(path).check(expected["tokens"])
        if name.startswith("dev") and (view.target.any() or expected["labelled"]):
            raise ValueError("Validation labels present at inference")
        if name.startswith("train") and not (
            view.target.any() and expected["labelled"]
        ):
            raise ValueError("Missing training labels")
        views[name] = view
    for key in ("train", "dev"):
        a, b = views[key + "-0"], views[key + "-1"]
        if not np.array_equal(a.target[a.position >= 0], b.target[b.position >= 0]):
            raise ValueError("Shifted document labels changed")
    return views, meta


def optimizer(net, device, lr, head):
    groups = []
    for module, base in ((net.trunk, lr), (net.project, head)):
        for decay in (True, False):
            params = [
                p
                for p in module.parameters()
                if p.requires_grad and (p.ndim > 1) == decay
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "weight_decay": 0.01 if decay else 0.0,
                        "lr": base,
                        "start_rate": base,
                    }
                )
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.98), eps=1e-6, fused=device.type == "cuda"
    )


def fit(args):
    if (
        args.batch < 1
        or args.epochs < 1
        or (args.temperature and not 58 <= args.temperature <= 85)
    ):
        raise ValueError("Bad training settings")
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Use a CUDA device with BF16 support, or explicitly select CPU"
            )
        temperature(0, args.temperature)
    elif args.temperature is not None:
        raise ValueError("Temperature checks require CUDA")
    args.out.mkdir(exist_ok=False, parents=True)
    log = args.out / "training.jsonl"
    t = time.monotonic()

    def emit(**record):
        payload = json.dumps(
            dict(elapsed=round(time.monotonic() - t, 2), **record), allow_nan=False
        )
        with log.open("a", encoding="utf-8") as f:
            print(payload, file=f)
        print(payload, flush=True)

    views, meta = read_views(args.windows)
    monitor = partial(temperature, 0, args.temperature) if args.temperature else None
    docs = list(source_docs(args.data, "dev"))
    emit(
        event="init",
        device=device.type,
        batch=args.batch,
        seed=args.seed,
        lr=args.lr,
        head=args.head,
        epochs=args.epochs,
        window_sha=digest(args.windows / "meta.json"),
        revision=REVISION,
        torch=torch.__version__,
    )
    net = load_tagger(args.model).to(device)
    opt = optimizer(net, device, args.lr, args.head)
    total = sum(
        math.ceil(len(views[f"train-{e % 2}"].ids) / args.batch)
        for e in range(args.epochs)
    )
    best, seen = -1.0, 0
    for epoch in range(args.epochs):
        net.train()
        view = views[f"train-{epoch % 2}"]
        order = rng.permutation(len(view.ids))
        acc = words = 0
        for i in range(0, len(order), args.batch):
            loss, n = step(
                net, opt, view, order[i : i + args.batch], device, rate(seen, total)
            )
            acc += loss * n
            words += n
            seen += 1
            if seen == 1 or seen % 20 == 0:
                temp = temperature(0, args.temperature)
                if seen == 1 or seen % 80 == 0:
                    peak = (
                        torch.cuda.max_memory_allocated() // 1048576
                        if device.type == "cuda"
                        else None
                    )
                    emit(
                        event="training",
                        epoch=epoch + 1,
                        step=seen,
                        total=total,
                        loss=round(acc / words, 6),
                        peak_mib=peak,
                        gpu_c=temp,
                    )
        assert words == view.size
        scores = emissions(net, views["dev-0"], args.batch, monitor=monitor)
        report = validate(docs, scores)
        f = report["partial"]["f1"]
        record = {
            "epoch": epoch + 1,
            "partial": round(f, 7),
            "strict": round(report["strict"]["f1"], 7),
            "loss": round(acc / words, 6),
        }
        if f > best:
            best = f
            net.snapshot(args.out / "reader.safetensors")
            np.save(args.out / "validation-single.npy", scores, allow_pickle=False)
            details = dict(
                **record,
                validation=report,
                revision=REVISION,
                weights=digest(args.out / "reader.safetensors"),
                length=meta["length"],
                margin=meta["margin"],
                seed=args.seed,
            )
            (args.out / "checkpoint.json").write_text(
                json.dumps(details, indent=2) + "\n", encoding="utf-8"
            )
        emit(event="dev", **record)
    del opt, net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reader = load_tagger(args.model, args.out / "reader.safetensors").to(device)
    a = emissions(reader, views["dev-0"], args.batch, monitor=monitor)
    z = np.load(args.out / "validation-single.npy", allow_pickle=False)
    delta = float(np.abs(a - z).max())
    if delta > 0.03:
        raise RuntimeError("Checkpoint reload mismatch")
    b = emissions(reader, views["dev-1"], args.batch, monitor=monitor)
    y = (a + b) * 0.5
    np.save(args.out / "validation-f32.npy", y, allow_pickle=False)
    emit(
        event="reloaded",
        max_reload_delta=delta,
        validation=validate(docs, y),
        emission_sha=digest(args.out / "validation-f32.npy"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["data", "model", "windows", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.000029)
    p.add_argument("--head", type=float, default=0.00052)
    p.add_argument("--seed", type=int, default=291)
    p.add_argument("--temperature", type=int)
    fit(p.parse_args())
