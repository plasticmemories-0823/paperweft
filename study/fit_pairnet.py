"""Train an encoder on the 80 labelled training documents only."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from paperweft.corpus import digest, source_docs
from paperweft.joint import chart, cuts, finish
from paperweft.links import Links, jitter
from paperweft.measure import evaluate
from paperweft.pairnet import PairNet, estimate, read, restore
from paperweft.reader import batch, load_tagger, mixed
from paperweft.spans import gather, training_rows
from paperweft.windows import REVISION
from study.fit_reader import rate, read_views, temperature, validate


def build_opt(net, device, rate_backbone, rate_head):
    groups = []
    for body, lr in [(True, rate_backbone), (False, rate_head)]:
        for decay in (True, False):
            selected = [
                p
                for name, p in net.named_parameters()
                if p.requires_grad
                and p.ndim > 0
                and name.startswith("tagger.trunk.") == body
                and (p.ndim > 1) == decay
            ]
            if selected:
                groups.append(
                    {
                        "params": selected,
                        "lr": lr,
                        "start_rate": lr,
                        "weight_decay": 0.01 if decay else 0,
                    }
                )
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.98), eps=1e-6, fused=device.type == "cuda"
    )


def step(net, optimizer, view, rows, selected, weight, factor):
    device = next(net.parameters()).device
    for group in optimizer.param_groups:
        group["lr"] = group["start_rate"] * factor
    optimizer.zero_grad(set_to_none=True)
    inputs, positions = batch(view, selected, device)
    keep = torch.as_tensor(positions >= 0, device=device)
    labels = torch.as_tensor(
        view.target[selected, : positions.shape[1]], dtype=torch.long, device=device
    )
    pairs = torch.as_tensor(gather(rows, selected), dtype=torch.long, device=device)
    with mixed(device):
        vectors, token_logits = net.encode(*inputs)
        loss = net.loss(vectors, token_logits, pairs, labels, keep, weight)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.item()), len(pairs)


def train(args):
    if (
        not 0 <= args.jitter <= 1
        or not 0 < args.weight <= 3
        or args.epochs < 1
        or args.batch < 1
    ):
        raise ValueError("Bad training parameters")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("Expected CUDA with BF16")
        if args.temperature is not None and not 55 <= args.temperature <= 82:
            raise ValueError("Invalid temperature")
        temperature(0, args.temperature)
    elif args.temperature is not None:
        raise ValueError("Temperature requires CUDA")
    monitor = partial(temperature, 0, args.temperature) if args.temperature else None
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.monotonic()

    def log(**values):
        msg = json.dumps(
            dict(seconds=round(time.monotonic() - start, 2), **values), allow_nan=False
        )
        with (args.out / "train.jsonl").open("a", encoding="utf8", newline="\n") as f:
            print(msg, file=f)
        print(msg, flush=True)

    views, meta = read_views(args.windows)
    train_docs = list(source_docs(args.data, "train"))
    dev_docs = list(source_docs(args.data, "dev"))
    # The candidate boundaries used for early stopping depend only on
    # two earlier taggers. No gold mentions enter the forward pass.
    anchors = np.mean(
        [np.load(p / "validation-f32.npy", allow_pickle=False) for p in args.ref],
        axis=0,
        dtype=np.float32,
    )
    links = Links(args.trees)
    bounds = cuts(dev_docs)
    charts = [
        chart(d, anchors[lo:hi], links, 0.15, 0.80)
        for d, lo, hi in zip(dev_docs, bounds[:-1], bounds[1:], strict=True)
    ]
    log(
        kind="init",
        device=device.type,
        seed=args.seed,
        lr=args.lr,
        head=args.head,
        weight=args.weight,
        gap=args.gap,
        jitter=args.jitter,
        batch=args.batch,
        epochs=args.epochs,
        initial=digest(args.init) if args.init else None,
        ref_hashes=[digest(p / "validation-f32.npy") for p in args.ref],
        tree_hash=digest(args.trees / "relations.json"),
        windows=digest(args.windows / "meta.json"),
        torch=torch.__version__,
    )
    model = PairNet(load_tagger(args.model, args.init), gap=args.gap).to(device)
    opt = build_opt(model, device, args.lr, args.head)
    total = sum(
        math.ceil(len(views[f"train-{i % 2}"].ids) / args.batch)
        for i in range(args.epochs)
    )
    seen = 0
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        key = f"train-{epoch % 2}"
        view = views[key]
        rows = training_rows(
            jitter(train_docs, args.jitter, seed=args.seed + epoch), view
        )
        order = rng.permutation(len(view.ids))
        acc = word = 0
        for batch_i in range(0, len(order), args.batch):
            loss, n = step(
                model,
                opt,
                view,
                rows,
                order[batch_i : batch_i + args.batch],
                args.weight,
                rate(seen, total),
            )
            seen += 1
            word += n
            acc += loss * n
            if seen == 1 or seen % 10 == 0:
                temp = temperature(0, args.temperature)
                if seen == 1 or seen % 80 == 0:
                    log(
                        kind="progress",
                        step=seen,
                        total=total,
                        epoch=epoch + 1,
                        pairs=word,
                        loss=round(acc / max(word, 1), 5),
                        temperature=temp,
                        mib=torch.cuda.max_memory_allocated() // (1 << 20)
                        if device.type == "cuda"
                        else None,
                    )
        val, vectors = read(model, views["dev-0"], args.batch, monitor=monitor)
        tag_score = validate(dev_docs, val)["partial"]["f1"]
        out = []
        for doc, lo, hi, table in zip(
            dev_docs, bounds[:-1], bounds[1:], charts, strict=True
        ):
            neural = estimate(model, vectors[lo:hi], table.features)
            out.append(
                finish(
                    doc,
                    table,
                    anchors[lo:hi],
                    neural,
                    alpha=0.72,
                    threshold=0.18,
                    retain=0.35,
                    begin=0.80,
                )
            )
        score = evaluate(dev_docs, out)
        criterion = score["re_plus"]["f1"] + 0.20 * tag_score
        log(
            kind="validation",
            epoch=epoch + 1,
            tagger=tag_score,
            criterion=criterion,
            pairs=word,
            metrics={k: v["f1"] for k, v in score.items()},
        )
        if criterion > best:
            best = criterion
            item = args.out / "pairnet.safetensors"
            model.save(item)
            np.save(args.out / "selected.npy", val, allow_pickle=False)
            record = {
                "revision": REVISION,
                "weights": digest(item),
                "epoch": epoch + 1,
                "length": meta["length"],
                "margin": meta["margin"],
                "seed": args.seed,
                "development": "labelled validation",
                "criterion": criterion,
                "metrics": score,
                "tag": tag_score,
            }
            (args.out / "checkpoint.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf8", newline="\n"
            )
    del opt, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    check = restore(args.model, args.out / "pairnet.safetensors").to(device)
    for j in range(2):
        values, states = read(check, views[f"dev-{j}"], args.batch, monitor=monitor)
        err = 0.0
        if j == 0:
            err = float(
                np.max(
                    np.abs(
                        values - np.load(args.out / "selected.npy", allow_pickle=False)
                    )
                )
            )
            if err > 0.05:
                raise RuntimeError("Reload differs from saved predictions")
        np.save(args.out / f"words-{j}.npy", values, allow_pickle=False)
        np.save(args.out / f"latent-{j}.npy", states, allow_pickle=False)
        log(kind="replay", view=j, reload_max=err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "windows", "trees", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("ref", nargs="+", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--temperature", type=int)
    p.add_argument("--seed", type=int, default=1847)
    p.add_argument("--lr", type=float, default=3.4e-5)
    p.add_argument("--head", type=float, default=0.00065)
    p.add_argument("--weight", type=float, default=0.48)
    p.add_argument("--jitter", type=float, default=0.30)
    p.add_argument("--init", type=Path)
    p.add_argument("--gap", action="store_true")
    train(p.parse_args())
