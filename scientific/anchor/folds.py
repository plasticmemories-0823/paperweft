"""Train only on the 80-paper release. Emit predictions for omitted folds."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

# name, seed, epochs trained, schedule epochs, batch size, base and head rates
RECIPES = {
    "m1": (291, 3, 5, 6, 2.9e-5, 0.00052),
    "m2": (1457, 3, 5, 8, 4.2e-5, 0.00070),
    "s": (3671, 4, 4, 6, 2.9e-5, 0.00052),
}
K = 3
COUNT = 551842
WIDTH, MARGIN = 384, 40
VIEWS = (0, 151)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def token_count(doc):
    return sum(map(len, doc["sentences"]))


def split(docs):
    if len(docs) != 80 or sum(token_count(x) for x in docs) != COUNT:
        raise ValueError("Expected the 80 released training articles")
    keys = [
        hashlib.sha256(("paperweft/mention-rank/7/" + d["doc_id"]).encode()).hexdigest()
        for d in docs
    ]
    if len(set(keys)) != len(docs):
        raise ValueError("non-unique article")
    assignment = {x: i % K for i, x in enumerate(sorted(keys))}
    return [assignment[x] for x in keys]


def mask(docs):
    return [{"doc_id": d["doc_id"], "sentences": d["sentences"]} for d in docs]


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


class Guard:
    def __init__(self, dest, cuda):
        self.cuda = cuda
        self.samples = 0
        self.slept = 0
        self.low = None
        self.high = 0.0
        self.dest = dest

    def stats(self):
        return {
            "samples": self.samples,
            "paused": self.slept,
            "min_free_mib": self.low,
            "peak_sampled_c": self.high,
        }

    def __call__(self, starting=False):
        from scibranch.safety import available, sample

        start = time.monotonic()
        ceiling = 62 if starting else 72
        while True:
            if (self.dest / "STOP").is_file():
                raise InterruptedError("Cancelled before batch")
            mem = available()
            ready = mem is None or mem >= (4450 if starting and self.cuda else 1700)
            if mem is not None:
                self.low = mem if self.low is None else min(mem, self.low)
            if self.cuda:
                temp, free = sample()
                self.high = max(self.high, temp)
                self.samples += 1
                if temp >= ceiling or free < (5300 if starting else 420):
                    ready = False
                if not starting and temp >= 72:
                    ceiling = 66
            if ready:
                break
            if time.monotonic() - start > (900 if starting else 210):
                raise RuntimeError("No room for the next step")
            self.slept += 1
            time.sleep(3.0 if starting else 1.4)


def prepare(docs, folder, scientific, labels):
    import numpy as np

    from paperweft.windows import pack, vocabulary

    if not labels and any(set(d) != {"doc_id", "sentences"} for d in docs):
        raise ValueError("Inference received annotations")
    if scientific:
        from scibranch.wordpiece import views

        seq = list(views(docs, folder, labelled=labels))
    else:
        vocab = vocabulary(docs, folder)
        seq = [
            pack(docs, vocab, length=WIDTH, margin=MARGIN, shift=k, labelled=labels) for k in VIEWS
        ]
    expected = sum(map(token_count, docs))
    for v in seq:
        v.check(expected)
        if bool(v.target.any()) != labels:
            raise ValueError("Wrong label visibility")
    if not np.array_equal(*(v.target[v.position >= 0] for v in seq)):
        raise ValueError("Views disagree")
    return seq


def fit(args):
    if not __debug__:
        raise ValueError("Use Python with checks enabled")
    t0 = time.monotonic()
    home = args.out
    job = home / f"f{args.fold}-{args.reader}"
    if job.exists():
        raise FileExistsError(job)
    guard = Guard(home, args.device == "cuda")
    guard(starting=True)
    import numpy as np
    import torch
    from scibranch.reader import make_model, scores

    from paperweft.corpus import source_docs
    from paperweft.reader import emissions, load_tagger
    from study.fit_reader import optimizer, rate, step

    seed, epochs, span, batch, lr, head = RECIPES[args.reader]
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    random.seed(seed)
    if device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA with bfloat16 required")
    docs = list(source_docs(args.data, "train"))
    fold = split(docs)
    train = [d for d, j in zip(docs, fold, strict=True) if j != args.fold]
    omitted = [i for i, k in enumerate(fold) if k == args.fold]
    held = mask([docs[i] for i in omitted])
    if {d["doc_id"] for d in train} & {d["doc_id"] for d in held}:
        raise ValueError("Split violation")
    words = sum(map(token_count, train))
    n_out = sum(map(token_count, held))
    if words + n_out != COUNT:
        raise ValueError("Incomplete split")
    del docs
    scientific = args.reader == "s"
    base = args.scibase if scientific else args.modern
    guard()
    data = prepare(train, base, scientific, True)
    del train
    steps = sum(math.ceil(len(data[i % 2].ids) / batch) for i in range(epochs))
    schedule = sum(math.ceil(len(data[i % 2].ids) / batch) for i in range(span))
    job.mkdir(parents=True, exist_ok=False)

    def log(event, **extra):
        row = dict(event=event, elapsed=round(time.monotonic() - t0, 2), **extra)
        blob = json.dumps(row, allow_nan=False)
        with (job / "train.jsonl").open("a", encoding="utf8", newline="\n") as f:
            f.write(blob + "\n")
        print(blob, flush=True)

    log(
        "begin",
        reader=args.reader,
        fold=args.fold,
        steps=steps,
        train=words,
        held=n_out,
        resources=guard.stats(),
    )
    guard()
    net = (make_model(base, encoder=args.encoder) if scientific else load_tagger(base)).to(device)
    gc.collect()
    opt = optimizer(net, device, lr, head)
    seen = 0
    for e in range(epochs):
        net.train()
        view = data[e % 2]
        order = rng.permutation(len(view.ids))
        acc = 0.0
        count = 0
        for i in range(0, len(order), batch):
            if i % (2 * batch) == 0:
                guard()
            loss, n = step(net, opt, view, order[i : i + batch], device, rate(seen, schedule))
            if not math.isfinite(loss):
                raise ValueError("Nonfinite loss")
            seen += 1
            acc += n * loss
            count += n
            if seen == 1 or seen % 100 == 0:
                log(
                    "training",
                    index=seen,
                    mean_loss=round(acc / count, 6),
                    resources=guard.stats(),
                    peak_mib=torch.cuda.max_memory_allocated() // 2**20
                    if device.type == "cuda"
                    else 0,
                )
        if count != words:
            raise ValueError("Missing words")
        log("epoch", epoch=e + 1, words=count, loss=round(acc / count, 6), index=seen)
    if seen != steps:
        raise ValueError("Updates missing")
    del opt, data, view
    gc.collect()
    guard()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    trial = prepare(held, base, scientific, False)
    estimates = []
    for v in trial:
        if scientific:
            a = scores(net, v, monitor=guard)
        else:
            a = emissions(net, v, 6, monitor=guard)
        estimates.append(a)
    values = np.mean(estimates, axis=0, dtype=np.float32)
    if (
        values.shape != (n_out, 20)
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Invalid projection")
    del net, trial
    if device.type == "cuda":
        torch.cuda.empty_cache()
    path = job / "omitted.npy"
    with path.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    if not np.array_equal(np.load(path, allow_pickle=False), values):
        raise RuntimeError("Replay mismatch")
    receipt = {
        "reader": args.reader,
        "recipe": RECIPES[args.reader],
        "fold": args.fold,
        "held_indices": omitted,
        "held_lengths": list(map(token_count, held)),
        "n_train": words,
        "n_held": n_out,
        "total": COUNT,
        "device": args.device,
        "training": sha(args.data / "train.jsonl"),
        "source": sha(Path(__file__)),
        "version": str(torch.__version__),
        "steps": seen,
        "omitted_sha256": sha(path),
        "resources": guard.stats(),
    }
    write(job / "receipt.json", receipt)
    log("sealed", sha256=sha(job / "receipt.json"), resources=guard.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "modern", "scibase", "encoder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--reader", choices=tuple(RECIPES), required=True)
    p.add_argument("--fold", type=int, choices=range(K), required=True)
    fit(p.parse_args())
