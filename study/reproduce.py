"""Run the public PaperWeft recipe in isolated, sequential Python processes."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def networks(root, variant):
    names = {
        "ner": (),
        "plain": ("pair1847",),
        "gap": ("gap1847",),
        "both": ("pair1847", "gap1847"),
    }
    return [root / name for name in names[variant]]


def steps(root, hardware, *, fetch=False, variant="plain"):
    """No competition input path is accepted by the training pipeline."""
    data, model = root / "data", root / "base"
    views, links = root / "windows", root / "links"
    readers = [root / "reader291", root / "reader1457"]
    contexts = networks(root, variant)
    yield "assets", data, model, *(["--fetch"] if fetch else [])
    yield "prepare_windows", data, model, views, "--length", 384, "--margin", 40
    if contexts:
        yield "links_probe", data, links, root / "tree-check.json", "--train"
    for reader, seed, batch, lr, head in (
        (readers[0], 291, 6, 2.9e-5, 5.2e-4),
        (readers[1], 1457, 8, 4.2e-5, 7.0e-4),
    ):
        yield (
            "fit_reader",
            data,
            model,
            views,
            reader,
            "--seed",
            seed,
            "--batch",
            batch,
            "--lr",
            lr,
            "--head",
            head,
            "--epochs",
            5,
            *hardware,
        )
    yield (
        "mention_probe",
        data,
        root / "mention-check.json",
        *readers,
        "--recipe",
        root / "entities" / "recipe.json",
    )
    yield prediction(
        root,
        data,
        "validation",
        root / "entities" / "replay.json",
        hardware,
        variant="ner",
    )
    if not contexts:
        return
    for context in contexts:
        gap_option = ["--gap"] if context.name == "gap1847" else []
        yield (
            "fit_pairnet",
            data,
            model,
            views,
            links,
            context,
            *readers,
            "--seed",
            1847,
            "--batch",
            6,
            "--epochs",
            5,
            "--lr",
            3.4e-5,
            "--head",
            0.00065,
            "--weight",
            0.48,
            "--jitter",
            0.30,
            *gap_option,
            *hardware,
        )
    yield (
        "check_pairnet",
        data,
        links,
        root / "validation",
        "--taggers",
        *readers,
        "--encoders",
        *contexts,
        "--peak",
        "--consistency",
        0.15,
    )
    yield (
        "replay_validation",
        data,
        model,
        links,
        root / "validation" / "recipe.json",
        root / "validation" / "replay.json",
        "--taggers",
        *readers,
        "--encoders",
        *contexts,
        "--threads",
        1,
        "--batch",
        6,
        "--chunk",
        10,
        *hardware,
    )


def prediction(root, source, phase, out, hardware, *, variant="plain"):
    contexts = networks(root, variant)
    if not contexts:
        return (
            "predict_ner",
            source,
            root / "base",
            root / "entities" / "recipe.json",
            out,
            "--taggers",
            root / "reader291",
            root / "reader1457",
            "--phase",
            phase,
            "--threads",
            1,
            "--batch",
            6,
            "--chunk",
            10,
            *hardware,
        )
    return (
        "predict_pairnet",
        source,
        root / "base",
        root / "links",
        root / "validation" / "recipe.json",
        out,
        "--taggers",
        root / "reader291",
        root / "reader1457",
        "--encoders",
        *contexts,
        "--phase",
        phase,
        "--threads",
        1,
        "--batch",
        6,
        "--chunk",
        10,
        *hardware,
    )


def command(step):
    module, *args = step
    return [sys.executable, "-B", "-m", "study." + module, *map(str, args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="a dedicated working directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--temperature", type=int, help="GPU 0 pause limit in Celsius")
    parser.add_argument(
        "--variant", choices=["ner", "plain", "gap", "both"], default="plain"
    )
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="fit and validate on GSAP-ERE")
    train.add_argument("--fetch", action="store_true", help="retrieve missing assets")
    infer = modes.add_parser("predict", help="create a local CodaBench submission ZIP")
    infer.add_argument("phase", choices=["development", "evaluation"])
    infer.add_argument("source", type=Path)
    infer.add_argument("out", type=Path)
    a = parser.parse_args()
    hardware = ["--device", a.device]
    if a.temperature is not None:
        if a.device != "cuda" or not 55 <= a.temperature <= 82:
            parser.error("a temperature limit between 55 and 82 needs CUDA")
        hardware += ["--temperature", a.temperature]
    if a.mode == "train":
        plan = steps(a.root, hardware, fetch=a.fetch, variant=a.variant)
    else:
        plan = [
            prediction(a.root, a.source, a.phase, a.out, hardware, variant=a.variant)
        ]
    child_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
    }
    for step in plan:
        argv = command(step)
        print(
            subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv),
            flush=True,
        )
        if not a.dry_run:
            subprocess.run(argv, check=True, env=child_env)


if __name__ == "__main__":
    main()
