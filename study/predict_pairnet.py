"""Generate a joint extraction ZIP or serve the entity-only entry point."""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch

from paperweft.corpus import digest
from paperweft.links import Links
from paperweft.mentions import NER_LIMITS, entities
from paperweft.stack import ballots, decode, infer_views
from paperweft.submit import package, read_input, read_models
from study.fit_reader import temperature


def operating_points(recipe):
    values = recipe["limits"]
    expected = {
        "tag_weight",
        "cut",
        "begin",
        "alpha",
        "exponent",
        "threshold",
        "retain",
    }
    if (
        set(values) != expected
        or not all(
            type(x) in (int, float) and 0 <= x <= (3 if k == "exponent" else 1)
            for k, x in values.items()
        )
        or values["cut"] > values["retain"]
    ):
        raise ValueError("Unexpected operating points")
    first = {k: values[k] for k in ("tag_weight", "cut", "begin")}
    last = {k: values[k] for k in ("alpha", "exponent", "threshold", "retain", "begin")}
    if "mentions" in recipe:
        options = recipe["mentions"]
        if (
            not isinstance(options, dict)
            or set(options) != {"peak", "consistency"}
            or type(options["peak"]) is not bool
            or type(options["consistency"]) not in (int, float)
            or not 0 <= options["consistency"] <= 1
        ):
            raise ValueError("Unexpected mention options")
        first["consistency"] = options["consistency"]
        last["peak"] = options["peak"]
    return first, last


def validate_assets(recipe, taggers, encoders, links):
    if not taggers or not encoders:
        raise ValueError("Empty ensemble")
    if digest(links / "relations.json") != recipe["relations"]:
        raise ValueError("Wrong relation model")
    if [digest(v / "reader.safetensors") for v in taggers] != recipe["taggers"]:
        raise ValueError("Failed to reproduce token readers")
    if [digest(v / "pairnet.safetensors") for v in encoders] != recipe["encoders"]:
        raise ValueError("Failed to reproduce context readers")


def infer_chunk(args, docs, model, first, last, monitor):
    base = read_models(
        args.model, args.taggers, docs, args.device, args.batch, monitor=monitor
    )
    if model is None:
        return list(entities(docs, base, first))
    networks = []
    for encoder in args.encoders:
        networks.append(
            infer_views(
                args.model, encoder, docs, args.device, args.batch, monitor=monitor
            )
        )
        print("Context network", len(networks), "ready", flush=True)
    return [
        decode(row, **last) for row in ballots(docs, base, model, networks, **first)
    ]


def prepare(args):
    if args.threads < 1 or args.batch < 1 or args.chunk < 1:
        raise ValueError("Expected positive resource settings")
    monitor = None
    if args.temperature is not None:
        if args.device != "cuda" or not 55 <= args.temperature <= 82:
            raise ValueError("Temperature monitoring requires CUDA and a valid limit")
        monitor = partial(temperature, 0, args.temperature)
        monitor()
    torch.set_num_threads(args.threads)
    settings = json.loads(args.recipe.read_bytes())
    if settings.get("task") == "NER":
        if args.encoders or args.links is not None or not args.taggers:
            raise ValueError("NER requires only the token readers")
        expected = {"peak": True, "consistency": NER_LIMITS["consistency"]}
        tags = [digest(d / "reader.safetensors") for d in args.taggers]
        if (
            settings["limits"] != NER_LIMITS
            or settings["mentions"] != expected
            or settings["taggers"] != tags
        ):
            raise ValueError("Wrong NER model or phrase thresholds")
        return settings, settings["limits"], {}, monitor
    validate_assets(settings, args.taggers, args.encoders, args.links)
    first, last = operating_points(settings)
    return settings, first, last, monitor


def infer_documents(args, docs, first, last, monitor):
    if any(set(d) != {"doc_id", "sentences"} for d in docs):
        raise ValueError("Inference accepts only article IDs and sentence tokens")
    model = Links(args.links) if args.links is not None else None
    outputs = []
    for i in range(0, len(docs), args.chunk):
        chunk = docs[i : i + args.chunk]
        outputs.extend(infer_chunk(args, chunk, model, first, last, monitor))
        print("Completed", len(outputs), "of", len(docs), "documents", flush=True)
    return outputs


def run(args):
    start = time.monotonic()
    settings, first, last, monitor = prepare(args)
    source = digest(args.source)
    docs = read_input(args.source, args.phase)
    args.out.mkdir(exist_ok=False, parents=True)
    outputs = infer_documents(args, docs, first, last, monitor)
    if digest(args.source) != source:
        raise RuntimeError("Input changed")
    receipt = package(args.out, docs, outputs)
    receipt.update(
        input_sha256=source,
        task=settings.get("task", "ERE"),
        phase=args.phase,
        model_manifest=digest(args.recipe),
        executable=digest(Path(__file__)),
        encoder_revisions=settings.get("encoders", []),
        tagger_revisions=settings["taggers"],
        tree_revision=settings.get("relations"),
        limits=settings["limits"],
        mentions_mode=settings.get("mentions", {"peak": False, "consistency": 0.0}),
        device=args.device,
        batch=args.batch,
        chunk=args.chunk,
        temperature=args.temperature,
        threads=args.threads,
        torch=torch.__version__,
        elapsed=round(time.monotonic() - start, 2),
        submission_status="Prepared and checked locally",
    )
    with (args.out / "receipt.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(receipt), flush=True)


def model_args(p, *, ner=False):
    names = ("model", "recipe", "out") if ner else ("model", "links", "recipe", "out")
    for n in names:
        p.add_argument(n, type=Path)
    p.add_argument("--taggers", type=Path, nargs="+", required=True)
    if ner:
        p.set_defaults(links=None, encoders=[])
    else:
        p.add_argument("--encoders", type=Path, nargs="+", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--chunk", type=int, default=10, help="articles per memory block")
    p.add_argument("--temperature", type=int, help="GPU 0 pause threshold in Celsius")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    model_args(p)
    p.add_argument("--phase", choices=["development", "evaluation"], required=True)
    run(p.parse_args())
