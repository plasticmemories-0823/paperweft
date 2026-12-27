"""Local validation, independent token inference and verified residual ERE packaging."""
from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import subprocess

import torch

from paperweft.corpus import save, validate
from paperweft.links import Links
from paperweft.measure import evaluate, types
from paperweft.stack import check_weights, infer_views
from paperweft.submit import package, read_input, read_models
from scibranch.assessment import watch_modern
from scibranch.ner import eligible
from scibranch.provenance import DEFAULTS, corpus, read, require, unlabelled, write
from scibranch.reader import predict
from scibranch.retrained import check_retrain, input_lines
from scibranch.safety import Watch, room
from study.predict_pairnet import operating_points, validate_assets

from .audit import FINGERPRINTS, ORDER, approved, sha
from .count import tally
from .inference import dual_decode
from .identity import PLAN_HASHES


def check_assets(args):
    args.recipe = args.recipes / "ner-recipe.json"
    identity = check_retrain(args)
    expected = read(args.lock)["recipes"]["ere"]
    ere = read(require(args.recipes / "ere-recipe.json", expected))
    validate_assets(ere, args.taggers, args.contexts, args.links)
    for folder in args.contexts:
        metadata = check_weights(folder, "pairnet.safetensors")
        if (metadata["length"], metadata["margin"]) != (DEFAULTS["width"], DEFAULTS["margin"]):
            raise ValueError("Changed context windows")
    operating_points(ere)
    if (ere["taggers"] != identity["taggers"]
            or ere["mentions"] != {"peak": True, "consistency": 0.15}):
        raise ValueError("Mismatched reader or mention policy")
    identity.update(ere_recipe=expected, contexts=ere["encoders"], trees=ere["relations"])
    return identity, ere


def check_release(folder, identity):
    if folder is None:
        raise ValueError("Supply the original scientific evidence directory")
    audit = require(folder / "audit.json",
                    "e4f938f008eb30fe541b53229c844320239b904eaecab2b72554db2bc4743446")
    eligible(audit, identity)
    release = approved(folder / "residual")
    for key, expected in (
        ("lock", "lock"), ("weights", "third_reader"), ("taggers", "previous_taggers"),
        ("contexts", "context_readers"), ("ere_recipe", "recipe"),
    ):
        if identity[key] != release[expected]:
            raise ValueError("Changed weights or recipe after the approved replay")
    return FINGERPRINTS["fresh.json"]


def preflight(device):
    """Require enough headroom immediately before starting a full encoder."""
    room(3900)
    if device == "cpu":
        return None
    if (device != "cuda" or os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,"0")
            or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Select the monitored GPU or CPU")
    sample = subprocess.check_output([
        "nvidia-smi", "-i", "0",
        "--query-gpu=temperature.gpu,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    temp, free, activity = (float(x.strip()) for x in sample.strip().split(","))
    if not (10 < temp <= 62 and math.isfinite(free) and free >= 5600 and 0 <= activity <= 15):
        raise RuntimeError("Insufficient GPU headroom")
    return {"temperature_c":temp, "free_mib":free, "utilization_percent":activity}


def infer(args, docs, recipe, monitor):
    """Read articles without labels and score both graphs from the same context vectors."""
    if not docs or any(set(d) != {"doc_id", "sentences"} for d in docs):
        raise ValueError("Only stripped, tokenized articles are allowed")
    tree = Links(args.links)
    for index in range(0, len(docs), 10):
        block = docs[index:index+10]
        with watch_modern(monitor):
            regular = read_models(args.modern, args.taggers, block,
                                  args.device, 6, monitor=monitor)
            sci = predict(args.base, args.trained, block, args.device, monitor=monitor)
            contexts = []
            for folder in args.contexts:
                monitor()
                contexts.append(infer_views(args.modern, folder, block,
                                            args.device, 6, monitor=monitor))
        yield from dual_decode(block, regular, sci, tree, contexts, recipe, monitor=monitor)
        del regular, sci, contexts
        gc.collect()


def validation_metrics(labels, outputs):
    counts = []
    for doc, output in zip(labels, outputs, strict=True):
        primary = evaluate([doc], [output])
        other = tally(doc, output).tolist()
        for j, name in enumerate(ORDER):
            original = [primary[name][k] for k in ("tp", "proposed", "gold")]
            if other[j] != original:
                raise ValueError("Independent assignment disagrees with the original score")
        counts.append(other)
    return {**evaluate(labels, outputs), "by_paper":counts}


def verify_result(doc, before, after):
    validate(doc, before)
    validate(doc, after)
    for prev, curr, old, new in zip(
        before["predicted_ner"], after["predicted_ner"], before["predicted_rel"],
        after["predicted_rel"], strict=True
    ):
        if old != new[:len(old)]:
            raise ValueError("A previously supported edge was removed")
        pairs = [tuple(sorted(((u,v),(x,y)))) for u,v,x,y,_ in new]
        if len(pairs) != len(set(pairs)):
            raise ValueError("Repeated unordered pair")
        left, right = types(prev), types(curr)
        for endpoints, graph in ((left, old), (right, new)):
            for a,b,c,d,_ in graph:
                if (a,b) == (c,d) and len(endpoints[a,b]) < 2:
                    raise ValueError("Cannot emit a self-edge with fewer than two distinct types")
        if any(not left[endpoint] <= right[endpoint]
               for pair in pairs[:len(old)] for endpoint in pair):
            raise ValueError("A previously linked type was removed")


def finalize(out, phase, meta, docs, results, *, labels=None):
    if out.exists():
        raise FileExistsError(out)
    if not docs or any(set(d) != {"doc_id", "sentences"} for d in docs):
        raise ValueError("Expected unlabelled documents")
    old, new = map(list, zip(*results, strict=True))
    if len(docs) != len(new):
        raise ValueError("Missing output documents")
    for doc, before, after in zip(docs, old, new, strict=True):
        verify_result(doc, before, after)
    independent = {"research_only": True, "original_submission": False,
                   "eligible_for_submission": False}
    if phase == "validation":
        if labels is None:
            raise ValueError("Missing validation annotations")
        result = {**meta, **independent, "metric_order": ORDER,
                  "control": validation_metrics(labels, old),
                  "primary": validation_metrics(labels, new)}
        out.mkdir(parents=True)
        write(out / "metrics.json", result)
        print("Local RE+ F1", result["control"]["re_plus"]["f1"],
              result["primary"]["re_plus"]["f1"])
    elif phase == "tokens":
        if labels is not None:
            raise ValueError("Local predictions must use stripped inputs")
        out.mkdir(parents=True)
        file = out / "local-graph.jsonl"
        save(file, docs, new)
        write(out / "independent-run.json", {
            **meta, **independent, "local_sha256": sha(file),
        })
    elif phase in ("development", "evaluation"):
        expected = {"development": 10, "evaluation": 28}[phase]
        if (labels is not None or len(docs) != expected
                or meta.get("phase") != phase or meta.get("device") != "cuda"
                or not FINGERPRINTS or meta.get("approved_replay") != FINGERPRINTS["fresh.json"]
                or meta.get("driver_sha256") != sha(Path(__file__))
                or meta.get("approved_sources") != FINGERPRINTS["drivers.json"]
                or meta.get("plans") != PLAN_HASHES):
            raise ValueError("Wrong execution path, source, phase or evidence")
        out.mkdir(parents=True)
        receipt = {**meta, **package(out, docs, new), "uploaded": False}
        write(out / "receipt.json", receipt)
        print("Local ERE package", receipt["documents"], "documents",
              receipt["relations"], "relations", receipt["archive_sha256"])
    else:
        raise ValueError("Unknown phase")


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.phase in ("development", "evaluation") and args.device != "cuda":
        raise ValueError("The reviewed archive path requires CUDA. Use validation or tokens on CPU.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    identity, ere = check_assets(args)
    driver = sha(Path(__file__))
    meta = {"task": "ERE", "phase": args.phase, "model": identity,
            "device": args.device, "threads": 1, "batch": 6, "chunk": 10,
            "driver_sha256": driver}
    labels = None
    source = args.source
    if args.phase == "validation":
        labels = corpus(source, "dev")
        docs = unlabelled(labels)
        source = source / "dev.jsonl"
        meta["input_sha256"] = sha(source)
    elif args.phase == "tokens":
        meta["input_sha256"] = sha(source)
        docs = input_lines(source)
    elif args.phase in ("development", "evaluation"):
        meta["approved_replay"] = check_release(args.evidence, identity)
        meta["approved_sources"] = FINGERPRINTS["drivers.json"]
        meta["plans"] = dict(PLAN_HASHES)
        meta["input_sha256"] = sha(source)
        docs = read_input(source, args.phase)
    else:
        raise ValueError("Unknown phase")

    watch = Watch(args.device)
    meta["startup"] = preflight(args.device)
    watch(starting=True)

    def monitor():
        room(2500)
        temperature = watch()
        room(2500)
        return temperature

    results = list(infer(args, docs, ere, monitor))
    if (sha(source) != meta["input_sha256"] or check_assets(args) != (identity,ere)
            or sha(Path(__file__)) != driver):
        raise ValueError("Inputs, parameters or driver changed during prediction")
    if "approved_replay" in meta:
        check_release(args.evidence, identity)
    meta["documents"] = len(docs)
    meta["monitor"] = watch.stats()
    finalize(args.out, args.phase, meta, docs, results, labels=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation","tokens","development","evaluation"))
    for key in ("source","modern","links","base","trained","recipes","lock","out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--taggers", type=Path, nargs=2, required=True)
    parser.add_argument("--contexts", type=Path, nargs=2, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), required=True)
    parser.add_argument("--evidence", type=Path)
    run(parser.parse_args())
