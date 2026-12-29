"""Validate Tether locally or prepare a separate, sealed, 20-paper ERE package."""

from __future__ import annotations

import argparse
import gc
import math
import sys
from collections import Counter
from functools import partial
from pathlib import Path

from residual.identity import sha
from scibranch.provenance import corpus, original, read, require, unlabelled, write
from scibranch.retrained import input_lines

from paperweft.submit import package, parse
from scientific import evaluate

from . import audit
from .runtime import Monitor, destination

FROZEN = "5fde830c94ec76b351844a85c4b61c340aa546b80dbd34f43a9a663351927948"
RELEASE = ("seal", "evaluation")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("validation", "tokens", *RELEASE):
        p = commands.add_parser(phase)
        sources = ("ner_input", "ere_input") if phase in RELEASE else ("source",)
        for key in (
            *sources,
            "out",
            "modern",
            "links",
            "base",
            "trained",
            "recipes",
            "lock",
            "reader",
        ):
            p.add_argument(key, type=Path)
        for key in ("taggers", "contexts"):
            p.add_argument("--" + key, type=Path, nargs=2, required=True)
        p.add_argument("--evidence", type=Path, default=audit.EVIDENCE)
        if phase in RELEASE:
            p.set_defaults(device="cuda")
        else:
            p.add_argument("--device", choices=("cpu", "cuda"), required=True)
        if phase == "evaluation":
            p.add_argument("--seal", type=Path, required=True)
    return parser.parse_args(argv)


def reader_identity(folder, released):
    receipt = folder / "frozen.json"
    if released:
        require(receipt, FROZEN)
    record = read(receipt)
    if (
        type(record["steps"]) is not int
        or record["steps"] < 1
        or not math.isfinite(record["reload_max"])
        or record["reload_max"] < 0
        or (released and (record["weights"] != audit.READER or record["steps"] != 1612))
    ):
        raise ValueError("Invalid Tether reader receipt")
    require(folder / "reader.safetensors", record["weights"])
    return {"reader": record["weights"], "steps": record["steps"], "receipt": sha(receipt)}


def sources():
    """Bind the active implementation, including the shared release input parser."""
    result = {"evaluate": sha(Path(evaluate.__file__))}
    for module in ("__init__", "audit", "graph", "inference", "reader", "run", "runtime"):
        path = audit.HERE / (module + ".py")
        imported = sys.modules.get("scientific.tether." + module)
        if imported and Path(imported.__file__).resolve() != path.resolve():
            raise ValueError("Inconsistent Tether import")
        result[module] = sha(path)
    return result


def models(args):
    from residual.run import check_assets, check_release

    from paperweft.windows import asset

    released = args.phase in RELEASE
    reader = reader_identity(args.reader, released)
    for name in ("config.json", "vocab.txt"):
        original(args.base, name)
    for name in ("config.json", "tokenizer.json"):
        asset(args.modern, name)
    identity, recipe = check_assets(args)
    result = {"control": identity, "tether": reader, "sources": sources()}
    if released:
        result["control_replay"] = check_release(args.evidence, identity)
        audit.reference(args.evidence)
        result["tether_replay"] = audit.REFERENCE
    return result, recipe


def inputs(args):
    if args.phase == "validation":
        labels = corpus(args.source, "dev")
        return unlabelled(labels), {"validation": sha(args.source / "dev.jsonl")}, labels
    if args.phase == "tokens":
        original_hash = sha(args.source)
        docs = input_lines(args.source)
        require(args.source, original_hash)
        return docs, {"tokens": original_hash}, None
    raw, identity = evaluate.inputs(args.ner_input, args.ere_input)
    return parse(raw, evaluate.DOCUMENTS), identity, None


def assemble(args):
    docs, ids, labels = inputs(args)
    identity, recipe = models(args)
    manifest = {
        "phase": "evaluation" if args.phase in RELEASE else args.phase,
        "task": "ERE",
        "input_sha256": ids,
        "documents": len(docs),
        "model": identity,
        "batch": evaluate.BATCH,
        "chunk": evaluate.CHUNK,
        "threads": 1,
        "device": args.device,
        "tether_precision": "float32",
    }
    if args.phase == "evaluation" and read(args.seal) != manifest:
        raise ValueError("Evaluation does not match its sealed inputs, model and code")
    return docs, labels, manifest, recipe


def predict(args, docs, recipe, monitor):
    """Complete the five upstream encoders before loading the additional reader."""
    import torch
    from scibranch.assessment import watch_modern
    from scibranch.reader import predict as scientific_scores

    from paperweft.links import Links
    from paperweft.stack import infer_views
    from paperweft.submit import read_models

    from . import inference, reader

    if not docs or any(set(doc) != {"doc_id", "sentences"} for doc in docs):
        raise ValueError("Expected stripped articles")
    forest = Links(args.links)
    block_size = evaluate.CHUNK
    blocks = (
        evaluate.batches(docs)
        if args.phase == "evaluation"
        else (docs[i : i + block_size] for i in range(0, len(docs), block_size))
    )
    for block in blocks:
        monitor()
        with watch_modern(monitor):
            regular = read_models(
                args.modern, args.taggers, block, args.device, evaluate.BATCH, monitor=monitor
            )
            sci = scientific_scores(args.base, args.trained, block, args.device, monitor=monitor)
            contexts = []
            for path in args.contexts:
                monitor()
                contexts.append(
                    infer_views(
                        args.modern, path, block, args.device, evaluate.BATCH, monitor=monitor
                    )
                )
        monitor()
        net = reader.restore(args.base, args.reader / "reader.safetensors").to(args.device)
        predictor = inference.Predictor(net, args.device, monitor.before_reader)

        voter = partial(inference.vote, base=args.base, predict=predictor)

        yield from inference.decode_block(
            block, regular, sci, forest, contexts, recipe, voter, monitor
        )
        del net, predictor, voter, regular, sci, contexts
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


def collect(docs, predictions, *, validation):
    """Discard the controls after each article unless a paired audit needs them."""
    outputs, exclusions = [], []
    totals = Counter()
    for i, (doc, (systems, stats)) in enumerate(zip(docs, predictions, strict=True)):
        if set(systems) != set(audit.SYSTEMS) or any(
            p["doc_id"] != doc["doc_id"] or p["sentences"] != doc["sentences"]
            for p in systems.values()
        ):
            raise ValueError("Missing graph or mismatched article")
        missing = stats["excluded"]
        if stats["voted"] + sum(row["pairs"] for row in missing) != stats["pairs"]:
            raise ValueError("Unaccounted relation pairs")
        if missing:
            exclusions.append({"index": i, "sentences": missing})
        totals.update({k: v for k, v in stats.items() if k != "excluded"})
        outputs.append(systems if validation else systems["tether"])
        print("Decoded", i + 1, "articles, covered", totals["voted"], "pairs", flush=True)
    return outputs, {"totals": dict(totals), "overflow": exclusions}


def report(labels, systems, evidence):
    from residual.replay import checked_counts

    counts = {
        name: [
            checked_counts(truth, output[name])
            for truth, output in zip(labels, systems, strict=True)
        ]
        for name in audit.SYSTEMS
    }
    return audit.compare(counts, audit.baseline(evidence))


def export(out, docs, outputs, meta):
    """Publish only the ERE ZIP. Never touch the paired runner's NER archive."""
    if (
        meta["task"] != "ERE"
        or meta["phase"] != "evaluation"
        or meta["device"] != "cuda"
        or len(docs) != len(outputs)
        or len(docs) != evaluate.DOCUMENTS
        or meta["documents"] != len(docs)
        or meta["model"]["tether"]["reader"] != audit.READER
        or meta["model"]["tether_replay"] != audit.REFERENCE
        or meta["model"]["control_replay"] != audit.FINGERPRINTS["fresh.json"]
        or not meta["coverage"]["totals"]["voted"]
    ):
        raise ValueError("Unverified or incomplete ERE evaluation")
    with destination(out) as temp:
        proof = package(temp, docs, outputs)
        if (
            proof["documents"] != evaluate.DOCUMENTS
            or not proof["mentions"]
            or not proof["relations"]
        ):
            raise ValueError("Incomplete ERE predictions")
        write(temp / "receipt.json", {**meta, **proof, "uploaded": False})
    print("Local ERE archive", proof["archive_sha256"], "relations", proof["relations"])


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    import torch

    from paperweft.corpus import save

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fixed = assemble(args)
    docs, labels, manifest, recipe = fixed
    if args.phase == "seal":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, manifest)
        print("Frozen ERE inputs, models and code", sha(args.out))
        return
    monitor = Monitor(args.device, args.out.parent)
    outputs, coverage = collect(
        docs, predict(args, docs, recipe, monitor), validation=args.phase == "validation"
    )
    if assemble(args) != fixed:
        raise ValueError("Inputs, models, recipe or implementation changed")
    meta = {**manifest, **monitor.stats(), "coverage": coverage}
    if args.phase == "evaluation":
        export(args.out, docs, outputs, {**meta, "seal": sha(args.seal)})
        return
    with destination(args.out) as temp:
        if args.phase == "validation":
            scores = report(labels, outputs, args.evidence)
            write(temp / "metrics.json", {**meta, "research_only": True, **scores})
            print(
                "Local RE+ F1",
                scores["records"]["tether"]["f1"][2:],
                "matched admission",
                scores["accepted"],
            )
        elif args.phase == "tokens":
            file = temp / "local-ere.jsonl"
            save(file, docs, outputs)
            write(
                temp / "independent-run.json",
                {**meta, "research_only": True, "local_sha256": sha(file)},
            )
        else:
            raise ValueError("Unexpected run phase")


if __name__ == "__main__":
    run(arguments())
