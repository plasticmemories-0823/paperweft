"""Run the frozen PaperWeft readers once per block for both IE4ML evaluation tasks.

The released evaluation archives have 20 articles, while the earlier task
description said 28. This entry point binds both inputs to the released
20-article file and leaves the historical development/validation paths intact.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
from pathlib import Path
import tempfile
import time
import zipfile

DOCUMENTS = 20
INPUT_NAME = "ie4ml-evaluation-input.jsonl"
INPUT_SHA = "cd8b2040178877f1a9a7d31f83f52a50e36d6fc5072ad6135470a72b4ca1e74c"
ARCHIVES = {
    "NER": "241db1bed693d7a906e92149d41146336df4e7884512daa652f42b8608332a79",
    "ERE": "8ee801e2fd6a38c311610047bd98bb2f6ea7cf7883f9af56c2a6f90102d28cfd",
}
VALIDATION = "16e329b0138bdbaa4ce1680181772148eca572136cbae9cfbe340eeb63e08252"
ANCHOR = "c583c0c7d706dc11a0386ef21214e82ddc002bd1cd1a6845c38ed2491713b427"
BATCH, CHUNK = 6, 10


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(ner, ere):
    """Only consume the original archives or their matching inner JSONL."""
    data = {}
    identity = {}
    for task, path in (("NER", ner), ("ERE", ere)):
        if not path.is_file() or path.stat().st_size > 100_000_000:
            raise ValueError(f"Expected a local {task} evaluation input")
        content = digest(path)
        if path.suffix.lower() == ".zip" and content == ARCHIVES[task]:
            with zipfile.ZipFile(path) as z:
                data[task] = z.read(INPUT_NAME)
        elif path.suffix.lower() == ".jsonl" and content == INPUT_SHA:
            data[task] = path.read_bytes()
        else:
            raise ValueError(f"Unexpected {task} release or wrong track")
        if hashlib.sha256(data[task]).hexdigest() != INPUT_SHA or digest(path) != content:
            raise ValueError("Input changed while being read")
        identity[task] = content
    if data["NER"] != data["ERE"]:
        raise ValueError("The two prediction tasks must have identical tokenized input")
    return data["NER"], identity


def verify_models(args):
    """Retain each public decoder's model, code, audit and validation checks."""
    from residual import run as graph
    from scibranch.ner import verify_identity
    from scibranch.provenance import read, require
    from scientific import anchor_ner as anchor

    joint, recipe = graph.check_assets(args)
    reviewed = graph.check_release(args.evidence, joint)
    identity = verify_identity(args)
    if any(joint[key] != value for key, value in identity.items()):
        raise ValueError("The two tracks need identical reader weights")
    receipt = read(require(args.evidence / "anchor-validation.json", VALIDATION))
    audit = read(args.evidence / "audit.json")
    anchor.review(receipt, identity, ANCHOR, args.device, audit["replay"]["ner"]["f1_after"])
    require(args.calibrator / "manifest.json", ANCHOR)
    if (anchor.BATCH, anchor.CHUNK) != (BATCH, CHUNK):
        raise ValueError("Original reader parameters changed")
    provenance = {
        "driver_sha256": digest(Path(__file__)),
        "anchor_module_sha256": digest(Path(anchor.__file__)),
        "relation_module_sha256": digest(Path(graph.__file__)),
        "approved_replay": reviewed,
        "approved_sources": graph.FINGERPRINTS["drivers.json"],
        "plans": dict(graph.PLAN_HASHES),
        "anchor_validation": VALIDATION,
    }
    return identity, joint, recipe, provenance


def batches(docs):
    if len(docs) != DOCUMENTS or any(set(doc) != {"doc_id", "sentences"} for doc in docs):
        raise ValueError("Expected the twenty unlabelled evaluation articles")
    for start in range(0, len(docs), CHUNK):
        yield docs[start:start + CHUNK]


def predict(args, docs, recipe, monitor):
    import numpy as np
    from paperweft.links import Links
    from paperweft.stack import infer_views
    from residual.inference import dual_decode
    from residual.run import verify_result
    from scibranch.assessment import watch_modern
    from scientific import anchor_ner as anchor

    model = anchor.load(args.calibrator, ANCHOR)
    tree = Links(args.links)
    ner, ere, edits = [], [], Counter()
    for block in batches(docs):
        monitor()
        scores = anchor.encode(args, block, monitor)
        # Compute the original two-tagger mean before either decoder runs.
        regular = np.mean(np.stack(scores[:2]), axis=0, dtype=np.float32)
        for _, proposal, stats in anchor.paired(block, scores, model):
            ner.append(proposal)
            edits.update(stats)
        contexts = []
        with watch_modern(monitor):
            for folder in args.contexts:
                monitor()
                contexts.append(infer_views(
                    args.modern, folder, block, args.device, BATCH, monitor=monitor
                ))
        graphs = dual_decode(block, regular, scores[2], tree, contexts, recipe, monitor=monitor)
        for doc, (original, revised) in zip(block, graphs, strict=True):
            verify_result(doc, original, revised)
            ere.append(revised)
        del scores, regular, contexts, graphs
        gc.collect()
        print("Decoded", len(ner), len(ere), "articles", flush=True)
    if len(ner) != DOCUMENTS or len(ere) != DOCUMENTS:
        raise ValueError("Missing predictions")
    return {"NER": ner, "ERE": ere}, dict(edits)


def export(root, docs, preds, receipts):
    """Make both archives visible only after the two separate checks pass."""
    from paperweft.submit import package
    from scibranch.provenance import write

    if root.exists():
        raise FileExistsError(root)
    if len(docs) != DOCUMENTS or set(preds) != set(ARCHIVES):
        raise ValueError("Incomplete evaluation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as stage:
        pair = Path(stage) / "pair"
        for task in ARCHIVES:
            dest = pair / task
            dest.mkdir(parents=True)
            proof = package(dest, docs, preds[task])
            if (proof["documents"] != DOCUMENTS or not proof["mentions"]
                    or (task == "NER" and (proof["relations"] != 0
                        or proof["mentions"] != receipts[task]["edits"]["final"]))
                    or (task == "ERE" and not proof["relations"])):
                raise ValueError("Unexpected track output")
            write(dest / "receipt.json", {**receipts[task], **proof})
        pair.rename(root)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    raw, sources = inputs(args.ner_input, args.ere_input)
    import torch
    from paperweft.submit import parse
    from residual.run import preflight
    from scibranch.safety import Watch, room

    args.device = "cuda"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    docs = parse(raw, DOCUMENTS)
    fixed = verify_models(args)
    identity, joint, recipe, provenance = fixed
    # A brief display or desktop burst can coincide with the first sample.
    # Recheck the same limits before loading any encoder.
    for attempt in range(31):
        try:
            startup = preflight(args.device)
            break
        except RuntimeError as exc:
            if str(exc) != "Insufficient GPU headroom" or attempt == 30:
                raise
            time.sleep(2)
    watch = Watch(args.device)
    watch(starting=True)

    def monitor():
        room(2500)
        temp = watch()
        room(2500)
        return temp

    preds, edits = predict(args, docs, recipe, monitor)
    if inputs(args.ner_input, args.ere_input) != (raw, sources) or verify_models(args) != fixed:
        raise ValueError("Inputs, models or reviewed sources changed during inference")
    if docs != parse(raw, DOCUMENTS):
        raise ValueError("Token sequences changed during inference")
    shared = {
        **provenance, "phase": "evaluation", "device": args.device, "threads": 1,
        "batch": BATCH, "chunk": CHUNK, "input_jsonl": INPUT_SHA, "startup": startup,
        "monitor": watch.stats(), "shared_readers": True, "uploaded": False,
    }
    receipts = {
        "NER": {**shared, "task": "NER", "identity": identity, "manifest": ANCHOR,
                "edits": edits, "input_sha256": sources["NER"]},
        "ERE": {**shared, "task": "ERE", "model": joint, "input_sha256": sources["ERE"]},
    }
    export(args.out, docs, preds, receipts)
    print("Created both local prediction archives.")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ner_input", "ere_input", "out", "modern", "links", "base",
                "trained", "recipes", "lock", "evidence", "calibrator"):
        parser.add_argument(key, type=Path)
    for key in ("taggers", "contexts"):
        parser.add_argument("--" + key, type=Path, nargs=2, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
