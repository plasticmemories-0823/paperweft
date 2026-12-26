"""Make a CodaBench prediction archive. No labels or manual edits enter this path."""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from paperweft.corpus import digest, save, validate
from paperweft.links import Links
from paperweft.windows import REVISION
from study.links_joint import infer
from study.threshold import unpack


def read_input(source, phase):
    """Accept only the unlabelled task documents. Do not extract a directory."""
    if phase not in ("development", "evaluation"):
        raise ValueError("Unknown phase")
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as arc:
            entries = [x for x in arc.infolist() if not x.is_dir()]
            picks = [
                x
                for x in entries
                if PurePosixPath(x.filename).suffix.lower() == ".jsonl"
            ]
            if len(picks) != 1 or picks[0].file_size > 100_000_000:
                raise ValueError("Expected one input JSONL")
            item = picks[0]
            if (
                "input" not in PurePosixPath(item.filename).name.lower()
                or "reference" in item.filename.lower()
            ):
                raise ValueError("Wrong input path")
            raw = arc.read(item)
    else:
        if source.suffix.lower() != ".jsonl" or source.stat().st_size > 100_000_000:
            raise ValueError("Expected task input JSONL or ZIP")
        raw = source.read_bytes()
    return parse(raw, 10 if phase == "development" else 28)


def parse(raw, expected):
    """Read the minimal interface or the organizers' empty annotation envelope.

    The GSAP release retains offsets for character spans. The reader uses
    the supplied tokens and document order only. Never give the model an
    annotation field, even when the field has passed the emptiness check.
    """
    rows = []
    seen = set()
    for line in raw.decode("utf-8-sig").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        minimal = {"doc_id", "sentences"}
        empty = {"ner", "relations", "clusters"}
        if not isinstance(row, dict) or set(row) not in (
            minimal,
            minimal | empty,
            minimal | empty | {"doc_token_spans"},
        ):
            raise ValueError("Expected unlabelled documents")
        key = row["doc_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Missing or duplicate identifier")
        seen.add(key)
        sentences = row["sentences"]
        if (
            not isinstance(sentences, list)
            or not sentences
            or not all(
                isinstance(s, list) and all(isinstance(t, str) for t in s)
                for s in sentences
            )
        ):
            raise ValueError("Invalid sentence or token")
        for field in empty & row.keys():
            entry = row[field]
            if not isinstance(entry, list) or (
                entry and (len(entry) != len(sentences) or any(x != [] for x in entry))
            ):
                raise ValueError("Refusing nonempty or malformed labels")
        rows.append({"doc_id": key, "sentences": sentences})
    if len(rows) != expected:
        raise ValueError("Missing or extra documents")
    return rows


def validate_zip(path, docs):
    with zipfile.ZipFile(path) as arc:
        if arc.namelist() != ["predictions.jsonl"] or arc.testzip() is not None:
            raise ValueError("Bad upload layout")
        raw = arc.read("predictions.jsonl")
        n = ner = rel = 0
        for doc, line in zip(docs, io.BytesIO(raw), strict=True):
            pred = json.loads(line)
            validate(doc, pred)
            n += 1
            ner += sum(map(len, pred["predicted_ner"]))
            rel += sum(map(len, pred["predicted_rel"]))
    return {"documents": n, "mentions": ner, "relations": rel}


def package(folder, docs, outputs):
    path = folder / "predictions.jsonl"
    save(path, docs, outputs)
    archive = folder / "predictions.zip"
    member = zipfile.ZipInfo(path.name, (2026, 1, 1, 0, 0, 0))
    member.compress_type = zipfile.ZIP_DEFLATED
    member.external_attr = 0o100644 << 16
    with zipfile.ZipFile(archive, "x") as dest:
        dest.writestr(member, path.read_bytes())
    return {
        **validate_zip(archive, docs),
        "archive_sha256": digest(archive),
        "predictions_sha256": digest(path),
    }


def read_models(model, checkpoints, docs, device, batch, *, monitor=None):
    import torch

    from paperweft.reader import load_tagger, predict

    matrices = []
    for i, path in enumerate(checkpoints):
        meta = json.loads((path / "checkpoint.json").read_bytes())
        source = path / "reader.safetensors"
        if meta["revision"] != REVISION or meta["weights"] != digest(source):
            raise ValueError("Tagger checkpoint mismatch")
        net = load_tagger(model, source).to(device).eval()
        result = predict(
            net,
            docs,
            model,
            length=meta["length"],
            margin=meta["margin"],
            size=batch,
            passes=2,
            monitor=monitor,
        )
        matrices.append(result)
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
        print("Tagger", i + 1, "complete", flush=True)
    return np.mean(np.stack(matrices), axis=0, dtype=np.float32)


def run(a):
    import torch

    t = time.monotonic()
    if a.threads < 1 or a.batch < 1:
        raise ValueError("Invalid resource limits")
    torch.set_num_threads(a.threads)
    spec = json.loads(a.recipe.read_bytes())
    if digest(a.links / "relations.json") != spec["relations_sha256"]:
        raise ValueError("Mismatched link parameters")
    if [digest(p / "reader.safetensors") for p in a.readers] != spec["reader_sha256"]:
        raise ValueError("Wrong model ensemble")
    initial = digest(a.source)
    docs = read_input(a.source, a.phase)
    a.out.mkdir(exist_ok=False, parents=True)
    parameters = spec["recommended"]["params"]
    results = read_models(a.model, a.readers, docs, a.device, a.batch)
    parts = unpack(docs, results)
    outputs = infer(Links(a.links), docs, parts, meta=True, **parameters)
    if digest(a.source) != initial:
        raise ValueError("The input changed")
    receipt = package(a.out, docs, outputs)
    receipt.update(
        phase=a.phase,
        device=a.device,
        batch=a.batch,
        threads=a.threads,
        reader_hashes=spec["reader_sha256"],
        relations_sha256=spec["relations_sha256"],
        parameters=parameters,
        recipe=digest(a.recipe),
        input=initial,
        elapsed=round(time.monotonic() - t, 2),
        submission_status="file verified locally",
    )
    (a.out / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "model", "links", "recipe", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("readers", nargs="+", type=Path)
    p.add_argument("--phase", choices=("development", "evaluation"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    run(p.parse_args())
