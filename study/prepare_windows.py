"""Build immutable training and validation token tables, with no test input."""

import argparse
import json
from pathlib import Path

from paperweft.corpus import digest, source_docs
from paperweft.windows import REVISION, Pack, pack, vocabulary


def prepare(data, model, out, length, margin):
    out.mkdir(exist_ok=False, parents=True)
    meta = {"length": length, "margin": margin, "revision": REVISION}
    for split in ("train", "dev"):
        docs = list(source_docs(data, split))
        words = vocabulary(docs, model)
        for n, shift in enumerate((0, (length - 2 - 2 * margin) // 2)):
            key = f"{split}-{n}"
            table = pack(
                docs,
                words,
                labelled=split == "train",
                length=length,
                margin=margin,
                shift=shift,
            )
            path = out / (key + ".npz")
            table.save(path)
            proof = Pack.load(path)
            if proof.size != table.size:
                raise RuntimeError("Round-trip error")
            meta[key] = {
                "sha256": digest(path),
                "tokens": table.size,
                "windows": len(table.ids),
                "shift": shift,
                "documents": len(docs),
                "labelled": split == "train",
            }
            print(key, meta[key], flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--length", type=int, default=384)
    cli.add_argument("--margin", type=int, default=40)
    args = cli.parse_args()
    prepare(args.data, args.model, args.output, args.length, args.margin)
