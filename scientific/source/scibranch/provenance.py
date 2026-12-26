"""Pin assets by content and restrict analysis to labelled GSAP train and validation."""
from __future__ import annotations

import json
from pathlib import Path

from scibranch.assets import digest, MODEL, REVISION

ORIGINAL = {
    "config.json": "488e7dbd68e27a38337ecb16358810da6df4226ac3b8880a0fde44bfdc37ccf0",
    "pytorch_model.bin": "e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a",
    "vocab.txt": "f0a650346e51ede8996710f79ba65d83fdb8da05b159f17037b74ba4e3a36c6f",
}
SIZE = {"train":(80,551842),"dev":(10,76423)}
WIDTH = 384
MARGIN = 40
VIEWS = (0, (WIDTH-2-2*MARGIN)//2)
HEADER = {"model":MODEL,"revision":REVISION,"original":ORIGINAL}
DEFAULTS = dict(seed=3671, epochs=4, batch=6, lr=0.000029, head=0.00052, width=WIDTH,
                margin=MARGIN, shifts=list(VIEWS), candidate_weight=1/3,
                task_tags=20, criterion="final fixed epoch")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x",encoding="utf8",newline="\n") as dest:
        json.dump(obj,dest,indent=2,allow_nan=False)
        dest.write("\n")


def require(path, expected):
    if not path.is_file() or path.is_symlink() or digest(path) != expected:
        raise ValueError(f"File integrity mismatch for {path.name}")
    return path


def original(folder, name):
    return require(folder / name, ORIGINAL[name])


def corpus(data, split):
    """Reject any other split, even if renamed."""
    from paperweft.corpus import source_docs
    from study.assets import TRAIN
    if split not in SIZE:
        raise ValueError("Only the two public labelled splits are accepted")
    for name in (f"{split}.jsonl","vocabulary.json"):
        require(data / name, TRAIN[name])
    docs=list(source_docs(data,split))
    if (len(docs),sum(len(s)for d in docs for s in d["sentences"]))!=SIZE[split]:
        raise ValueError("GSAP document or word count mismatch")
    return docs


def unlabelled(docs):
    return [{"doc_id":d["doc_id"],"sentences":d["sentences"]} for d in docs]
