"""Bind the two original research plans, correction and loaded source modules."""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
from pathlib import Path
import sys


PLAN_HASHES = {
    "PLAN.md": "e6733b6517fe2d49e540acdbc94d1f86bfd1af5790ac1d6af543d8a175c9bd84",
    "GRAPH-PLAN.md": "134f31168cc2004371728ee5ed735921f885e462d99540e7eb8a45479e5a91c6",
    "REVISION.md": "f60ef2c2d23ae5a6c0db62c7648648b1f3642fbe5c890a3818d8bb5f14b77ae2",
}

MODULES = {
    "residual": (
        "__init__", "audit", "count", "identity", "inference",
        "pairs", "policy", "replay", "run",
    ),
    "paperweft": (
        "__init__", "corpus", "joint", "links", "links_cues", "links_features",
        "measure", "mentions", "pairnet", "reader", "spans", "stack", "submit",
        "tag", "windows",
    ),
    "scibranch": (
        "__init__", "assessment", "assets", "measure", "ner", "provenance",
        "reader", "retrained", "safety", "train", "wordpiece",
    ),
    "study": (
        "__init__", "assets", "fit_reader", "links_joint", "predict_pairnet", "threshold",
    ),
}


def sha(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Unavailable evidence or source {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_plans(folder):
    for name, expected in PLAN_HASHES.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Changed protocol {name}")


def current():
    """Inspect providers on the active import path, including modules already loaded."""
    sources = {}
    for package, names in MODULES.items():
        spec = find_spec(package)
        if not spec or not spec.origin:
            raise ValueError(f"Missing source for {package}")
        folder = Path(spec.origin).parent
        for module in names:
            dotted = package if module == "__init__" else f"{package}.{module}"
            source = folder / (module + ".py")
            loaded = sys.modules.get(dotted)
            if loaded is not None and Path(loaded.__file__).resolve() != source.resolve():
                raise ValueError(f"Different imported module {dotted}")
            sources[f"{package}/{module}.py"] = sha(source)
    return {"revision": 2, "plans": dict(PLAN_HASHES), "sources": sources}


def check_sources(folder, declared):
    check_plans(folder)
    if current() != declared:
        raise ValueError("Active source differs from the reviewed graph decoder")
