"""Fetch the fixed public SciBERT assets. No model repository code is imported."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import ssl
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

MODEL = "allenai/scibert_scivocab_uncased"
REVISION = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
API = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
LIMITS = {"config.json": 20_000, "vocab.txt": 500_000, "pytorch_model.bin": 460_000_000}
LICENSE = "https://github.com/allenai/scibert/blob/master/LICENSE.txt"
TERMS = "https://huggingface.co/allenai/scibert_scivocab_uncased/discussions/1"
PAPER = "https://aclanthology.org/D19-1371/"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_url(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (parts.scheme != "https" or parts.username or parts.password
            or not any(host == h or host.endswith("." + h) for h in ("huggingface.co", "hf.co"))):
        raise ValueError("Unexpected asset endpoint")


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(url, f, limit):
    check_url(url)
    for trial in range(3):
        try:
            fetcher = build_opener(HTTPSOnly(), HTTPSHandler(context=ssl.create_default_context()))
            req = Request(url, headers={"User-Agent": "PaperWeft-asset-preparation/1"})
            f.seek(0)
            f.truncate()
            with fetcher.open(req, timeout=50) as response:
                check_url(response.url)
                if response.status != 200:
                    raise ValueError("Partial response")
                while b := response.read(1 << 20):
                    if f.tell()+len(b) > limit:
                        raise ValueError("Oversized response")
                    f.write(b)
                f.flush()
            return
        except Exception as e:
            msg = type(e).__name__
            if isinstance(e, HTTPError):
                msg += f" HTTP {e.code}"
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(msg) from None
            if isinstance(e, ValueError):
                raise RuntimeError(msg) from None
            if trial == 2:
                raise RuntimeError(msg) from None
            print("Retry", trial+1, msg, flush=True)
            time.sleep(1 << trial)


def inspect_model():
    from io import BytesIO
    buffer = BytesIO()
    request(API, buffer, 2_000_000)
    payload = json.loads(buffer.getvalue())
    if (payload["id"] != MODEL or payload["sha"] != REVISION or payload["private"]
            or payload["gated"] or payload.get("disabled", False)):
        raise ValueError("Model identity or visibility changed")
    rows = {v["rfilename"]:v for v in payload["siblings"] if v["rfilename"] in LIMITS}
    if set(rows) != set(LIMITS):
        raise ValueError("Incomplete file list")
    result = {}
    for name, row in rows.items():
        if not 0 < row["size"] <= LIMITS[name] or not re.fullmatch("[0-9a-f]{40}", row["blobId"]):
            raise ValueError("Unexpected metadata")
        item = {"size": row["size"], "blob": row["blobId"]}
        if name == "pytorch_model.bin":
            if (row["lfs"]["size"] != row["size"]
                    or not re.fullmatch("[0-9a-f]{64}", row["lfs"]["sha256"])):
                raise ValueError("Missing LFS digest")
            item["sha256"] = row["lfs"]["sha256"]
        result[name] = item
    return {"model":MODEL, "revision":REVISION, "files":result,
            "license":"Apache-2.0", "license_reference":LICENSE, "model_terms":TERMS, "paper":PAPER}


def validate(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError("Size mismatch")
    if "sha256" in spec and digest(path) != spec["sha256"]:
        raise ValueError("Digest mismatch")
    if "sha256" not in spec:
        blob = b"blob " + str(spec["size"]).encode("ascii") + b"\0" + path.read_bytes()
        if hashlib.sha1(blob).hexdigest() != spec["blob"]:
            raise ValueError("File is not from the specified revision")
    return digest(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--meta-only", action="store_true")
    args = parser.parse_args()
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=True)
    spec = inspect_model()
    print(json.dumps(spec), flush=True)
    if args.meta_only:
        return
    for name in LIMITS:
        item = spec["files"][name]
        path = dest / name
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                stage = Path(tmp.name)
                try:
                    request(BASE+"/"+name, tmp, item["size"])
                    tmp.close()
                    validate(stage, item)
                    path.hardlink_to(stage)
                finally:
                    tmp.close()
                    stage.unlink(missing_ok=True)
        item["sha256"] = validate(path, item)
        print("Verified",name,item["sha256"],flush=True)
    index = dest/"source.json"
    if index.exists() and json.loads(index.read_bytes()) != spec:
        raise ValueError("An incompatible set was already staged")
    if not index.exists():
        index.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    main()
