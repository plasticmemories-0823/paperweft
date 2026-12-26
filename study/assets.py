"""Fetch or verify only the three GSAP preparation files and the pinned base encoder."""

from __future__ import annotations

import argparse
import os
import socket
import ssl
import sys
import tempfile
import time
import urllib.request
from http.client import HTTPException, IncompleteRead, RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from paperweft.corpus import VOCAB, digest
from paperweft.windows import ASSETS, REVISION

BERD = "https://berd-platform.de/api/records/c4c1d-s0587/files"
VOCAB_URL = "https://raw.githubusercontent.com/ottowg/gsap-ere/main/vocabulary.json"
TRAIN = {
    "train.jsonl": "6d96539b482b4ca5ab8cc9c2d25f2158daf73cd2ebbffd9907a713ab203ec7a8",
    "dev.jsonl": "4c490a9e1705dc6b46f267059027739a2a22b9dd6bf90bf4b20ef60f715ba76e",
    "vocabulary.json": VOCAB,
}
BASE = f"https://huggingface.co/answerdotai/ModernBERT-base/resolve/{REVISION}"
BACKOFF = (1, 2)
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def files(data, model):
    for name, checksum in TRAIN.items():
        url = VOCAB_URL if name == "vocabulary.json" else f"{BERD}/{name}/content"
        yield data / name, url, checksum, 18_000_000
    for name, checksum in ASSETS.items():
        yield model / name, f"{BASE}/{name}", checksum, 610_000_000


class RejectedAsset(ValueError):
    """A permanent failure with no remote URL or server text in its message."""


def require_https(url):
    try:
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname and parts.username is None:
            return
    except ValueError:
        pass
    raise RejectedAsset("Expected an HTTPS asset without embedded credentials")


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener():
    # Keep the default certificate and hostname checks local to this downloader.
    tls = urllib.request.HTTPSHandler(context=ssl.create_default_context())
    return urllib.request.build_opener(tls, HTTPSRedirect())


def failure(error, delay):
    """Return a safe diagnostic and a bounded wait, or None to stop."""
    if isinstance(error, HTTPError):
        code = error.code
        after = (error.headers or {}).get("Retry-After")
        error.close()
        reason = f"HTTP {code}" if type(code) is int else "HTTP failure"
        if code not in RETRY_STATUS:
            return reason, None
        if after is not None:
            # Defer to the operator for long or date-based server requests.
            try:
                wait = int(after)
            except (ValueError, TypeError):
                return reason, None
            if not 0 <= wait <= 30:
                return reason, None
            delay = max(wait, delay)
        return reason, delay
    if isinstance(error, URLError):
        error = error.reason
    if isinstance(error, ssl.SSLCertVerificationError):
        return "TLS certificate verification failed", None
    if isinstance(error, ssl.SSLEOFError) or (
        isinstance(error, ssl.SSLError)
        and getattr(error, "reason", None) == "UNEXPECTED_EOF_WHILE_READING"
    ):
        return "unexpected TLS EOF", delay
    if isinstance(error, TimeoutError):
        return "timeout", delay
    if isinstance(error, socket.gaierror) and error.errno == socket.EAI_AGAIN:
        return "temporary DNS failure", delay
    if isinstance(
        error,
        (
            ConnectionResetError,
            ConnectionAbortedError,
            IncompleteRead,
            RemoteDisconnected,
        ),
    ):
        return "interrupted transfer", delay
    return "transfer failed", None


def transfer(client, url, staging, limit):
    with client.open(url, timeout=120) as body, staging.open("xb") as stream:
        length = body.headers.get("Content-Length")
        if length is not None:
            length = int(length)
            if not 0 <= length <= limit:
                raise RejectedAsset("Invalid asset size")
        total = 0
        while block := body.read(1 << 20):
            total += len(block)
            if total > limit or (length is not None and total > length):
                raise RejectedAsset("Download size limit exceeded")
            stream.write(block)
        if length is not None and total < length:
            raise IncompleteRead(b"", length - total)


def verify(target, expected):
    if digest(target) != expected:
        raise RejectedAsset(f"Unexpected SHA-256 for {target.name}")


def prepare(target, url, expected, limit, *, fetch=False):
    if target.exists():
        verify(target, expected)
        return
    if not fetch:
        raise FileNotFoundError(target)
    require_https(url)
    target.parent.mkdir(exist_ok=True, parents=True)
    client = opener()
    for attempt, pause in enumerate((*BACKOFF, 0), start=1):
        # A fresh request starts at the public URL and can obtain a fresh redirect.
        with tempfile.TemporaryDirectory(
            prefix=".paperweft-", dir=target.parent
        ) as tmp:
            staged = Path(tmp) / target.name
            try:
                transfer(client, url, staged, limit)
            except RejectedAsset:
                raise
            except (OSError, HTTPException, ValueError) as error:
                reason, delay = failure(error, pause)
            else:
                verify(staged, expected)
                try:
                    # Never replace a file created by a concurrent writer.
                    os.link(staged, target)
                except FileExistsError:
                    verify(target, expected)
                return
        # Exceptions from redirected requests can contain signed URLs. Raise a
        # new error outside the handler and only expose the local asset name.
        if not pause or delay is None:
            raise RuntimeError(
                f"Could not fetch {target.name} ({reason}, attempt {attempt}). "
                "Check the offline setup in README.md."
            )
        print(
            f"Retrying {target.name} in {delay}s ({reason})",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="download missing assets over HTTPS"
    )
    args = parser.parse_args()
    for item in files(args.data, args.model):
        prepare(*item, fetch=args.fetch)
        print(item[0].name, item[2], flush=True)


if __name__ == "__main__":
    main()
