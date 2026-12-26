"""Pack words into overlapping document windows with one score per input token."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paperweft.corpus import digest
from paperweft.tag import TARGETS, target

REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
ASSETS = {
    "config.json": "1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f",
    "tokenizer.json": "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
    "model.safetensors": "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9",
}
CLS, SEP, PAD = 50281, 50282, 50283


def asset(folder, name):
    path = Path(folder) / name
    if digest(path) != ASSETS[name]:
        raise ValueError(f"Expected {name} from answerdotai/ModernBERT-base {REVISION}")
    return path


def vocabulary(docs, model):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(asset(model, "tokenizer.json")))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    # Encode a token once, including the leading space used by this byte BPE.
    # Empty strings and whitespace tokens must retain a place in the document.
    vocab = {}
    for doc in docs:
        words = sorted({x for s in doc["sentences"] for x in s if x not in vocab})
        if any(type(x) is not str for x in words):
            raise ValueError("Expected string tokens")
        for j in range(0, len(words), 1024):
            block = words[j : j + 1024]
            encoded = tokenizer.encode_batch(
                [" " + x for x in block], add_special_tokens=False
            )
            for x, y in zip(block, encoded, strict=True):
                if not y.ids:
                    raise ValueError("Tokenizer dropped a supplied word")
                vocab[x] = tuple(y.ids)
    return vocab


@dataclass
class Pack:
    # ids covers both context and core. All other columns index core words only.
    ids: np.ndarray
    first: np.ndarray
    last: np.ndarray
    position: np.ndarray
    target: np.ndarray

    def check(self, size=None):
        n, length = self.ids.shape
        if (
            not n
            or length < 8
            or len(self.first.shape) != 2
            or self.first.shape[0] != n
        ):
            raise ValueError("Invalid window dimensions")
        for array in vars(self).values():
            if array.dtype != np.int32 or (
                array is not self.ids and array.shape != self.first.shape
            ):
                raise ValueError("Incompatible window table")
        if (
            np.any(self.ids < 0)
            or np.any(self.ids >= 50368)
            or np.any(self.ids[:, 0] != CLS)
        ):
            raise ValueError("Out-of-vocabulary token or missing CLS")
        used = self.position >= 0
        if (
            (self.position[~used] != -1).any()
            or not np.all(used[:, 0])
            or np.any(used[:, 1:] & ~used[:, :-1])
            or np.any(self.first[used] <= 0)
            or np.any(self.first > self.last)
            or np.any(self.last >= length - 1)
            or np.any(self.first[~used] != 0)
            or np.any(self.last[~used] != 0)
            or np.any(self.target[~used] != 0)
            or np.any(self.target < 0)
            or np.any(self.target >= (1 << TARGETS))
            or not np.array_equal(
                self.position[used], np.arange(used.sum() if size is None else size)
            )
        ):
            raise ValueError("Bad word offsets or duplicate positions")
        return self

    @property
    def size(self):
        return int((self.position >= 0).sum())

    def save(self, path):
        self.check()
        with Path(path).open("xb") as f:
            np.savez_compressed(f, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: data[k] for k in data.files}).check()


def windows(sentences, vocab, length, margin, *, shift=0):
    """The margin may contain parts of other words. The scored core never does."""
    core = length - 2 - 2 * margin
    if not 16 <= length <= 2048 or margin < 0 or core < 8 or not 0 <= shift < core:
        raise ValueError("Invalid context budget")
    pieces, starts, ends = [], [], []
    for sentence in sentences:
        if not sentence:
            continue
        if pieces:
            pieces.append(SEP)
        for token in sentence:
            ids = vocab[token]
            if not ids:
                raise ValueError("Empty tokenization")
            if len(ids) > core:
                middle = core // 2
                ids = (*ids[:middle], *ids[-(core - middle) :])
            starts.append(len(pieces))
            pieces.extend(ids)
            ends.append(len(pieces))
    start = 0
    while start < len(starts):
        budget = core - shift if start == 0 else core
        stop = max(start + 1, bisect_right(ends, starts[start] + budget, lo=start))
        lo = max(0, starts[start] - margin)
        hi = min(len(pieces), lo + length - 2)
        lo = max(0, hi - (length - 2))
        if ends[stop - 1] > hi or lo > starts[start]:
            raise RuntimeError("A supervised word would be truncated")
        ids = [CLS, *pieces[lo:hi], SEP]
        first = [i - lo + 1 for i in starts[start:stop]]
        last = [i - lo for i in ends[start:stop]]
        yield ids, first, last, start, stop
        start = stop


def pack(docs, vocab, *, labelled=False, length=384, margin=40, shift=0):
    """Only pass labelled=True on the released supervised training partition."""
    tables, offset = [], 0
    for doc in docs:
        sentences = doc["sentences"]
        size = sum(map(len, sentences))
        truth = np.zeros(size, np.int32)
        if labelled:
            base = 0
            for tokens, spans in zip(sentences, doc["ner"], strict=True):
                stop = base + len(tokens)
                truth[base:stop] = target(len(tokens), spans, base)
                base = stop
        for ids, first, last, start, stop in windows(
            sentences, vocab, length, margin, shift=shift
        ):
            tables.append(
                (
                    ids,
                    first,
                    last,
                    range(offset + start, offset + stop),
                    truth[start:stop],
                )
            )
        offset += size
    if not tables:
        raise ValueError("The partition contains no words")
    n, width = len(tables), max(len(row[1]) for row in tables)
    arrays = [np.full((n, length), PAD, np.int32)]
    arrays.extend(np.full((n, width), x, np.int32) for x in [0, 0, -1, 0])
    for i, row in enumerate(tables):
        for dst, seq in zip(arrays, row, strict=True):
            dst[i, : len(seq)] = seq
    return Pack(*arrays).check(offset)
