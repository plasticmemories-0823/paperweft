"""Parse only the public 80 training articles and the 10 labelled validation articles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

NER = (
    "DataSource",
    "Dataset",
    "DatasetGeneric",
    "MLModel",
    "MLModelGeneric",
    "Method",
    "ModelArchitecture",
    "ReferenceLink",
    "Task",
    "URL",
)
REL = (
    "appliedTo",
    "architecture",
    "benchmarkFor",
    "citation",
    "coreference",
    "evaluatedOn",
    "generatedBy",
    "hasInstanceType",
    "isBasedOn",
    "isComparedTo",
    "isHyponymOf",
    "isPartOf",
    "processed",
    "size",
    "sourcedFrom",
    "trainedOn",
    "transformedFrom",
    "url",
    "usedFor",
    "versionOf",
)
BIDIRECTIONAL = frozenset(("coreference", "isComparedTo"))
SOURCE = {
    "dev": ("b3e379d168a21ca371cfaea80b1cbede", 10, 2939, 76423, 6717, 3818),
    "train": ("8466624a14973b2d88d658068c417db3", 80, 20756, 551842, 49390, 27776),
}
VOCAB = "06b3c4ead6b5cfd05276955b66ddb5ef4754ad5e534de556e9eeabfd1909b0a1"


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def lines(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def source_docs(folder, split):
    expected, n, ns, nt, ne, nr = SOURCE[split]
    path, words = folder / (split + ".jsonl"), folder / "vocabulary.json"
    if digest(path, "md5") != expected or digest(words) != VOCAB:
        raise ValueError("expected pinned GSAP-ERE training or validation file")
    vocabulary = json.loads(words.read_bytes())
    docs = set()
    a = b = c = d = 0
    for row in lines(path):
        key = row["doc_id"]
        if key in docs:
            raise ValueError("duplicate document")
        docs.add(key)
        sentences = [
            [vocabulary[t] if type(t) is int else t for t in sent]
            for sent in row["sentences"]
        ]
        if not all(isinstance(token, str) for sent in sentences for token in sent):
            raise TypeError("expected string tokens")
        a += len(sentences)
        b += sum(map(len, sentences))
        c += sum(map(len, row["ner"]))
        d += sum(map(len, row["relations"]))
        yield {
            "doc_id": key,
            "sentences": sentences,
            "ner": row["ner"],
            "relations": row["relations"],
        }
    if (len(docs), a, b, c, d) != (n, ns, nt, ne, nr):
        raise ValueError("dataset totals mismatch")


def validate(doc, prediction):
    if set(prediction) != {"doc_id", "sentences", "predicted_ner", "predicted_rel"}:
        raise ValueError("output fields")
    for k in ("doc_id", "sentences"):
        if doc[k] != prediction[k]:
            raise ValueError("source identity changed")
    offset = 0
    for tokens, spans, links in zip(
        doc["sentences"],
        prediction["predicted_ner"],
        prediction["predicted_rel"],
        strict=True,
    ):
        mentions = set()

        stop = offset + len(tokens)

        def valid(a, b, lo=offset, hi=stop):
            return type(a) is int and type(b) is int and lo <= a <= b < hi

        for a, b, label in spans:
            if not valid(a, b) or label not in NER:
                raise ValueError("invalid mention")
            mentions.add((a, b))
        for a, b, c, d, label in links:
            if (
                not valid(a, b)
                or not valid(c, d)
                or (a, b) not in mentions
                or (c, d) not in mentions
                or label not in REL
            ):
                raise ValueError("invalid relation")
        offset += len(tokens)


def save(path, documents, outputs):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(".part")
    if path.exists():
        raise FileExistsError(path)
    seen = set()
    with part.open("x", encoding="utf8", newline="\n") as writer:
        for row, prediction in zip(documents, outputs, strict=True):
            validate(row, prediction)
            if row["doc_id"] in seen:
                raise ValueError("duplicate prediction")
            seen.add(row["doc_id"])
            writer.write(
                json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    if not seen:
        raise ValueError("empty file")
    part.rename(path)
