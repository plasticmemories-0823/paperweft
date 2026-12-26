"""Replay the deployed system on the ten labelled GSAP-ERE validation papers."""

import argparse
import json
from pathlib import Path

from paperweft.corpus import digest, source_docs
from paperweft.measure import evaluate
from study.predict_pairnet import infer_documents, model_args, prepare


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    settings, first, last, monitor = prepare(args)
    references = list(source_docs(args.data, "dev"))
    articles = [
        {"doc_id": row["doc_id"], "sentences": row["sentences"]} for row in references
    ]
    outputs = infer_documents(args, articles, first, last, monitor)
    scores = evaluate(references, outputs)
    task = settings.get("task", "ERE")
    if task == "NER":
        scores = {key: scores[key] for key in ("ner", "ner_exact")}
    report = {
        "split": "GSAP-ERE labelled validation",
        "task": task,
        "documents": len(articles),
        "recipe": digest(args.recipe),
        "metrics": scores,
        "device": args.device,
        "batch": args.batch,
        "chunk": args.chunk,
        "threads": args.threads,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    model_args(parser)
    run(parser.parse_args())
