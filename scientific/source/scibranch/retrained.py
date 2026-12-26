"""Rebuild local recipes and evaluate an independent retraining of PaperWeft NER.

Only research predictions or aggregate validation metrics are written. This
entry point never writes a competition archive or an original-run receipt.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from scibranch.assets import digest
from scibranch.provenance import DEFAULTS, HEADER, corpus, read, require, unlabelled, write


def collect(root, out):
    """Bind a new pair of recipes to the matching full training and replay run."""
    if out.exists():
        raise FileExistsError(out)
    gathered={}
    for tag, directory, metric in (("ner","entities","ner"),("ere","validation","re_plus")):
        model=root/directory/"recipe.json"
        replay=root/directory/"replay.json"
        record=read(replay)
        if (record["recipe"]!=digest(model) or record["task"]!=tag.upper()
                or record["documents"]!=10 or record["split"]!="GSAP-ERE labelled validation"):
            raise ValueError("The generated control recipe and validation report disagree")
        cell=record["metrics"][metric]
        value=2*cell["tp"]/max(1,cell["gold"]+cell["proposed"])
        if not math.isclose(cell["f1"],value,abs_tol=1e-12,rel_tol=0):
            raise ValueError("Control counts disagree with the reported F1")
        gathered[tag+"-recipe.json"]=model.read_bytes()
        gathered[tag+"-replay.json"]=replay.read_bytes()
    expected=[digest(root/d/"reader.safetensors") for d in ("reader291","reader1457")]
    import json
    if any(json.loads(gathered[k+"-recipe.json"])["taggers"]!=expected for k in ("ner","ere")):
        raise ValueError("Both control reports must refer to this retrained pair")
    out.mkdir(parents=True)
    for name,data in gathered.items():
        (out/name).write_bytes(data)


def input_lines(source):
    from paperweft.submit import parse
    if source.suffix.lower()!=".jsonl" or not 0<source.stat().st_size<=100_000_000:
        raise ValueError("Supply a local token-only JSONL file")
    data=source.read_bytes()
    n=sum(bool(x.strip()) for x in data.split(b"\n"))
    if not 1<=n<=10000:
        raise ValueError("Unexpected number of documents")
    return parse(data,n)


def check_retrain(args):
    from scibranch.ner import verify_identity
    identity=verify_identity(args)
    lock=read(args.lock)
    if lock["base"]!=HEADER or lock["design"]!=DEFAULTS:
        raise ValueError("Changed training design")
    for name in ("reader.py","wordpiece.py","provenance.py","train.py"):
        require(Path(__file__).with_name(name),lock["sources"]["scibranch/"+name])
    return identity


def record(out, identity, phase, device, docs, predictions, *, labelled=None):
    from paperweft.corpus import save
    from paperweft.measure import evaluate
    if out.exists():
        raise FileExistsError(out)
    if phase not in ("tokens","validation") or (phase=="validation")!=(labelled is not None):
        raise ValueError("Specify local text or labelled validation")
    if not docs or len(docs)!=len(predictions):
        raise ValueError("Missing output rows")
    if any(set(x)!={"doc_id","sentences"} for x in docs):
        raise ValueError("Strip labels before making predictions")
    if any(any(p["predicted_rel"]) for p in predictions):
        raise ValueError("This branch is limited to NER")
    result={"run_kind":"independent-retraining","research_only":True,
            "original_submission":False,"eligible_for_submission":False,
            "documents":len(docs),"scope":phase,"model":identity,"device":device,
            "batch":6,"chunk":10,"threads":1}
    if labelled is not None:
        results=evaluate(labelled,predictions)
        result["metrics"]={k:results[k]for k in ("ner","ner_exact")}
    out.mkdir(parents=True)
    if labelled is None:
        file=out/"local-entities.jsonl"
        save(file,docs,predictions)
        result["local_sha256"]=digest(file)
    write(out/"independent-run.json",result)
    return result


def predict(args):
    import torch
    from scibranch.ner import infer
    from scibranch.safety import Watch

    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.modern=args.reference/"base"
    args.taggers=[args.reference/v for v in ("reader291","reader1457")]
    args.recipe=args.recipes/"ner-recipe.json"
    identity=check_retrain(args)
    labels=None
    if args.phase=="validation":
        labels=corpus(args.reference/"data","dev")
        docs=unlabelled(labels)
    else:
        initial=digest(args.tokens)
        docs=input_lines(args.tokens)
    monitor=Watch(args.device)
    monitor(starting=True)
    predictions=list(infer(args,docs,monitor))
    if (identity!=check_retrain(args)
            or (args.phase=="tokens" and initial!=digest(args.tokens))):
        raise ValueError("Local inputs changed during inference")
    result=record(args.out,identity,args.phase,args.device,docs,predictions,labelled=labels)
    print("Research-only documents",result["documents"],result.get("metrics",{}))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="phase",required=True)
    recipe=modes.add_parser("collect")
    recipe.add_argument("reference",type=Path)
    recipe.add_argument("recipes",type=Path)
    for mode in ("validation","tokens"):
        run=modes.add_parser(mode)
        for key in ("reference","recipes","base","trained","lock","out"):
            run.add_argument(key,type=Path)
        if mode=="tokens":
            run.add_argument("tokens",type=Path)
        run.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=cli.parse_args()
    if args.phase=="collect":
        collect(args.reference,args.recipes)
    else:
        predict(args)


if __name__=="__main__":
    main()
