"""Run the locked three-vote NER path locally, with no submission service."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from paperweft.measure import evaluate
from paperweft.mentions import entities, NER_LIMITS
from paperweft.stack import check_weights
from paperweft.submit import read_models, read_input, package
from scibranch.assessment import watch_modern
from scibranch.assets import digest
from scibranch.provenance import DEFAULTS, HEADER, corpus, read, require, unlabelled, write
from scibranch.reader import predict, vote
from scibranch.safety import Watch


def verify_identity(args):
    lock=read(args.lock)
    if lock["design"]!=DEFAULTS or lock["base"]!=HEADER:
        raise ValueError("Unexpected domain model")
    recipe=read(require(args.recipe,lock["recipes"]["ner"]))
    if (recipe.get("task")!="NER" or recipe.get("limits")!=NER_LIMITS
            or recipe.get("mentions")!={"peak":True,"consistency":NER_LIMITS["consistency"]}):
        raise ValueError("Use the exact two-reader NER recipe")
    versions=[]
    for folder in args.taggers:
        meta=check_weights(folder,"reader.safetensors")
        if meta["length"]!=DEFAULTS["width"] or meta["margin"]!=DEFAULTS["margin"]:
            raise ValueError("Changed tagger windows")
        versions.append(meta["weights"])
    if versions!=recipe["taggers"]:
        raise ValueError("Wrong control readers")
    extra=read(args.trained/"checkpoint.json")
    if (extra["recipe"]!=DEFAULTS or extra["identity"]!=HEADER
            or extra["lock"]!=digest(args.lock) or extra["steps"]!=1402):
        raise ValueError("Wrong domain training run")
    require(args.trained/"reader.safetensors",extra["weights"])
    return {"lock":extra["lock"],"taggers":versions,"weights":extra["weights"],
            "baseline_recipe":lock["recipes"]["ner"],"weight":DEFAULTS["candidate_weight"],
            "decoder":NER_LIMITS}


_NER_GATES = frozenset({
    "minimum_gain",
    "minimum_vs_history",
    "paper_majority",
    "all_omissions_positive",
    "exact_change_limit",
})


def eligible(audit, identity):
    """Require the full set of audited NER checks and their exact boolean values."""
    result = read(audit)
    try:
        decision = result["replay"]["ner"]
        gates = decision["gates"]
        accepted = (
            result["lock"] == identity["lock"]
            and result["weights"] == identity["weights"]
            and decision["can_advance"] is True
            and isinstance(gates, dict)
            and gates.keys() == _NER_GATES
            and all(value is True for value in gates.values())
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed NER review") from exc
    if not accepted:
        raise ValueError("Unverified NER reader")


def infer(args,docs,monitor):
    if not docs or any(set(row)!={"doc_id","sentences"} for row in docs):
        raise ValueError("Provide only IDs and token sequences")
    for n in range(0,len(docs),10):
        chunk=docs[n:n+10]
        with watch_modern(monitor):
            old=read_models(args.modern,args.taggers,chunk,args.device,6,monitor=monitor)
        extra=predict(args.base,args.trained,chunk,args.device,monitor=monitor)
        combined=vote(old,extra,DEFAULTS["candidate_weight"])
        yield from entities(chunk,combined,NER_LIMITS)


def run(args):
    torch.set_num_threads(1)
    if args.out.exists():
        raise FileExistsError(args.out)
    identity=verify_identity(args)
    validation=args.phase=="validation"
    if validation:
        labels=corpus(args.source,"dev")
        docs=unlabelled(labels)
        src=digest(args.source/"dev.jsonl")
    else:
        if args.audit is None:
            raise ValueError("Supply the matched audit")
        eligible(args.audit,identity)
        src=digest(args.source)
        docs=read_input(args.source,args.phase)
    monitor=Watch(args.device)
    monitor(starting=True)
    outputs=list(infer(args,docs,monitor))
    result={"task":"NER","phase":args.phase,"documents":len(docs),"input_sha256":src,
            **identity,"device":args.device,"batch":6,"threads":1,"chunk":10,
            "monitor":monitor.stats(),"driver_sha256":digest(Path(__file__))}
    if verify_identity(args)!=identity:
        raise RuntimeError("Model assets changed during inference")
    if validation:
        results=evaluate(labels,outputs)
        result["metrics"]={k:results[k] for k in ("ner","ner_exact")}
        if args.audit is not None:
            audit=read(args.audit)
            if audit["lock"]!=identity["lock"] or audit["weights"]!=identity["weights"]:
                raise ValueError("Unmatched audit")
            expected=audit["replay"]["ner"]["f1_after"]
            result["difference_from_audited_primary"]=results["ner"]["f1"]-expected
            if args.device=="cuda" and abs(result["difference_from_audited_primary"])>1e-12:
                raise ValueError("Validation replay diverged")
        print("Validation overlap",results["ner"]["f1"],"exact",results["ner_exact"]["f1"])
    elif digest(args.source)!=src:
        raise RuntimeError("Input changed during inference")
    args.out.mkdir(parents=True)
    if not validation:
        result.update(package(args.out,docs,outputs))
    write(args.out/"receipt.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","modern","base","trained","recipe","lock","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--taggers",type=Path,nargs=2,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),required=True)
    parser.add_argument("--phase",choices=("development","evaluation","validation"),required=True)
    parser.add_argument("--audit",type=Path)
    run(parser.parse_args())
