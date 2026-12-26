"""Compare cached emissions and fresh replays on the labelled validation articles."""
from __future__ import annotations

import argparse
import gc
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import ModernBertModel

from paperweft.links import Links
from paperweft.mentions import NER_LIMITS, entities
from paperweft.stack import ballots, cache_views, check_weights, decode, infer_views
from paperweft.submit import read_models
from study.predict_pairnet import operating_points, validate_assets

from scibranch.assets import digest
from scibranch.measure import DRAWS, DRAW_SEED, counts, compare, paired
from scibranch.provenance import DEFAULTS, HEADER, SIZE, corpus, read, require, unlabelled, write
from scibranch.reader import predict, vote
from scibranch.safety import Watch, room
from scibranch.train import freeze


@contextmanager
def watch_modern(monitor):
    """Poll the GPU twice per four backbone calls without touching model outputs."""
    invocations=[0]
    def before(module, inputs):
        if isinstance(module,ModernBertModel):
            if invocations[0]%2==0:
                monitor()
            invocations[0]+=1
    handle=torch.nn.modules.module.register_module_forward_pre_hook(before)
    try:
        yield invocations
    finally:
        handle.remove()


def identity(args):
    current=freeze(args.data,args.windows,args.encoder,args.protocol,args.recipes)
    if current!=read(args.lock):
        raise ValueError("Changed training assets")
    ner,ere=[read(args.recipes/(k+"-recipe.json")) for k in ("ner","ere")]
    if (ner["limits"]!=NER_LIMITS or ner["taggers"]!=ere["taggers"]
            or ner["mentions"]!=ere["mentions"]):
        raise ValueError("Mismatched recipes")
    validate_assets(ere,args.taggers,args.encoders,args.links)
    for folder in args.taggers:
        check_weights(folder,"reader.safetensors")
    for folder in args.encoders:
        check_weights(folder,"pairnet.safetensors")
    new=read(args.trained/"checkpoint.json")
    require(args.trained/"reader.safetensors",new["weights"])
    if (new.get("recipe")!=DEFAULTS or new["identity"]!=HEADER
            or new["lock"]!=digest(args.lock) or new["steps"]!=1402):
        raise ValueError("Unexpected fitted domain reader")
    training=[json.loads(line) for line in (args.trained/"training.jsonl").read_text("utf8").splitlines()]
    if ([x["step"] for x in training if x["stage"]=="epoch"]!=[347,701,1048,1402]
            or training[-1]["stage"]!="reloaded" or training[-1]["delta"]>1e-5):
        raise ValueError("Training or reloading incomplete")
    require(args.trained/"validation-f32.npy",training[-1]["checksum"])
    return current,ere,new


def cached(args):
    tags=[np.load(f/"validation-f32.npy",allow_pickle=False) for f in args.taggers]
    extra=np.load(args.trained/"validation-f32.npy",allow_pickle=False)
    contexts=[cache_views(folder) for folder in args.encoders]
    for matrix in [*tags,extra,*(c.tokens for c in contexts)]:
        if (matrix.shape!=(SIZE["dev"][1],20) or not np.isfinite(matrix).all()
                or matrix.min()<0 or matrix.max()>1):
            raise ValueError("Unaligned validation emissions")
    return np.mean(tags,axis=0,dtype=np.float32),extra,contexts


def fresh(args,bare,watch):
    if (len(bare)!=SIZE["dev"][0] or any(set(d)!={"doc_id","sentences"} for d in bare)
            or sum(len(s) for d in bare for s in d["sentences"])!=SIZE["dev"][1]):
        raise ValueError("Only stripped validation articles are allowed")
    with watch_modern(watch) as called:
        old=read_models(args.modern,args.taggers,bare,args.device,6,monitor=watch)
        print("Reloaded fixed token readers",called[0],flush=True)
        extra=predict(args.base,args.trained,bare,args.device,monitor=watch)
        check=np.load(args.trained/"validation-f32.npy",allow_pickle=False)
        diff=float(np.max(np.abs(check-extra)))
        if not np.isfinite(diff) or diff>1e-5:
            raise ValueError(f"Re-encoding mismatch {diff}")
        print("Domain reader reloaded",diff,flush=True)
        contexts=[]
        for folder in args.encoders:
            room()
            contexts.append(infer_views(args.modern,folder,bare,args.device,6,monitor=watch))
            print("Reloaded context",len(contexts),called[0],flush=True)
            gc.collect()
    if called[0]==0:
        raise ValueError("No backbone calls observed")
    return old,extra,contexts,diff,called[0]


def count_variants(bare,docs,old,extra,contexts,ere,tree,mode):
    first,last=operating_points(ere)
    ner_rows=[]
    ere_rows=[]
    mixes=[old,vote(old,extra,DEFAULTS["candidate_weight"])]
    for n,matrix in enumerate(mixes):
        room()
        ner_rows.append(counts(docs,entities(bare,matrix,NER_LIMITS),2))
        targets=[]
        for row in ballots(bare,matrix,tree,contexts,**first):
            targets.append(decode(row,**last))
        ere_rows.append(counts(docs,targets,4))
        print(mode,["control","primary"][n],ner_rows[-1].sum(0).tolist(),
              ere_rows[-1].sum(0).tolist(),flush=True)
    return ner_rows,ere_rows


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    replay=args.mode=="replay"
    watch=Watch(args.device if replay else "cpu")
    if replay:
        watch(starting=True)
    elif args.device!="cpu":
        raise ValueError("Cached comparison uses CPU")
    t=time.monotonic()
    frozen,ere,new=identity(args)
    docs=corpus(args.data,"dev")
    bare=unlabelled(docs)
    if replay:
        original,extra,contexts,delta,calls=fresh(args,bare,watch)
    else:
        original,extra,contexts=cached(args)
        delta=calls=None
    tree=Links(args.links)
    ner_rows,ere_rows=count_variants(bare,docs,original,extra,contexts,ere,tree,args.mode)
    report={
        "split":"GSAP-ERE labelled validation", "mode":args.mode, "articles":len(docs),
        "input_tokens":len(extra), "batch":6 if replay else None,
        "device":args.device,"threads":1, "article_chunk":10, "reload_delta":delta,
        "legacy_backbone_calls":calls,"paired_draws":DRAWS,"seed":DRAW_SEED,
        "domain_reader":new["weights"], "training_lock":digest(args.lock),
        "recipe_sha256":frozen["recipes"],"monitor":watch.stats(),
        "ner":compare(*ner_rows,frozen["controls"]["ner"],ranking="ner",replay=replay),
        "ere":compare(*ere_rows,frozen["controls"]["ere"],ranking="re_plus",replay=replay),
    }
    if not replay:
        report["diagnostic_only"]={}
        for key,weight in (("one_sixth",1/6),("half",.5),("alone",1.0)):
            matrix=vote(original,extra,weight)
            rows=counts(docs,entities(bare,matrix,NER_LIMITS),2)
            report["diagnostic_only"][key]=paired(rows,ner_rows[0])
    for track in ("ner","ere"):
        data=report[track]
        idx=data["metrics"].index(data["ranking"])
        print(track,data["control"]["f1"][idx],data["primary"]["f1"][idx],
              data["checks"],flush=True)
    report["elapsed_s"]=round(time.monotonic()-t,3)
    write(args.output,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("cached","replay"))
    for key in ("data","modern","links","base","encoder","windows","protocol","recipes",
                "lock","trained","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--taggers",nargs=2,type=Path,required=True)
    parser.add_argument("--encoders",nargs=2,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    run(parser.parse_args())
