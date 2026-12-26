"""Fit a scientific encoder with the unmodified PaperWeft loss and optimizer."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from paperweft import reader as token_reader
from paperweft import windows as window_system
from study import fit_reader
from study.assets import TRAIN
from scibranch.assets import digest
from scibranch.provenance import DEFAULTS, HEADER, SIZE, require, read, write
from scibranch.safety import Watch
from scibranch.reader import make_model, scores
from scibranch.wordpiece import load_windows

CORE=("__init__","assets","convert","provenance","wordpiece","safety","reader","train")
P=Path(__file__).resolve().parent


def freeze(data, windows, encoder, protocol, recipes):
    for name,checksum in TRAIN.items():
        require(data/name,checksum)
    sources={f"scibranch/{k}.py":digest(P/f"{k}.py") for k in CORE}
    sources.update({
        "paperweft/windows.py":digest(Path(window_system.__file__)),
        "paperweft/reader.py":digest(Path(token_reader.__file__)),
        "study/fit_reader.py":digest(Path(fit_reader.__file__)),
        "PROTOCOL.md":digest(protocol),
    })
    return {"design":DEFAULTS,"base":HEADER,"sources":sources,"data":TRAIN,
            "recipes":{s:digest(recipes/(s+"-recipe.json"))for s in ("ner","ere")},
            "controls":{s:read(recipes/(s+"-replay.json"))["metrics"][k]["f1"]
                        for s,k in [("ner","ner"),("ere","re_plus")]},
            "encoder_manifest":digest(encoder/"manifest.json"),
            "windows_manifest":digest(windows/"manifest.json"),
            "torch":str(torch.__version__),"transformers":transformers.__version__,
            "numpy":np.__version__}


def run(args):
    bundle=freeze(args.data,args.windows,args.encoder,args.protocol,args.recipes)
    if args.freeze:
        write(args.lock,bundle)
        print("Locked protocol",digest(args.lock),bundle["controls"],flush=True)
        return
    if read(args.lock)!=bundle:
        raise ValueError("Training no longer matches the frozen inputs")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    seed=DEFAULTS["seed"]
    random.seed(seed)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    device=torch.device(args.device)
    monitor=Watch(args.device)
    monitor(starting=True)
    if args.device=="cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected BF16-capable hardware")
    t=time.monotonic()
    args.out.mkdir(parents=True)
    def record(tag, **kw):
        row={"stage":tag,"seconds":round(time.monotonic()-t,3),**kw}
        msg=json.dumps(row,allow_nan=False)
        with (args.out/"training.jsonl").open("a",encoding="utf8",newline="\n")as f:
            f.write(msg+"\n")
        print(msg,flush=True)

    train=load_windows(args.windows,"train")
    if not np.array_equal(*(v.target[v.position>=0] for v in train)):
        raise ValueError("Unaligned labels")
    batch=DEFAULTS["batch"]
    total=sum(math.ceil(len(train[i%2].ids)/batch)for i in range(DEFAULTS["epochs"]))
    if total!=1402:
        raise RuntimeError("Unexpected number of training batches")
    record("begin",lock=digest(args.lock),scheduled=total,monitor=monitor.stats())
    net=make_model(args.base,encoder=args.encoder).to(device)
    opt=fit_reader.optimizer(net,device,DEFAULTS["lr"],DEFAULTS["head"])
    steps=0
    for epoch in range(DEFAULTS["epochs"]):
        net.train()
        view=train[epoch%2]
        order=rng.permutation(len(view.ids))
        acc=words=0
        for j in range(0,len(order),batch):
            if j%(2*batch)==0:
                monitor()
            loss,n=fit_reader.step(net,opt,view,order[j:j+batch],device,
                                   fit_reader.rate(steps,total))
            if not math.isfinite(loss):
                raise ValueError("Invalid loss")
            words+=n
            acc+=loss*n
            steps+=1
            if steps==1 or steps%50==0:
                peak=torch.cuda.max_memory_allocated()//1048576 if args.device=="cuda" else 0
                record("update",epoch=epoch+1,step=steps,mean_loss=round(acc/words,7),
                       peak_mib=peak,temperature=monitor.last,monitor=monitor.stats())
        if words!=SIZE["train"][1]:
            raise ValueError("Incomplete training pass")
        record("epoch",epoch=epoch+1,step=steps,words=words,mean_loss=round(acc/words,7))
    if steps!=total:
        raise RuntimeError("Incomplete optimization")
    del train,view,opt
    gc.collect()
    monitor()
    file=args.out/"reader.safetensors"
    net.snapshot(file)
    meta={"recipe":DEFAULTS,"identity":HEADER,"steps":steps,"weights":digest(file),
          "lock":digest(args.lock),"device":args.device}
    write(args.out/"checkpoint.json",meta)
    record("fixed",weights=meta["weights"])
    dev=load_windows(args.windows,"dev")
    initial=scores(net,dev[0],monitor=monitor)
    del net
    gc.collect()
    if args.device=="cuda":
        torch.cuda.empty_cache()
    monitor()
    reader=make_model(args.base,trained=args.out).to(device)
    estimates=[scores(reader,table,monitor=monitor) for table in dev]
    diff=float(np.abs(estimates[0]-initial).max())
    if diff>1e-5:
        raise RuntimeError(f"Unexpected reload discrepancy {diff}")
    result=np.mean(estimates,axis=0,dtype=np.float32)
    pred=args.out/"validation-f32.npy"
    np.save(pred,result,allow_pickle=False)
    record("reloaded",delta=diff,rows=len(result),columns=result.shape[1],
           checksum=digest(pred),monitor=monitor.stats())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("data","base","encoder","windows","protocol","recipes","lock","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--device",choices=["cuda","cpu"],required=True)
    parser.add_argument("--freeze",action="store_true")
    run(parser.parse_args())
