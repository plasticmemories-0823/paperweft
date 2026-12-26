"""Recalculate admission decisions from integer confusion counts, without reading text."""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
from pathlib import Path

import numpy as np

from scibranch.assets import digest
from scibranch.provenance import read, write

PRIOR={
    "ner":{"ner":(5254,6851,6717),"ner_exact":(4713,6851,6717)},
    "ere":{"ner":(5289,6984,6717),"ner_exact":(4792,6984,6717),
           "re_plus":(1585,2780,3811),"re_plus_exact":(1379,2780,3811)},
}


def ensure(condition, error):
    if not condition:
        raise ValueError(error)


def equal(a, b):
    if not math.isclose(float(a),float(b),abs_tol=1e-13,rel_tol=1e-13):
        raise ValueError(f"Changed statistic {a} vs {b}")


def micro(row):
    h,p,g=row
    if not (0<=h<=p and h<=g):
        raise ValueError("Infeasible counts")
    return Fraction(2*h,max(1,p+g))


def collapse(cases):
    return tuple(map(sum,zip(*cases,strict=True)))


def bootstrap(control, candidate, draws):
    diffs=[]
    for draw in draws:
        x=micro(collapse([candidate[i] for i in draw]))
        y=micro(collapse([control[i] for i in draw]))
        diffs.append(float(x-y))
    diffs.sort()
    def quantile(q):
        p=(len(diffs)-1)*q
        lo=int(p)
        return diffs[lo]+(diffs[lo+1]-diffs[lo])*(p-lo)
    return quantile(.025),quantile(.975)


def check_profiles(block, track, replay, draws):
    before=block["control"]
    after=block["primary"]
    keys=list(PRIOR[track])
    ensure(block["metrics"]==keys,"Unexpected metric order")
    ix=0 if track=="ner" else 2
    for n,key in enumerate(keys):
        old=[row[n] for row in before["paper_counts"]]
        new=[row[n] for row in after["paper_counts"]]
        ensure(len(old)==len(new)==10,"Article count mismatch")
        ensure([v[2]for v in old]==[v[2] for v in new],"References differ")
        for obs,values in [(before,old),(after,new)]:
            total=collapse(values)
            ensure(total==tuple(obs["counts"][n]),"Total count mismatch")
            equal(micro(total),obs["f1"][n])
            equal(Fraction(total[0],total[1]),obs["precision"][n])
            equal(Fraction(total[0],total[2]),obs["recall"][n])
        if replay:
            ensure(collapse(old)==PRIOR[track][key],"Unexpected control counts")
        win=loss=0
        delta=[]
        for i in range(10):
            step=micro(new[i])-micro(old[i])
            equal(step, after["paper_delta"][i][n])
            win+=int(step>0)
            loss+=int(step<0)
            left=micro(collapse(new[:i]+new[i+1:]))-micro(collapse(old[:i]+old[i+1:]))
            delta.append(left)
            equal(left,after["omit_one_delta"][i][n])
        ensure((win,loss,10-win-loss)==tuple(after[j][n] for j in ("wins","losses","ties")),"Article tally")
        equal(min(delta),after["omit_one_min"][n])
        equal(max(delta),after["omit_one_max"][n])
        diff=micro(collapse(new))-micro(collapse(old))
        equal(diff,after["delta"][n])
        low,high=bootstrap(old,new,draws)
        equal(low,after["paired_interval"][0][n])
        equal(high,after["paired_interval"][1][n])
        if n==ix:
            above=diff>=Fraction(1,1000)
            ahead=micro(collapse(new))-micro(PRIOR[track][key])>=Fraction(1,1000)
            consistent=win>=6
            omissions=min(delta)>0
            ensure(bool(low<=0<=high)==block["crosses_zero"],"Interval sign")
        if n==ix+1:
            exact=diff>=-Fraction(5,1000)
    gates={"minimum_gain":above,"minimum_vs_history":ahead,"paper_majority":consistent,
           "all_omissions_positive":omissions,"exact_change_limit":exact}
    ensure(block["checks"]==gates,"Inconsistent gate report")
    ensure((replay and all(gates.values()))==block["can_advance"],"Invalid promotion")
    return {"comment":"Local labelled validation only","can_advance":block["can_advance"],
            "f1_before":before["f1"][ix],"f1_after":after["f1"][ix],
            "delta":after["delta"][ix],"exact_delta":after["delta"][ix+1],
            "gates":gates,"wins":after["wins"][ix],"losses":after["losses"][ix],
            "ties":after["ties"][ix],"paired_95":[a[ix] for a in after["paired_interval"]],
            "leave_one_out_range":[after["omit_one_min"][ix],after["omit_one_max"][ix]]}


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    draws=np.random.default_rng(7121).integers(0,10,(4096,10)).tolist()
    trained=read(args.reader/"checkpoint.json")
    ensure(digest(args.reader/"reader.safetensors")==trained["weights"],"Weights changed")
    checks={"lock":digest(args.lock),"weights":trained["weights"],"paired_per_article":True,
            "independent_bootstraps":12,"articles":10,"draws":len(draws),"seed":7121}
    for mode in ("cached","replay"):
        source=getattr(args,mode)
        raw=read(source)
        ensure(raw["training_lock"]==checks["lock"]==trained["lock"],"Inputs changed")
        ensure(raw["domain_reader"]==checks["weights"],"Model mismatch")
        ensure(raw["mode"]==mode and raw["input_tokens"]==76423 and raw["articles"]==10,"Wrong split")
        ensure(raw["paired_draws"]==4096 and raw["seed"]==7121,"Draw settings")
        if mode=="replay":
            ensure(raw["batch"]==6 and raw["article_chunk"]==10 and raw["device"]=="cuda"
                   and raw["reload_delta"]<=1e-5 and raw["legacy_backbone_calls"]>0,
                   "Missing replay")
        checks[mode]={"digest":digest(source)}
        for task in ("ner","ere"):
            result=check_profiles(raw[task],task,mode=="replay",draws)
            checks[mode][task]=result
            print(mode,task,result["f1_after"],result["gates"])
    write(args.output,checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("lock","reader","cached","replay","output"):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
