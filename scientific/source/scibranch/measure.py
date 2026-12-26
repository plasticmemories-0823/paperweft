"""Compute article-paired changes while retaining all raw confusion counts."""
from __future__ import annotations

import numpy as np

from paperweft.measure import evaluate

METRICS=("ner","ner_exact","re_plus","re_plus_exact")
DRAW_SEED=7121
DRAWS=4096


def counts(reference, outputs, width):
    """The public metric matches at most one prediction to one reference."""
    guesses=list(outputs)
    if width not in (2,4) or len(guesses)!=len(reference):
        raise ValueError("Mismatched metric shape")
    def compute(ref,pred):
        result=evaluate(ref,pred)
        return [[result[name][field] for field in ("tp","proposed","gold")]
                for name in METRICS[:width]]
    rows=np.asarray([compute([doc],[prediction]) for doc,prediction in
                     zip(reference,guesses,strict=True)],dtype=np.int64)
    if not np.array_equal(rows.sum(0),compute(reference,guesses)):
        raise ValueError("By-paper and corpus counts disagree")
    return rows


def f1(array):
    return (2*array[...,0])/np.maximum(array[...,1]+array[...,2],1)


def paired(rows, control):
    """Percentile bootstrap of pooled F1 differences, clustered by article."""
    if (rows.shape!=control.shape or rows.ndim!=3 or rows.shape[-1]!=3
            or len(rows)<2 or rows.shape[1] not in (2,4)
            or not np.array_equal(rows[:,:,2],control[:,:,2])):
        raise ValueError("Mismatched validation data")
    for source in (rows,control):
        if (source.dtype.kind not in 'iu' or np.any(source<0)
                or np.any(source[...,0]>source[...,1]) or np.any(source[...,0]>source[...,2])):
            raise ValueError("Invalid confusion counts")
    n=len(rows)
    sampled=np.random.default_rng(DRAW_SEED).integers(0,n,(DRAWS,n))
    boot=(f1(rows[sampled].sum(1))-f1(control[sampled].sum(1)))
    total=rows.sum(0)
    difference=f1(rows)-f1(control)
    leave=f1(total-rows)-f1(control.sum(0)-control)
    return {
        "counts":total.tolist(), "paper_counts":rows.tolist(),
        "f1":f1(total).tolist(), "delta":(f1(total)-f1(control.sum(0))).tolist(),
        "precision":(total[:,0]/np.maximum(1,total[:,1])).tolist(),
        "recall":(total[:,0]/np.maximum(1,total[:,2])).tolist(),
        "wins":(difference>0).sum(0).tolist(),
        "losses":(difference<0).sum(0).tolist(),
        "ties":(difference==0).sum(0).tolist(),
        "paper_delta":difference.tolist(),
        "omit_one_min":leave.min(0).tolist(),"omit_one_max":leave.max(0).tolist(),
        "omit_one_delta":leave.tolist(),
        "paired_interval":np.quantile(boot,[0.025,0.975],axis=0).tolist(),
    }


def compare(control, candidate, prior, *, ranking, replay):
    if (control.shape[0]!=10 or ranking not in ("ner","re_plus")
            or len(control.shape)!=3 or control.shape[1]!=(2 if ranking=="ner" else 4)):
        raise ValueError("Expected a paired ten-paper NER or ERE evaluation")
    before=paired(control,control)
    after=paired(candidate,control)
    i=METRICS.index(ranking)
    target=after["f1"][i]
    decision={
        "minimum_gain":target>=before["f1"][i]+0.001,
        "minimum_vs_history":target>=prior+0.001,
        "paper_majority":after["wins"][i]>=6,
        "all_omissions_positive":after["omit_one_min"][i]>0,
        "exact_change_limit":after["f1"][i+1]>=before["f1"][i+1]-0.005,
    }
    interval=[r[i] for r in after["paired_interval"]]
    return {"metrics":list(METRICS[:control.shape[1]]),"ranking":ranking,
            "prior_deployment":prior,"control":before,"primary":after,
            "control_drift":before["f1"][i]-prior,"checks":decision,
            "crosses_zero":bool(interval[0]<=0<=interval[1]),
            "can_advance":bool(replay and all(decision.values()))}
