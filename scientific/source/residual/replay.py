"""CPU-only staged validation of graph decisions on frozen ten-paper emissions."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import os
from pathlib import Path
import time

import numpy as np
import torch

from paperweft.corpus import NER
from paperweft.links import Links
from paperweft.measure import evaluate
from paperweft.pairnet import restore_head
from paperweft.stack import Context, cache_views
from scibranch.provenance import SIZE, corpus, read, require, unlabelled, write
from scibranch.safety import room

from .audit import OLD, ORDER
from .count import tally
from .identity import check_sources, PLAN_HASHES, sha
from .inference import dual_decode
from .run import check_assets, verify_result


ENCODING = "b73fd2775c1e73d12a87d2e119d0c184e5dd509b46eadba5886ded049ab52962"
NAMES = ("original", "residual", "standalone_only", "ungated")
PREVIOUS = 2 * OLD["fresh"][0] / sum(OLD["fresh"][1:])


def peak():
    if os.name == "nt":
        fields = (ctypes.c_ulonglong * 12)()
        fields[0] = ctypes.sizeof(fields)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(fields), ctypes.sizeof(fields)
        ):
            raise OSError("Cannot read the process working set")
        return fields[1]/1048576
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


class Guard:
    def __init__(self):
        self.started = time.monotonic()
        self.cpu = time.process_time()
        self.checks = 0
        self.low = None
        self.wait = 0.0
        self()

    def __call__(self):
        now = time.monotonic()
        available = room(2500, timeout=180)
        if available is None:
            raise RuntimeError("Free RAM measurement unavailable")
        if peak() >= 1180:
            raise MemoryError("Unexpectedly high CPU working set")
        self.low = available if self.low is None else min(available, self.low)
        self.wait += time.monotonic()-now
        self.checks += 1

    def stats(self):
        return {
            "device":"cpu", "threads":1, "peak_rss_mib":round(peak(),2),
            "lowest_active_mib":self.low, "memory_check_count":self.checks,
            "waiting_s":round(self.wait,3),
            "wall_s":round(time.monotonic()-self.started,3),
            "cpu_s":round(time.process_time()-self.cpu,3),
        }


def f1(rows):
    return 2*rows[...,0]/np.maximum(1, rows[...,1]+rows[...,2])


def paired(rows, control):
    if (rows.shape != (10,4,3) or rows.shape != control.shape
            or not np.array_equal(rows[:,:,2],control[:,:,2])):
        raise ValueError("Wrong paper order or counts")
    total = rows.sum(axis=0)
    earlier = control.sum(axis=0)
    changes = f1(rows)-f1(control)
    pooled = f1(total)
    leave = f1(total-rows)-f1(earlier-control)
    draws = np.random.default_rng(7121).integers(0,10,(4096,10))
    diffs = f1(rows[draws].sum(axis=1))-f1(control[draws].sum(axis=1))
    return {
        "counts":total.tolist(), "by_paper":rows.tolist(),
        "precision":(total[:,0]/np.maximum(1,total[:,1])).tolist(),
        "recall":(total[:,0]/np.maximum(1,total[:,2])).tolist(),
        "f1":pooled.tolist(), "delta":(pooled-f1(earlier)).tolist(),
        "paper_delta":changes.tolist(), "wins":(changes>0).sum(axis=0).tolist(),
        "ties":(changes==0).sum(axis=0).tolist(), "losses":(changes<0).sum(axis=0).tolist(),
        "omit_one_min":leave.min(axis=0).tolist(), "omit_one_max":leave.max(axis=0).tolist(),
        "omissions":leave.tolist(), "interval":np.quantile(diffs,[.025,.975],axis=0).tolist(),
    }


def decision(candidate, baseline):
    checks = {
        "minimum_cached_gain":candidate["f1"][2]>=baseline["f1"][2]+.001,
        "minimum_vs_deployment":candidate["f1"][2]>=PREVIOUS+.001,
        "paper_majority":candidate["wins"][2]>=6,
        "positive_omissions":candidate["omit_one_min"][2]>0,
        "exact_limit":candidate["delta"][3]>=-.005,
    }
    low,high = candidate["interval"]
    return {"checks":checks, "eligible":all(checks.values()),
            "interval_crosses_zero":low[2]<=0<=high[2]}


def array(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def words(value):
    if (value.shape != (SIZE["dev"][1],2*len(NER)) or value.dtype!=np.float32
            or not np.isfinite(value).all() or value.min()<0 or value.max()>1):
        raise ValueError("Changed validation token probabilities")
    return value


def emissions(args, encoding, guard):
    if args.mode == "fresh":
        if args.encoded is None:
            raise ValueError("Supply the saved full-reload arrays")
        require(args.encoded/"identity.json",ENCODING)

        def get(name):
            guard()
            return array(require(args.encoded/name,encoding["files"][name]))

        base = words(get("original.npy"))
        domain = words(get("scientific.npy"))
        contexts = []
        for index, folder in enumerate(args.contexts):
            guard()
            head = restore_head(folder/"pairnet.safetensors")
            tokens = words(get(f"context{index}.npy"))
            latent = tuple(get(f"latent{index}-{j}.npy") for j in range(2))
            contexts.append(Context(head,tokens,latent))
        return base,domain,contexts
    if args.mode != "cached" or args.encoded is not None:
        raise ValueError("Unexpected validation mode")
    tables = [words(array(d/"validation-f32.npy")) for d in args.taggers]
    base = np.mean(tables,axis=0,dtype=np.float32)
    domain = words(array(require(args.trained/"validation-f32.npy",
                                 encoding["files"]["scientific.npy"])))
    contexts = []
    for d in args.contexts:
        guard()
        contexts.append(cache_views(d))
    return base,domain,contexts


def checked_counts(labelled, output):
    measured = evaluate([labelled],[output])
    actual = [[measured[k][key] for key in ("tp","proposed","gold")] for k in ORDER]
    if tally(labelled,output).tolist() != actual:
        raise ValueError("Independent assignment differs from maximum matching")
    return actual


def self_edges(prediction):
    return sum((a,b)==(c,d) for group in prediction["predicted_rel"] for a,b,c,d,_ in group)


def replay(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    guard = Guard()
    folder = args.evidence
    driver = read(folder/"drivers.json")
    check_sources(folder,driver)
    encoding = read(require(folder/"encoding.json",ENCODING))
    guard()
    identity,recipe = check_assets(args)
    for key, recorded in (
        ("lock","lock"), ("weights","third_reader"), ("taggers","previous_taggers"),
        ("contexts","context_readers"), ("ere_recipe","recipe"),
    ):
        if identity[key] != encoding[recorded]:
            raise ValueError("Use the original frozen models and recipes")
    guard()
    labels = corpus(args.data,"dev")
    docs = unlabelled(labels)
    regular,scientific,contexts = emissions(args,encoding,guard)
    guard()
    trees = Links(args.links)
    queue = []

    def capture(standalone, ungated):
        queue.append((standalone,ungated))

    pairs = dual_decode(docs,regular,scientific,trees,contexts,recipe,
                        monitor=guard, diagnostics=capture)
    counts = {k:[] for k in NAMES}
    loops = Counter({k:0 for k in NAMES})
    additions = []
    for i,(doc,labelled,(old,new)) in enumerate(zip(docs,labels,pairs,strict=True)):
        guard()
        if len(queue)!=1:
            raise ValueError("Lost a diagnostic prediction")
        extra,free = queue.pop()
        verify_result(doc,old,new)
        verify_result(doc,old,free)
        verify_result(doc,extra,extra)
        for name,out in zip(NAMES,(old,new,extra,free),strict=True):
            guard()
            counts[name].append(checked_counts(labelled,out))
            loops[name] += self_edges(out)
        additions.append(sum(len(b)-len(a) for a,b in zip(
            old["predicted_rel"],new["predicted_rel"],strict=True)))
        print("Checked paper",i+1,guard.stats(),flush=True)
    guard()
    control = np.asarray(counts["original"])
    if tuple(control.sum(axis=0)[2]) != OLD[args.mode]:
        raise ValueError("Original control changed")
    records = {k:paired(np.asarray(v),control) for k,v in counts.items()}
    report = {
        "revision":2, "scope":"Ten labelled GSAP-ERE validation articles",
        "mode":args.mode, "reloaded_transformers":False,
        "emissions":"Saved full CUDA re-encoding" if args.mode=="fresh" else "Training-time cache",
        "plans":dict(PLAN_HASHES), "drivers":sha(folder/"drivers.json"),
        "metrics":ORDER, "previous_cuda":PREVIOUS, "records":records,
        "decision":decision(records["residual"],records["original"]),
        "recipe":identity["ere_recipe"], "bootstrap_seed":7121, "draws":4096,
        "resource":guard.stats(),
    }
    if args.mode == "fresh":
        report["encoded_identity"] = ENCODING
    check_sources(folder,driver)
    args.out.mkdir(parents=True)
    write(args.out/"scores.json",report)
    proof = {
        "revision":2, "mode":args.mode, "source":sha(args.out/"scores.json"),
        "method":"Independent linear assignment versus maximum-cardinality matching",
        "agrees":True, "preserved_all_baseline_edges":True, "preserved_endpoint_types":True,
        "all_self_edges_have_two_distinct_types":True, "no_duplicate_pairs":True,
        "self_edges":dict(loops), "decisions":len(NAMES)*4*len(docs),
        "added_by_article":additions, "added_total":sum(additions),
    }
    write(args.out/"proof.json",proof)
    print("Control and corrected",records["original"]["counts"],records["residual"]["counts"])
    print("Decision",report["decision"],guard.stats())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("cached","fresh"))
    for field in ("data","links","trained","recipes","lock","out"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--taggers",type=Path,nargs=2,required=True)
    cli.add_argument("--contexts",type=Path,nargs=2,required=True)
    cli.add_argument("--evidence",type=Path,required=True)
    cli.add_argument("--encoded",type=Path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    replay(cli.parse_args())
