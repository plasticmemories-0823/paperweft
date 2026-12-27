"""Verify the frozen study and reproduce its admission decision from integer counts."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from .identity import PLAN_HASHES, check_sources, sha
from .seals import FINGERPRINTS

REQUIRED = {"cached.json", "fresh.json", "recount.json", "encoding.json",
            "drivers.json", "history.json"}
VARIANTS = {"original", "residual", "standalone_only", "ungated"}
GATES = frozenset({
    "minimum_cached_gain", "minimum_vs_deployment", "paper_majority",
    "positive_omissions", "exact_limit",
})
OLD = {"cached":(1584,2781,3811), "fresh":(1585,2780,3811)}
ORDER = ["ner","ner_exact","re_plus","re_plus_exact"]


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Evidence mismatch for {path.name}")
    return json.loads(path.read_bytes())


def require_gates(record):
    if not isinstance(record,dict) or record.get("eligible") is not True:
        raise ValueError("Reader did not qualify")
    checks = record.get("checks")
    if (not isinstance(checks,dict) or checks.keys() != GATES
            or not all(value is True for value in checks.values())):
        raise ValueError("Incomplete or negative residual-graph review")


def fraction(row):
    tp,count,gold = row
    if any(type(x) is not int for x in row) or not 0<=tp<=min(count,gold):
        raise ValueError("Impossible article counts")
    return Fraction(2*tp,max(1,count+gold))


def total(rows):
    return tuple(map(sum,zip(*rows,strict=True)))


def check_integer_rows(row):
    articles = row["by_paper"]
    if (len(articles)!=10 or len(row["counts"])!=len(ORDER)
            or len(row["f1"])!=len(ORDER) or any(len(p)!=len(ORDER) for p in articles)):
        raise ValueError("Missing paper or metric in the diagnostic")
    for i in range(len(ORDER)):
        counts = [paper[i] for paper in articles]
        for triple in counts:
            fraction(triple)
        pooled = total(counts)
        if tuple(row["counts"][i]) != pooled or row["f1"][i] != float(fraction(pooled)):
            raise ValueError("Diagnostic counts do not reproduce the reported metric")


def check_history(history):
    if (history["metrics"] != ORDER or history["scope"] != "Historical controls only"
            or history["plans"] != {k:v for k,v in PLAN_HASHES.items() if k!="REVISION.md"}):
        raise ValueError("Wrong historical experiment")
    expected = {"base_cached","direct_cached","agreement","cutoff_only","calibration",
                "old_cutoff","direct_full","first_graph_cached","first_graph_full",
                "first_graph_ungated","first_graph_standalone"}
    if history["records"].keys() != expected:
        raise ValueError("A historical comparison is missing")
    for entry in history["records"].values():
        check_integer_rows(entry)
    if ([row["excluded"] for row in history["folds"]] != list(range(10))
            or any(sorted(row["fitted"]) != [j for j in range(10) if j!=row["excluded"]]
                   for row in history["folds"])):
        raise ValueError("Calibration did not hold out whole articles")


def check_scores(record, mode):
    require_gates(record["decision"])
    if (record["revision"]!=2 or record["reloaded_transformers"] is not False
            or record["plans"]!=PLAN_HASHES or record["records"].keys()!=VARIANTS
            or record["mode"]!=mode or record["metrics"]!=ORDER
            or record["bootstrap_seed"]!=7121 or record["draws"]!=4096):
        raise ValueError("Unexpected comparison design")
    for row in record["records"].values():
        check_integer_rows(row)
    base, proposed = [record["records"][k] for k in ("original","residual")]
    gains = []
    for k in range(4):
        old = [r[k] for r in base["by_paper"]]
        new = [r[k] for r in proposed["by_paper"]]
        if len(old)!=10 or len(new)!=10 or [x[2] for x in old]!=[x[2]for x in new]:
            raise ValueError("Different document samples")
        if k == 2 and total(old)!=OLD[mode]:
            raise ValueError("Wrong original control")
        changes = [fraction(y)-fraction(x) for x,y in zip(old,new,strict=True)]
        wins = sum(x>0 for x in changes)
        leave = [fraction(total(new[:i]+new[i+1:]))-fraction(total(old[:i]+old[i+1:]))
                 for i in range(len(old))]
        if (wins!=proposed["wins"][k]
                or abs(float(min(leave))-proposed["omit_one_min"][k])>1e-12
                or abs(float(max(leave))-proposed["omit_one_max"][k])>1e-12):
            raise ValueError("Paper-level result mismatch")
        for summary, counts in ((base,old),(proposed,new)):
            if (tuple(summary["counts"][k])!=total(counts)
                    or abs(float(fraction(total(counts)))-summary["f1"][k])>1e-12):
                raise ValueError("Pooled result mismatch")
        delta = fraction(total(new))-fraction(total(old))
        if abs(float(delta)-proposed["delta"][k])>1e-12:
            raise ValueError("Change mismatch")
        gains.append(delta)
        if k == 2:
            if not (wins>=6 and min(leave)>0 and delta>=Fraction(1,1000)
                    and fraction(total(new))-fraction(OLD["fresh"])>=Fraction(1,1000)):
                raise ValueError("Insufficient typed relation improvement")
            draws=np.random.default_rng(7121).integers(0,10,(4096,10)).tolist()
            values=sorted(
                float(fraction(total([new[i] for i in indices]))
                      -fraction(total([old[i] for i in indices])))
                for indices in draws
            )
            for side, q in enumerate((.025,.975)):
                p=q*(len(values)-1)
                j=int(p)
                estimate=values[j]+(values[j+1]-values[j])*(p-j)
                if abs(estimate-proposed["interval"][side][k])>1e-12:
                    raise ValueError("Bootstrap mismatch")
            sign = proposed["interval"][0][k] <= 0 <= proposed["interval"][1][k]
            if record["decision"]["interval_crosses_zero"] is not sign:
                raise ValueError("Incorrect interval interpretation")
    if gains[3] < Fraction(-5,1000):
        raise ValueError("Too many exact matches lost")
    return [float(x) for x in gains]


def check_recount(proof, report, source):
    old, new = (report["records"][k]["by_paper"] for k in ("original","residual"))
    additions = [b[2][1]-a[2][1] for a,b in zip(old,new,strict=True)]
    if (proof["revision"]!=2 or proof["mode"]!=report["mode"] or proof["source"]!=source
            or proof["agrees"] is not True or proof["preserved_all_baseline_edges"] is not True
            or proof["preserved_endpoint_types"] is not True
            or proof["all_self_edges_have_two_distinct_types"] is not True
            or proof["self_edges"].keys()!=VARIANTS
            or any(type(n) is not int or n<0 for n in proof["self_edges"].values())
            or min(additions)<0 or proof["added_by_article"]!=additions
            or proof["added_total"]!=sum(additions)
            or proof["no_duplicate_pairs"] is not True or proof["decisions"]!=160):
        raise ValueError("Missing independent verification")


def approved(folder):
    if FINGERPRINTS.keys()!=REQUIRED:
        raise ValueError("Missing approved evidence fingerprints")
    evidence = {k:checked(folder/k,v) for k,v in FINGERPRINTS.items()}
    check_sources(folder,evidence["drivers.json"])
    check_history(evidence["history.json"])
    fresh=evidence["fresh.json"]
    info=evidence["encoding.json"]
    if (fresh["encoded_identity"]!=FINGERPRINTS["encoding.json"]
            or info["recipe"]!=fresh["recipe"] or info["rows"]!=76423 or info["batch"]!=6
            or info["chunk"]!=10 or info["threads"]!=1 or info["backbone_calls"]!=396
            or info["device"]!="cuda" or info["domain_difference"]!=0):
        raise ValueError("A matched full validation encoding is required")
    for mode in OLD:
        report=evidence[mode+".json"]
        check_scores(report,mode)
        check_recount(evidence["recount.json"][mode],report,FINGERPRINTS[mode+".json"])
        if report["recipe"]!=info["recipe"] or report["drivers"]!=FINGERPRINTS["drivers.json"]:
            raise ValueError("Evidence is from a different policy")
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    args=parser.parse_args()
    info=approved(args.evidence)
    print("Two controls and all decision checks verified on",info["rows"],"labelled words.")
