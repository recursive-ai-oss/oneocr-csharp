"""Selection by a verifier over a candidate set written by `rectify cands --verifier`: the candidate with the highest p is the answer if p >= threshold.

    python3 cands_verify.py DOC_DIR NEG_DIR THRESHOLD [THRESHOLD ...]

Prints s2 (answer within 2% of the diagonal of the truth) over document pictures, and answers over document-free pictures.
"""
import json
import sys
from collections import defaultdict


def load(d):
    pics = {}
    for line in open(f"{d}/pics.jsonl"):
        p = json.loads(line)
        pics[p["pic"]] = p
    best = {}
    for line in open(f"{d}/cands.jsonl"):
        c = json.loads(line)
        if c["p"] is None:
            continue
        if c["pic"] not in best or c["p"] > best[c["pic"]]["p"]:
            best[c["pic"]] = c
    return pics, best


def main():
    docs, dbest = load(sys.argv[1])
    negs, nbest = load(sys.argv[2])
    for thr in map(float, sys.argv[3:]):
        hit = defaultdict(int)
        n = defaultdict(int)
        for k, p in docs.items():
            for key in ("ALL", p["source"]):
                n[key] += 1
                c = dbest.get(k)
                if c is not None and c["p"] >= thr and c["label"] == 1:
                    hit[key] += 1
        false = sum(1 for k in negs if k in nbest and nbest[k]["p"] >= thr)
        print(f"threshold {thr}: s2 {100 * hit['ALL'] / n['ALL']:.1f}% ({hit['ALL']}/{n['ALL']}); document-free answered {false}/{len(negs)}")
        for key in sorted(n):
            if key != "ALL":
                print(f"    {key:70s} {100 * hit[key] / n[key]:5.1f}% ({hit[key]}/{n[key]})")


main()
