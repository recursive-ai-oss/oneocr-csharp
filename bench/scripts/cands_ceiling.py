"""Ceiling of a perfect per-candidate verifier on a candidate set written by `OneOcr.Bench rectify cands`.

    python3 cands_ceiling.py DIR_WITH_pics.jsonl_and_cands.jsonl [--neg DIR]

For every picture with a document: s2 if some candidate (of the chosen sources) has its worst corner within 2% of the diagonal.
Reported pooled and per source (dataset project), for all candidates, classical only (first k by rank), model only, and the classical
rank-1 candidate alone (what needs no verifier). With --neg: how many candidates a verifier would have to reject per document-free picture.
"""
import json
import sys
from collections import defaultdict


def load(d):
    pics = {}
    for line in open(f"{d}/pics.jsonl"):
        p = json.loads(line)
        pics[p["pic"]] = p
    cands = defaultdict(list)
    for line in open(f"{d}/cands.jsonl"):
        c = json.loads(line)
        cands[c["pic"]].append(c)
    return pics, cands


def ceiling(pics, cands, pick, thr):
    by = defaultdict(lambda: [0, 0])
    for n, p in pics.items():
        if p["truth"] is None:
            continue
        hit = any(c["worst_corner"] is not None and c["worst_corner"] <= thr and c["crop"] >= 0 and pick(c) for c in cands.get(n, []))
        for key in ("ALL", p["source"]):
            by[key][0] += hit
            by[key][1] += 1
    return by


def main():
    d = sys.argv[1]
    pics, cands = load(d)
    rows = [
        ("all candidates (hough top-8 + model)", lambda c: True),
        ("hough top-8", lambda c: c["source"] == "hough"),
        ("hough top-4", lambda c: c["source"] == "hough" and c["cand"] < 4),
        ("hough top-2", lambda c: c["source"] == "hough" and c["cand"] < 2),
        ("hough rank 1 only (no verifier)", lambda c: c["source"] == "hough" and c["cand"] == 0),
        ("model only (gate ignored)", lambda c: c["source"] == "model"),
    ]
    for thr in (0.02, 0.01, 0.05):
        print(f"\n== worst corner <= {thr * 100:.0f}% of the diagonal")
        table = {name: ceiling(pics, cands, pick, thr) for name, pick in rows}
        keys = sorted(table[rows[0][0]].keys(), key=lambda k: (k != "ALL", k))
        for k in keys:
            n = table[rows[0][0]][k][1]
            print(f"  {k}  (n={n})")
            for name, _ in rows:
                h = table[name][k][0]
                print(f"      {name:40s} {100 * h / n:5.1f}%  ({h}/{n})")
    docs = [n for n, p in pics.items() if p["truth"] is not None]
    cnt = [len(cands.get(n, [])) for n in docs]
    pos = [sum(1 for c in cands.get(n, []) if c["label"] == 1) for n in docs]
    print(f"\ncandidates per document picture: mean {sum(cnt) / len(cnt):.2f}, max {max(cnt)}; correct candidates per picture mean {sum(pos) / len(pos):.2f}")
    print(f"candidate-level positives {sum(pos)} of {sum(cnt)} ({100 * sum(pos) / max(1, sum(cnt)):.1f}%) on document pictures")
    if len(sys.argv) > 3 and sys.argv[2] == "--neg":
        npics, ncands = load(sys.argv[3])
        negs = [n for n, p in npics.items() if p["truth"] is None]
        c = [len(ncands.get(n, [])) for n in negs]
        print(f"document-free pictures {len(negs)}: candidates per picture mean {sum(c) / len(c):.2f}; pictures with any candidate {sum(1 for x in c if x)}; model outline present on {sum(1 for n in negs if any(x['source'] == 'model' for x in ncands.get(n, [])))}")


main()
