"""Candidate sources combined: ceilings and verifier choices on candidate sets written by `OneOcr.Bench rectify cands`
(with --models and --guided). Rows with "+r" sources only exist in dumps made while a refinement experiment was in the bench.

    python3 cands_combo.py DOC_DIR [NEG_DIR]

Per combination of sources: the perfect-chooser ceiling at 1%, 2% and 5% of the diagonal for the raw candidates, for their refined siblings alone
and for both; then, with the verifier's p, the real choice: (A) the best p among raw and refined candidates, (B) the best p among raw candidates with
the chosen one replaced by its refined sibling. With NEG_DIR the threshold is picked so that about 2% of the document-free pictures get an answer
(and the value is reported at the given threshold too).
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


MODELS = ["f", "e", "g", "g384"]
COMBOS = {
    "hough4": ["hough"],
    "f": ["model-f"],
    "hough4+f": ["hough", "model-f"],
    "hough4+f+e": ["hough", "model-f", "model-e"],
    "hough4+f+g": ["hough", "model-f", "model-g"],
    "hough4+f+e+g": ["hough", "model-f", "model-e", "model-g"],
    "hough4+all4": ["hough"] + [f"model-{m}" for m in MODELS],
    "hough4+all4+guided": ["hough"] + [f"model-{m}" for m in MODELS] + [f"guided-{m}" for m in MODELS],
    "hough4+f+guided-f": ["hough", "model-f", "guided-f"],
    "all4 models only": [f"model-{m}" for m in MODELS],
    "all4+guided no hough": [f"model-{m}" for m in MODELS] + [f"guided-{m}" for m in MODELS],
}


def pick(cs, sources, kinds):
    out = []
    for c in cs:
        base = c["source"][:-2] if c["source"].endswith("+r") else c["source"]
        ref = c["source"].endswith("+r")
        if base in sources and c["crop"] >= 0 and ((ref and "r" in kinds) or (not ref and "o" in kinds)):
            out.append(c)
    return out


def ceiling(pics, cands, sources, kinds):
    r = {0.01: 0, 0.02: 0, 0.05: 0}
    n = 0
    for k, p in pics.items():
        if p["truth"] is None:
            continue
        n += 1
        errs = [c["worst_corner"] for c in pick(cands.get(k, []), sources, kinds) if c["worst_corner"] is not None]
        for t in r:
            r[t] += any(e <= t for e in errs)
    return [100 * r[t] / n for t in (0.01, 0.02, 0.05)], n


def choose(cs, sources, mode, byidx):
    """(candidate, p) with the best p, or None."""
    best = None
    if mode == "A":
        pool = pick(cs, sources, "or")
    elif mode == "R":
        pool = pick(cs, sources, "o")
    else:
        pool = pick(cs, sources, "o")
    for c in pool:
        if c["p"] is None:
            continue
        if best is None or c["p"] > best["p"]:
            best = c
    if best is None:
        return None
    if mode == "B":
        sib = [c for c in cs if c["source"] == best["source"] + "+r" and c["parent"] == best["cand"]]
        if sib:
            return best, sib[0]
    return best, best


def main():
    pics, cands = load(sys.argv[1])
    negs = load(sys.argv[2]) if len(sys.argv) > 2 else None
    print("ceilings (1% / 2% / 5%), perfect chooser")
    for name, srcs in COMBOS.items():
        row = [f"{name:24s}"]
        for kinds, lab in (("o", "raw"), ("r", "refined"), ("or", "both")):
            c, n = ceiling(pics, cands, srcs, kinds)
            row.append(f"{lab} {c[0]:5.1f} {c[1]:5.1f} {c[2]:5.1f}")
        print("  ".join(row), f"(n={n})")
    print("\nverifier choice: s1 / s2 / s5 at p thresholds picked for ~2% false on the document-free set (R: raw candidates; A: raw+refined candidates; B: raw, chosen one refined)")
    for name, srcs in COMBOS.items():
        for mode in ("R", "A", "B"):
            thr = None
            if negs is not None:
                ps = []
                for k, p in negs[0].items():
                    ch = choose(negs[1].get(k, []), srcs, mode, None)
                    ps.append(ch[0]["p"] if ch else -1)
                ps.sort(reverse=True)
                idx = int(0.02 * len(ps))
                thr = ps[idx] + 1e-9 if idx < len(ps) else 1.0
            else:
                thr = 0.0059
            hit = {0.01: 0, 0.02: 0, 0.05: 0}
            n = 0
            for k, p in pics.items():
                if p["truth"] is None:
                    continue
                n += 1
                ch = choose(cands.get(k, []), srcs, mode, None)
                if ch and ch[0]["p"] >= thr and ch[1]["worst_corner"] is not None:
                    for t in hit:
                        hit[t] += ch[1]["worst_corner"] <= t
            fa = ""
            if negs is not None:
                f = sum(1 for k in negs[0] if (lambda ch: ch is not None and ch[0]["p"] >= thr)(choose(negs[1].get(k, []), srcs, mode, None)))
                fa = f"false {f}/{len(negs[0])}"
            print(f"  {name:24s} {mode} thr {thr:.4f}  s1 {100 * hit[0.01] / n:5.1f}  s2 {100 * hit[0.02] / n:5.1f}  s5 {100 * hit[0.05] / n:5.1f}  {fa}")


main()
