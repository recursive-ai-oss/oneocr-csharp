"""The ranker's answers on a candidate dump made with `OneOcr.Bench rectify cands ... --ranker FILE`: the library's own search with the ranker, one answer per picture
(`rank_p`, `rank_worst` = worst corner as a share of the diagonal), read at given probability thresholds.

    python3 rank_dev.py DOC_DIR NEG_DIR [THRESHOLD ...]     (default thresholds: 0.9706 0.8089, the file's fp1 and fp2)

Prints, per threshold, the share of the document pictures answered within 1 / 2 / 5% of the diagonal (s1, s2, s5) and the number of document-free pictures answered.
Also prints the threshold at which 8 of the document-free pictures are answered (the operating point used for the verifier rows).
"""
import json
import sys


def load(d):
    return [json.loads(line) for line in open(f"{d}/pics.jsonl")]


def main():
    doc, neg = load(sys.argv[1]), load(sys.argv[2])
    docs = [p for p in doc if p["truth"] is not None]
    negs = [p for p in neg if p["truth"] is None]
    thresholds = [float(x) for x in sys.argv[3:]] or [0.9706, 0.8089]
    best_neg = sorted((p.get("rank_p") or 0.0 for p in negs), reverse=True)
    if len(best_neg) > 8:
        thresholds.append(best_neg[8] + 1e-9)

    def row(thr):
        s = {0.01: 0, 0.02: 0, 0.05: 0}
        for p in docs:
            if p.get("rank_p") is not None and p["rank_p"] >= thr and p.get("rank_worst") is not None:
                for t in s:
                    s[t] += p["rank_worst"] <= t
        false = sum(1 for p in negs if (p.get("rank_p") or 0.0) >= thr)
        n = len(docs)
        return f"thr {thr:.4f}  s1 {100*s[0.01]/n:5.1f}  s2 {100*s[0.02]/n:5.1f}  s5 {100*s[0.05]/n:5.1f}  false {false}/{len(negs)}  (n={n})"

    for thr in thresholds:
        print(row(thr))


if __name__ == "__main__":
    main()
