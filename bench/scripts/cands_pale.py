"""Candidate-recall ceilings per slice for sets written by `rectify cands`, with and without extra candidate sources.

Usage: python3 cands_pale.py SETDIR META.jsonl [--neg NEGDIR] [--extra pale-1,pale-2,...] [--k N]

A picture counts as correct when some candidate of the chosen sources has worst_corner <= 0.02 (a perfect chooser). Slices come from the set's own
meta (pale flag, source) and the truth quad (tilt), never from the finder. --k limits the extra sources to their first N candidates per picture.
"""

import json
import math
import sys
from collections import defaultdict


def tilt(q):
    out = []
    for k in range(4):
        dx, dy = q[2 * ((k + 1) % 4)] - q[2 * k], q[2 * ((k + 1) % 4) + 1] - q[2 * k + 1]
        a = math.degrees(math.atan2(dy, dx)) % 90.0
        out.append(min(a, 90.0 - a))
    return sum(out) / 4


def load(d):
    pics = [json.loads(l) for l in open(d + "/pics.jsonl")]
    cands = defaultdict(list)
    for l in open(d + "/cands.jsonl"):
        c = json.loads(l)
        cands[c["pic"]].append(c)
    return pics, cands


def is_base(src):
    return src == "hough" or src.startswith("model") or src.startswith("guided")


def greedy(d, meta_path, extra, k):
    """Adds the extra source that raises the all-pictures ceiling most, one at a time (ties: the pale slice)."""
    meta = [json.loads(l) for l in open(meta_path)]
    pics, cands = load(d)
    base, pale = {}, {}
    per = {e: {} for e in extra}
    for p in pics:
        if p["truth"] is None:
            continue
        m = meta[int(p["id"])] if int(p["id"]) < len(meta) else {}
        pale[p["pic"]] = bool(m.get("pale")) or float(m.get("pale_bg", 0) or 0) >= 0.8
        ok = lambda c: c["worst_corner"] is not None and c["worst_corner"] <= 0.02
        base[p["pic"]] = any(is_base(c["source"]) and ok(c) for c in cands[p["pic"]])
        for e in extra:
            per[e][p["pic"]] = any(ok(c) for c in [c for c in cands[p["pic"]] if c["source"] == e][:k])
    have = dict(base)
    npale = sum(pale.values())
    def pct(h):
        return "all %.1f pale %.1f" % (100 * sum(h.values()) / len(h), 100 * sum(v for q, v in h.items() if pale[q]) / npale)
    print("base:", pct(have))
    left = list(extra)
    while left:
        best = max(left, key=lambda e: (sum(have[q] or per[e][q] for q in have), sum(have[q] or per[e][q] for q in have if pale[q])))
        for q in have:
            have[q] = have[q] or per[best][q]
        left.remove(best)
        print("+%-8s %s" % (best, pct(have)))


def main():
    a = sys.argv[1:]
    if "--greedy" in a:
        greedy(a[0], a[1], a[a.index("--extra") + 1].split(","), int(a[a.index("--k") + 1]) if "--k" in a else 99)
        return
    d, meta_path = a[0], a[1]
    extra = a[a.index("--extra") + 1].split(",") if "--extra" in a else []
    k = int(a[a.index("--k") + 1]) if "--k" in a else 99
    meta = [json.loads(l) for l in open(meta_path)]
    pics, cands = load(d)
    configs = [("base", lambda c: is_base(c["source"]))]
    for e in extra:
        configs.append(("base+" + e, lambda c, e=e: is_base(c["source"]) or c["source"] == e))
        configs.append((e + " only", lambda c, e=e: c["source"] == e))
    if len(extra) > 1:
        configs.append(("base+all", lambda c: is_base(c["source"]) or c["source"] in extra))
    rows = defaultdict(lambda: [0] * len(configs))
    counts = defaultdict(int)
    for p in pics:
        if p["truth"] is None:
            continue
        m = meta[int(p["id"])] if int(p["id"]) < len(meta) else {}
        t = tilt(p["truth"])
        tags = ["all"]
        pale = bool(m.get("pale")) or float(m.get("pale_bg", 0) or 0) >= 0.8
        if pale:
            tags.append("pale")
        if t > 10:
            tags.append("tilt>10")
        if pale and t > 10:
            tags.append("pale+tilt>10")
        tags.append("src:" + p["source"].split("/")[-1][:30])
        seen_extra = defaultdict(int)
        cs = []
        for c in cands[p["pic"]]:
            if not is_base(c["source"]):
                seen_extra[c["source"]] += 1
                if seen_extra[c["source"]] > k:
                    continue
            cs.append(c)
        for tag in tags:
            counts[tag] += 1
            for i, (_, f) in enumerate(configs):
                if any(f(c) and c["worst_corner"] is not None and c["worst_corner"] <= 0.02 for c in cs):
                    rows[tag][i] += 1
    print("%-44s %5s " % ("slice", "n") + " ".join("%14s" % n[:14] for n, _ in configs))
    for tag in sorted(counts, key=lambda s: (not s.startswith(("all", "pale", "tilt")), s)):
        if counts[tag] >= 8:
            print("%-44s %5d " % (tag, counts[tag]) + " ".join("%14.1f" % (100.0 * v / counts[tag]) for v in rows[tag]))
    if "--neg" in a:
        nd = a[a.index("--neg") + 1]
        npics, ncands = load(nd)
        print("\ndev_neg (%d document-free pictures): pictures with >= 1 candidate / candidates per picture" % len(npics))
        srcs = sorted({c["source"] for cs in ncands.values() for c in cs})
        for s in srcs:
            has = sum(1 for p in npics if any(c["source"] == s for c in ncands[p["pic"]]))
            tot = sum(1 for p in npics for c in ncands[p["pic"]] if c["source"] == s)
            print("  %-10s %4d pictures (%.1f%%), %.2f per picture" % (s, has, 100.0 * has / len(npics), tot / len(npics)))


if __name__ == "__main__":
    main()
