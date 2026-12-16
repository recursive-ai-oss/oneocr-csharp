"""Which tile-read lines would add a readout torch counts, and what the engine's rules do to them (needs a scan.tsv with tileread rows)."""
import json, sys, glob, os, collections
R, ROOTS = sys.argv[1], sys.argv[2]
def bb(q):
    xs = [p[0] for p in q]; ys = [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]
def area(b): return max(0, b[2]-b[0]) * max(0, b[3]-b[1])
def inter(a, b): return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
def iou(a, b):
    i = inter(a, b); return i / max(1e-9, area(a)+area(b)-i)
cnt = collections.Counter(); truths_total = 0; matched_single = 0
for f in range(4):
    for sd in sorted(glob.glob(f"{R}/f{f}/*__eval")):
        sname = os.path.basename(sd)
        scan = collections.defaultdict(lambda: {"wf": [], "tr": [], "blocks": 0})
        for raw in open(sd + "/scan.tsv"):
            p = raw.rstrip("\n").split("\t")
            pid, kind = p[0], p[1]
            if kind == "page": scan[pid]["blocks"] += 1
            if scan[pid]["blocks"] > 1: continue
            if kind == "wfound": scan[pid]["wf"].append([float(x) for x in p[2:6]])
            elif kind == "tileread": scan[pid]["tr"].append(([float(x) for x in p[2:6]], p[7]))
        for tpath in sorted(glob.glob(f"{ROOTS}/f{f}/{sname}/truth/*.json")):
            pid = os.path.basename(tpath)[:-5]
            t = json.load(open(tpath)); s = scan.get(pid)
            for l in t["lines"]:
                tb = bb(l["quad"]); truths_total += 1
                if not s: continue
                if any(iou(tb, w) >= 0.5 for w in s["wf"]): matched_single += 1; continue
                hits = [(b, st) for b, st in s["tr"] if iou(tb, b) >= 0.5]
                if not hits: cnt["unmatched, no tile line"] += 1; continue
                sts = {st for _, st in hits}
                if "new" in sts: cnt["tile 'new' matches"] += 1
                elif "single" in sts:
                    # which single line absorbed it
                    b = hits[0][0]
                    mates = [w for w in s["wf"] if iou(b, w) >= 0.5 or inter(b, w) / max(1, min(area(b), area(w))) >= 0.5]
                    ious = max((iou(tb, w) for w in mates), default=0)
                    cnt[f"only 'single'-status (absorbed by a single line, IoU to truth {'<0.3' if ious < .3 else '0.3-0.5'})"] += 1
                else: cnt["only cut"] += 1
print("truths", truths_total, "matched by single read", matched_single)
for k, v in sorted(cnt.items()): print(v, k)
