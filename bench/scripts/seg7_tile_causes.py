"""Follows each tile candidate that torch would count (a truth readout no single-read line matches) through the engine trace."""
import json, sys, glob, os, collections
R = sys.argv[1]            # r1/tr400
ROOTS = sys.argv[2]        # foldroots
BASE = sys.argv[3] if len(sys.argv) > 3 else None

def bb(q):
    xs = [p[0] for p in q]; ys = [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]
def area(b): return max(0, b[2]-b[0]) * max(0, b[3]-b[1])
def inter(a, b): return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
def rel(a, b):  # same readout: IoU, or most of the smaller box inside the other
    return iou(a, b) >= 0.3 or inter(a, b) / max(1e-9, min(area(a), area(b))) >= 0.6
def iou(a, b):
    i = inter(a, b); return i / max(1e-9, area(a)+area(b)-i)

cnt = collections.Counter(); detail = []
for f in range(4):
    for sd in sorted(glob.glob(f"{R}/f{f}/*__eval")):
        sname = os.path.basename(sd)
        scan = collections.defaultdict(lambda: {"wf": [], "tile": [], "blocks": 0})
        for raw in open(sd + "/scan.tsv"):
            p = raw.rstrip("\n").split("\t")
            pid, kind = p[0], p[1]
            if kind == "page": scan[pid]["blocks"] += 1
            if scan[pid]["blocks"] > 1: continue
            if kind == "wfound": scan[pid]["wf"].append([float(x) for x in p[2:6]])
            elif kind == "tile": scan[pid]["tile"].append([float(x) for x in p[2:6]])
        for tpath in sorted(glob.glob(f"{ROOTS}/f{f}/{sname}/truth/*.json")):
            pid = os.path.basename(tpath)[:-5]
            t = json.load(open(tpath))
            truths = [bb(l["quad"]) for l in t["lines"]]
            s = scan.get(pid)
            if not s or not s["tile"]: continue
            final = [l["box"] for l in json.load(open(f"{sd}/{pid}.json"))["lines"]]
            stages = [x.rstrip("\n").split("\t") for x in open(f"{sd}/{pid}.stages.tsv")]
            first = min((int(r[1]) for r in stages), default=0)
            stages = [r for r in stages if int(r[1]) == first]  # the first reading; the page stays on it unless the angle search turns it
            strips = [[float(x) for x in r[2:6]] for r in stages if r[0] == "strip"]
            reads = [[float(x) for x in r[2:6]] for r in stages if r[0] == "read"]
            rejects = [([float(x) for x in r[2:6]], r[6], r[7] if len(r) > 7 else "") for r in stages if r[0] == "tile-reject"]
            drops = [([float(x) for x in r[2:6]], r[0]) for r in stages if r[0].startswith("junk-drop") or r[0] == "faint-drop"]
            for tb in truths:
                if any(iou(tb, w) >= 0.5 for w in s["wf"]): continue
                tiles = [c for c in s["tile"] if iou(tb, c) >= 0.5]
                if not tiles: continue
                c = max(tiles, key=lambda c: iou(tb, c))
                cnt["potential"] += 1
                key = f"{sname}/{pid}"
                if not any(rel(c, r) for r in reads):
                    rj = [x for x in rejects if rel(c, x[0])]
                    if rj: cause = f"1b tile filter rejected (raw conf {rj[0][1]}, text {rj[0][2]!r})"
                    elif any(rel(c, r) for r in strips): cause = "1c strip made, no read, not rejected"
                    else: cause = "1a no strip"
                else:
                    cr = [d for d, n in drops if iou(c, d) >= 0.3]
                    ok = [fl for fl in final if iou(tb, fl) >= 0.5]
                    near = [fl for fl in final if iou(tb, fl) > 0.05]
                    if ok: cause = "6 final line matches truth"
                    elif cr: cause = "3 junk/faint drop"
                    elif near: cause = "5 final line overlaps, IoU<0.5 (box)"
                    else: cause = "4 read but not in final (merge/angle/other)"
                cnt[cause] += 1
                detail.append((cause, key, tb, c))
for k, v in sorted(cnt.items()): print(k, v)
json.dump(detail, open(R + "/tilecauses.json", "w"))
