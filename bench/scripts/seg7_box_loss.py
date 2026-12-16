"""For each truth readout of the eval photos: the best IoU of the final lines, of the refiner's window lines, and of the detected lines the page reader got.
Counts where the box rule (the line box the page reports) loses a readout the detector box would have matched."""
import json, sys, glob, os, collections
R, ROOTS = sys.argv[1], sys.argv[2]
def bb(q):
    xs = [p[0] for p in q]; ys = [p[1] for p in q]
    return [min(xs), min(ys), max(xs), max(ys)]
def area(b): return max(0, b[2]-b[0]) * max(0, b[3]-b[1])
def iou(a, b):
    i = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return i / max(1e-9, area(a)+area(b)-i)
cnt = collections.Counter(); rows = []
for f in range(4):
    for sd in sorted(glob.glob(f"{R}/f{f}/*__eval")):
        sname = os.path.basename(sd)
        wf = collections.defaultdict(list); blocks = collections.Counter()
        for raw in open(sd + "/scan.tsv"):
            p = raw.rstrip("\n").split("\t")
            if p[1] == "page": blocks[p[0]] += 1
            if blocks[p[0]] <= 1 and p[1] == "wfound": wf[p[0]].append([float(x) for x in p[2:6]])
        for tpath in sorted(glob.glob(f"{ROOTS}/f{f}/{sname}/truth/*.json")):
            pid = os.path.basename(tpath)[:-5]
            t = json.load(open(tpath))
            final = [l["box"] for l in json.load(open(f"{sd}/{pid}.json"))["lines"]]
            for l in t["lines"]:
                tb = bb(l["quad"])
                fi = max((iou(tb, b) for b in final), default=0)
                wi = max((iou(tb, b) for b in wf[pid]), default=0)
                k = ("final>=.5" if fi >= .5 else "final .3-.5" if fi >= .3 else "final<.3") + " / " + ("det>=.5" if wi >= .5 else "det .3-.5" if wi >= .3 else "det<.3")
                cnt[k] += 1; rows.append((k, sname, pid, round(fi, 2), round(wi, 2)))
for k, v in sorted(cnt.items()): print(v, k)
json.dump(rows, open(R + "/boxcauses.json", "w"))
