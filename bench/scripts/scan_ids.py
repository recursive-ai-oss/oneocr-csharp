"""Lists the pages on which the display scan ran (any call of the page), as lines `set/id` per group file: OUT/<group>.ids

python scan_ids.py RUN_DIR
"""
import glob, os, sys
run = sys.argv[1]
for g in ("v4", "v5", "fin", "ms"):
    ids = set()
    for f in glob.glob(os.path.join(run, g, "*", "scan.tsv")):
        s = os.path.basename(os.path.dirname(f))
        for l in open(f):
            p = l.rstrip("\n").split("\t")
            if p[1] == "page" and p[-1] == "1":
                ids.add(f"{s}/{p[0]}")
    open(os.path.join(run, g + ".ids"), "w").write("\n".join(sorted(ids)) + "\n")
    print(g, len(ids), "pages scanned")
