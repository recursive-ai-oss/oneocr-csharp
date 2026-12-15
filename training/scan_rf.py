import json, os, sys, urllib.request
key = os.environ["ROBOFLOW_API_KEY"]
for p in sys.argv[1:]:
    try:
        with urllib.request.urlopen(f"https://api.roboflow.com/{p}?api_key={key}", timeout=60) as r:
            d = json.load(r)
    except Exception as e:
        print(p, "ERR", str(e)[:50]); continue
    pr = d.get("project", {})
    vs = [(v.get("id", "").split("/")[-1], v.get("images"), bool(v.get("augmentation")), v.get("splits")) for v in d.get("versions", [])]
    print(p, "|", pr.get("type"), pr.get("images"), pr.get("license"), "|", [(a, b, "aug" if c else "raw") for a, b, c, _ in vs][:6], flush=True)
