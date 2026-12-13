#!/usr/bin/env python3
"""Generate photos of cards and receipts lying on tables with an image model, with the printed words fixed in the prompt.

Evaluation only (dev, not a public claim): the outline finder is scored on corners marked by eye and the words the prompt asked for.
usage: rectify_ai.py SETTING N START
Every call is appended to the ledger (spend.jsonl in the output directory); the run stops at the cap (CAP, dollars, default 5).
"""
import json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("OUT", "ai")
CAP = float(os.environ.get("CAP", "5"))
BASE = os.environ.get("IMAGE_API", "http://localhost:4808/alera/images/providers")
SETTINGS = {
    "g31-512": ("google/gemini-generate-image", {"model": "gemini-3.1-flash-image", "resolution": "512"}),
    "oa-low-512": ("openai/openai-generate-image", {"model": "gpt-image-2.6-flare", "quality": "low", "size": "512x512"}),
    "oa-low-1024": ("openai/openai-generate-image", {"model": "gpt-image-2.6-flare", "quality": "low", "size": "1024x1024"}),
}
lock = threading.Lock()
SURF = ["a wooden table", "a dark desk", "a light grey desk", "a kitchen counter", "a white table", "a car seat", "a patterned tablecloth", "a carpet", "a green felt table", "a glass table"]
CAM = ["photographed from above at a slight angle", "photographed from a low angle, strongly tilted", "photographed from the side at about 40 degrees", "photographed from above, slightly rotated",
       "photographed with the phone held at an angle, with a soft shadow across it", "photographed in dim warm light"]
NEAR = ["", "", "A coffee cup, a pen and a set of keys lie nearby. ", "Other papers and a phone lie next to it. ", "A hand is not in the picture. "]
NAMES = ["ANNA MUSTER", "JOHN SAMPLE", "LUCIA ROSSI", "PETER KOWALSKI", "MARIA SANTOS", "KEN TANAKA"]
SHOPS = ["GREEN MARKET", "CORNER CAFE", "CITY PHARMACY", "BLUE BOOKS", "FRESH BAKERY", "SUPER MART"]


def make(i):
    r = random.Random(104729 * i + 11)
    surf, cam = r.choice(SURF), r.choice(CAM)
    near = r.choice(NEAR)
    if r.random() < 0.5:
        name, num = r.choice(NAMES), f"{r.randint(10000000, 99999999)}"
        words = name.split() + [num]
        return "card", words, (f"A phone photo of a plastic identity card lying on {surf}, {cam}. The card shows the printed text \"{name}\" and the number \"{num}\" and a small portrait photo. "
                               f"{near}The whole card is visible with some table around it, its four corners clearly in frame.")
    shop, total = r.choice(SHOPS), f"{r.randint(3, 99)}.{r.randint(0, 99):02d}"
    words = shop.split() + ["TOTAL", total]
    return "receipt", words, (f"A phone photo of a paper shop receipt lying on {surf}, {cam}. The receipt heading reads \"{shop}\" and near the bottom it says \"TOTAL {total}\". "
                              f"{near}The whole receipt is visible with some table around it, its four corners clearly in frame.")


def spent():
    p = f"{ROOT}/spend.jsonl"
    return sum(json.loads(l).get("cost", 0) for l in open(p)) if os.path.exists(p) else 0


def one(setting, i):
    prov, params = SETTINGS[setting]
    kind, words, prompt = make(i)
    out = f"{ROOT}/{setting}/a{i:04d}.{'jpg' if prov.startswith('google') else 'png'}"
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    body = {"prompt": prompt, "outputPath": out, **params}
    if prov.startswith("google"):
        body["aspectRatio"] = random.Random(i).choice(["4:3", "3:4", "3:2", "1:1"])
    with lock:
        if spent() + 0.08 > CAP:
            return
    r = subprocess.run(["curl", "-s", "-m", "240", "-X", "POST", f"{BASE}/{prov}", "-H", "Content-Type: application/json", "-d", json.dumps(body)], capture_output=True, text=True)
    try:
        j = json.loads(r.stdout)
    except Exception:  # noqa: BLE001
        j = {"raw": r.stdout[:300]}
    cost = j.get("cost")
    if isinstance(cost, dict):
        cost = cost.get("total") or cost.get("usd") or next(iter(cost.values()), 0)
    ok = os.path.exists(out)
    with lock, open(f"{ROOT}/spend.jsonl", "a") as f:
        f.write(json.dumps({"setting": setting, "i": i, "cost": float(cost or 0), "ok": ok, "kind": kind, "words": words, "prompt": prompt, "t": time.time(), "err": None if ok else str(j)[:300]}) + "\n")
    if ok:
        json.dump({"setting": setting, "kind": kind, "words": words, "prompt": prompt, "file": os.path.basename(out)}, open(out.rsplit(".", 1)[0] + ".json", "w"))


if __name__ == "__main__":
    s, n, start = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with ThreadPoolExecutor(4) as ex:
        for i in range(start, start + n):
            ex.submit(one, s, i)
