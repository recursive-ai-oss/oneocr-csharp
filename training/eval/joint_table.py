"""Line-level table of recognizer checkpoints: CER and exact-line rate on every validation set of a config plus extra line crops, and CPU latency.

    uv run python -m eval.joint_table CONFIG.yaml --model NAME=CKPT[@HEIGHT] [--model ...] [--crops NAME=DIR ...] [--limit 3000] [--out table.json]
    uv run python -m eval.joint_table --latency --model NAME=CKPT[@HEIGHT] ...

Sets are those the trainer scores (`val` and `extra_val`), read at each model's input height (`@HEIGHT` forces one, e.g. the 32 px starting model
read at 48). Crop sets (`--crops`, from eval.seg7_crops) are evaluation only. Nothing here selects a checkpoint. Latency is a single torch CPU
thread (a proxy for the C# kernels, not their speed) on one line of the same text: 32x1000 for a 32 px model, 48x1500 for a 48 px one.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import yaml

from data import charset as cs
from eval.lines import evaluate
from export.container import read_container
from models import build, load_folded
from train.data import LineSet, ShardedPackSet

BASE = Path(__file__).resolve().parents[1]


def load(spec: str):
    name, rest = spec.split("=", 1)
    path, _, h = rest.partition("@")
    if path.endswith(".onm"):  # a container: the folded graph on its fp16-rounded tensors, as the C# side reads it
        manifest, tensors = read_container(path)
        m = load_folded(manifest["config"], {k: torch.from_numpy(v) for k, v in tensors.items()})
        return name, m, manifest["charset"], int(manifest["config"].get("input_height", 32))
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    if h:
        cfg["input_height"] = int(h)
    m = build(cfg)
    m.load_state_dict(ck["model"])
    return name, m, ck["charset"], int(cfg.get("input_height", 32))


def latency(m, h: int, reps: int = 15) -> float:
    torch.set_num_threads(1)
    m = m.cpu().eval()
    w = round(1000 * h / 32)
    x, widths = torch.randn(1, 1, h, w), torch.tensor([w])
    with torch.no_grad():
        for _ in range(3):
            m(x, widths)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            m(x, widths)
            ts.append(time.perf_counter() - t)
    return 1000 * statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--crops", action="append", default=[])
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    models = [load(s) for s in a.model]
    if a.latency:
        res = {n: round(latency(m, h), 1) for n, m, _, h in models}
        print(json.dumps({"latency_ms_1thread": res}))
        return
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a.config).read_text(encoding="utf-8")))))
    charset = cs.load(BASE / cfg["charset"])
    sets: dict[str, tuple[str, bool]] = {"val": (str(Path(cfg["data_dir"]) / "val"), False)}
    for k, v in cfg.get("extra_val", {}).items():
        sets[k] = (v, "*" in v)
    for c in a.crops:
        n, d = c.split("=", 1)
        sets[n] = (d, False)
    dev = "cuda"
    table: dict[str, dict] = {}
    cache: dict[tuple[str, int], object] = {}
    for name, m, ck_charset, h in models:
        assert ck_charset == charset
        m = m.to(dev)
        for sn, (path, sharded) in sets.items():
            key = (sn, h)
            if key not in cache:
                cache[key] = ShardedPackSet(sorted(Path(path).parent.glob(Path(path).name)), charset, height=h) if sharded else LineSet(Path(path), charset, height=h)
            r = evaluate(m, cache[key], charset, dev, limit=a.limit)
            table.setdefault(sn, {})[name] = {"cer": round(100 * r["cer"], 3), "exact": round(100 * r["line_acc"], 2), "n": r["lines"]}
        m.cpu()
    names = [n for n, *_ in models]
    print("| set | n | " + " | ".join(f"{n} CER/exact %" for n in names) + " |")
    print("|---|---|" + "---|" * len(names))
    for sn, row in table.items():
        print(f"| {sn} | {next(iter(row.values()))['n']} | " + " | ".join(f"{row[n]['cer']:.2f} / {row[n]['exact']:.1f}" for n in names) + " |")
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
