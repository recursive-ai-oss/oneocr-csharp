"""Display-only line recognizer training: CRNN + CTC on seven-segment / LCD / LED readout crops, resumable, selected on real photo slices.

Usage: uv run python -m train.display CONFIG.yaml [--until STEP]

The model reads only lines that the page reader finds inside display regions, so it is trained on display crops alone and carries no document
rule. What it needs from its data:
  * real crops (spelled by the datasets' own digit and point boxes), cut like the page reader and like a dataset window box, near-square ones included;
  * photographed synthetic lines and device-scene crops with exact truth from the generator;
  * crop-box jitter (vertical shift and scale, which also makes margins larger and the crop nearer to square), photometric and width jitter.
Models start from random weights or from our own display checkpoint (`init_from`); the loop, checkpoints and manifest follow `train.seg7`.
CRNN: Shi et al. 2015; CTC: Graves et al. 2006.

A source is {name, kind: lines|packs, dir, per_batch, [where: {field: value}], [balance: {cap, other_cap}], [aug: photo|none], [jitter: {...}]}.
`lines` = a directory of images/<id>.png + labels.jsonl (cut at their own size, scaled to the input height); `packs` = clean.u8 packs
(shards `<dir>-sNN` are expanded).
"""

from __future__ import annotations

import json
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data import charset as cs
from eval.display_lines import DevLines, evaluate_display
from models import build, macs_per_column
from train.data import LineSet, to_input
from train.family import MultiPackSet
from train.run import augment_real, lr_at, run_manifest, sha256_file

BASE = Path(__file__).resolve().parents[1]


class Source:
    """One data source: a way to draw `per_batch` lines for step `step` and collate them."""

    def __init__(self, spec: dict, charset: list[str], height: int):
        self.spec = spec
        self.name = spec["name"]
        self.per_batch = int(spec["per_batch"])
        self.aug = spec.get("aug", "photo")
        self.jitter = spec.get("jitter")
        root = Path(spec["dir"])
        if spec["kind"] == "lines":
            self.ds = LineSet(root, charset, height=height, drop_unknown=True)
            rows = self.ds.rows
            keep = [all(r.get(k) == v for k, v in spec.get("where", {}).items()) for r in rows]
            w = self.ds.balanced_weights(spec["balance"]["cap"], spec["balance"]["other_cap"]) if "balance" in spec else [1.0] * len(rows)
            self.weights = [wi if k else 0.0 for wi, k in zip(w, keep, strict=True)]
            self.labels_sha = sha256_file(root / "labels.jsonl")
            self.dirs = [root.name]
        else:
            dirs = sorted(d for d in root.parent.glob(f"{root.name}-s*") if (d / "labels.jsonl").exists())  # shards of the packed sets
            self.ds = MultiPackSet([(d, 1) for d in dirs], charset, visual=False, max_width=spec.get("max_width", 1200))
            assert all(r[1] == height for r in self.ds.rows[:1000]), f"{self.name}: pack height differs from the model's {height}"
            self.weights = None
            self.labels_sha = [p["labels_sha256"][:16] for p in self.ds.packs]
            self.dirs = [d.name for d in dirs]
        self.n = sum(1 for w in self.weights if w > 0) if self.weights else len(self.ds)

    def draw(self, rnd: random.Random) -> list[int]:
        if self.weights is None:
            return [rnd.randrange(len(self.ds)) for _ in range(self.per_batch)]
        return rnd.choices(range(len(self.ds)), weights=self.weights, k=self.per_batch)


def collate(parts: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    wmax = max(int(x.shape[3]) for x, _ in parts)
    xs, ws = [], []
    for x, w in parts:
        pad = wmax - x.shape[3]
        xs.append(torch.cat([x, x[..., -1:].expand(-1, -1, -1, pad)], 3) if pad else x)  # the padding is each line's own paper colour
        ws.append(w)
    return torch.cat(xs), torch.cat(ws)


def main() -> None:
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
    tc = cfg["train"]
    seed = cfg["seed"]
    charset_path = BASE / cfg["charset"]
    charset = cs.load(charset_path)
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    random.seed(seed)
    torch.manual_seed(seed)
    model_cfg = {**cfg["model"], "classes": len(charset)}
    model = build(model_cfg).to(dev)
    height = int(model_cfg.get("input_height", 32))
    params = sum(p.numel() for p in model.parameters())

    sources = [Source(s, charset, height) for s in cfg["sources"]]
    batch = sum(s.per_batch for s in sources)
    dev_sets = {k: DevLines(Path(v), charset, height) for k, v in cfg["dev"].items()}
    print(f"{params / 1e6:.2f}M parameters, batch {batch}, sources " + ", ".join(f"{s.name}={s.n}" for s in sources), flush=True)

    manifest = run_manifest(cfg, {}, charset_path)
    manifest["parameters"] = params
    manifest["macs_per_column"] = macs_per_column(model.config)
    manifest["data"] = {
        "sources": {s.name: {"dirs": s.dirs, "labels_sha256": s.labels_sha, "per_batch": s.per_batch, "provenance": s.spec["provenance"]} for s in sources},
        "dev": {k: sha256_file(Path(v) / "labels.jsonl") for k, v in cfg["dev"].items()},
    }
    if not (run_dir / "run_manifest.json").exists():
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    step, best = 0, float("inf")
    ckpt_path = run_dir / "ckpt-latest.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", float("inf"))
        print(f"resumed from step {step}", flush=True)
    elif cfg.get("init_from"):
        model.load_state_dict(torch.load(cfg["init_from"], map_location=dev, weights_only=False)["model"])

    log = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "config": model.config, "charset": charset,
                    "manifest": manifest}, tmp)  # fmt: skip
        tmp.replace(path)

    stop = tc["steps"] if until is None else min(until, tc["steps"])

    def producer(first: int, q: queue.Queue) -> None:
        for st in range(first, stop):
            rnd = random.Random(seed * 100003 + st)
            parts, targets, groups = [], [], []
            for s in sources:
                idx = s.draw(rnd)
                x, w = s.ds.batch(idx)
                parts.append((x, w))
                targets += [s.ds.targets[i] for i in idx]
                groups.append((s.aug, s.jitter, len(idx)))
            x, w = collate(parts)
            q.put((x.pin_memory(), w, targets, groups))

    q: queue.Queue = queue.Queue(maxsize=12)
    threading.Thread(target=producer, args=(step, q), daemon=True).start()
    t0, first = time.time(), step
    emit({"chunk_start": step, "until": stop, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": manifest["git_commit"]})
    run_loss, run_n = 0.0, 0
    while step < stop:
        gx, gw, gt, groups = q.get()
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed * 31 + step)
        gx = gx.to(dev, non_blocking=True)
        outs, ws, k = [], [], 0
        for aug, jitter, n in groups:  # photometric and crop-box jitter per source; the packed synthetic lines are already photographed
            xs, wss = gx[k : k + n], gw[k : k + n]
            if aug == "photo" or jitter:
                xs, wss = augment_real(xs, wss, gen, jitter)
            outs.append((xs.float(), wss))
            k += n
        x, widths = collate(outs)
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(to_input(x, dev), widths)
        lp = F.log_softmax(logits.float(), -1).transpose(0, 1)
        lens = torch.tensor([model.out_len(int(w)) for w in widths])
        tg = torch.tensor([c for t in gt for c in t], dtype=torch.long)
        tl = torch.tensor([len(t) for t in gt])
        loss = F.ctc_loss(lp, tg, lens, tl, blank=0, reduction="sum", zero_infinity=True) / len(gt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        run_loss += float(loss)
        run_n += 1
        if step % tc["log_every"] == 0:
            emit({"step": step, "loss": round(run_loss / run_n, 4), "lr": round(lr, 7), "s_per_step": round((time.time() - t0) / max(1, step - first), 3)})
            run_loss, run_n = 0.0, 0
        if step % tc["eval_every"] == 0 or step == stop:
            ev = {k: evaluate_display(model, charset, d, dev) for k, d in dev_sets.items()}
            w = tc["select"]
            score = sum(w[k] * ev[k]["cer"] for k in w) / sum(w.values())
            miss = [1.0 - (ev[k]["dot_exact"] or 0.0) for k in tc.get("point_sets", [])]
            if miss:
                score += tc.get("point_weight", 0.1) * sum(miss) / len(miss)
            score += tc.get("empty_weight", 0.0) * sum(ev[k]["empty"] for k in tc.get("empty_sets", [])) / max(1, sum(ev[k]["lines"] for k in tc.get("empty_sets", [])))
            emit({"step": step, "score": round(score, 5), "dev": {k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in r.items() if m != "by_src"} for k, r in ev.items()}})
            if score < best:
                best = score
                save(run_dir / "best.pt")
        if step % tc["ckpt_every"] == 0 or step == stop:
            save(ckpt_path)
    if step < tc["steps"]:
        emit({"chunk_end": step, "elapsed_s": round(time.time() - t0, 1)})
        return
    save(run_dir / "final.pt")
    emit({"final": {"step": step, "train_seconds": round(time.time() - t0, 1)}})


if __name__ == "__main__":
    main()
