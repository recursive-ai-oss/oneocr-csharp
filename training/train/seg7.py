"""Seven-segment display recognizer training: CRNN + CTC on exact-truth display line packs, resumable, selected on held-out-style dev lines.

Usage: uv run python -m train.seg7 CONFIG.yaml [--until STEP]

The loop is `train.family`'s (seeded batches, bf16 autocast, checkpoints every N steps, metrics appended to a log) with the changes displays need:
  * the packs already carry their own appearance (LCD / LED / VFD looks, glare, blur, JPEG: gen/seg7.py), so the line degradation of the text
    recognizers is not applied; a light on-GPU augmentation (gain, offset, gamma, noise, width stretch, rare polarity flip) varies every pass,
  * model selection is on materialised dev lines of held-out display styles and words (`gen.seg7 devlines`), never on the dev panels.
Models are randomly initialised; the only labels are the exact-truth packs named in the config. CRNN: Shi et al. 2015; CTC: Graves et al. 2006.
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
from eval.ms_lines import DevSet, evaluate_dev
from models import build, macs_per_column
from train.data import to_input
from train.family import MultiPackSet, expand_pack_dirs
from train.run import lr_at, pad_group, run_manifest, sha256_file

BASE = Path(__file__).resolve().parents[1]


def augment(im: torch.Tensor, rnd: random.Random) -> torch.Tensor:
    """One line [1, 1, H, W] float 0..255: contrast/offset/gamma, noise, width stretch, rare polarity flip."""
    if rnd.random() < 0.08:
        im = 255.0 - im
    if rnd.random() < 0.6:
        a, b = rnd.uniform(0.55, 1.15), rnd.uniform(-25, 25)
        mid = float(im.mean())
        im = (im - mid) * a + mid + b
    if rnd.random() < 0.3:
        g = rnd.uniform(0.7, 1.5)
        im = 255.0 * (im.clamp(0, 255) / 255.0) ** g
    if rnd.random() < 0.4:
        im = im + torch.randn_like(im) * rnd.uniform(1.0, 7.0)
    if rnd.random() < 0.4:
        w = max(8, round(im.shape[3] * rnd.uniform(0.85, 1.18)))
        im = F.interpolate(im, size=(im.shape[2], w), mode="bilinear", align_corners=False)
    return im.clamp(0, 255)


def main() -> None:
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
    tc, dc = cfg["train"], cfg["data"]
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
    params = sum(p.numel() for p in model.parameters())
    height = int(model_cfg.get("input_height", 32))
    root = Path(dc["root"])
    dirs = [(d, int(dc.get("repeat", {}).get(name, 1))) for name in dc["train_sets"] for d in expand_pack_dirs(root, name)]
    train = MultiPackSet(dirs, charset, visual=False, max_width=dc.get("max_width"))
    dev_sets = {name: DevSet(Path(p), charset, height) for name, p in dc["dev"].items()}
    for d in dev_sets.values():
        d.texts = d.logical
    print(f"{len(train)} training lines ({train.dropped} dropped), {params / 1e6:.2f}M parameters, dev {sum(len(d) for d in dev_sets.values())}", flush=True)

    batch = tc["batch"]
    steps_per_epoch = math.ceil(len(train) / batch)
    manifest = run_manifest(cfg, {}, charset_path)
    manifest["parameters"] = params
    manifest["macs_per_column"] = macs_per_column(model.config)
    manifest["data"] = {"packs": train.packs, "label_provenance": "exact-truth procedural segment-display renderer (gen.seg7), no fonts, models or datasets",
                        "dev": {k: sha256_file(Path(p) / "labels.jsonl") for k, p in dc["dev"].items()}}  # fmt: skip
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
        cached_epoch, batches = -1, []
        for st in range(first, stop):
            epoch, i = divmod(st, steps_per_epoch)
            if epoch != cached_epoch:
                cached_epoch, batches = epoch, train.epoch_batches(batch, random.Random(seed * 100003 + epoch))
            idx = batches[i]
            x, widths = train.batch(idx)
            q.put((x.pin_memory(), widths, [train.targets[k] for k in idx]))

    q: queue.Queue = queue.Queue(maxsize=16)
    threading.Thread(target=producer, args=(step, q), daemon=True).start()
    t0 = time.time()
    emit({"chunk_start": step, "until": stop, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": manifest["git_commit"]})
    run_loss, run_n = 0.0, 0
    while step < stop:
        gx, gw, gt = q.get()
        rnd = random.Random(seed * 31 + step)
        gx = gx.to(dev, non_blocking=True)
        gl = gw.tolist()
        imgs, ws = [], []
        for k in range(gx.shape[0]):
            im = gx[k : k + 1, :, :, : int(gl[k])].float()
            if im.shape[2] != height:
                nw = max(8, round(im.shape[3] * height / im.shape[2]))
                im = F.interpolate(im, size=(height, nw), mode="bicubic", antialias=True, align_corners=False)
            im = augment(im, rnd)
            imgs.append(im)
            ws.append(int(im.shape[3]))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        model.train()
        opt.zero_grad(set_to_none=True)
        x, widths = pad_group(imgs, ws)
        x = to_input(x.round().clamp(0, 255), dev)
        tgt = torch.tensor([t for ts in gt for t in ts])
        tlen = torch.tensor([len(ts) for ts in gt])
        ilen = torch.tensor([model.out_len(int(w)) for w in widths])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, widths)
        lp = logits.float().log_softmax(-1).transpose(0, 1)
        loss = F.ctc_loss(lp, tgt, ilen, tlen, blank=0, reduction="mean", zero_infinity=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        run_loss += loss.item()
        run_n += 1
        if step % tc["log_every"] == 0:
            emit({"step": step, "loss": run_loss / run_n, "lr": lr_at(step, tc), "elapsed_s": round(time.time() - t0, 1)})
            run_loss, run_n = 0.0, 0
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            res = {k: evaluate_dev(model, d, charset, dev, limit=tc.get("eval_lines", 2000)) for k, d in dev_sets.items()}
            score = float(np.mean([r["cer"] for r in res.values()]))
            emit({"step": step, "dev": {k: round(v["cer"], 5) for k, v in res.items()}, "dev_cer": score})
            if score < best:  # selected on dev lines only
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
