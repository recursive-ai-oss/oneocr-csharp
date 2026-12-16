"""Trains crnn-v0 on rendered line crops with CTC. Resumable; appends metrics to a log; writes a run manifest.

Usage: uv run python -m train.run CONFIG.yaml [--until STEP]

--steps N shortens the schedule (probes), --run-dir DIR moves the run, --accum N splits each step into N micro-batches.
--until stops the process at that step after writing the resumable checkpoint, so a long schedule runs as chunks of a
few hours: start the same command again and it continues from `ckpt-latest.pt` (weights, optimizer, step, best validation
CER). Nothing else is state: the learning rate is a function of the step, the batch order of the seed and epoch, and the
degradation draws of the seed and step, so a resumed run sees the same batches as an uninterrupted one.

Training lines are the clean packs of the line set (DATA_DIR/clean/train); every step degrades a fresh batch on the GPU
(degrade/gpu.py, training ranges), seeded from the run seed and the step so a resumed run draws the same batches.
Validation and held-out sets are the materialised crops (degrade/materialize.py). Any architecture in `models`.

Paths in the config may use environment variables (e.g. ${ONEOCR_HOME}) so worker locations stay out of the repo.
CRNN: Shi et al. 2015. SVTR: Du et al. 2022. CTC: Graves et al. 2006.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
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
from degrade.gpu import degrade
from eval.lines import evaluate
from models import build, default_config, macs_per_column
from train.adaptive import Adaptive
from train.data import LineSet, PackSet, ShardedPackSet, to_input

BASE = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_manifest(cfg: dict, data_dirs: dict[str, Path], charset_path: Path) -> dict:
    return {
        "config": cfg,
        "seed": cfg["seed"],
        "git_commit": os.environ.get("ONEOCR_GIT_COMMIT", "unknown"),
        "charset_sha256": sha256_file(charset_path),
        "data": {
            k: {"labels_sha256": sha256_file(d / "labels.jsonl"), "label_provenance": "exact-truth synthetic"} for k, d in data_dirs.items()
        },
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def shift_rows(f: torch.Tensor, dy: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """f [B,1,H,W] floats: each image moved down by dy rows and scaled vertically by `scale` about its centre, edge rows repeated (the paper
    colour at the crop's edge), as a crop box that sits a few pixels higher, lower, taller or shorter would show the line."""
    b, _, h, w = f.shape
    mid = (h - 1) / 2
    ys = torch.arange(h, device=f.device).float().view(1, h, 1)
    src = (ys - dy.view(b, 1, 1) - mid) / scale.view(b, 1, 1) + mid
    gx = torch.linspace(-1, 1, w, device=f.device).view(1, 1, w).expand(b, h, w)
    grid = torch.stack([gx, (src.expand(b, h, w) + 0.5) / h * 2 - 1], -1)
    return torch.nn.functional.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=False)


def augment_real(
    x: torch.Tensor, widths: torch.Tensor, g: torch.Generator, jitter: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Light photometric and width jitter for real crops (uint8 [B,1,32,W], paper-padded): contrast and brightness, gamma, a little
    blur and noise, width scaled by 0.85-1.15. Real crops are the scarcest data, so they are seen many times with small changes."""
    dev = x.device
    b = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b, generator=g, device=dev)  # noqa: E731
    f = x.float() / 255.0
    if jitter:  # crop-box jitter: dy rows up or down (of the 32), vertical scale, drawn for a share `p` of the crops
        on = (torch.rand(b, generator=g, device=dev) < jitter["p"]).float()
        lo, hi = jitter.get("scale", [1.0, 1.0])
        f = shift_rows(f, u(-jitter["dy"], jitter["dy"]) * on, 1 + (u(lo, hi) - 1) * on)
    f = f ** u(0.75, 1.35).view(b, 1, 1, 1)
    f = (f - 0.5) * u(0.7, 1.1).view(b, 1, 1, 1) + 0.5 + u(-0.08, 0.08).view(b, 1, 1, 1)
    sig = u(0.3, 0.9) * (torch.rand(b, generator=g, device=dev) < 0.3)
    k = torch.arange(-2, 3, device=dev).float().view(1, -1)
    w = torch.exp(-(k**2) / (2 * sig.clamp(min=1e-3).view(-1, 1) ** 2))
    w = torch.where(sig.view(-1, 1) > 0, w / w.sum(1, keepdim=True), (k == 0).float())
    f = torch.nn.functional.conv2d(torch.nn.functional.pad(f, (2, 2, 0, 0), mode="replicate").transpose(0, 1), w.view(b, 1, 1, 5), groups=b)
    f = f.transpose(0, 1)
    f = f + torch.randn(f.shape, generator=g, device=dev) * u(0.0, 0.03).view(b, 1, 1, 1)
    f = f.clamp(0, 1) * 255.0
    outs, ws = [], []
    scale = u(0.85, 1.15).tolist()  # one transfer for the batch: a per-sample .item() on the GPU stalls the stream 140 times a step
    wl = widths.tolist()
    for i in range(b):
        wi = int(wl[i])
        nw = max(4, int(round(wi * scale[i])))
        outs.append(torch.nn.functional.interpolate(f[i : i + 1, :, :, :wi], size=(f.shape[2], nw), mode="bilinear", align_corners=False))
        ws.append(nw)
    return pad_group(outs, ws)


def pad_group(imgs: list[torch.Tensor], widths: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stacks [1,1,H,w] images to a common width, repeating each image's last column (paper) as padding."""
    wmax = max(widths)
    pad = torch.nn.functional.pad
    out = torch.stack([pad(im[0], (0, wmax - w), mode="replicate") if w < wmax else im[0] for im, w in zip(imgs, widths, strict=True)])
    return out, torch.tensor(widths)


def lr_at(step: int, tc: dict) -> float:
    if step < tc["warmup"]:
        return tc["lr"] * (step + 1) / tc["warmup"]
    p = (step - tc["warmup"]) / max(1, tc["steps"] - tc["warmup"])
    return tc["lr"] * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))


def main() -> None:
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
    if "--steps" in sys.argv:  # a short schedule for probes: the cosine runs over this many steps
        cfg["train"]["steps"] = int(sys.argv[sys.argv.index("--steps") + 1])
    if "--accum" in sys.argv:  # micro-batches per step: memory only, the step is the same batch
        cfg["train"]["accum"] = int(sys.argv[sys.argv.index("--accum") + 1])
    if "--run-dir" in sys.argv:
        cfg["run_dir"] = sys.argv[sys.argv.index("--run-dir") + 1]
    tc = cfg["train"]
    seed = cfg["seed"]
    charset_path = BASE / cfg["charset"]
    charset = cs.load(charset_path)
    data_root = Path(cfg["data_dir"])
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    random.seed(seed)
    torch.manual_seed(seed)
    if tc.get("deterministic"):  # bit-reproducible kernels, slower; used to check that resuming is exact
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model_cfg = cfg.get("model") or default_config(cfg["arch"], len(charset))
    assert model_cfg["classes"] == len(charset)
    # `input_height: 48` reads every source at 48 px: the model takes taller crops (the conv stack still ends at height 1), the GPU degradation writes 48 px
    # crops, and crops cut at another height are resized to it. Pack and packed sources keep their rendered height until resized here.
    H = int(cfg.get("input_height", 32))
    if H != 32:
        model_cfg = {**model_cfg, "input_height": H}
    model = build(model_cfg).to(dev)
    params = sum(p.numel() for p in model.parameters())

    sets = {"train": PackSet(data_root / "clean" / "train", charset), "val": LineSet(data_root / "val", charset, height=H),
            "eval": LineSet(data_root / "eval", charset, height=H)}  # fmt: skip
    side = yaml.safe_load((BASE / cfg["line_set"]).read_text(encoding="utf-8"))["gpu_degrade"]["train"]
    for k, v in cfg.get(
        "main_override", {}
    ).items():  # e.g. the reader's resampling on the production mix: {p: {resample: 0.3}, ranges: {...}}
        side = {**side, k: {**side.get(k, {}), **v}}
    if H != 32:
        side = {**side, "out_h": H}
    # extra training sources mixed into every batch (fine-tune stages): a clean pack degraded on the GPU with its own side of a line-set
    # config (kind pack), or real crops already at model height (kind crops); extra validation sets are scored next to `val`
    sources = []
    cfg["sources"] = [s for s in cfg.get("sources", []) if s.get("enabled", True)]  # a source can sit in the config switched off
    for sc in cfg["sources"]:
        if sc["kind"] == "pack":
            ds = PackSet(Path(sc["dir"]), charset)
            sd = yaml.safe_load((BASE / sc["line_set"]).read_text(encoding="utf-8"))["gpu_degrade"][sc["side"]]
            for k, v in sc.get("degrade_override", {}).items():  # e.g. {jitter: {p: 0.5, dy: 6}} on top of the line set's side
                sd = {**sd, k: {**sd.get(k, {}), **v}}
            if H != 32:
                sd = {**sd, "out_h": H}
        elif sc["kind"] == "packed":  # lines already at the input height and already photographed (display scenes): shards read as they are
            ds, sd = ShardedPackSet(sorted(Path(sc["dir"]).glob(sc.get("glob", "*"))), charset, height=H), None
        else:
            ds, sd = LineSet(Path(sc["dir"]), charset, height=sc.get("height", H)), None
        sources.append((sc, ds, sd))
    adaptive = None
    for sc, ds, sd in sources:
        if sc.get("adaptive"):  # the targeted-error stream: weighted draws from this pack, degradation bins from the measured errors
            stream = PackSet(Path(sc["adaptive"]["stream_dir"]), charset)
            adaptive = Adaptive(ds, stream, charset, sc["adaptive"], sd, seed, run_dir)
            adaptive_src = sc["name"]
    def shards(v: str) -> list[Path]:  # "dir/lines-s*" names packed shards (display scene lines), a plain path is a PNG line set
        return sorted(Path(v).parent.glob(Path(v).name)) if "*" in v else []

    extra_val = {k: ShardedPackSet(shards(v), charset, height=H) if "*" in v else LineSet(Path(v), charset, height=cfg.get("extra_val_height", {}).get(k, H)) for k, v in cfg.get("extra_val", {}).items()}
    n_extra = sum(sc["per_batch"] for sc, _, _ in sources)
    main_batch = tc["batch"] - n_extra
    gen = torch.Generator(device=dev)
    dirs = {"train": data_root / "clean" / "train", "val": data_root / "val", "eval": data_root / "eval"}
    manifest = run_manifest(cfg, dirs, charset_path)
    manifest["parameters"] = params
    def labels_hash(sc: dict) -> str:  # a sharded source hashes its shards' label files in order
        if sc["kind"] != "packed":
            return sha256_file(Path(sc["dir"]) / "labels.jsonl")
        return hashlib.sha256("".join(sha256_file(d / "labels.jsonl") for d in sorted(Path(sc["dir"]).glob(sc.get("glob", "*")))).encode()).hexdigest()

    manifest["sources"] = [{"name": sc["name"], "kind": sc["kind"], "per_batch": sc["per_batch"], "label_provenance": sc["provenance"],
                            "labels_sha256": labels_hash(sc)} for sc, _, _ in sources]  # fmt: skip
    manifest["extra_val"] = {k: hashlib.sha256("".join(sha256_file(d / "labels.jsonl") for d in shards(v)).encode()).hexdigest() if "*" in v
                             else sha256_file(Path(v) / "labels.jsonl") for k, v in cfg.get("extra_val", {}).items()}  # fmt: skip
    manifest["macs_per_column"] = macs_per_column(model.config)
    if not (run_dir / "run_manifest.json").exists():
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    step = 0
    best = float("inf")
    ckpt_path = run_dir / "ckpt-latest.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        best = ck.get("best", float("inf"))
        print(f"resumed from step {step}", flush=True)

    if step == 0 and cfg.get("init_from"):  # a second stage starts from an earlier checkpoint's weights (optimizer and schedule are fresh)
        model.load_state_dict(torch.load(cfg["init_from"], map_location=dev, weights_only=False)["model"])
        print(f"initialised from {cfg['init_from']}", flush=True)

    # distillation: a frozen teacher (the production recognizer, same architecture and input height) holds the student's per-frame
    # output distribution on the lines of every source not marked `distill: false` (display lines are the new behaviour, not held)
    teacher = None
    if tc.get("distill"):
        tck = torch.load(tc["distill"]["teacher"], map_location=dev, weights_only=False)
        assert tck["config"].get("input_height", 32) == model_cfg.get("input_height", 32) and tck["charset"] == charset
        teacher = build(tck["config"]).to(dev)
        teacher.load_state_dict(tck["model"])
        teacher.eval().requires_grad_(False)
        distill_w = float(tc["distill"].get("weight", 1.0))
    src_distill = {0: True} | {si: sc.get("distill", True) for si, (sc, _, _) in enumerate(sources, 1)}

    train = sets["train"]
    steps_per_epoch = math.ceil(len(train) / main_batch)
    log = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    def save(path: Path) -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "config": model_cfg, "charset": charset, "manifest": manifest}, path)  # fmt: skip

    if extra_val:  # starting model's CER on every validation set: the unit the selection score is measured in
        if step == 0:
            tc["val_baseline"] = {"val": evaluate(model, sets["val"], charset, dev, limit=1500)["cer"]} | {
                k: evaluate(model, d, charset, dev, limit=3000)["cer"] for k, d in extra_val.items()}  # fmt: skip
            tc["val_baseline_wer"] = {k: evaluate(model, d, charset, dev, limit=3000)["wer"] for k, d in extra_val.items()}
            # share of lines with a decimal point that are read exactly, on the sets named in `point_sets`
            tc["val_baseline_dot"] = {k: evaluate(model, extra_val[k], charset, dev, limit=3000)["dot_exact"] or 0.0 for k in tc.get("point_sets", [])}
            emit({"baseline": tc["val_baseline"], "baseline_wer": tc["val_baseline_wer"], "baseline_dot": tc["val_baseline_dot"]})
        else:
            lines = (run_dir / "metrics.jsonl").read_text().splitlines()
            first = next(json.loads(ln) for ln in lines if '"baseline"' in ln)
            tc["val_baseline"], tc["val_baseline_wer"] = first["baseline"], first.get("baseline_wer", {})
            tc["val_baseline_dot"] = first.get("baseline_dot", {})

    balanced = {si: ds.balanced_weights(sc["balance"]["cap"], sc["balance"]["other_cap"]) for si, (sc, ds, _) in enumerate(sources, 1) if sc.get("balance")}

    def producer(first: int, q: queue.Queue) -> None:
        """Builds batches on a background thread so the GPU is not waiting for numpy."""
        cached_epoch, batches = -1, []
        for st in range(first, tc["steps"] if until is None else min(until, tc["steps"])):
            epoch, i = divmod(st, steps_per_epoch)
            if epoch != cached_epoch:
                cached_epoch, batches = epoch, train.epoch_batches(main_batch, random.Random(seed * 100003 + epoch))
            idx = batches[i]
            x, widths = train.batch(idx)
            groups = [(0, x.pin_memory(), widths, [train.targets[k] for k in idx])]
            srng = random.Random(seed * 7919 + st)
            for si, (sc, ds, _) in enumerate(sources, 1):
                if adaptive is not None and sc["name"] == adaptive_src:
                    sidx = adaptive.sample(st, sc["per_batch"])
                elif si in balanced:
                    sidx = srng.choices(range(len(ds)), balanced[si], k=sc["per_batch"])
                else:
                    sidx = [srng.randrange(len(ds)) for _ in range(sc["per_batch"])]
                sx, sw = ds.batch(sidx)
                groups.append((si, sx.pin_memory(), sw, [ds.targets[k] for k in sidx]))
            q.put(groups)

    if adaptive is not None:  # weights versions are files next to the checkpoint; the producer needs the current one before it starts
        for v in (step // adaptive.every - 1, step // adaptive.every):
            if v >= 0:
                adaptive.load(v)
        if step % adaptive.every and (step // adaptive.every) not in adaptive.versions:
            raise SystemExit(f"adapt-v{step // adaptive.every:03d}.json is missing next to the checkpoint")

    q: queue.Queue = queue.Queue(maxsize=24)
    threading.Thread(target=producer, args=(step, q), daemon=True).start()

    t0 = time.time()
    stop = tc["steps"] if until is None else min(until, tc["steps"])
    emit({"chunk_start": step, "until": stop, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": manifest["git_commit"]})
    run_loss, run_n = 0.0, 0
    while step < stop:
        if adaptive is not None and step % adaptive.every == 0 and (step // adaptive.every) not in adaptive.versions:
            v = step // adaptive.every
            if not adaptive.load(v):
                prev = adaptive.versions[v - 1] if v - 1 in adaptive.versions else adaptive.initial()
                state, report = adaptive.measure(model, v, dev, prev)
                adaptive.publish(v, state)
                emit({"adapt": report})
        groups = q.get()
        gen.manual_seed(seed * 1_000_003 + step)
        imgs, ws, tl, dflag = [], [], [], []
        for si, gx, gw, gt in groups:
            gx, gw = gx.to(dev, non_blocking=True), gw.to(dev)
            if si == 0:
                gx, gw, _ = degrade(gx, gw, side, gen)
            elif sources[si - 1][2] is not None:
                sd = sources[si - 1][2]
                if adaptive is not None and sources[si - 1][0]["name"] == adaptive_src:
                    sd = {**sd, "_bins": adaptive.bins_for(step // adaptive.every)}
                gx, gw, _ = degrade(gx, gw, sd, gen)
            elif sources[si - 1][0].get("augment", True):
                gx, gw = augment_real(gx, gw, gen, sources[si - 1][0].get("jitter"))
            gl = gw.tolist()
            for k in range(gx.shape[0]):
                imgs.append(gx[k : k + 1, :, :, : int(gl[k])].float())
                ws.append(int(gl[k]))
            tl += gt
            dflag += [src_distill[si]] * gx.shape[0]
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        model.train()
        if tc.get("freeze_bn"):  # a model started from a container has its batch norms folded away (identity statistics): keep them fixed
            for mod in model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()
        opt.zero_grad(set_to_none=True)
        # `accum` > 1 splits the batch into that many micro-batches whose gradients add up, for models whose activations do not fit at the
        # full batch (the loss is a per-line mean, so each micro-batch is weighted by its share of the lines)
        accum = int(tc.get("accum", 1))
        cut = [round(len(imgs) * k / accum) for k in range(accum + 1)]
        loss_sum = 0.0
        for m in range(accum):
            mi, mw, mt = imgs[cut[m] : cut[m + 1]], ws[cut[m] : cut[m + 1]], tl[cut[m] : cut[m + 1]]
            x, widths = pad_group(mi, mw)
            x = x.round().clamp(0, 255)
            tgt = torch.tensor([t for ts in mt for t in ts])
            tlen = torch.tensor([len(ts) for ts in mt])
            ilen = torch.tensor([model.out_len(int(w)) for w in widths])
            x = to_input(x, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, widths)
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            if tc.get("deterministic"):  # the CUDA CTC backward uses atomic adds, whose order varies from run to run; the CPU one is exact
                loss = F.ctc_loss(lp.cpu(), tgt, ilen, tlen, blank=0, reduction="mean", zero_infinity=True).to(dev)
            else:
                loss = F.ctc_loss(lp, tgt, ilen, tlen, blank=0, reduction="mean", zero_infinity=True)
            share = len(mi) / len(imgs)
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tlog = teacher(x, widths)
                lp_t = tlog.float().log_softmax(-1)
                lp_s = lp.transpose(0, 1)
                kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)  # [B, T]: KL(teacher || student) per frame
                valid = torch.arange(kl.shape[1], device=dev)[None, :] < ilen.to(dev)[:, None]
                valid &= torch.tensor(dflag[cut[m] : cut[m + 1]], device=dev)[:, None]
                loss = loss + distill_w * (kl * valid).sum() / valid.sum().clamp(min=1)
            (loss * share).backward()
            loss_sum += loss.item() * share
        loss = torch.tensor(loss_sum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        run_loss += loss.item()
        run_n += 1
        if step % tc["log_every"] == 0:
            emit({"step": step, "loss": run_loss / run_n, "lr": lr_at(step, tc), "elapsed_s": round(time.time() - t0, 1)})
            run_loss, run_n = 0.0, 0
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            v = evaluate(model, sets["val"], charset, dev, limit=1500)
            ev = {k: evaluate(model, d, charset, dev, limit=3000) for k, d in extra_val.items()}
            emit({"step": step, "val": v, "extra_val": ev, "eval_heldout": evaluate(model, sets["eval"], charset, dev, limit=1500)})
            score = v["cer"]
            # fine-tune: mean CER relative to the starting model on each validation set, plus a penalty for the line set getting worse
            if ev:
                base = tc["val_baseline"]
                # val_weights: optional per-set weight (default 1) so the sets a fine-tune is aimed at count for more
                w = tc.get("val_weights", {})
                score = (v["cer"] / base["val"] + sum(w.get(k, 1.0) * r["cer"] / base[k] for k, r in ev.items())) / (
                    1 + sum(w.get(k, 1.0) for k in ev)
                )
                score += tc.get("val_penalty", 3.0) * max(0.0, v["cer"] / base["val"] - 1.0)
                # point-exact term: the share of decimal-point lines that are still misread, relative to the starting model's, averaged over
                # `point_sets` and weighted by `point_weight`, so a checkpoint that reads points beats one that only lowers CER
                if tc.get("point_sets"):
                    miss = [(1.0 - (ev[k]["dot_exact"] or 0.0)) / max(1.0 - tc["val_baseline_dot"][k], 0.05) for k in tc["point_sets"]]
                    score += tc.get("point_weight", 0.2) * sum(miss) / len(miss)
                # hard guard: a named set more than `tol` worse than the starting model cannot give the best checkpoint
                cur = {"val": v["cer"]} | {k: r["cer"] for k, r in ev.items()}
                # word-level guard (space errors show up as word errors): a set whose WER rises above the starting model's by more
                # than `tol` (relative) cannot give the best checkpoint
                for name, tol in tc.get("guard_wer", {}).items():
                    score += 100.0 * max(0.0, ev[name]["wer"] / tc["val_baseline_wer"][name] - 1.0 - tol)
                for name, tol in tc.get("guard", {}).items():
                    score += 100.0 * max(0.0, cur[name] / base[name] - 1.0 - tol)
            if score < best:  # the best checkpoint is picked on validation sets, never on the held-out or page evaluation sets
                best = score
                save(run_dir / "best.pt")
        if step % tc["ckpt_every"] == 0 or step == stop:
            save(ckpt_path)
    if step < tc["steps"]:
        emit({"chunk_end": step, "elapsed_s": round(time.time() - t0, 1)})
        return
    save(run_dir / "final.pt")
    final = {"step": step, "val": evaluate(model, sets["val"], charset, dev),
             "eval_heldout": evaluate(model, sets["eval"], charset, dev), "train_seconds": round(time.time() - t0, 1)}  # fmt: skip
    emit({"final": final})
    (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
