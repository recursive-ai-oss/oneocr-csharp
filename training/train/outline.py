"""Trains the document outline network (models/outline.py) on synthetic scenes from gen/outline_scene.py.

    uv run python -m train.outline --config configs/outline-v1.yaml            # train, resumable from the latest checkpoint
    uv run python -m train.outline --config configs/outline-v1.yaml --eval-only

Config keys: run_dir, train_data, val_data (directories written by `gen.outline_scene make`), extra_data (optional list of more
directories, same format), val_limit (optional), extra_val (name: directory, evaluated and logged next to val;
the real-photo dev slice `real_dev` also enters the selection score at weight `real_weight`), model, steps, batch, lr, weight_decay, warmup, seed, eval_every, ckpt_every. Paths may use $ENV_VARS.

Augmentation runs on the GPU and moves the corner truth with the pixels: the 8 flips and quarter turns, a small affine (scale,
rotation, shift), brightness / contrast / gamma / colour gain and noise. Selection is on the held-out synthetic val set: the
checkpoint with the best fraction of pictures whose worst corner lies within 2 % of the picture diagonal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from models.outline import DocOutline, corner_error, count_macs, count_params, extract, loss_fn, make_targets


def path(s: str) -> Path:
    return Path(os.path.expandvars(s)).expanduser()


def load_set(d: str | Path, planes: bool | str = False):
    """(images, corners, presence, meta, sizes), plus with `planes` the extra input planes `planes.npy` [N, K, S, S] uint8 written beside the
    images by the library's plane dumper (the same code the runtime uses, so training sees exactly the runtime's inputs)."""
    d = path(str(d))
    imgs = np.load(d / "images.npy", mmap_mode="r")
    cors = np.load(d / "corners.npy")
    meta = [json.loads(line) for line in open(d / "meta.jsonl")]
    pres = np.array([m["presence"] for m in meta], dtype=np.float32)
    wh = np.array([m["size"] for m in meta], dtype=np.int64)
    if planes == "dump":  # planes come from the library dumper; images.npy is not used for the input
        return imgs, cors, pres, meta, wh, load_dump(d)
    if planes:
        return imgs, cors, pres, meta, wh, np.load(d / "planes.npy", mmap_mode="r")
    return imgs, cors, pres, meta, wh


PLANE_GROUPS = {"rgb": [0, 1, 2], "pale": [3, 4, 5, 6, 7, 8], "hough": [9]}  # channel indices in the library's 10-plane dump (input contract 1)


def plane_channels(planes: list[str]) -> list[int]:
    return [c for g in ("rgb", "pale", "hough") if g in planes for c in PLANE_GROUPS[g]]


def dump_dir(d: str | Path) -> Path:
    """Where the library's plane dumper wrote the canvas planes of a stored set: `$ONEOCR_HOME/u206/planes/<set>-c320`, set = `<parent>-<name>` for rf4."""
    d = path(str(d))
    name = f"{d.parent.name}-{d.name}" if d.parent.name == "rf4" else d.name
    return path("${ONEOCR_HOME}/u206/planes") / f"{name}-c320"


def load_dump(d: str | Path) -> np.ndarray:
    dd = dump_dir(d)
    info = json.load(open(dd / "planes.json"))
    return np.memmap(dd / "planes.u8", dtype=np.uint8, mode="r", shape=(info["count"], info["channels"], info["canvas"], info["canvas"]))


def canvas_of_dump(dump: torch.Tensor, wh: np.ndarray, canvas: int, sel: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Canvas tensor from the library's own planes (uint8 [B, 10, S, S], already placed): colour and pale planes map to (q/255 - 0.5)/0.5 after
    `normalize`; the line plane is q/255 in the runtime, so it is stored as 0.5 + 0.5 q/255, which `normalize` turns into q/255. `org` is the
    placed picture's top-left, the same centring as `canvas_of`."""
    x = dump.float() / 255.0
    x[:, 9] = 0.5 + 0.5 * x[:, 9]
    sw = scaled_wh(wh, canvas)
    org = torch.from_numpy(np.stack([(canvas - sw[:, 0]) // 2, (canvas - sw[:, 1]) // 2], 1)).float().to(dump.device)
    return x[:, sel], org


def dihedral(x: torch.Tensor, c: torch.Tensor, k: torch.Tensor, flip: torch.Tensor):
    """Quarter turns and a mirror, per sample. x [B, 3, S, S]; c [B, 4, 2] fractions (x right, y down)."""
    xo, co = x.clone(), c.clone()
    for r in range(4):
        for f in (0, 1):
            sel = (k == r) & (flip == f)
            if not sel.any():
                continue
            xs, cs = x[sel], c[sel]
            if f:
                xs = xs.flip(3)
                cs = torch.stack([1 - cs[..., 0], cs[..., 1]], -1)
            for _ in range(r):  # rotate 90 degrees clockwise: (x, y) -> (1 - y, x)
                xs = xs.rot90(-1, (2, 3))
                cs = torch.stack([1 - cs[..., 1], cs[..., 0]], -1)
            xo[sel], co[sel] = xs, cs
    return xo, co


def augment(x: torch.Tensor, c: torch.Tensor, gen: torch.Generator):
    B = x.shape[0]
    dev = x.device
    k = torch.randint(0, 4, (B,), device=dev, generator=gen)
    fl = torch.randint(0, 2, (B,), device=dev, generator=gen)
    x, c = dihedral(x, c, k, fl)
    # small affine, output -> input: x_in = M x_out + t, all in [-1, 1] picture coordinates
    s = torch.exp((torch.rand(B, device=dev, generator=gen) - 0.5) * 0.5)  # zoom 0.78 .. 1.28
    a = (torch.rand(B, device=dev, generator=gen) - 0.5) * math.radians(24)
    t = (torch.rand(B, 2, device=dev, generator=gen) - 0.5) * 0.3
    M = torch.stack([torch.stack([torch.cos(a) / s, -torch.sin(a) / s], -1), torch.stack([torch.sin(a) / s, torch.cos(a) / s], -1)], 1)
    theta = torch.cat([M, t[:, :, None]], 2)
    grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    x = torch.nn.functional.grid_sample(x - 0.5, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.5  # neutral fill, like the canvas
    # Photometric changes touch the colour planes only: the extra planes are re-expressions that are already normalised for lighting.
    x, xp = x[:, :3], x[:, 3:]
    cn = c * 2 - 1
    cn = torch.linalg.solve(M[:, None].expand(-1, 4, -1, -1), (cn - t[:, None, :])[..., None])[..., 0]  # x_out = M^-1 (x_in - t)
    c = (cn + 1) / 2
    br = (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.4
    ct = torch.exp((torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.7)
    gain = 1 + (torch.rand(B, 3, 1, 1, device=dev, generator=gen) - 0.5) * 0.2
    x = ((x - 0.5) * ct + 0.5 + br) * gain
    gam = torch.exp((torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.6)
    x = x.clamp(0, 1) ** gam
    x = x + torch.randn(x.shape, device=dev, generator=gen) * (torch.rand(B, 1, 1, 1, device=dev, generator=gen) * 0.04)
    return torch.cat([x.clamp(0, 1), xp], 1), c


STORED_LONG = 288  # long side of every stored scene
MARGIN = 16


def scene_scale(canvas: int) -> float:
    """How much a stored scene is enlarged to fill a canvas: 1.0 at 320 (288 px + a 16 px margin each side). The library resizes a picture to
    the canvas minus its margins, so a larger canvas sees the same picture at a larger scale; stored scenes are upsampled to match."""
    return (canvas - 2 * MARGIN) / STORED_LONG


def scaled_wh(wh: np.ndarray, canvas: int) -> np.ndarray:
    s = scene_scale(canvas)
    return wh if s == 1.0 else np.maximum(1, np.rint(wh * s)).astype(np.int64)


def canvas_of(u8: torch.Tensor, wh: np.ndarray, canvas: int, planes: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Places each stored scene (top-left in a square array) at the centre of the neutral canvas, as the library does when it letterboxes a
    picture. Returns the canvas [B, 3, C, C] in 0..1 and each scene's top-left offset [B, 2] in canvas pixels. `wh` are the stored sizes;
    the scene is enlarged by scene_scale(canvas), so callers measure corners against scaled_wh(wh, canvas)."""
    B = u8.shape[0]
    K = 0 if planes is None else planes.shape[1]
    x = torch.full((B, 3 + K, canvas, canvas), 0.5, device=u8.device)  # planes hold 128 (0.5) outside the placed picture
    org = torch.zeros(B, 2, device=u8.device)
    sw = scaled_wh(wh, canvas)
    for i in range(B):
        w0, h0 = int(wh[i, 0]), int(wh[i, 1])
        w, h = int(sw[i, 0]), int(sw[i, 1])
        ox, oy = (canvas - w) // 2, (canvas - h) // 2
        src = u8[i, :h0, :w0].permute(2, 0, 1).float()[None] / 255.0
        if K:
            src = torch.cat([src, planes[i, :, :h0, :w0].float()[None] / 255.0], 1)
        if (w, h) != (w0, h0):
            src = torch.nn.functional.interpolate(src, size=(h, w), mode="bilinear", align_corners=False)
        x[i, : 3 + K, oy : oy + h, ox : ox + w] = src[0]
        org[i, 0], org[i, 1] = ox, oy
    return x, org


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - 0.5) / 0.5  # the container input spec: mean 0.5, std 0.5


@torch.no_grad()
def evaluate(model, val, device, batch: int = 48, sel: list[int] | None = None) -> dict:
    imgs, cors, pres, meta, whs, *pl = val
    C = model.cfg["canvas"]
    model.eval()
    rows = []
    for i in range(0, len(imgs), batch):
        pk = torch.from_numpy(np.array(pl[0][i : i + batch])).to(device) if pl else None
        if sel is not None:
            xc, org = canvas_of_dump(pk, whs[i : i + batch], C, sel)
        else:
            xc, org = canvas_of(torch.from_numpy(np.array(imgs[i : i + batch])).to(device), whs[i : i + batch], C, pk)
        out = {k: v.float().cpu().numpy() for k, v in model(normalize(xc)).items()}
        org = org.cpu().numpy()
        for j in range(xc.shape[0]):
            m = meta[i + j]
            r = extract(out["seg"][j, 0], out["corner"][j, 0], out["offset"][j], float(out["present"][j]), model.cfg)
            rec = {"present": bool(pres[i + j]), "found": r is not None, "p": r["confidence"] if r else 0.0}
            if pres[i + j] and r is not None:
                pred = r["quad"] - org[j]  # canvas pixels -> picture pixels (the scene is stored at scale 1)
                sw = scaled_wh(whs[i + j : i + j + 1], C)[0]
                truth = np.clip(cors[i + j] * sw + org[j], 0, C) - org[j]  # a corner beyond the canvas is clipped to it, as in training
                rec["mean"], rec["max"] = corner_error(pred, truth, tuple(int(v) for v in sw))
            rec["m"] = m
            rows.append(rec)
    model.train()
    return summarize(rows)


def summarize(rows: list[dict]) -> dict:
    def group(sel):
        pos = [r for r in rows if sel(r) and r["present"]]
        if not pos:
            return None
        ok2 = sum(1 for r in pos if r.get("max") is not None and r["max"] <= 0.02)
        ok5 = sum(1 for r in pos if r.get("max") is not None and r["max"] <= 0.05)
        errs = [r["mean"] for r in pos if "mean" in r]
        return {"n": len(pos), "success2": ok2 / len(pos), "success5": ok5 / len(pos), "mean_err": float(np.mean(errs)) if errs else None,
                "median_err": float(np.median(errs)) if errs else None, "missed": sum(1 for r in pos if not r["found"]) / len(pos)}  # fmt: skip

    out = {"all": group(lambda r: True)}
    for k in ("card", "receipt", "letter", "invoice"):
        out[k] = group(lambda r, k=k: r["m"].get("doc_kind") == k)
    out["pale_bg"] = group(lambda r: "pale_bg" in r["m"])
    out["pale_real"] = group(lambda r: bool(r["m"].get("pale")))  # real photos flagged by the loader: document and surroundings alike in brightness
    out["src_receipt"] = group(lambda r: "receipt" in str(r["m"].get("source", "")))
    out["src_pages"] = group(lambda r: str(r["m"].get("source", "")).startswith("kaggle:mdarobinislam"))  # phone photos of printed and handwritten pages
    out["src_scanner"] = group(lambda r: str(r["m"].get("source", "")).startswith("kaggle:tiendq"))
    out["sleeve"] = group(lambda r: r["m"].get("sleeve", False))
    out["hand"] = group(lambda r: r["m"].get("hand", False))
    out["cropped"] = group(lambda r: r["m"].get("area", 0) > 0 and r["m"].get("visible", 1) < 0.98 * r["m"].get("area", 0))
    neg = [r for r in rows if not r["present"]]
    out["negatives"] = {"n": len(neg), "false_positive": sum(1 for r in neg if r["found"]) / max(1, len(neg))}
    for s in ("empty", "fullframe", "distractor", "lookalike"):
        g = [r for r in neg if r["m"]["scene"] == s]
        if g:
            out["negatives"][s] = sum(1 for r in g if r["found"]) / len(g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps in this invocation (a lease chunk)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = path(cfg["run_dir"])
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    mcfg = cfg.get("model") or {}
    sel = None
    if mcfg.get("planes"):  # input planes from the library's dumper (contract 1): the model takes the chosen groups of the 10-plane dump
        sel = plane_channels(mcfg["planes"])
        mcfg["in_ch"] = len(sel)
    use_pl = ("dump" if sel is not None else True) if mcfg.get("in_ch", 3) > 3 or sel is not None else False  # extra input planes: every directory then needs them
    sets = [load_set(d, use_pl) for d in [cfg["train_data"], *cfg.get("extra_data", []), *cfg.get("real_data", []), *cfg.get("pale_synth", [])]]
    n_pale_syn = sum(len(load_set(d)[0]) for d in cfg.get("pale_synth", []))  # synthetic pale-on-pale scenes: drawn at `pale_synth_share` of each batch
    # real_data (real photos and generated negatives) is a small pool: it is drawn at `real_share` of each batch, not at its size share
    n_syn = sum(len(s[0]) for s in sets[: 1 + len(cfg.get("extra_data", []))])
    train_imgs = np.concatenate([np.array(s[0]) for s in sets])
    train_c = np.concatenate([s[1] for s in sets])
    train_p = np.concatenate([s[2] for s in sets])
    train_wh = np.concatenate([s[4] for s in sets])
    train_pl = np.concatenate([np.array(s[5]) for s in sets]) if use_pl else None
    # real pictures whose document is close to its surroundings in brightness (flagged `pale` by the loader) are drawn `pale_boost` times as often
    pale = np.nonzero(np.concatenate([[bool(m.get("pale")) for m in s[3]] for s in sets]))[0]
    n_real_end = len(train_imgs) - n_pale_syn
    pale = pale[pale < n_real_end]
    real_pool = np.concatenate([np.arange(n_syn, n_real_end), *([pale] * (cfg.get("pale_boost", 1) - 1))]) if n_real_end > n_syn else np.zeros(0, int)
    val = tuple(v[: cfg["val_limit"]] for v in load_set(cfg["val_data"], use_pl)) if cfg.get("val_limit") else load_set(cfg["val_data"], use_pl)
    extra_val = {k: tuple(x[:: max(1, len(x) // cfg.get("extra_limit", 400))] for x in load_set(d, use_pl)) for k, d in cfg.get("extra_val", {}).items()}
    model = DocOutline(mcfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["steps"]
    step = 0
    best = -1.0
    ck = run / "latest.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, best = st["step"], st["best"]
        print("resumed at step", step)
    elif cfg.get("init_from"):  # a fine-tune of one of our own earlier outline checkpoints: weights only, fresh optimiser and schedule
        init = torch.load(path(cfg["init_from"]), map_location=dev, weights_only=False)["model"]
        own = model.state_dict()
        for k, v in init.items():  # a model with more input planes starts from the colour-only one: its stem keeps the colour taps, new planes start at zero
            if k in own and own[k].shape != v.shape and own[k].ndim == v.ndim == 4 and own[k].shape[1] >= v.shape[1]:
                z = torch.zeros_like(own[k])
                z[:, : v.shape[1]] = v
                init[k] = z
        model.load_state_dict({k: v for k, v in init.items() if k in own and own[k].shape == v.shape}, strict=False)
        print("initialised from", cfg["init_from"])
    print(f"params {count_params(model)} (fp16 {2 * count_params(model) / 1e6:.2f} MB), {count_macs(model) / 1e6:.1f} MMACs at {model.cfg['canvas']}")
    if a.eval_only:
        print(json.dumps({"val": evaluate(model, val, dev, sel=sel), **{k: evaluate(model, v, dev, sel=sel) for k, v in extra_val.items()}}, indent=1))
        return
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    (run / "manifest.json").write_text(json.dumps({"config": cfg, "git_commit": commit, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
                                                  "train_n": int(len(train_imgs)), "val_n": int(len(val[0])), "params": count_params(model)}, indent=1))  # fmt: skip
    gen = torch.Generator(device=dev)
    gen.manual_seed(cfg["seed"] + step)
    rng = np.random.default_rng(cfg["seed"] + step)
    log = open(run / "metrics.jsonl", "a")
    B = cfg["batch"]
    t0, done = time.time(), 0
    model.train()
    while step < steps:
        is_real = rng.random(B) < cfg.get("real_share", 0.0) if len(real_pool) else np.zeros(B, bool)
        idx = np.where(is_real, real_pool[rng.integers(0, max(1, len(real_pool)), B)] if len(real_pool) else 0, rng.integers(0, n_syn, B))
        if n_pale_syn:
            is_ps = (rng.random(B) < cfg.get("pale_synth_share", 0.1)) & ~is_real
            idx = np.where(is_ps, rng.integers(n_real_end, len(train_imgs), B), idx)
        idx = np.sort(idx)
        C = model.cfg["canvas"]
        if sel is not None:
            x, org = canvas_of_dump(torch.from_numpy(train_pl[idx]).to(dev), train_wh[idx], C, sel)
        else:
            x, org = canvas_of(torch.from_numpy(train_imgs[idx]).to(dev), train_wh[idx], C, torch.from_numpy(train_pl[idx]).to(dev) if use_pl else None)
        wh = torch.from_numpy(scaled_wh(train_wh[idx], C)).float().to(dev)
        c = (org[:, None, :] + torch.from_numpy(train_c[idx]).to(dev) * wh[:, None, :]) / C  # canvas fractions
        p = torch.from_numpy(train_p[idx]).to(dev)
        x, c = augment(x, c, gen)
        lr = cfg["lr"] * min(1, (step + 1) / cfg["warmup"]) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.98 + 0.02)
        for g in opt.param_groups:
            g["lr"] = lr
        tgt = make_targets(c * C, p, C)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(normalize(x))
        loss, parts = loss_fn({k: v.float() for k, v in out.items()}, tgt, cfg.get("present_weight", 0.5))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        done += 1
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "loss": loss.item(), "lr": lr, **parts, "sec": round(time.time() - t0)}) + "\n")
            log.flush()
        if step % cfg["eval_every"] == 0 or step == steps:
            r = evaluate(model, val, dev, sel=sel)
            extra = {k: evaluate(model, v, dev, sel=sel) for k, v in extra_val.items()}
            log.write(json.dumps({"step": step, "val": r, "extra": extra}) + "\n")
            log.flush()
            s = r["all"]["success2"]
            keys = ("rf_dev", "midv_dev") if "rf_dev" in extra else ("real_dev", "midv_dev")  # SmartDoc dev is saturated, so it only counts when no document-photo dev exists
            devs = [extra[k]["all"]["success2"] for k in keys if k in extra]
            if devs:
                w = cfg.get("real_weight", 0.3)
                s = (1 - w) * s + w * sum(devs) / len(devs)
            negk = [k for k in ("rf_negdev", "ai_negatives") if k in extra]
            if negk and cfg.get("fp_penalty"):  # selection also pays for false outlines on real no-document pictures at the 0.5 presence threshold
                s -= cfg["fp_penalty"] * sum(extra[k]["negatives"]["false_positive"] for k in negk) / len(negk)
            print(f"step {step} val success@2% {s:.3f} mean err {r['all']['mean_err'] or 0:.4f} fp {r['negatives']['false_positive']:.3f}", flush=True)
            if s > best:
                best = s
                torch.save({"model": model.state_dict(), "cfg": model.cfg, "step": step, "val": r}, run / "best.pt")
        if step % cfg["ckpt_every"] == 0 or step == steps or (a.max_steps and done >= a.max_steps):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, ck)
        if a.max_steps and done >= a.max_steps:
            break


if __name__ == "__main__":
    main()
