"""Trains the document-candidate verifier with picture-grouped batches; resumable; selected on the dev pictures only.

Usage: uv run python -m train.docverify2 CONFIG.yaml [--until STEP]
       uv run python -m train.docverify2 table CONFIG.yaml CHECKPOINT [--json OUT]

What differs from train.docverify (same network, same candidate directories, same dev scoring):
- A step draws whole pictures and takes every candidate the runtime would score (the classical top 4 and the model outline), so the loss can
  compare candidates of one picture, which is how the verifier is used: the best-scored candidate of a picture is the answer.
- Loss = per-candidate cross entropy (calibrates the absolute score that the threshold cuts) + a listwise term over the candidates of
  pictures that have a correct one (softmax over the picture's candidates against a target that spreads over the correct ones by how close
  their corners are).
- Pictures are drawn per set by weight, and inside a set per source project with mass proportional to count^(1 - alpha), so one
  large project does not decide what the network learns.
- Extra augmentation on the crops: blur, occluding patches, a very small affine jitter, optional polarity flip.
Labels are the datasets' own quads or the generators' exact corners; nothing is labelled by eye.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models.docverify import DEFAULT_CONFIG, DocVerify, aspect_plane
from train.docverify import TOLS, CandSet, baselines, best_per_pic, per_source, predict, pth, score
from train.run import lr_at, run_manifest

BASE = Path(__file__).resolve().parents[1]
SLOTS = 5  # the Hough top 4 and the model outline
SCORE_K = 4


def affine_jitter(x: torch.Tensor, g: torch.Generator, aug: dict) -> torch.Tensor:
    b, dev = x.shape[0], x.device
    u = lambda lo, hi: torch.empty(b, device=dev).uniform_(lo, hi, generator=g)  # noqa: E731
    s = 1.0 + u(-aug["scale"], aug["scale"])
    a = u(-aug["rot"], aug["rot"]) * math.pi / 180.0
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = s * torch.cos(a), -s * torch.sin(a), s * torch.sin(a), s * torch.cos(a)
    theta[:, 0, 2], theta[:, 1, 2] = u(-aug["shift"], aug["shift"]), u(-aug["shift"], aug["shift"])
    grid = F.affine_grid(theta, list(x.unsqueeze(1).shape), align_corners=False)
    return F.grid_sample(x.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1)


def augment(x: torch.Tensor, g: torch.Generator, aug: dict) -> torch.Tensor:
    """x [B,96,96] float in 0..1."""
    b, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(b, 1, 1, device=dev).uniform_(lo, hi, generator=g)  # noqa: E731
    p = lambda: torch.rand(b, 1, 1, device=dev, generator=g)  # noqa: E731
    flip = torch.rand(b, device=dev, generator=g)
    x = torch.where((flip < 0.5).view(-1, 1, 1), x.flip(-1), x)
    x = torch.where(((flip > 0.25) & (flip < 0.75)).view(-1, 1, 1), x.flip(-2), x)
    if aug.get("shift", 0) or aug.get("scale", 0) or aug.get("rot", 0):
        x = affine_jitter(x, g, aug)
    if aug.get("blur", 0):
        xb = F.avg_pool2d(F.pad(x.unsqueeze(1), (1, 1, 1, 1), mode="replicate"), 3, 1).squeeze(1)
        x = torch.where(p() < aug["blur"], xb, x)
    x = x.clamp(0, 1) ** r(1 / aug["gamma"], aug["gamma"])
    x = (x - 0.5) * r(1 - aug["contrast"], 1 + aug["contrast"]) + 0.5 + r(-aug["brightness"], aug["brightness"])
    if aug.get("invert", 0):
        x = torch.where(p() < aug["invert"], 1 - x, x)
    if aug.get("erase", 0):
        # one rectangle of a flat gray per crop (a hand, a shadow, an object over the edge), at the given rate
        ys, xs = torch.arange(96, device=dev).view(1, -1, 1), torch.arange(96, device=dev).view(1, 1, -1)
        h, w = r(6, 36), r(6, 36)
        y0, x0 = r(0, 96 - 6), r(0, 96 - 6)
        inside = (ys >= y0) & (ys < y0 + h) & (xs >= x0) & (xs < x0 + w) & (p() < aug["erase"])
        x = torch.where(inside, r(0.0, 1.0).expand_as(x), x)
    x = x + torch.randn(x.shape, device=dev, generator=g) * r(0, aug["noise"])
    return x.clamp(0, 1)


def corner_offsets(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N,16] (candidate quad, dataset quad) -> [N,8] offsets of the dataset corners from the candidate's, in fractions of the candidate's
    own width and height along its axes (best cyclic corner matching), and the matching worst corner error in pixels."""
    c, t = corners[:, :8].reshape(-1, 4, 2), corners[:, 8:].reshape(-1, 4, 2)
    best, best_cost = None, None
    for sh in range(4):
        ts = np.roll(t, sh, axis=1)
        cost = ((ts - c) ** 2).sum((1, 2))
        if best is None:
            best, best_cost = ts.copy(), cost
        else:
            better = cost < best_cost
            best[better], best_cost = ts[better], np.where(better, cost, best_cost)
    wv = ((c[:, 1] - c[:, 0]) + (c[:, 2] - c[:, 3])) / 2
    hv = ((c[:, 3] - c[:, 0]) + (c[:, 2] - c[:, 1])) / 2
    det = wv[:, 0] * hv[:, 1] - wv[:, 1] * hv[:, 0]
    det = np.where(np.abs(det) < 1e-6, 1e-6, det)
    d = best - c  # [N,4,2]
    a = (d[:, :, 0] * hv[:, None, 1] - d[:, :, 1] * hv[:, None, 0]) / det[:, None]
    b = (wv[:, None, 0] * d[:, :, 1] - wv[:, None, 1] * d[:, :, 0]) / det[:, None]
    return np.stack([a, b], -1).reshape(-1, 8), best_cost


class Pool:
    """All training candidates on the GPU plus the per-picture slot table."""

    def __init__(self, entries: list[dict], root: Path, device: str, alpha: float):
        crops, asp, worst, lab, slots, pw, src, aux, mask, postol, taus = [], [], [], [], [], [], [], [], [], [], []
        base = 0
        for e in entries:
            cs = CandSet(root / e["set"])
            keep = cs.is_model | (cs.rank < SCORE_K)
            crops.append(torch.from_numpy(cs.crops[cs.crop[keep]]))
            asp.append(cs.aspect[keep])
            worst.append(cs.worst[keep])
            # labels from the corner error and the entry's tolerances: noisy-quad sources get a wide band that is ignored between the
            # positive and the negative range; exact-truth sources keep the 2% rule
            pt, it = e.get("pos_tol", 0.02), e.get("ignore_tol", e.get("pos_tol", 0.02))
            wk = cs.worst[keep]
            lab.append((wk <= pt).astype(np.int64))
            mask.append(((wk <= pt) | (wk > it)).astype(np.float32))
            postol.append(np.full(int(keep.sum()), pt, np.float32))
            taus.append(np.full(int(keep.sum()), e.get("tau", 0.01), np.float32))
            aux.append(corner_offsets(cs.corners[keep])[0])
            kept_idx = np.nonzero(keep)[0]
            by_pic: dict[int, list[int]] = {}
            for j, i in enumerate(kept_idx):
                by_pic.setdefault(int(cs.pic[i]), []).append(base + j)
            inc, exc = e.get("include_sources"), e.get("exclude_sources", [])
            by_pic = {
                p: v
                for p, v in by_pic.items()
                if (not inc or any(t in cs.pics[p]["source"] for t in inc)) and not any(t in cs.pics[p]["source"] for t in exc)
            }
            srcs = {p: cs.pics[p]["source"] + ("|pale" if cs.pics[p].get("pale") else "") for p in by_pic}
            count: dict[str, int] = {}
            for s in srcs.values():
                count[s] = count.get(s, 0) + 1
            raw = {p: count[srcs[p]] ** (-alpha) for p in by_pic}
            tot = sum(raw.values())
            for p, idxs in by_pic.items():
                row = (idxs + [-1] * SLOTS)[:SLOTS]
                slots.append(row)
                pw.append(e.get("weight", 1.0) * raw[p] / tot)
            src.append((cs.name, len(by_pic), int(cs.label.sum()), len(cs.neg_pics), len(count)))
            base += int(keep.sum())
            print(
                f"{cs.name}: {len(by_pic)} pictures ({len(cs.doc_pics)} with a document, {len(count)} sources), "
                f"{int(keep.sum())} candidates, "
                f"{int(cs.label[keep].sum())} correct",
                flush=True,
            )
        self.crops = torch.cat(crops).to(device)
        self.aspect = torch.from_numpy(np.concatenate(asp)).to(device)
        self.worst = torch.from_numpy(np.concatenate(worst)).float().to(device)
        self.label = torch.from_numpy(np.concatenate(lab)).to(device)
        self.mask = torch.from_numpy(np.concatenate(mask)).to(device)
        self.postol = torch.from_numpy(np.concatenate(postol)).to(device)
        self.tau = torch.from_numpy(np.concatenate(taus)).to(device)
        self.aux = torch.from_numpy(np.concatenate(aux)).float().to(device)
        self.slots = torch.tensor(slots, dtype=torch.long, device=device)
        self.pw = torch.tensor(pw, dtype=torch.float, device=device)
        self.sources = src


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table_cmd()
        return
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    tc, d = cfg["train"], cfg["data"]
    run_dir = pth(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    dv = "cuda"
    torch.manual_seed(cfg["seed"])
    model = DocVerify(cfg.get("model") or DEFAULT_CONFIG).to(dv)
    root = pth(d["root"])
    pool = Pool(d["train"], root, dv, d.get("source_alpha", 0.5))
    dev, neg = CandSet(root / d["dev"]), CandSet(root / d["dev_neg"])
    if d.get("dev_sources"):  # score only the pictures of these sources (cross-project folds)
        dev.doc_pics = [p for p in dev.doc_pics if any(t in dev.pics[p]["source"] for t in d["dev_sources"])]
    print(f"dev {len(dev)} cands / {len(dev.doc_pics)} pics; dev_neg {len(neg)} / {len(neg.neg_pics)}", flush=True)

    ema = copy.deepcopy(model).eval() if tc.get("ema", 0) > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    g = torch.Generator(device=dv)
    g.manual_seed(cfg["seed"])
    step, best = 0, None
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dv, weights_only=False)
        model.load_state_dict(ck["model"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best")
        g.manual_seed(cfg["seed"] + step)
        print(f"resumed at step {step}", flush=True)
    manifest = run_manifest(cfg, {}, BASE / "data/charset-v1.txt")
    prov = "dataset-provided quads and synthetic truth (worst corner within 2% of the diagonal)"
    manifest["data"] = {}
    for e in d["train"]:
        digest = hashlib.sha256((root / e["set"] / "cands.jsonl").read_bytes()).hexdigest()
        manifest["data"][e["set"]] = {"cands_sha256": digest, "label_provenance": prov}
    manifest["parameters"] = sum(p.numel() for p in model.parameters())
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log = (run_dir / "metrics.jsonl").open("a")
    end = min(tc["steps"], until) if until else tc["steps"]
    lw = tc.get("listwise", 1.0)
    t0, run_loss = time.time(), 0.0
    while step < end:
        model.train()
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, tc)
        pic = torch.multinomial(pool.pw, tc["pictures"], replacement=True, generator=g)
        sl = pool.slots[pic]  # [P, SLOTS]
        valid = sl >= 0
        idx = sl[valid]
        x = augment(pool.crops[idx].float() / 255.0, g, d["augment"])
        xin = ((x - 0.5) / 0.5).unsqueeze(1)
        if model.config.get("aspect_channel"):
            xin = torch.cat([xin, aspect_plane(pool.aspect[idx])], 1)
        if model.aux is not None:
            logits, off = model(xin, with_aux=True)
        else:
            logits = model(xin)
        mk = pool.mask[idx]
        loss = (F.cross_entropy(logits, pool.label[idx], reduction="none") * mk).sum() / mk.sum().clamp(min=1)
        if model.aux is not None and tc.get("aux", 0) > 0:
            near = (pool.worst[idx] <= tc.get("aux_within", 0.1)) & (pool.label[idx] >= 0)
            if near.any():
                tgt = (pool.aux[idx][near] * 20.0).clamp(-4, 4)
                loss = loss + tc["aux"] * F.smooth_l1_loss(off[near], tgt)
        if lw > 0:
            s = torch.full(sl.shape, -1e4, device=dv, dtype=logits.dtype)
            s[valid] = logits[:, 1] - logits[:, 0]
            w = torch.where(valid, pool.worst[sl.clamp(min=0)], torch.full_like(s, 9.0))
            pos = valid & (w <= pool.postol[sl.clamp(min=0)])
            has = pos.any(1)
            if has.any():
                tgt = torch.where(pos, torch.exp(-w / pool.tau[sl.clamp(min=0)]), torch.zeros_like(w))
                tgt = tgt / tgt.sum(1, keepdim=True).clamp(min=1e-9)
                lp = F.log_softmax(s, 1)
                loss = loss + lw * -(tgt[has] * lp[has]).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        if ema is not None:
            decay = min(tc["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                    pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
                for be, bm in zip(ema.buffers(), model.buffers(), strict=True):
                    be.copy_(bm)
        run_loss += float(loss.detach())
        if step % tc["log_every"] == 0:
            print(f"step {step} loss {run_loss / tc['log_every']:.4f} {time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
        if step % tc["eval_every"] == 0 or step == end:
            ev = ema if ema is not None else model
            pd, pn = predict(ev, dev), predict(ev, neg)
            row = {"step": step}
            for rate in (0.01, 0.02):
                r = score(dev, neg, pd, pn, SCORE_K, rate)
                row[f"k4_fp{int(rate * 100)}"] = {m: round(r[m], 2) for m in ("threshold", "s1", "s2", "s5", "false_pct")}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            key = sum(row[f"k4_fp{f}"][m] for f in (1, 2) for m in ("s2", "s5"))
            if best is None or key > best:
                best = key
                torch.save(
                    {"model": model.state_dict(), "step": step, "config": model.config, "manifest": manifest, "row": row},
                    run_dir / "best.pt",
                )
            state = {"model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None}
            torch.save({**state, "opt": opt.state_dict(), "step": step, "best": best}, last)
    fin = ema if ema is not None else model
    torch.save({"model": fin.state_dict(), "step": step, "config": model.config, "manifest": manifest}, run_dir / "final.pt")


def table_cmd() -> None:
    a = sys.argv[2:]
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a[0]).read_text()))))
    d = cfg["data"]
    ck = torch.load(a[1], map_location="cuda", weights_only=False)
    model = DocVerify(ck["config"]).to("cuda")
    model.load_state_dict(ck["model"])
    root = pth(d["root"])
    dev, neg = CandSet(root / d["dev"]), CandSet(root / d["dev_neg"])
    pd, pn = predict(model, dev), predict(model, neg)
    res = {"step": ck["step"], "baselines": baselines(dev, neg), "rows": []}
    for k in (4, 8):
        for rate in (0.01, 0.02):
            r = score(dev, neg, pd, pn, k, rate)
            r["per_source"] = per_source(dev, pd, r["threshold"], k)
            res["rows"].append(r)
    # information rows: other held-out candidate sets at the dev_neg thresholds
    fp = {1: res["rows"][0]["threshold"], 2: res["rows"][1]["threshold"]}
    res["monitor"] = {}
    for n in d.get("monitor", []):
        cs = CandSet(root / n)
        p = predict(model, cs)
        for name, thr in fp.items():
            bd = best_per_pic(cs, p, SCORE_K)
            if cs.doc_pics:
                row = {
                    f"s{int(t * 100)}": round(
                        100.0 * sum(1 for q in cs.doc_pics if q in bd and bd[q][0] >= thr and bd[q][1] <= t) / len(cs.doc_pics), 1
                    )
                    for t in TOLS
                }
            else:
                row = {"false_pct": round(100.0 * sum(1 for v in bd.values() if v[0] >= thr) / max(1, len(cs.neg_pics)), 1)}
            res["monitor"][f"{n}@fp{name}"] = row
    txt = json.dumps(res, indent=1)
    if "--json" in a:
        Path(a[a.index("--json") + 1]).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
