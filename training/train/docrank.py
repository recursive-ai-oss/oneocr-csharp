# ruff: noqa: E501
"""Trains the candidate ranker (models/docrank.py) on `rectify cands` dumps; resumable; selected on the dev pictures only.

Usage: uv run python -m train.docrank CONFIG.yaml [--until STEP]
       uv run python -m train.docrank table CONFIG.yaml CHECKPOINT [--json OUT]

A step draws whole pictures (every candidate the runtime scores) and trains per-candidate cross entropy plus a listwise term over each
picture's candidates. Labels are the datasets' own quads or the generators' exact corners (worst corner within a tolerance of the picture
diagonal, computed when the dump was made). Selection compares the best candidate's probability per picture with a threshold that lets 1%
or 2% of the document-free dev pictures through.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models.docrank import DEFAULT_CONFIG, DocRank
from train.docrank_data import RankSet, ceiling, evaluate, is_pale_meta, tilt_deg
from train.run import lr_at, run_manifest

BASE = Path(__file__).resolve().parents[1]


def rank_spec(cfg: dict) -> dict:
    """The candidate-list rule of a config, or the one given as `--rank MAX,PALE_KEEP,PALE_LAST` on the command line."""
    if "--rank" in sys.argv:
        mc, pk, pl = (int(v) for v in sys.argv[sys.argv.index("--rank") + 1].split(","))
        return {"max_c": mc, "pale_keep": pk, "pale_last": bool(pl)}
    return cfg["data"].get("rank") or {}


def pth(s: str) -> Path:
    return Path(os.path.expandvars(s)).expanduser()


def augment(x: torch.Tensor, g: torch.Generator, aug: dict) -> torch.Tensor:
    """x [B,2,96,96] in 0..1: both crops get the same flips and photometric change; noise is independent."""
    b, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi, generator=g)  # noqa: E731
    p = lambda: torch.rand(b, 1, 1, 1, device=dev, generator=g)  # noqa: E731
    flip = torch.rand(b, 1, 1, 1, device=dev, generator=g)
    x = torch.where(flip < 0.5, x.flip(-1), x)
    x = torch.where((flip > 0.25) & (flip < 0.75), x.flip(-2), x)
    if aug.get("blur", 0):
        xb = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
        x = torch.where(p() < aug["blur"], xb, x)
    x = x.clamp(0, 1) ** r(1 / aug["gamma"], aug["gamma"])
    x = (x - 0.5) * r(1 - aug["contrast"], 1 + aug["contrast"]) + 0.5 + r(-aug["brightness"], aug["brightness"])
    if aug.get("erase", 0):
        ys, xs = torch.arange(96, device=dev).view(1, 1, -1, 1), torch.arange(96, device=dev).view(1, 1, 1, -1)
        h, w = r(6, 36), r(6, 36)
        y0, x0 = r(0, 90), r(0, 90)
        inside = (ys >= y0) & (ys < y0 + h) & (xs >= x0) & (xs < x0 + w) & (p() < aug["erase"])
        x = torch.where(inside, r(0.0, 1.0).expand_as(x), x)
    x = x + torch.randn(x.shape, device=dev, generator=g) * r(0, aug["noise"])
    return x.clamp(0, 1)


class Pool:
    def __init__(self, entries: list[dict], root: Path, device: str, alpha: float, use_crops: bool, use_strips: bool = False, spec: dict | None = None):
        spec = spec or {}
        max_c = spec.get("max_c", 12)
        strips, crops, feats, worst, lab, mask, taus, slots, pw, near = [], [], [], [], [], [], [], [], [], []
        base = 0
        for e in entries:
            cs = RankSet(root / e["set"], **spec)
            if use_crops:
                crops.append(torch.from_numpy(np.stack([cs.crops[cs.crop], cs.wide[cs.crop]], 1)))
            if use_strips:
                strips.append(torch.from_numpy(cs.strips[cs.crop]))
            feats.append(cs.feat)
            pt, it = e.get("pos_tol", 0.02), e.get("ignore_tol", e.get("pos_tol", 0.02))
            worst.append(cs.worst)
            lab.append((cs.worst <= pt).astype(np.int64))
            m_ = ((cs.worst <= pt) | (cs.worst > it)).astype(np.float32)
            if e.get("ignore_outside"):
                # a document cut by the picture edge has corners outside the frame that no candidate can match; such pictures teach nothing about
                # the candidates that follow the visible part, so their candidates leave the loss instead of all counting as wrong
                for j in range(len(cs)):
                    info = cs.pics[int(cs.pic[j])]
                    t_ = np.array(info["truth"]).reshape(4, 2) if info["truth"] is not None else None
                    if t_ is not None and ((t_[:, 0] < -1) | (t_[:, 0] > info["width"] + 1) | (t_[:, 1] < -1) | (t_[:, 1] > info["height"] + 1)).any() and cs.worst[j] > pt:
                        m_[j] = 0.0
            mask.append(m_)
            # near misses: on exact-truth sets, a candidate 3-8% of the diagonal off in a picture that also offers a correct one. They are the wrong
            # answers that outrank the exact outline, so they get extra loss weight, a pairwise margin (below) and a larger share of the pictures.
            nm = np.zeros(len(cs), np.float32)
            if e.get("near"):
                lo_n, hi_n = e["near"]
                has_ok: dict[int, bool] = {}
                for j in range(len(cs)):
                    if cs.worst[j] <= pt:
                        has_ok[int(cs.pic[j])] = True
                for j in range(len(cs)):
                    if lo_n < cs.worst[j] <= hi_n and has_ok.get(int(cs.pic[j])):
                        nm[j] = 1.0
            near.append(nm)
            taus.append(np.full(len(cs), e.get("tau", 0.01), np.float32))
            by_pic: dict[int, list[int]] = {}
            for j in range(len(cs)):
                by_pic.setdefault(int(cs.pic[j]), []).append(base + j)
            count: dict[str, int] = {}
            for p in by_pic:
                s = cs.pics[p]["source"]
                count[s] = count.get(s, 0) + 1
            wsum = sum(v ** (1 - alpha) for v in count.values())
            meta = []
            if e.get("meta"):  # the picture set's own flags (ids index into it), for the pale and tilt boosts below
                mp = Path(os.path.expandvars(e["meta"])) / "meta.jsonl"
                meta = [json.loads(line) for line in mp.read_text().splitlines()]
            for p, v in by_pic.items():
                row = (v + [-1] * max_c)[:max_c]
                slots.append(row)
                # picture weight: the set's weight spread over its sources by count^(1-alpha), then evenly inside a source
                s = cs.pics[p]["source"]
                boost = 1.0
                info = cs.pics[p]
                if info["truth"] is not None and e.get("tilt_boost") and tilt_deg(info["truth"]) > 10:
                    boost *= e["tilt_boost"]
                if e.get("pale_boost") and meta and is_pale_meta(meta[int(info["id"])]):
                    boost *= e["pale_boost"]
                if e.get("near_pic_boost") and any(nm[j - base] > 0 for j in v):
                    boost *= e["near_pic_boost"]
                pw.append(boost * e.get("weight", 1.0) * (count[s] ** (1 - alpha) / wsum) / count[s])
            base += len(cs)
            print(f"{cs.name}: {len(by_pic)} pictures, {len(cs)} candidates, {int((cs.worst <= pt).sum())} correct", flush=True)
        # the crops stay in host memory (the pale-source pool does not fit the 12 GB card next to a second run); a step gathers its own
        self.crops = torch.cat(crops) if use_crops else None
        self.strips = torch.cat(strips) if use_strips else None
        self.feat = torch.from_numpy(np.concatenate(feats)).to(device)
        self.worst = torch.from_numpy(np.concatenate(worst)).float().to(device)
        self.label = torch.from_numpy(np.concatenate(lab)).to(device)
        self.mask = torch.from_numpy(np.concatenate(mask)).to(device)
        self.near = torch.from_numpy(np.concatenate(near)).to(device)
        self.tau = torch.from_numpy(np.concatenate(taus)).to(device)
        self.slots = torch.tensor(slots, dtype=torch.long, device=device)
        self.pw = torch.tensor(pw, dtype=torch.float, device=device)


def make_x(crops_u8: torch.Tensor) -> torch.Tensor:
    return (crops_u8.float() / 255.0 - 0.5) / 0.5


@torch.no_grad()
def predict(model: DocRank, cs: RankSet, device: str = "cuda", batch: int = 1024) -> np.ndarray:
    model.eval()
    out = np.zeros(len(cs), np.float32)
    for a in range(0, len(cs), batch):
        sl = slice(a, min(len(cs), a + batch))
        x = None
        if model.conv:
            x = make_x(torch.from_numpy(np.stack([cs.crops[cs.crop[sl]], cs.wide[cs.crop[sl]]], 1)).to(device))
        f = torch.from_numpy(cs.feat[sl, : model.config["features"]]).to(device)  # a v1 model (35 features) ignores the pale slot
        s = make_x(torch.from_numpy(cs.strips[cs.crop[sl]]).to(device)) if model.sconv else None
        out[sl] = torch.softmax(model(x, f, s).float(), -1)[:, 1].cpu().numpy()
    return out


def listwise(logit: torch.Tensor, worst: torch.Tensor, mask: torch.Tensor, valid: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """logit/worst/valid [P, C]: cross entropy of the picture's softmax over its candidates against a target spread over the correct ones."""
    neg_inf = torch.finfo(logit.dtype).min
    ok = valid & (worst <= 0.02 + 0.0)  # reference band for "correct" in the listwise target
    has = ok.any(1)
    tgt = torch.where(ok, torch.exp(-worst / tau), torch.zeros_like(worst))
    tgt = tgt / tgt.sum(1, keepdim=True).clamp(min=1e-9)
    lp = torch.log_softmax(torch.where(valid, logit, torch.full_like(logit, neg_inf)), 1)
    loss = -(tgt * lp.masked_fill(~valid, 0)).sum(1)
    return (loss * has).sum() / has.sum().clamp(min=1)


def near_margin(logit: torch.Tensor, worst: torch.Tensor, near: torch.Tensor, valid: torch.Tensor, margin: float) -> torch.Tensor:
    """Hinge on the logit gap: the best correct candidate of a picture must beat each of its near-miss candidates by `margin`."""
    neg_inf = torch.finfo(logit.dtype).min
    ok = valid & (worst <= 0.02)
    best_ok = torch.where(ok, logit, torch.full_like(logit, neg_inf)).max(1).values
    nm = valid & (near > 0)
    pairs = nm & ok.any(1, keepdim=True)
    gap = F.relu(margin - (best_ok[:, None] - logit))
    return (gap * pairs).sum() / pairs.sum().clamp(min=1)


def table(model: DocRank, dev: RankSet, neg: RankSet, easy: RankSet | None = None, extra: dict[str, RankSet] | None = None) -> dict:
    pn = predict(model, neg)
    res = evaluate(dev, neg, predict(model, dev), pn)
    if easy is not None:  # the easy pictures are answered at the thresholds the document-free dev pictures set
        for k, v in evaluate(easy, neg, predict(model, easy), pn).items():
            res[k]["easy_s2"] = v["s2"]
            res[k]["easy_s5"] = v["s5"]
    for name, cs in (extra or {}).items():  # more dev slices (blank sheets, pale tables), answered at the same thresholds
        for k, v in evaluate(cs, neg, predict(model, cs), pn).items():
            res[k][name + "_s2"] = v["s2"]
    return res


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[2]).read_text()))))
        ck = torch.load(sys.argv[3], map_location="cuda", weights_only=False)
        model = DocRank(ck["config"]).cuda()
        model.load_state_dict(ck["model"])
        root = pth(cfg["data"]["root"])
        spec = rank_spec(cfg)
        dev, neg = RankSet(root / cfg["data"]["dev"], **spec), RankSet(root / cfg["data"]["dev_neg"], **spec)
        easy = RankSet(root / cfg["data"]["dev_easy"], **spec) if cfg["data"].get("dev_easy") else None
        extra = {k: RankSet(root / v, **spec) for k, v in (cfg["data"].get("dev_extra") or {}).items()}
        res = table(model, dev, neg, easy, extra)
        res["ceiling"] = ceiling(dev)
        print(json.dumps(res, indent=1))
        if "--json" in sys.argv:
            Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1))
        return
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    tc, d = cfg["train"], cfg["data"]
    run_dir = pth(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    dv = "cuda"
    torch.manual_seed(cfg["seed"])
    mcfg = {**DEFAULT_CONFIG, **(cfg.get("model") or {})}
    model = DocRank(mcfg).to(dv)
    root = pth(d["root"])
    spec = d.get("rank") or {}
    pool = Pool(d["train"], root, dv, d.get("source_alpha", 0.5), mcfg.get("use_crops", True), mcfg.get("use_strips", False), spec)
    dev, neg = RankSet(root / d["dev"], **spec), RankSet(root / d["dev_neg"], **spec)
    easy = RankSet(root / d["dev_easy"], **spec) if d.get("dev_easy") else None
    extra = {k: RankSet(root / v, **spec) for k, v in (d.get("dev_extra") or {}).items()}
    print(f"dev {len(dev)} cands / {len(dev.doc_pics)} pics; dev_neg {len(neg)} / {len(neg.neg_pics)}; ceiling {ceiling(dev)}", flush=True)
    if tc.get("init_from") and not (run_dir / "last.pt").exists():  # a warm restart: start from another run's averaged weights, with a fresh schedule
        model.load_state_dict(torch.load(pth(tc["init_from"]), map_location=dv, weights_only=False)["ema"])
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    g = torch.Generator(device=dv)
    g.manual_seed(cfg["seed"])
    step, best = 0, None
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dv, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best")
        g.manual_seed(cfg["seed"] + step)
        print(f"resumed at step {step}", flush=True)
    manifest = run_manifest(cfg, {}, BASE / "data/charset-v1.txt")
    manifest["data"] = {}
    for e in d["train"]:
        digest = hashlib.sha256((root / e["set"] / "cands.jsonl").read_bytes()).hexdigest()
        manifest["data"][e["set"]] = {"cands_sha256": digest, "label_provenance": e.get("provenance", "dataset-provided quads and synthetic truth")}
    manifest["parameters"] = sum(p.numel() for p in model.parameters())
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log = (run_dir / "metrics.jsonl").open("a")
    end = min(tc["steps"], until) if until else tc["steps"]
    fj = tc.get("feature_jitter", 0.0)
    t0, run_loss = time.time(), 0.0
    while step < end:
        model.train()
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, tc)
        pic = torch.multinomial(pool.pw, tc["pictures"], replacement=True, generator=g)
        sl = pool.slots[pic]
        valid = sl >= 0
        idx = sl.clamp(min=0)
        f = pool.feat[idx]
        if fj:
            f = f + torch.randn(f.shape, device=dv, generator=g) * fj
        x = None
        if model.conv:
            x = make_x(augment(pool.crops[idx[valid].cpu()].to(dv).float() / 255.0, g, d["augment"]) * 255.0)
        st = None
        if model.sconv:
            sx = pool.strips[idx[valid].cpu()].to(dv).float() / 255.0
            sx = (sx - 0.5) / 0.5
            sg = torch.empty(sx.shape[0], 1, 1, 1, device=dv).uniform_(-0.35, 0.35, generator=g)
            sc = torch.empty(sx.shape[0], 1, 1, 1, device=dv).uniform_(0.6, 1.4, generator=g)
            sx = sx * sc + sg + torch.randn(sx.shape, device=dv, generator=g) * 0.08
            if tc.get("strip_flip", True):
                fl = torch.rand(sx.shape[0], 1, 1, 1, device=dv, generator=g) < 0.5
                sx = torch.where(fl, sx.flip(-1), sx)
                inv = torch.rand(sx.shape[0], 1, 1, 1, device=dv, generator=g) < 0.25
                sx = torch.where(inv, -sx, sx)
            st = sx
        # forward on valid candidates only
        logits_v = model(x, f[valid], st)
        mk = pool.mask[idx[valid]] * (1.0 + tc.get("near_weight", 0.0) * pool.near[idx[valid]])
        loss = (F.cross_entropy(logits_v, pool.label[idx[valid]], reduction="none") * mk).sum() / mk.sum().clamp(min=1)
        if tc.get("listwise", 0) > 0:
            sc = torch.zeros(sl.shape, device=dv)
            sc[valid] = logits_v[:, 1] - logits_v[:, 0]
            wr = torch.where(valid, pool.worst[idx], torch.full(sl.shape, 9.0, device=dv))
            loss = loss + tc["listwise"] * listwise(sc, wr, pool.mask[idx], valid, torch.tensor(tc.get("tau", 0.01), device=dv))
            if tc.get("margin", 0) > 0:
                loss = loss + tc.get("margin_weight", 1.0) * near_margin(sc, wr, pool.near[idx], valid, tc["margin"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        step += 1
        dec = tc.get("ema", 0.0)
        with torch.no_grad():
            if dec > 0:
                m = min(dec, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
                    pe.mul_(m).add_(pm.detach(), alpha=1 - m)
                for be, bm in zip(ema.buffers(), model.buffers(), strict=True):
                    be.copy_(bm)
            else:
                ema.load_state_dict(model.state_dict())
        run_loss += float(loss)
        if step % tc["log_every"] == 0:
            print(f"step {step} loss {run_loss / tc['log_every']:.4f} {time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
        if step % tc["eval_every"] == 0 or step == end:
            res = table(ema, dev, neg, easy, extra)
            a, b = res["fp1"], res["fp2"]
            print(
                f"  dev s1/s2/s5 fp1 {a['s1']:.1f}/{a['s2']:.1f}/{a['s5']:.1f}  fp2 {b['s1']:.1f}/{b['s2']:.1f}/{b['s5']:.1f}  easy s2 {a.get('easy_s2', 0):.1f}/{b.get('easy_s2', 0):.1f}", flush=True
            )
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "fp1": {k: a[k] for k in ("s1", "s2", "s5", "false", "threshold", "easy_s2", "blank_s2", "pale_s2") if k in a},
                        "fp2": {k: b[k] for k in ("s1", "s2", "s5", "false", "threshold", "easy_s2", "blank_s2", "pale_s2") if k in b},
                    }
                )
                + "\n"
            )
            log.flush()
            crit = b["s2"] + b["s5"] * 0.5 + a["s2"]  # selection on dev only: fp2 s2, fp2 s5, fp1 s2
            if easy is not None:  # the easy pictures must be kept (>= 98% within 2%) at the fp2 threshold: a shortfall costs three times its size
                crit -= 3.0 * max(0.0, 98.0 - b["easy_s2"])
            if "blank_s2" in b:  # bare sheets must be accepted at the fp2 threshold: a shortfall under 95% costs three times its size
                crit -= 3.0 * max(0.0, 95.0 - b["blank_s2"])
            if best is None or crit > best["crit"]:
                best = {"step": step, "crit": crit}
                torch.save({"model": ema.state_dict(), "config": mcfg, "step": step, "manifest": manifest}, run_dir / "best.pt")
            torch.save(
                {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "config": mcfg},
                last,
            )
    print("best", best, flush=True)


if __name__ == "__main__":
    main()
