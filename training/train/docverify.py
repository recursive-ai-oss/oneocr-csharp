"""Trains the document-candidate verifier (models/docverify.py) on candidate crops; resumable; selected on the dev pictures.

Usage: uv run python -m train.docverify CONFIG.yaml [--until STEP]
       uv run python -m train.docverify table CONFIG.yaml CHECKPOINT [--json OUT]

A candidate set is a directory with `pics.jsonl`, `cands.jsonl` and `crops.u8` (96 x 96 gray crops, packed). A candidate is a positive when
its worst corner is within 2% of the picture diagonal of the dataset's own quad (computed when the set was made, never by eye); every
candidate of a picture without a document is a negative. Selection looks only at the dev set's pictures: the best candidate's probability
is compared with a threshold that lets `dev_false` of the document-free dev pictures through, and the share of document pictures whose
chosen candidate is within 2% of the diagonal is the score.
"""

from __future__ import annotations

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

from models.docverify import DEFAULT_CONFIG, SIZE, DocVerify, aspect_plane, make_input
from train.run import lr_at, run_manifest

BASE = Path(__file__).resolve().parents[1]
TOLS = (0.01, 0.02, 0.05)


def pth(s: str) -> Path:
    return Path(os.path.expandvars(s)).expanduser()


class CandSet:
    """One candidate directory: a table of the candidates that have a crop, and their crops."""

    def __init__(self, root: Path):
        self.root = root
        pics = {p["pic"]: p for p in map(json.loads, (root / "pics.jsonl").read_text().splitlines())}
        rows, rank, corn = [], {}, []
        for ln in (root / "cands.jsonl").read_text().splitlines():
            c = json.loads(ln)
            if c["source"] == "hough":
                rank[c["pic"]] = r = rank.get(c["pic"], -1) + 1
            else:
                r = -1
            if c["crop"] < 0:
                continue
            p = pics[c["pic"]]
            has_doc = p["truth"] is not None
            w = c["worst_corner"] if (has_doc and c["worst_corner"] is not None) else 9.0
            mc = c["model_conf"] if c["model_conf"] is not None else -1.0
            corn.append(c["corners"] + (p["truth"] if has_doc else [0.0] * 8))
            rows.append((c["pic"], 1 if c["source"] == "model" else 0, r, c["crop"], w, c["aspect"], c["label"] if has_doc else 0, mc))
        a = np.array(rows, dtype=np.float64).reshape(-1, 8)
        self.pic, self.is_model, self.rank = a[:, 0].astype(np.int64), a[:, 1].astype(bool), a[:, 2].astype(np.int64)
        self.crop, self.worst, self.aspect = a[:, 3].astype(np.int64), a[:, 4], a[:, 5].astype(np.float32)
        self.corners = np.array(corn, dtype=np.float64).reshape(-1, 16)  # candidate corners, then the dataset quad
        self.label, self.model_conf = a[:, 6].astype(np.int64), a[:, 7]
        self.pics = pics
        self.doc_pics = sorted(k for k, p in pics.items() if p["truth"] is not None)
        self.neg_pics = sorted(k for k, p in pics.items() if p["truth"] is None)
        self.crops = np.fromfile(root / "crops.u8", np.uint8).reshape(-1, SIZE, SIZE)
        self.name = root.name

    def __len__(self) -> int:
        return len(self.pic)


def best_per_pic(cs: CandSet, prob: np.ndarray, k: int | None) -> dict[int, tuple[float, float]]:
    """Per picture: (probability, worst corner) of the best-scored candidate among the Hough top `k` (None = all) and the model's."""
    ok = cs.is_model | ((cs.rank < k) if k is not None else np.ones(len(cs), bool))
    out: dict[int, tuple[float, float]] = {}
    for i in np.nonzero(ok)[0]:
        p = cs.pic[i]
        if p not in out or prob[i] > out[p][0]:
            out[p] = (float(prob[i]), float(cs.worst[i]))
    return out


def threshold_for(neg_best: list[float], n_neg: int, rate: float) -> float:
    """The smallest threshold (a probability) with at most `rate` of the document-free pictures at or above it."""
    allowed = int(np.floor(rate * n_neg + 1e-9))
    s = sorted(neg_best, reverse=True)
    if allowed >= len(s):
        return 0.0
    return float(np.nextafter(s[allowed], 1.0)) if allowed < len(s) else 0.0


def score(dev: CandSet, neg: CandSet, pd: np.ndarray, pn: np.ndarray, k: int | None, rate: float) -> dict:
    bd, bn = best_per_pic(dev, pd, k), best_per_pic(neg, pn, k)
    thr = threshold_for([v[0] for v in bn.values()], len(neg.neg_pics), rate)
    res = {"threshold": thr, "k": k, "n_doc": len(dev.doc_pics), "n_neg": len(neg.neg_pics)}
    for t in TOLS:
        ok = sum(1 for p in dev.doc_pics if p in bd and bd[p][0] >= thr and bd[p][1] <= t)
        res[f"s{int(t * 100)}"] = 100.0 * ok / len(dev.doc_pics)
    res["false"] = sum(1 for v in bn.values() if v[0] >= thr)
    res["false_pct"] = 100.0 * res["false"] / len(neg.neg_pics)
    return res


def per_source(dev: CandSet, pd: np.ndarray, thr: float, k: int | None) -> dict:
    bd = best_per_pic(dev, pd, k)
    out: dict[str, dict] = {}
    for p in dev.doc_pics:
        s = out.setdefault(dev.pics[p]["source"], {"n": 0, "s1": 0, "s2": 0, "s5": 0})
        s["n"] += 1
        if p in bd and bd[p][0] >= thr:
            for t in TOLS:
                s[f"s{int(t * 100)}"] += bd[p][1] <= t
    return {s: {"n": v["n"], **{m: round(100.0 * v[m] / v["n"], 1) for m in ("s1", "s2", "s5")}} for s, v in out.items()}


@torch.no_grad()
def predict(model: DocVerify, cs: CandSet, device: str = "cuda", batch: int = 1024) -> np.ndarray:
    model.eval()
    out = np.zeros(len(cs), np.float32)
    for a in range(0, len(cs), batch):
        sl = slice(a, min(len(cs), a + batch))
        crops = torch.from_numpy(cs.crops[cs.crop[sl]]).to(device)
        x = make_input(crops, torch.from_numpy(cs.aspect[sl]).to(device), model.config)
        out[sl] = torch.softmax(model(x).float(), -1)[:, 1].cpu().numpy()
    return out


def baselines(dev: CandSet, neg: CandSet) -> dict:
    """Selections that need no verifier: the model outline above its confidence gate, and the first Hough candidate."""
    res = {}
    for gate in (0.62, 0.65):
        n = sum(1 for p in neg.neg_pics if ((neg.pic == p) & neg.is_model & (neg.model_conf >= gate)).any())
        row = {"false": n, "false_pct": 100.0 * n / len(neg.neg_pics)}
        for t in TOLS:
            ok = 0
            for p in dev.doc_pics:
                m = (dev.pic == p) & dev.is_model & (dev.model_conf >= gate)
                ok += bool(m.any() and dev.worst[m].min() <= t)
            row[f"s{int(t * 100)}"] = 100.0 * ok / len(dev.doc_pics)
        res[f"model_gate_{gate}"] = row
    return res


def augment(x: torch.Tensor, g: torch.Generator, aug: dict) -> torch.Tensor:
    """x [B,96,96] float in 0..1: flips, contrast, brightness, gamma, noise."""
    b, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(b, 1, 1, device=dev).uniform_(lo, hi, generator=g)  # noqa: E731
    flip = torch.rand(b, device=dev, generator=g)
    x = torch.where((flip < 0.5).view(-1, 1, 1), x.flip(-1), x)
    x = torch.where(((flip > 0.25) & (flip < 0.75)).view(-1, 1, 1), x.flip(-2), x)
    x = x.clamp(0, 1) ** r(1 / aug["gamma"], aug["gamma"])
    x = (x - 0.5) * r(1 - aug["contrast"], 1 + aug["contrast"]) + 0.5 + r(-aug["brightness"], aug["brightness"])
    x = x + torch.randn(x.shape, device=dev, generator=g) * r(0, aug["noise"])
    return x.clamp(0, 1)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        table_cmd()
        return
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(sys.argv[1]).read_text()))))
    tc, d = cfg["train"], cfg["data"]
    run_dir = pth(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    dev_name = "cuda"
    torch.manual_seed(cfg["seed"])
    model = DocVerify(cfg.get("model") or DEFAULT_CONFIG).to(dev_name)

    # training sets, all on the GPU as uint8
    sets, weights = [], []
    for s in d["train"]:
        cs = CandSet(pth(d["root"]) / s["set"])
        sets.append(cs)
        weights.append(s.get("weight", 1.0))
        print(f"{cs.name}: {len(cs)} candidates, {int(cs.label.sum())} positive", flush=True)
    crops = torch.cat([torch.from_numpy(c.crops[c.crop]) for c in sets]).to(dev_name)
    asp = torch.cat([torch.from_numpy(c.aspect) for c in sets]).to(dev_name)
    wcorner = torch.cat([torch.from_numpy(c.worst) for c in sets]).float().to(dev_name)
    lab = torch.cat([torch.from_numpy(c.label) for c in sets]).to(dev_name)
    w = torch.cat([torch.full((len(c),), wt / len(c) * 1e4) for c, wt in zip(sets, weights, strict=True)]).to(dev_name)
    # a candidate of a document-free picture has worst == 9.0 and label 0; positives keep the hard rule unless soft targets are on
    soft = d.get("soft")
    if soft:
        target = ((soft["hi"] - wcorner) / (soft["hi"] - soft["lo"])).clamp(0, 1)
        target = torch.where(lab.bool() | (wcorner < 9.0), target, torch.zeros_like(target))
    else:
        target = lab.float()
    dev = CandSet(pth(d["root"]) / d["dev"])
    neg = CandSet(pth(d["root"]) / d["dev_neg"])
    print(f"dev {len(dev)} cands / {len(dev.doc_pics)} pics; dev_neg {len(neg)} cands / {len(neg.neg_pics)} pics", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    g = torch.Generator(device=dev_name)
    g.manual_seed(cfg["seed"])
    step, best = 0, None
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev_name, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best")
        g.manual_seed(cfg["seed"] + step)
        print(f"resumed at step {step}", flush=True)
    manifest = run_manifest(cfg, {}, BASE / "data/charset-v1.txt")
    prov = "dataset-provided quads and synthetic truth (worst corner within 2% of the diagonal)"
    manifest["data"] = {}
    for c in sets:
        digest = hashlib.sha256((c.root / "cands.jsonl").read_bytes()).hexdigest()
        manifest["data"][c.name] = {"cands_sha256": digest, "label_provenance": prov}
    manifest["parameters"] = sum(p.numel() for p in model.parameters())
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log = (run_dir / "metrics.jsonl").open("a")
    end = min(tc["steps"], until) if until else tc["steps"]
    t0 = time.time()
    run_loss = 0.0
    while step < end:
        model.train()
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, tc)
        idx = torch.multinomial(w, tc["batch"], replacement=True, generator=g)
        x = augment(crops[idx].float() / 255.0, g, d["augment"])
        xin = (x - 0.5) / 0.5
        xin = xin.unsqueeze(1)
        if model.config.get("aspect_channel"):
            xin = torch.cat([xin, aspect_plane(asp[idx])], 1)
        logits = model(xin)
        t = target[idx]
        if soft:
            lp = F.log_softmax(logits, -1)
            loss = -(t * lp[:, 1] + (1 - t) * lp[:, 0]).mean()
        else:
            loss = F.cross_entropy(logits, (t > 0.5).long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run_loss += float(loss)
        if step % tc["log_every"] == 0:
            print(f"step {step} loss {run_loss / tc['log_every']:.4f} {time.time() - t0:.0f}s", flush=True)
            run_loss = 0.0
        if step % tc["eval_every"] == 0 or step == end:
            pd, pn = predict(model, dev), predict(model, neg)
            row = {"step": step}
            for rate in (0.01, 0.02):
                r = score(dev, neg, pd, pn, 4, rate)
                row[f"k4_fp{int(rate * 100)}"] = {m: round(r[m], 2) for m in ("threshold", "s1", "s2", "s5", "false_pct")}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            key = row["k4_fp2"]["s2"] + row["k4_fp1"]["s2"]
            if best is None or key > best:
                best = key
                torch.save({"model": model.state_dict(), "step": step, "config": model.config, "manifest": manifest, "row": row},
                           run_dir / "best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, last)


def table_cmd() -> None:
    a = sys.argv[2:]
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(a[0]).read_text()))))
    d = cfg["data"]
    ck = torch.load(a[1], map_location="cuda", weights_only=False)
    model = DocVerify(ck["config"]).to("cuda")
    model.load_state_dict(ck["model"])
    dev, neg = CandSet(pth(d["root"]) / d["dev"]), CandSet(pth(d["root"]) / d["dev_neg"])
    pd, pn = predict(model, dev), predict(model, neg)
    res = {"step": ck["step"], "baselines": baselines(dev, neg), "rows": []}
    for k in (4, 8):
        for rate in (0.01, 0.02):
            r = score(dev, neg, pd, pn, k, rate)
            r["per_source"] = per_source(dev, pd, r["threshold"], k)
            res["rows"].append(r)
    txt = json.dumps(res, indent=1)
    if "--json" in a:
        Path(a[a.index("--json") + 1]).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
