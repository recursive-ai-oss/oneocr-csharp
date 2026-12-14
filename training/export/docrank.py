# ruff: noqa: E501
"""Exports a candidate ranker (docrank-v1) to the model container and writes its parity fixtures.

Usage: uv run python -m export.docrank export --checkpoint best.pt --config configs/docrank-s2.yaml --out docrank-0.1.0.onm [--version 0.1.0]
       uv run python -m export.docrank fixtures --model docrank.onm --config CONFIG --out testdata/parity/docrank-v1 [--n 8]

The thresholds in `config.postprocess` are picked on the document-free dev pictures with the fp16-rounded weights (what ships), so the dev
table printed here is the fp16 table. Layers are the verifier's: convolution (batch norm folded), ReLU, max-pool, a mean over columns (and
over the four sides of the strip trunk), linear. Inputs and the candidate feature vector are specified in `docrank-architecture.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from export.container import read_container, write_container
from models.docrank import LABELS, N_FEATURES, SIZE, SOURCE_FEATURE, SOURCES, DocRank, container_forward, fold_batch_norm
from train.docrank import make_x, pth
from train.docrank_data import RankSet, evaluate

CROP = {"size": SIZE, "margins": [0.15, 0.6], "gray": "(77 R + 150 G + 29 B + 128) >> 8", "resize": "Auto filter in gamma space",
        "strips": {"sides": 4, "rows": 24, "length": 96, "reach_of_diagonal": 0.06}}  # fmt: skip


@torch.no_grad()
def predict_container(config: dict, tensors: dict[str, torch.Tensor], cs: RankSet, device: str = "cuda", batch: int = 512) -> np.ndarray:
    t = {k: v.to(device) for k, v in tensors.items()}
    out = np.zeros(len(cs), np.float32)
    for a in range(0, len(cs), batch):
        sl = slice(a, min(len(cs), a + batch))
        x = (
            make_x(torch.from_numpy(np.stack([cs.crops[cs.crop[sl]], cs.wide[cs.crop[sl]]], 1)).to(device))
            if config.get("use_crops", True)
            else None
        )
        s = make_x(torch.from_numpy(cs.strips[cs.crop[sl]]).to(device)) if config.get("use_strips") else None
        f = torch.from_numpy(cs.feat[sl]).to(device)
        out[sl] = torch.softmax(container_forward(config, t, x, f, s).float(), -1)[:, 1].cpu().numpy()
    return out


def load_sets(cfg_path: str) -> tuple[RankSet, RankSet, RankSet | None, dict]:
    cfg = json.loads(os.path.expandvars(json.dumps(yaml.safe_load(Path(cfg_path).read_text()))))
    root = pth(cfg["data"]["root"])
    spec = cfg["data"].get("rank") or {}
    easy = RankSet(root / cfg["data"]["dev_easy"], **spec) if cfg["data"].get("dev_easy") else None
    return RankSet(root / cfg["data"]["dev"], **spec), RankSet(root / cfg["data"]["dev_neg"], **spec), easy, spec


def export(a) -> None:
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = DocRank(ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    config = {k: v for k, v in model.config.items() if k != "dropout"}
    tensors = {k: v.half().float() for k, v in fold_batch_norm(model).items()}
    dev, neg, easy, spec = load_sets(a.config)
    pn = predict_container(config, tensors, neg)
    res = evaluate(dev, neg, predict_container(config, tensors, dev), pn)
    if easy is not None:
        for k, v in evaluate(easy, neg, predict_container(config, tensors, easy), pn).items():
            res[k]["easy_s2"], res[k]["easy_s5"] = v["s2"], v["s5"]
    th = {"fp1": res["fp1"]["threshold"], "fp2": res["fp2"]["threshold"]}
    config.update({"labels": list(LABELS), "temperature": 1.0, "crop": CROP, "sources": SOURCES, "source_feature": SOURCE_FEATURE, "n_features": N_FEATURES,
                   "candidates": {"max": spec.get("max_c", 12), "pale_keep": spec.get("pale_keep", 0), "pale_last": spec.get("pale_last", False)},
                   "postprocess": {"threshold": th[a.threshold], "thresholds": th}})  # fmt: skip
    manifest = {
        "architecture": "docrank-v1", "name": "document-ranker", "version": a.version, "license": "MIT OR Apache-2.0",
        "input": {"height": SIZE, "width": SIZE, "channels": 2, "mean": 0.5, "std": 0.5, "invert": False},
        "charset": ["<blank>", *LABELS], "config": config, "calibration": {"raw": "word-mean-max-run", "scripts": {}},
        "provenance": {"step": ck["step"], "train_config": ck["manifest"]["config"],
                       "run": {k: ck["manifest"].get(k) for k in ("seed", "git_commit", "data", "parameters")}},
    }  # fmt: skip
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_container(out, manifest, {k: v.numpy() for k, v in fold_batch_norm(model).items()}, version=1)
    _, back = read_container(out)
    assert all((back[k] == tensors[k].numpy()).all() for k in tensors), "round trip mismatch"
    params = sum(v.size for v in back.values())
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    m = model.cpu().eval()
    x = torch.randn(1, 2, SIZE, SIZE)
    s = torch.randn(1, 4, 24, SIZE)
    f = torch.randn(1, N_FEATURES)
    with torch.no_grad():
        for _ in range(10):
            m(x, f, s if m.sconv else None)
        t0 = time.perf_counter()
        for _ in range(100):
            m(x, f, s if m.sconv else None)
    ms = (time.perf_counter() - t0) / 100 * 1000
    print(json.dumps({"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size,
                      "parameters": params, "fp16_kb": round(params * 2 / 1e3, 1), "cpu_ms_per_candidate_1thread": round(ms, 3),
                      "thresholds": th, "dev_fp16": res}, indent=1))  # fmt: skip


def fixtures(a) -> None:
    manifest, tensors = read_container(a.model)
    config = manifest["config"]
    t = {k: torch.from_numpy(v) for k, v in tensors.items()}
    dev, neg, easy, _ = load_sets(a.config)
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    pick = []
    for cs, n in ((dev, (a.n + 2) // 3), (neg, (a.n + 2) // 3), *(((easy, a.n // 3),) if easy is not None else ())):
        good = np.nonzero(cs.worst <= 0.02)[0]
        bad = np.nonzero(cs.worst > 0.02)[0]
        for i in range(n):
            pool = good if (i % 2 == 0 and len(good)) else bad
            pick.append((cs, int(rng.choice(pool))))
    rows, floor = [], {}
    for cs, i in pick:
        crops = torch.from_numpy(np.stack([cs.crops[cs.crop[i]], cs.wide[cs.crop[i]]]))
        strips = torch.from_numpy(cs.strips[cs.crop[i]])
        x, s = make_x(crops)[None], make_x(strips)[None]
        f = torch.from_numpy(cs.feat[i])[None]
        o32, o64 = {}, {}
        l32 = container_forward(config, t, x, f, s, out=o32)
        l64 = container_forward(config, t, x.double(), f.double(), s.double(), torch.float64, out=o64)
        name = f"{cs.name}-c{i}"
        (out / "data" / f"{name}.crops.u8").write_bytes(crops.numpy().tobytes())
        (out / "data" / f"{name}.strips.u8").write_bytes(strips.numpy().tobytes())
        entries = []
        layers = [("features", f[0]), *o32.items(), ("logits", l32[0])]
        ref64 = {**o64, "logits": l64[0]}
        for lname, arr in layers:
            arr = arr.contiguous().float()
            fl = out / "data" / f"{name}.{lname}.f32"
            fl.write_bytes(arr.numpy().astype("<f4").tobytes())
            assert fl.stat().st_size < 1_000_000
            entries.append(
                {"name": lname, "shape": list(arr.shape), "file": f"data/{fl.name}", "sha256": hashlib.sha256(fl.read_bytes()).hexdigest()}
            )
            if lname in ref64:
                d = float((arr.double() - ref64[lname].contiguous().double()).abs().max())
                floor[lname] = max(floor.get(lname, 0.0), d)
        rows.append({"id": name, "set": cs.name, "crops": f"data/{name}.crops.u8", "strips": f"data/{name}.strips.u8", "layers": entries,
                     "probabilities": torch.softmax(l32, -1)[0].tolist(), "correct": bool(cs.worst[i] <= 0.02)})  # fmt: skip
    doc = {"architecture": "docrank-v1", "model": "model.onm", "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
           "dtype": "float32 little-endian, row-major", "crops_bytes": "2 x 96 x 96 uint8 gray (15% margin, then 60% margin)",
           "strips_bytes": "4 x 24 x 96 uint8 gray", "feature_vector": N_FEATURES,
           "fp32_vs_fp64_floor_max_abs": floor, "candidates": rows}  # fmt: skip
    (out / "fixtures.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(rows)} candidates -> {out}; floor {json.dumps(floor)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--config", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--version", default="0.1.0")
    e.add_argument("--threshold", default="fp2")
    f = sub.add_parser("fixtures")
    f.add_argument("--model", required=True)
    f.add_argument("--config", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    export(a) if a.cmd == "export" else fixtures(a)


if __name__ == "__main__":
    main()
