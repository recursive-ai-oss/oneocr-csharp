"""Exports the document outline network to model container v1 (architecture `docoutline-v1`) and writes parity fixtures.

    uv run python -m export.outline --checkpoint best.pt --out document-outline.onm --version 0.1.0 [--data-manifest M.json]
    uv run python -m export.outline fixtures --model document-outline.onm --val DIR --out testdata/parity/docoutline-v1

Layout per the spec: tensors `stem`, `stage<i>.<j>.dw|pw`, `lat<i>`, `smooth8.dw|pw`, `smooth4.dw|pw`, `trunk.dw|pw`, `seg_out`,
`corner_out`, `offset_out` (each `.weight`, `.bias`, batch norm folded in float64 then rounded to fp16), `present.weight|bias`.

Fixtures: a seeded random input at a small canvas (96) with every layer's output in float32 and the float64 floor, plus a few real
synthetic pictures at the full canvas given as uint8 (the C# side builds the canvas itself) with the final maps and the extraction result.
Raw little-endian float32, each file under 1 MB; the manifest `fixtures.json` lists names, shapes and SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from export.container import read_container, write_container
from models.outline import DEFAULT, DocOutline, count_macs, count_params, extract
from models.outline import POST as POSTPROCESS
from train.outline import canvas_of_dump, load_dump, normalize, plane_channels, scaled_wh

INPUT = {"height": 320, "channels": 3, "mean": 0.5, "std": 0.5, "invert": False}


def fold(model: DocOutline) -> OrderedDict[str, torch.Tensor]:
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    model = model.eval()

    def conv_bn(path, seq):
        conv, bn = seq[0], seq[1]
        w = conv.weight.detach().double()
        scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
        out[f"{path}.weight"] = (w * scale.view(-1, 1, 1, 1)).float()
        out[f"{path}.bias"] = (bn.bias.detach().double() - bn.running_mean.detach().double() * scale).float()

    def plain(path, m):
        out[f"{path}.weight"] = m.weight.detach().float()
        out[f"{path}.bias"] = m.bias.detach().float()

    def dw(path, blk):
        conv_bn(f"{path}.dw", blk.dw)
        conv_bn(f"{path}.pw", blk.pw)

    conv_bn("stem", model.stem)
    for i, st in enumerate(model.stages):
        for j, blk in enumerate(st):
            dw(f"stage{i}.{j}", blk)
    for i, m in enumerate(model.lat):
        plain(f"lat{i}", m)
    dw("smooth8", model.smooth8)
    dw("smooth4", model.smooth4)
    dw("trunk", model.trunk)
    for j, blk in enumerate(model.trunk_extra):
        dw(f"trunk{j + 1}", blk)
    plain("seg_out", model.seg_out)
    plain("corner_out", model.corner_out)
    plain("offset_out", model.offset_out)
    if model.cfg["presence"] == "mlp":
        plain("present_hidden", model.present_hidden)
    plain("present", model.present)
    return out


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class Folded:
    """The exported graph on plain tensors; dtype float64 gives the exact reference for error floors."""

    def __init__(self, cfg: dict, tensors: dict[str, torch.Tensor], dtype=torch.float32):
        self.cfg = cfg
        self.t = {k: v.to(dtype) for k, v in tensors.items()}

    def conv(self, name, x, stride=1, groups=1, relu=True):
        w, b = self.t[f"{name}.weight"], self.t[f"{name}.bias"]
        y = F.conv2d(x, w, b, stride, w.shape[-1] // 2, groups=groups)
        return F.relu(y) if relu else y

    def block(self, name, x, stride=1):
        return self.conv(f"{name}.pw", self.conv(f"{name}.dw", x, stride, groups=x.shape[1]))

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        c, o = self.cfg, OrderedDict()
        h = o["stem"] = self.conv("stem", x, 2)
        feats = []
        for i, d in enumerate(c["depths"]):
            for j in range(d):
                h = self.block(f"stage{i}.{j}", h, 2 if j == 0 else 1)
            o[f"stage{i}"] = h
            feats.append(h)
        l4, l8, l16, l32 = (self.conv(f"lat{i}", f, relu=False) for i, f in enumerate(feats))
        p16 = l16 + up2(l32)
        o["p8"] = p8 = self.block("smooth8", l8 + up2(p16))
        o["p4"] = p4 = self.block("smooth4", l4 + up2(p8))
        o["trunk"] = t = self.block("trunk", p4)
        for j in range(self.cfg.get("trunk_depth", 1) - 1):
            t = self.block(f"trunk{j + 1}", t)
        o["trunk"] = t
        o["seg"] = self.conv("seg_out", t, relu=False)
        o["corner"] = self.conv("corner_out", t, relu=False)
        o["offset"] = self.conv("offset_out", t, relu=False)
        if self.cfg.get("presence", "linear") == "mlp":
            v = torch.cat([feats[2].mean((2, 3)), feats[3].mean((2, 3)), t.mean((2, 3)), torch.sigmoid(o["seg"]).mean((2, 3)), torch.sigmoid(o["corner"]).mean((2, 3))], 1)
            hid = F.relu(F.linear(v, self.t["present_hidden.weight"], self.t["present_hidden.bias"]))
            o["present"] = F.linear(hid, self.t["present.weight"], self.t["present.bias"])
        else:
            o["present"] = F.linear(feats[3].mean((2, 3)), self.t["present.weight"], self.t["present.bias"])
        return o


def export(ck: dict, path: Path, version: str, provenance: dict, gate: float | None = None) -> dict:
    model = DocOutline(ck["cfg"])
    model.load_state_dict(ck["model"])
    cfg = {k: model.cfg[k] for k in ("canvas", "margin", "stem", "widths", "depths", "fpn", "head")}
    for k in ("in_ch", "presence", "pres_hidden", "planes", "trunk_depth"):  # additive keys, written only when the model uses them
        if k in model.cfg and model.cfg[k] != DEFAULT.get(k):
            cfg[k] = model.cfg[k]
    cfg["postprocess"] = dict(POSTPROCESS)
    if gate is not None:  # the least confidence at which the outline is trusted by the guided search; picked on real document-free dev pictures
        cfg["postprocess"]["gate"] = gate
    manifest = {
        "architecture": "docoutline-v1",
        "name": "document-outline",
        "version": version,
        "license": "MIT OR Apache-2.0",
        "input": {**INPUT, "height": cfg["canvas"], "channels": model.cfg["in_ch"], **({"planes": model.cfg["planes"], "contract": 1} if model.cfg.get("planes") else {})},
        "charset": [],  # no output alphabet (the spec allows it absent or empty)
        "config": cfg,
        "calibration": {"raw": "word-mean-max-run", "scripts": {}},  # the version-1 envelope needs the member; no confidence curve yet
        "provenance": {"step": ck.get("step"), "val": ck.get("val", {}).get("all"), **provenance},
    }
    write_container(path, manifest, {k: v.numpy() for k, v in fold(model).items()}, version=1)
    return manifest


def latency_ms(model: DocOutline, reps: int = 30) -> float:
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    m = model.cpu().eval()
    s = m.cfg["canvas"]
    x = torch.randn(1, m.cfg["in_ch"], s, s)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        dt = (time.perf_counter() - t) / reps
    torch.set_num_threads(prev)
    return dt * 1000


def write_f32(out: Path, name: str, arr: np.ndarray) -> dict:
    f = out / "data" / name
    f.parent.mkdir(parents=True, exist_ok=True)
    b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    assert len(b) < 1_000_000, (name, len(b))
    f.write_bytes(b)
    return {"file": f"data/{name}", "shape": list(arr.shape), "sha256": hashlib.sha256(b).hexdigest()}


def fixtures(a) -> None:
    manifest, tensors = read_container(a.model)
    cfg = manifest["config"]
    t = {k: torch.from_numpy(v) for k, v in tensors.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref32, ref64 = Folded(cfg, t), Folded(cfg, t, torch.float64)
    g = torch.Generator().manual_seed(197)
    small = 96
    x = torch.randn(1, cfg.get("in_ch", 3), small, small, generator=g).clamp(-1, 1)
    o32, o64 = ref32.forward(x), ref64.forward(x.double())
    layers, floor = [], {}
    layers.append({"name": "input", **write_f32(out, "small.input.f32", x[0].numpy())})
    for k, v in o32.items():
        layers.append({"name": k, **write_f32(out, f"small.{k}.f32", v[0].numpy())})
        floor[k] = float((v.double() - o64[k]).abs().max())
    pics = []
    imgs = np.load(Path(a.val) / "images.npy", mmap_mode="r")
    meta = [json.loads(line) for line in open(Path(a.val) / "meta.jsonl")]
    cors = np.load(Path(a.val) / "corners.npy")
    picked = [i for i, m in enumerate(meta) if m["presence"]][:: max(1, len(meta) // 40)][:2] + [i for i, m in enumerate(meta) if m["scene"] == "empty"][:1]
    if cfg.get("in_ch", 3) > 3:  # plane models: the runtime builds the planes, so only the small random input is a fixture here
        picked = []
    C = cfg["canvas"]
    for i in picked:
        w0, h0 = meta[i]["size"]
        w, h = (int(v) for v in scaled_wh(np.array([[w0, h0]]), C)[0])  # a canvas above 320 enlarges the stored picture, as the library's resize does
        ox, oy = (C - w) // 2, (C - h) // 2
        canvas = np.full((C, C, 3), 128, dtype=np.uint8)  # the neutral value 0.5 * 255 rounded; the C# side builds exactly 0.5 after normalising
        pic = np.asarray(Image.fromarray(np.array(imgs[i][:h0, :w0])).resize((w, h), Image.BILINEAR)) if (w, h) != (w0, h0) else imgs[i][:h, :w]
        canvas[oy : oy + h, ox : ox + w] = pic
        xin = (torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
        xin[:, :oy, :] = 0
        xin[:, oy + h :, :] = 0
        xin[:, :, :ox] = 0
        xin[:, :, ox + w :] = 0
        o = ref32.forward(xin[None])
        r = extract(o["seg"][0, 0].numpy(), o["corner"][0, 0].numpy(), o["offset"][0].numpy(), float(o["present"][0, 0]), cfg, cfg.get("postprocess"))
        (out / "data").mkdir(exist_ok=True)
        pf = out / "data" / f"pic{i}.canvas.u8"
        pf.write_bytes(canvas.tobytes())
        ent = {"id": i, "canvas_u8": f"data/{pf.name}", "canvas_shape": [C, C, 3], "picture": {"x0": ox, "y0": oy, "width": w, "height": h},
               "truth_corners_px": (cors[i] * np.array([w, h])).tolist() if meta[i]["presence"] else None, "outputs": []}  # fmt: skip
        for k in ("seg", "corner", "offset", "present"):
            ent["outputs"].append({"name": k, **write_f32(out, f"pic{i}.{k}.f32", o[k][0].numpy())})
        ent["extraction"] = None if r is None else {"quad_canvas_px": r["quad"].tolist(), "confidence": r["confidence"], "supported": r["supported"]}
        pics.append(ent)
    if cfg.get("planes"):  # plane models: inputs are the library dumper's canvas planes of two positive pictures and one without a document
        dump = load_dump(a.val)
        sel = plane_channels(cfg["planes"])
        whs = np.array([m["size"] for m in meta], dtype=np.int64)
        pos = [i for i, m in enumerate(meta) if m["presence"]][:: max(1, len(meta) // 40)][:2]
        for i in pos:
            dd = torch.from_numpy(np.array(dump[i : i + 1]))
            xc, org = canvas_of_dump(dd, whs[i : i + 1], cfg["canvas"], sel)
            o = ref32.forward(normalize(xc))
            r = extract(o["seg"][0, 0].numpy(), o["corner"][0, 0].numpy(), o["offset"][0].numpy(), float(o["present"][0, 0]), cfg, cfg.get("postprocess"))
            (out / "data").mkdir(exist_ok=True)
            raw = np.ascontiguousarray(dump[i])  # [10, C, C] uint8; split in two files to stay under 1 MB each
            for part, sl in (("a", slice(0, 5)), ("b", slice(5, 10))):
                (out / "data" / f"pic{i}.planes_{part}.u8").write_bytes(raw[sl].tobytes())
            ent = {"id": i, "planes_u8": [f"data/pic{i}.planes_a.u8", f"data/pic{i}.planes_b.u8"], "planes_shape": [10, cfg["canvas"], cfg["canvas"]], "used_channels": sel,
                   "outputs": [{"name": k, **write_f32(out, f"pic{i}.{k}.f32", o[k][0].numpy())} for k in ("seg", "corner", "offset", "present")]}  # fmt: skip
            ent["extraction"] = None if r is None else {"quad_canvas_px": r["quad"].tolist(), "confidence": r["confidence"], "supported": r["supported"]}
            pics.append(ent)
    doc = {"architecture": "docoutline-v1", "model": "model.onm", "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
           "dtype": "float32 little-endian, row-major, CHW", "small_canvas": small, "fp32_vs_fp64_floor_max_abs": floor,
           "layers": layers, "pictures": pics}  # fmt: skip
    (out / "fixtures.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{len(layers)} layer tensors, {len(pics)} pictures -> {out}; floor {json.dumps(floor)}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "fixtures":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser()
        ap.add_argument("--model", required=True)
        ap.add_argument("--val", required=True, help="a synthetic set directory (gen.outline_scene make)")
        ap.add_argument("--out", required=True)
        fixtures(ap.parse_args())
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--gate", type=float, help="written as config.postprocess.gate")
    ap.add_argument("--data-manifest", help="JSON listing every data source and licence, recorded in the provenance")
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    prov = {"data": json.loads(Path(a.data_manifest).read_text())} if a.data_manifest else {}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(ck, out, a.version, prov, a.gate)
    written, tensors = read_container(out)
    model = DocOutline(ck["cfg"])
    model.load_state_dict(ck["model"])
    ref = {k: v.half().float().numpy() for k, v in fold(model.eval()).items()}
    assert all((tensors[k] == ref[k]).all() for k in ref) and set(tensors) == set(ref), "round trip mismatch"
    print(json.dumps({"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "parameters": count_params(model),
                      "macs_m": round(count_macs(model) / 1e6, 1), "cpu_ms_1thread": round(latency_ms(model), 2)}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
