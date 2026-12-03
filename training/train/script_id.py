"""Trains the script identifier (models/script_id.py) on the clean line packs, degraded on the GPU; resumable; selected on dev crops.

Usage: uv run python -m train.script_id CONFIG.yaml [--until STEP]
       uv run python -m train.script_id report CONFIG.yaml CHECKPOINT [--json OUT]

Classes are language groups (models.script_id.LABELS). Every class is drawn equally often in a batch from its train and rare packs, only lines
that hold at least one letter of the class's script (a line of ASCII digits says nothing about the script) and degraded with the family
recognizers' training ranges at height 32 (the Latin recognizer's input height, which is what the engine hands an identifier).
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data.families_ms import FAMILIES, script_of
from degrade.gpu import degrade
from eval.ms_lines import DevSet
from models.script_id import LABELS, ScriptID
from train.data import to_input
from train.run import lr_at, pad_group, run_manifest, sha256_file

BASE = Path(__file__).resolve().parents[1]
CLASS_OF_LANG = {"ar": "arab", "fa": "arab", "ur": "arab", "he": "hebr", "latn": "latn", **{k: k for k, _ in LABELS}}
LANG_SCRIPTS = {"latn": {"Latn", "Grek", "Cyrl"}, "zh-Hans": {"Hani"}, "zh-Hant": {"Hani"}, "ja": {"Hani", "Hira", "Kana"}, "ko": {"Hang", "Hani"},
                "arab": {"Arab"}, "hebr": {"Hebr"}, "hi": {"Deva"}, "bn": {"Beng"}, "ta": {"Taml"}, "te": {"Telu"}, "gu": {"Gujr"},
                "pa": {"Guru"}, "kn": {"Knda"}, "ml": {"Mlym"}, "or": {"Orya"}}  # fmt: skip


def has_script_letter(text: str, cls: str) -> bool:
    want = LANG_SCRIPTS[cls]
    return any(script_of(c) in want for c in text)


class IdPacks:
    def __init__(self, items: list[tuple[Path, str]]):
        self.mms: list[np.memmap] = []
        self.rows: list[tuple[int, int, int, int]] = []  # pack, offset, h, w
        self.cls: list[int] = []
        self.by_class: dict[int, list[int]] = {}
        self.packs: list[dict] = []
        names = [n for n, _ in LABELS]
        for d, cls in items:
            rows = [json.loads(ln) for ln in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
            self.mms.append(np.memmap(d / "clean.u8", dtype=np.uint8, mode="r"))
            self.packs.append({"dir": d.name, "class": cls, "lines": len(rows), "labels_sha256": sha256_file(d / "labels.jsonl")})
            for r in rows:
                if not has_script_letter(r["text"], cls):
                    continue
                self.by_class.setdefault(names.index(cls), []).append(len(self.rows))
                self.rows.append((len(self.mms) - 1, r["off"], r["h"], r["w"]))
                self.cls.append(names.index(cls))

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        wmax = max(self.rows[i][3] for i in idx)
        x = np.full((len(idx), 1, 48, wmax), 255, dtype=np.uint8)
        for k, i in enumerate(idx):
            p, off, h, w = self.rows[i]
            x[k, 0, :, :w] = self.mms[p][off : off + h * w].reshape(h, w)
        return torch.from_numpy(x), torch.tensor([self.rows[i][3] for i in idx])


def pack_dirs(root: Path, prefix: str, kinds: tuple[str, ...]) -> list[Path]:
    out = []
    for kind in kinds:
        out += sorted(p for p in root.glob(f"{prefix}_{kind}*") if (p / "labels.jsonl").exists())
    return out


def dev_sets(dev_root: Path, height: int, limit: int | None = None) -> list[tuple[str, str, DevSet]]:
    """(language, class, crops) for every dev directory: <dev_root>/<family>/<language>."""
    out = []
    for fname, fam in FAMILIES.items():
        if fname == "arhe":  # the same crops as arab and hebr (linked)
            continue
        for lang in fam["langs"]:
            d = dev_root / fname / lang
            if d.exists():
                out.append((lang, CLASS_OF_LANG[lang], DevSet(d, ["<blank>"], height, limit)))
    return out


@torch.no_grad()
def predict(model: ScriptID, data: DevSet, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    order = sorted(range(len(data)), key=lambda i: data.widths[i])
    probs = np.zeros((len(data), len(LABELS)), dtype=np.float32)
    for s in range(0, len(order), 128):
        idx = order[s : s + 128]
        x, w = data.batch(idx)
        probs[idx] = torch.softmax(model(to_input(x, device), w).float(), -1).cpu().numpy()
    return probs.argmax(1), probs.max(1)


def evaluate(model: ScriptID, sets, device: str = "cuda") -> dict:
    names = [n for n, _ in LABELS]
    res: dict = {"languages": {}, "kinds": {}}
    tot = ok = fam_ok = 0
    for lang, cls, data in sets:
        pred, conf = predict(model, data, device)
        keep = [i for i, r in enumerate(data.rows) if has_script_letter(r["text"], cls)]
        right = np.array([pred[i] == names.index(cls) for i in keep])
        # routing only needs the family recognizer: zh-Hans and zh-Hant share one (script Hani), so mixing them up is harmless
        fam_ok += int(sum(LABELS[pred[i]][1] == LABELS[names.index(cls)][1] for i in keep))
        res["languages"][lang] = {"lines": len(keep), "acc": float(right.mean()) if len(keep) else None,
                                  "confident_share": float(np.mean([conf[i] >= 0.5 for i in keep])) if keep else None}  # fmt: skip
        tot += len(keep)
        ok += int(right.sum())
        for n, i in enumerate(keep):
            r = data.rows[i]
            letters = sum(1 for c in r["text"] if script_of(c) in LANG_SCRIPTS[cls])
            for k in ("all", "mixed" if r["src"] == "mixed" else "plain", "vertical" if r["vertical"] else "horizontal",
                      "short(<=3 letters)" if letters <= 3 else "4-8 letters" if letters <= 8 else "9+ letters",
                      "scan" if r["degr"] == "heldout" else "clean"):
                a = res["kinds"].setdefault(k, [0, 0, 0])
                a[0] += int(right[n])
                a[1] += 1
                a[2] += int(conf[i] >= 0.5 and right[n])
    res["acc"] = ok / max(1, tot)
    res["family_acc"] = fam_ok / max(1, tot)
    res["kinds"] = {k: {"acc": a[0] / a[1], "lines": a[1], "confident_and_right": a[2] / a[1]} for k, a in res["kinds"].items()}
    return res


@torch.no_grad()
def fit_temperature(model: ScriptID, sets, device: str = "cuda") -> dict:
    """Single temperature minimising the negative log-likelihood of the right class on the calibration crops (family-level target)."""
    names = [n for n, _ in LABELS]
    logits, tgt = [], []
    model.eval()
    for lang, cls, data in sets:
        order = sorted(range(len(data)), key=lambda i: data.widths[i])
        out = np.zeros((len(data), len(LABELS)), dtype=np.float32)
        for s in range(0, len(order), 128):
            idx = order[s : s + 128]
            x, w = data.batch(idx)
            out[idx] = model(to_input(x, device), w).float().cpu().numpy()
        for i, r in enumerate(data.rows):
            if has_script_letter(r["text"], cls):
                logits.append(out[i])
                tgt.append(names.index(cls))
    z, y = torch.tensor(np.array(logits)), torch.tensor(tgt)
    best = (1e9, 1.0)
    for T in np.arange(0.5, 4.01, 0.05):
        lp = torch.log_softmax(z / T, -1)
        nll = float(-lp[torch.arange(len(y)), y].mean())
        best = min(best, (nll, float(T)))
    return {"temperature": round(best[1], 2), "nll": best[0], "lines": len(y)}


def main() -> None:
    until = int(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    report = sys.argv[1] == "report"
    calibrate = sys.argv[1] == "calibrate"  # CONFIG CHECKPOINT CALIB_ROOT: fit the temperature, print it as JSON
    cfg = yaml.safe_load(Path(sys.argv[2 if report or calibrate else 1]).read_text(encoding="utf-8"))
    cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
    tc = cfg["train"]
    dev = "cuda"
    height = 32
    sets = dev_sets(Path(sys.argv[4] if calibrate else cfg["data"]["dev_root"]), height)
    if calibrate:
        ck = torch.load(sys.argv[3], map_location=dev, weights_only=False)
        model = ScriptID(ck["config"]).to(dev)
        model.load_state_dict(ck["model"])
        print(json.dumps(fit_temperature(model, sets)))
        return
    if report:
        ck = torch.load(sys.argv[3], map_location=dev, weights_only=False)
        model = ScriptID(ck["config"]).to(dev)
        model.load_state_dict(ck["model"])
        res = evaluate(model, sets)
        print(json.dumps(res, indent=1))
        if "--json" in sys.argv:
            Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    seed = cfg["seed"]
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    model = ScriptID(cfg.get("model")).to(dev)
    side = {**yaml.safe_load((BASE / "configs/ms-degrade.yaml").read_text(encoding="utf-8"))["gpu_degrade"]["train"], "out_h": height}
    items = []
    for cls, prefixes in cfg["data"]["classes"].items():
        for prefix in prefixes:
            for root in cfg["data"]["roots"]:
                items += [(d, cls) for d in pack_dirs(Path(root), prefix, tuple(cfg["data"]["kinds"])) if d.name.endswith(("s00", "s01")) or "-s" not in d.name]
    train = IdPacks(items)
    per = tc["batch"] // len(LABELS)
    print(f"{len(train.rows)} lines, per class {[len(v) for _, v in sorted(train.by_class.items())]}", flush=True)
    manifest = run_manifest(cfg, {}, BASE / "data/charset-v1.txt")
    manifest["data"] = {"packs": train.packs, "label_provenance": "exact-truth synthetic lines (gen.ms_lines, gen.id_latin)"}
    manifest["parameters"] = sum(p.numel() for p in model.parameters())
    if not (run_dir / "run_manifest.json").exists():
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    step, best = 0, -1.0
    ckpt = run_dir / "ckpt-latest.pt"
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
    log = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")
    stop = tc["steps"] if until is None else min(until, tc["steps"])
    gen = torch.Generator(device=dev)
    t0 = time.time()

    def save(path: Path) -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "config": model.config,
                    "manifest": manifest}, path)  # fmt: skip

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

    run_loss = 0.0
    while step < stop:
        rng = random.Random(seed * 7919 + step)
        idx = [rng.choice(v) for _, v in sorted(train.by_class.items()) for _ in range(per)]
        x, w = train.batch(idx)
        y = torch.tensor([train.cls[i] for i in idx], device=dev)
        gen.manual_seed(seed * 1_000_003 + step)
        gx, gw, _ = degrade(x.to(dev), w.to(dev), side, gen)
        gl = gw.tolist()
        xp, wp = pad_group([gx[k : k + 1, :, :, : int(gl[k])].float() for k in range(gx.shape[0])], [int(v) for v in gl])
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        model.train()
        loss = F.cross_entropy(model(to_input(xp.round().clamp(0, 255), dev), wp), y, label_smoothing=0.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run_loss += loss.item()
        if step % tc["log_every"] == 0:
            emit({"step": step, "loss": run_loss / tc["log_every"], "elapsed_s": round(time.time() - t0, 1)})
            run_loss = 0.0
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            res = evaluate(model, sets)
            emit({"step": step, "dev_acc": res["acc"], "family_acc": res["family_acc"], "short": res["kinds"].get("short(<=3 letters)", {}).get("acc")})
            if res["family_acc"] > best:
                best = res["family_acc"]
                save(run_dir / "best.pt")
        if step % tc["ckpt_every"] == 0 or step == stop:
            save(ckpt)
    if step >= tc["steps"]:
        save(run_dir / "final.pt")


if __name__ == "__main__":
    main()
