"""Trains the script identifier (models/script_id.py) on the clean line packs, degraded on the GPU; resumable; selected on dev crops.

Usage: uv run python -m train.script_id CONFIG.yaml [--until STEP]
       uv run python -m train.script_id report CONFIG.yaml CHECKPOINT [--json OUT]

Classes are language groups (models.script_id.LABELS). Every class is drawn equally often in a batch from its train and rare packs, only lines
that hold at least one letter of the class's script (a line of ASCII digits says nothing about the script) and degraded with the family
recognizers' training ranges at height 32 (the Latin recognizer's input height, which is what the engine hands an identifier).
"""

from __future__ import annotations

import io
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
from PIL import Image

from data.families_ms import FAMILIES, script_of
from degrade.gpu import degrade
from eval.ms_lines import DevSet
from models.script_id import DEFAULT_CONFIG, LABELS, ScriptID, use_labels
from train.data import to_input
from train.run import lr_at, pad_group, run_manifest, sha256_file

BASE = Path(__file__).resolve().parents[1]
CLASS_OF_LANG = {"seg7": "seg7", "ar": "arab", "fa": "arab", "ur": "arab", "he": "hebr", "latn": "latn", **{k: k for k, _ in LABELS}}
LANG_SCRIPTS = {"latn": {"Latn", "Grek", "Cyrl"}, "zh-Hans": {"Hani"}, "zh-Hant": {"Hani"}, "ja": {"Hani", "Hira", "Kana"}, "ko": {"Hang", "Hani"},
                "arab": {"Arab"}, "hebr": {"Hebr"}, "hi": {"Deva"}, "bn": {"Beng"}, "ta": {"Taml"}, "te": {"Telu"}, "gu": {"Gujr"},
                "pa": {"Guru"}, "kn": {"Knda"}, "ml": {"Mlym"}, "or": {"Orya"}, "seg7": set()}  # fmt: skip


def has_script_letter(text: str, cls: str) -> bool:
    if cls == "seg7":  # a display line is judged by its look, not by letters
        return True
    want = LANG_SCRIPTS[cls]
    return any(script_of(c) in want for c in text)


def distractor(rng: random.Random, h: int = 48) -> np.ndarray:
    """Marks the page stage hands the identifier that are not text in any script: a bullet, a rule, a dash run, a few specks. They are
    Latin-page furniture, so they carry the Latin label (the identifier must not name another script for them)."""
    w = rng.randint(h // 2, 6 * h)
    c = np.full((h, w), 255, dtype=np.uint8)
    ink = rng.randint(0, 90)
    kind = rng.choice(("bullet", "rule", "dashes", "specks", "underscore"))
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == "bullet":
        r = rng.uniform(0.08, 0.22) * h
        cx, cy = rng.uniform(r + 1, max(r + 2, w - r - 1)), h / 2 + rng.uniform(-0.1, 0.1) * h
        c[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = ink
    elif kind == "rule":
        t0 = rng.randint(1, 3)
        y0 = rng.randint(h // 3, 2 * h // 3)
        c[y0 : y0 + t0, :] = ink
    elif kind == "underscore":
        y0 = rng.randint(2 * h // 3, h - 4)
        c[y0 : y0 + rng.randint(1, 3), rng.randint(0, w // 4) :] = ink
    elif kind == "dashes":
        y0, x0 = rng.randint(h // 3, 2 * h // 3), 2
        while x0 < w - 6:
            n = rng.randint(h // 6, h // 2)
            c[y0 : y0 + 2, x0 : x0 + n] = ink
            x0 += n + rng.randint(3, h // 2)
    else:
        for _ in range(rng.randint(1, 6)):
            s = rng.randint(1, 3)
            y0, x0 = rng.randint(0, h - s), rng.randint(0, max(0, w - s))
            c[y0 : y0 + s, x0 : x0 + s] = ink
    return c


def augment(c: np.ndarray, rng: random.Random, aug: dict, cls: int) -> np.ndarray:
    """Makes a renderer crop look like what the page stage cuts: short pieces of a line, extra margin, a sliver of a neighbouring line."""
    h, w = c.shape
    if LABELS[cls][0] == "latn" and rng.random() < aug.get("distractor", 0.0):
        return distractor(rng, h)
    if rng.random() < aug.get("window", 0.0) and w > 2 * h:  # one to four characters, about one em each
        n = int(rng.randint(1, 4) * h * rng.uniform(0.8, 1.1))
        n = min(n, w)
        s = rng.randint(0, w - n)
        win = c[:, s : s + n]
        if win.min() < 160:  # a window that landed in a gap says nothing: keep the whole line then
            c = win
    if rng.random() < aug.get("lowres", 0.0) and LABELS[cls][0] != "seg7":  # small, soft, faint, noisy text as on receipts, phone photos and small screen text
        f = rng.uniform(1.5, 5.0)
        im = Image.fromarray(c).resize((max(4, int(c.shape[1] / f)), max(4, int(h / f))), Image.BILINEAR).resize((c.shape[1], h), Image.BICUBIC)
        a = np.asarray(im).astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        contrast = rng.uniform(0.25, 1.0)
        a = hi - (hi - a) * contrast
        a += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0, 14), a.shape)
        c = np.clip(a, 0, 255).astype(np.uint8)
    bg = int(np.median(np.concatenate([c[0], c[-1]])))
    if rng.random() < aug.get("margin", 0.0):
        left, right = rng.randint(0, h // 2), rng.randint(0, h // 2)
        c = np.pad(c, ((0, 0), (left, right)), constant_values=bg)
    if rng.random() < aug.get("sliver", 0.0):
        c = np.array(c)
        ink = int(c.min())
        thick = rng.randint(1, 3)
        x0 = rng.randint(0, max(0, c.shape[1] // 2))
        x1 = rng.randint(x0 + 1, c.shape[1])
        if rng.random() < 0.5:
            c[:thick, x0:x1] = ink
        else:
            c[-thick:, x0:x1] = ink
    return c


class IdPacks:
    def __init__(self, items: list[tuple[Path, str]]):
        self.mms: list[np.memmap] = []
        self.rows: list[tuple[int, int, int, int]] = []  # pack, offset, h, w
        self.cls: list[int] = []
        self.by_class: dict[int, list[int]] = {}
        self.vertical: dict[int, list[int]] = {}  # lines stored turned a quarter turn counter-clockwise, as the page stage feeds them
        self.packs: list[dict] = []
        names = [n for n, _ in LABELS]
        for d, cls in items:
            rows = [json.loads(ln) for ln in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
            self.mms.append(np.memmap(d / "clean.u8", dtype=np.uint8, mode="r"))
            self.packs.append({"dir": d.name, "class": cls, "lines": len(rows), "labels_sha256": sha256_file(d / "labels.jsonl")})
            for r in rows:
                if cls != "latn" and not has_script_letter(r["text"], cls):  # digits-only Latin lines (prices, numbers) are Latin page text too
                    continue
                self.by_class.setdefault(names.index(cls), []).append(len(self.rows))
                if r.get("vertical"):
                    self.vertical.setdefault(names.index(cls), []).append(len(self.rows))
                self.rows.append((len(self.mms) - 1, r["off"], r["h"], r["w"]))
                self.cls.append(names.index(cls))

    def batch(self, idx: list[int], rng: random.Random | None = None, aug: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        crops = []
        for i in idx:
            p, off, h, w = self.rows[i]
            c = np.array(self.mms[p][off : off + h * w].reshape(h, w))
            crops.append(augment(c, rng, aug, self.cls[i]) if aug else c)
        wmax = max(c.shape[1] for c in crops)
        x = np.full((len(idx), 1, 48, wmax), 255, dtype=np.uint8)
        for k, c in enumerate(crops):
            x[k, 0, :, : c.shape[1]] = c
        return torch.from_numpy(x), torch.tensor([c.shape[1] for c in crops])


ENGINE_LANG = {"ja": "ja", "zhhans": "zh-Hans", "zhhant": "zh-Hant", "ko": "ko", "ar": "arab", "fa": "arab", "ur": "arab", "he": "hebr",
               "hi": "hi", "bn": "bn", "ta": "ta", "te": "te", "gu": "gu", "pa": "pa", "kn": "kn", "ml": "ml", "or": "or"}


class EngineCrops:
    """Crops cut by the page stage (already 32 rows high, vertical lines turned a quarter turn counter-clockwise as the stage feeds them).

    Layout: <root>/latin/<set>/ for the Latin bench pages (label Latin), <root>/<family>/ for pages of the multi-script calibration packs
    (label from the page name), <root>/cjk-vertical/ for vertical pages (vertical crops of cjk/ are stale and skipped). Each directory has
    crops.jsonl {page, n, file, vertical, width, height}. A page may have been probed twice: crops are de-duplicated by image hash. Pages are
    split by hash into training and selection, so no page is in both.
    """

    def __init__(self, root: Path, select_every: int = 5, min_width: int = 20):
        import hashlib
        import re

        names = [n for n, _ in LABELS]
        self.train: dict[int, list] = {}
        self.sel: list[dict] = []
        seen: set[str] = set()
        dirs = [(d, "latin") for d in sorted((root / "latin").glob("*"))] + [(root / f, f) for f in ("cjk", "cjk-vertical", "arab", "hebr", "indic")]
        for d, fam in dirs:
            if not (d / "crops.jsonl").exists():
                continue
            for ln in (d / "crops.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(ln)
                if fam == "latin":
                    cls = "latn"
                else:
                    m = re.match(r"ms-([a-z]+)-v?calib", r["page"])
                    if not m or m.group(1) not in ENGINE_LANG:
                        continue
                    cls = ENGINE_LANG[m.group(1)]
                    if r["vertical"] != (fam == "cjk-vertical") or r["width"] < min_width:
                        continue
                raw = (d / r["file"]).read_bytes()
                h = hashlib.md5(raw).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                with Image.open(io.BytesIO(raw)) as im:
                    a = np.asarray(im.convert("L"), dtype=np.uint8)
                if a.shape[0] != 32:
                    continue
                rec = {"x": a, "cls": names.index(cls), "set": d.name if fam == "latin" else fam, "page": f"{d.name}/{r['page']}", "vertical": bool(r["vertical"])}
                if int(hashlib.md5(rec["page"].encode()).hexdigest()[:8], 16) % select_every == 0:
                    self.sel.append(rec)
                else:
                    self.train.setdefault(rec["cls"], []).append(rec)
        self.counts = {LABELS[c][0]: len(v) for c, v in sorted(self.train.items())}

    def sample(self, rng: random.Random, n: int, latin_weight: int) -> list[dict]:
        classes = sorted(self.train)
        weights = [latin_weight if c == 0 else 1 for c in classes]
        return [rng.choice(self.train[c]) for c in rng.choices(classes, weights, k=n)]


@torch.no_grad()
def evaluate_engine(model: ScriptID, crops: list[dict], device: str = "cuda") -> dict:
    """Family accuracy by kind on held-out engine crops, the Latin false-alarm rate per Latin set at 0.5 and 0.9, and the per-page weighted
    non-Latin vote (sum of width x confidence over lines named another script, over the same sum of all lines)."""
    model.eval()
    probs = np.zeros((len(crops), len(LABELS)), dtype=np.float32)
    order = sorted(range(len(crops)), key=lambda i: crops[i]["x"].shape[1])
    for s in range(0, len(order), 256):
        idx = order[s : s + 256]
        wm = max(crops[i]["x"].shape[1] for i in idx)
        x = np.full((len(idx), 1, 32, wm), 255, dtype=np.uint8)
        for k, i in enumerate(idx):
            a = crops[i]["x"]
            x[k, 0, :, : a.shape[1]] = a
        w = torch.tensor([crops[i]["x"].shape[1] for i in idx])
        probs[idx] = torch.softmax(model(to_input(torch.from_numpy(x), device), w).float(), -1).cpu().numpy()
    pred, conf = probs.argmax(1), probs.max(1)
    fam = [s for _, s in LABELS]
    kinds: dict = {}
    fa: dict = {}
    pages: dict = {}
    for i, c in enumerate(crops):
        w = c["x"].shape[1]
        ok = fam[pred[i]] == fam[c["cls"]]
        if c["cls"] != 0:
            for k in ("all", "vertical" if c["vertical"] else "horizontal", "short(<64px)" if w < 64 else "long(>=64px)", LABELS[c["cls"]][0]):
                a = kinds.setdefault(k, [0, 0])
                a[0] += int(ok)
                a[1] += 1
        else:
            a = fa.setdefault(c["set"], [0, 0, 0])
            a[0] += int(pred[i] != 0 and conf[i] >= 0.5)
            a[1] += int(pred[i] != 0 and conf[i] >= 0.9)
            a[2] += 1
        pg = pages.setdefault(c["page"], [0.0, 0.0, c["cls"]])
        pg[1] += w * conf[i]
        pg[0] += w * conf[i] * int(pred[i] != 0)
    share = {p: v[0] / max(v[1], 1e-9) for p, v in pages.items()}
    lat = [s for p, s in share.items() if pages[p][2] == 0]
    oth = [s for p, s in share.items() if pages[p][2] != 0]
    return {"family_acc": {k: {"acc": a[0] / a[1], "crops": a[1]} for k, a in kinds.items()},
            "latin_false_alarm": {k: {"at_0.5": a[0] / a[2], "at_0.9": a[1] / a[2], "crops": a[2]} for k, a in fa.items()},
            "page_share": {"latin_max": max(lat) if lat else None, "latin_mean": float(np.mean(lat)) if lat else None, "latin_pages": len(lat),
                           "other_min": min(oth) if oth else None, "other_below_0.3": sum(s < 0.3 for s in oth), "other_pages": len(oth),
                           "latin_above_0.1": sum(s > 0.1 for s in lat)}}  # fmt: skip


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
        famr = np.array([LABELS[pred[i]][1] == LABELS[names.index(cls)][1] for i in keep])
        fam_ok += int(famr.sum())
        if cls == "latn":  # other scripts named for Latin lines, at the routing confidence the page stage uses
            res.setdefault("latin_false_alarm_0.9", float(np.mean([pred[i] != 0 and conf[i] >= 0.9 for i in keep])))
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
                a = res["kinds"].setdefault(k, [0, 0, 0, 0])
                a[0] += int(right[n])
                a[1] += 1
                a[2] += int(conf[i] >= 0.5 and right[n])
                a[3] += int(famr[n])
    res["acc"] = ok / max(1, tot)
    res["family_acc"] = fam_ok / max(1, tot)
    res["kinds"] = {k: {"acc": a[0] / a[1], "family_acc": a[3] / a[1], "lines": a[1], "confident_and_right": a[2] / a[1]} for k, a in res["kinds"].items()}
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
    engine_report = sys.argv[1] == "engine-report"  # CONFIG CHECKPOINT: held-out engine-crop metrics and the temperature on them
    calibrate = sys.argv[1] == "calibrate"  # CONFIG CHECKPOINT CALIB_ROOT: fit the temperature, print it as JSON
    cfg = yaml.safe_load(Path(sys.argv[2 if report or calibrate or engine_report else 1]).read_text(encoding="utf-8"))
    cfg = json.loads(os.path.expandvars(json.dumps(cfg)))
    tc = cfg["train"]
    dev = "cuda"
    height = 32
    if engine_report:
        ck = torch.load(sys.argv[3], map_location=dev, weights_only=False)
        use_labels(ck["config"]["classes"])
        model = ScriptID(ck["config"]).to(dev)
        model.load_state_dict(ck["model"])
        eng = EngineCrops(Path(cfg["data"]["engine"]))
        res = evaluate_engine(model, eng.sel)
        z = []
        for c in eng.sel:
            x = torch.from_numpy(c["x"])[None, None]
            with torch.no_grad():
                z.append(model(to_input(x, dev)).float().cpu()[0])
        z, y = torch.stack(z), torch.tensor([c["cls"] for c in eng.sel])
        nll = {round(float(T), 2): float(-torch.log_softmax(z / T, -1)[torch.arange(len(y)), y].mean()) for T in np.arange(0.5, 3.01, 0.05)}
        res["temperature_on_engine_selection"] = min(nll.items(), key=lambda kv: kv[1])
        res["selection_crops"] = len(eng.sel)
        print(json.dumps(res, indent=1, default=float))
        return
    sets = dev_sets(Path(sys.argv[4] if calibrate else cfg["data"]["dev_root"]), height)
    if calibrate:
        ck = torch.load(sys.argv[3], map_location=dev, weights_only=False)
        use_labels(ck["config"]["classes"])
        model = ScriptID(ck["config"]).to(dev)
        model.load_state_dict(ck["model"])
        print(json.dumps(fit_temperature(model, sets)))
        return
    if report:
        ck = torch.load(sys.argv[3], map_location=dev, weights_only=False)
        use_labels(ck["config"]["classes"])
        model = ScriptID(ck["config"]).to(dev)
        model.load_state_dict(ck["model"])
        res = evaluate(model, sets)
        print(json.dumps(res, indent=1, default=float))
        if "--json" in sys.argv:
            Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    seed = cfg["seed"]
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    if cfg["data"].get("seg7"):  # 0.4.0: one more class, the display
        use_labels(len(LABELS) + 1 if len(LABELS) == 16 else len(LABELS))
    model = ScriptID({**DEFAULT_CONFIG, "classes": len(LABELS)} if cfg["data"].get("seg7") else cfg.get("model")).to(dev)
    if cfg.get("init_from"):  # continue from the previous identifier: same layers, the new class row starts at random
        prev = torch.load(cfg["init_from"], map_location=dev, weights_only=False)["model"]
        cur = model.state_dict()
        for k, v in prev.items():
            if cur[k].shape == v.shape:
                cur[k] = v
            else:  # fc.weight / fc.bias gain a row
                cur[k][: v.shape[0]] = v
        model.load_state_dict(cur)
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
        log.write(json.dumps(rec, default=float) + "\n")
        log.flush()
        print(rec, flush=True)

    run_loss = 0.0
    aug = cfg["data"].get("augment") or {}
    engine = EngineCrops(Path(cfg["data"]["engine"])) if cfg["data"].get("engine") else None
    if engine is not None:
        print(f"engine crops: train {engine.counts}, selection {len(engine.sel)} crops", flush=True)
    while step < stop:
        rng = random.Random(seed * 7919 + step)
        idx = []
        for ci, v in sorted(train.by_class.items()):
            vv = train.vertical.get(ci)
            idx += [rng.choice(vv) if vv and rng.random() < aug.get("vertical_share", 0.0) else rng.choice(v) for _ in range(per * (aug.get("latin_weight", 1) if ci == 0 else 1))]
        x, w = train.batch(idx, rng, aug)
        y = [train.cls[i] for i in idx]
        gen.manual_seed(seed * 1_000_003 + step)
        is_disp = [LABELS[c][0] == "seg7" for c in y]
        text_k = [k for k, d in enumerate(is_disp) if not d]
        gx, gw, _ = degrade(x[text_k].to(dev), w[text_k].to(dev), side, gen)
        gl_t = [int(v) for v in gw.tolist()]
        imgs, gl = [None] * len(y), [0] * len(y)
        for j, k in enumerate(text_k):
            imgs[k], gl[k] = gx[j : j + 1, :, :, : gl_t[j]].float(), gl_t[j]
        for k, d in enumerate(is_disp):
            if d:  # display crops carry their own appearance (gen/seg7.py): only the height changes, as the page stage scales a crop
                wk = int(w[k])
                nw = max(4, round(wk * height / x.shape[2]))
                imgs[k] = F.interpolate(x[k : k + 1, :, :, :wk].to(dev).float(), size=(height, nw), mode="bicubic", antialias=True, align_corners=False).clamp(0, 255)
                gl[k] = nw
        if engine is not None:  # crops the page stage cut: used as they are (no further degradation, they are already what the model sees)
            for e in engine.sample(rng, int(len(idx) * aug.get("engine_share", 0.4)), aug.get("latin_weight", 1)):
                imgs.append(torch.from_numpy(e["x"]).float()[None, None].to(dev))
                gl.append(e["x"].shape[1])
                y.append(e["cls"])
        y = torch.tensor(y, device=dev)
        xp, wp = pad_group(imgs, gl)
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
            score = res["family_acc"]
            if engine is not None and engine.sel:
                er = evaluate_engine(model, engine.sel)
                emit({"step": step, "engine": er})
                fa_ = er["latin_false_alarm"]
                macro = float(np.mean([v["acc"] for k, v in er["family_acc"].items() if k in [n for n, _ in LABELS]]))
                score = 0.5 * res["family_acc"] + 0.5 * macro - float(np.mean([v["at_0.5"] for v in fa_.values()]))
            if score > best:
                best = score
                save(run_dir / "best.pt")
        if step % tc["ckpt_every"] == 0 or step == stop:
            save(ckpt)
    if step >= tc["steps"]:
        save(run_dir / "final.pt")


if __name__ == "__main__":
    main()
