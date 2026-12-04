"""Script-family recognizer training: CRNN + CTC on clean line packs degraded on the GPU, resumable, selected on dev lines.

Usage: uv run python -m train.family CONFIG.yaml [--until STEP]

Same loop as `train.run` (resumable checkpoints, seeded batches and degradation, metrics appended to a log) with the changes a script
family needs:
  * training lines come from several packs (each language's `_train` shards and its `_rare` pack, the latter optionally repeated),
  * right-to-left labels are put into print order first (data/visual_order.py) because CTC can only emit what the crop shows left to
    right; the reading engine returns the characters to logical order,
  * the model input height is a model setting (48 px for dense scripts),
  * model selection is on materialised dev crops (eval/ms_lines.py) of dev fonts and dev articles, scored per language.
Models are randomly initialised; the only labels are the exact-truth packs named in the config.
CRNN: Shi et al. 2015. CTC: Graves et al. 2006.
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
from data.visual_order import reorder
from degrade.gpu import degrade
from eval.ms_lines import DevSet, evaluate_dev
from models import build, macs_per_column
from train.data import LineSet, to_input
from train.run import lr_at, pad_group, run_manifest, sha256_file

BASE = Path(__file__).resolve().parents[1]


def expand_pack_dirs(root: Path, name: str) -> list[Path]:
    """`<name>` itself or its shards `<name>-s00`, `<name>-s01`, ..."""
    if (root / name / "labels.jsonl").exists():
        return [root / name]
    dirs = sorted(p for p in root.glob(f"{name}-s[0-9][0-9]") if (p / "labels.jsonl").exists())
    if not dirs:
        raise FileNotFoundError(f"no pack {name} under {root}")
    return dirs


class MultiPackSet:
    """Clean 48 px lines from several packs (clean.u8 + labels.jsonl each), as one set. Labels are in print order when `visual` is set."""

    epoch_batches = LineSet.epoch_batches

    def __init__(self, dirs: list[tuple[Path, int]], charset: list[str], visual: bool, natural: bool = False, max_width: int | None = None):
        self.natural = natural
        index = {c: i for i, c in enumerate(charset)}
        self.mms: list[np.memmap] = []
        self.ref: list[tuple[int, int]] = []  # (pack, row) per line
        self.rows: list[tuple[int, int, int]] = []  # offset, h, w
        self.texts: list[str] = []
        self.targets: list[list[int]] = []
        self.packs: list[dict] = []
        dropped = 0
        for d, repeat in dirs:
            rows = [json.loads(ln) for ln in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if ln]
            self.mms.append(np.memmap(d / "clean.u8", dtype=np.uint8, mode="r"))
            self.packs.append({"dir": d.name, "lines": len(rows), "repeat": repeat, "labels_sha256": sha256_file(d / "labels.jsonl")})
            for k, r in enumerate(rows):
                if max_width and r["w"] > max_width:  # a wide line makes every batch it lands in large; the GPU may be shared
                    dropped += 1
                    continue
                text = reorder(r["text"], bool(r.get("rtl"))) if visual else r["text"]
                try:
                    tgt = [index[c] for c in text]
                except KeyError:
                    dropped += 1
                    continue
                for _ in range(repeat):
                    self.ref.append((len(self.mms) - 1, k))
                    self.rows.append((r["off"], r["h"], r["w"]))
                    self.texts.append(text)
                    self.targets.append(tgt)
        self.widths = [w for _, _, w in self.rows]
        self.dropped = dropped

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        wmax = max(self.widths[i] for i in idx)
        h = self.rows[idx[0]][1]
        x = np.full((len(idx), 1, h, wmax), 255, dtype=np.uint8)
        for k, i in enumerate(idx):
            off, hh, w = self.rows[i]
            x[k, 0, :, :w] = self.mms[self.ref[i][0]][off : off + hh * w].reshape(hh, w)
        if self.natural:  # browser crops keep their own background: pad each line with its own paper level, not white
            for k, i in enumerate(idx):
                w = self.rows[i][2]
                if w < wmax:
                    x[k, 0, :, w:] = int(np.median(x[k, 0, :, :w][:, [0, w - 1]]))
        return torch.from_numpy(x), torch.tensor([self.widths[i] for i in idx])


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
    side = yaml.safe_load((BASE / "configs/ms-degrade.yaml").read_text(encoding="utf-8"))["gpu_degrade"]["train"]
    side = {**side, "out_h": height}

    root = Path(dc["root"])
    dirs = [(d, int(dc.get("repeat", {}).get(name, 1))) for name in dc.get("train_sets", []) for d in expand_pack_dirs(root, name)]
    for extra in dc.get("extra_packs", []):  # further pack roots (a fine-tune adds its new sets to a replay of the old ones)
        dirs += [(d, int(extra.get("repeat", {}).get(name, 1))) for name in extra["sets"] for d in expand_pack_dirs(Path(extra["root"]), name)]
    train = MultiPackSet(dirs, charset, visual=bool(dc.get("visual_order")), max_width=dc.get("max_width"))
    nat = None
    if dc.get("natural"):  # browser-rendered packs: read as they are (no GPU degradation), a fixed share of every batch
        nc = dc["natural"]
        ndirs = [(d, 1) for name in nc["sets"] for d in expand_pack_dirs(Path(nc["root"]), name)]
        nat = MultiPackSet(ndirs, charset, visual=bool(dc.get("visual_order")), natural=True, max_width=dc.get("max_width"))
    nat_batch = int(dc["natural"]["batch"]) if nat else 0
    dev_sets = {lang: DevSet(Path(dc["dev_root"]) / lang, charset, height) for lang in dc["dev_langs"]}
    web_dev = {lang: DevSet(Path(dc["dev_web_root"]) / lang, charset, height) for lang in dc["dev_langs"]} if dc.get("dev_web_root") else {}
    extra_dev = {name: DevSet(Path(p), charset, height) for name, p in dc.get("extra_dev", {}).items()}  # annotated-text check sets, in the selection
    dev_sets.update(extra_dev)
    if not dc.get("visual_order"):  # dev lines are scored against the label convention the model was trained on
        for d in dev_sets.values():
            d.texts = d.logical
    print(f"{len(train)} training lines ({train.dropped} dropped for out-of-charset or width), {params / 1e6:.2f}M parameters, "
          f"dev {sum(len(d) for d in dev_sets.values())}", flush=True)

    main_batch = tc["batch"]
    steps_per_epoch = math.ceil(len(train) / main_batch)
    manifest = run_manifest(cfg, {}, charset_path)
    manifest["parameters"] = params
    manifest["macs_per_column"] = macs_per_column(model.config)
    manifest["data"] = {"packs": train.packs, "natural_packs": nat.packs if nat else [], "natural_batch": nat_batch, "label_provenance": "exact-truth synthetic lines (gen.ms_lines, configs/lines-ms-v1.yaml)",
                        "dev": {k: sha256_file(Path(dc["dev_root"]) / k / "labels.jsonl") for k in dc["dev_langs"]}}  # fmt: skip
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
        print(f"initialised from {cfg['init_from']}", flush=True)

    log = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "config": model.config,
                    "charset": charset, "manifest": manifest}, tmp)  # fmt: skip
        tmp.replace(path)

    stop = tc["steps"] if until is None else min(until, tc["steps"])

    def producer(first: int, q: queue.Queue) -> None:
        cached_epoch, batches = -1, []
        for st in range(first, stop):
            epoch, i = divmod(st, steps_per_epoch)
            if epoch != cached_epoch:
                cached_epoch, batches = epoch, train.epoch_batches(main_batch, random.Random(seed * 100003 + epoch))
            idx = batches[i]
            x, widths = train.batch(idx)
            nb = None
            if nat:
                nidx = random.Random(seed * 7919 + st).sample(range(len(nat)), nat_batch)
                nx, nw = nat.batch(nidx)
                nb = (nx.pin_memory(), nw, [nat.targets[k] for k in nidx])
            q.put((x.pin_memory(), widths, [train.targets[k] for k in idx], nb))

    q: queue.Queue = queue.Queue(maxsize=16)
    threading.Thread(target=producer, args=(step, q), daemon=True).start()
    gen = torch.Generator(device=dev)
    t0 = time.time()
    emit({"chunk_start": step, "until": stop, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": manifest["git_commit"]})
    run_loss, run_n = 0.0, 0
    accum = int(tc.get("accum", 1))
    while step < stop:
        gx, gw, gt, nb = q.get()
        gen.manual_seed(seed * 1_000_003 + step)
        gx, gw, _ = degrade(gx.to(dev, non_blocking=True), gw.to(dev), side, gen)
        gl = gw.tolist()
        imgs = [gx[k : k + 1, :, :, : int(gl[k])].float() for k in range(gx.shape[0])]
        ws = [int(w) for w in gl]
        gen_py = random.Random(seed * 31 + step)
        if nb is not None:
            nx, nw, nt = nb
            nx = nx.to(dev, non_blocking=True)
            nl = nw.tolist()
            for k in range(nx.shape[0]):
                im = nx[k : k + 1, :, :, : int(nl[k])].float()
                if im.shape[2] != height:  # packs are 48 px high; the model may read fewer rows (antialiased bicubic, as the dev crops are scaled)
                    nw_ = max(8, round(im.shape[3] * height / im.shape[2]))
                    im = F.interpolate(im, size=(height, nw_), mode="bicubic", antialias=True, align_corners=False)
                    nl[k] = nw_
                if gen_py.random() < 0.5:  # mild contrast/brightness variation on top of the browser's own rendering
                    a, b = gen_py.uniform(0.7, 1.0), gen_py.uniform(-10, 10)
                    im = (im - 128.0) * a + 128.0 + b
                imgs.append(im.clamp(0, 255))
                ws.append(int(nl[k]))
            gt = list(gt) + nt
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        model.train()
        if tc.get("freeze_bn"):  # a model started from a container has its batch norms folded away (identity statistics): keep them fixed
            for mod in model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()
        opt.zero_grad(set_to_none=True)
        cut = [round(len(imgs) * k / accum) for k in range(accum + 1)]
        loss_sum = 0.0
        for m in range(accum):
            mi, mw, mt = imgs[cut[m] : cut[m + 1]], ws[cut[m] : cut[m + 1]], gt[cut[m] : cut[m + 1]]
            x, widths = pad_group(mi, mw)
            x = to_input(x.round().clamp(0, 255), dev)
            tgt = torch.tensor([t for ts in mt for t in ts])
            tlen = torch.tensor([len(ts) for ts in mt])
            ilen = torch.tensor([model.out_len(int(w)) for w in widths])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, widths)
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(lp, tgt, ilen, tlen, blank=0, reduction="mean", zero_infinity=True)
            share = len(mi) / len(imgs)
            (loss * share).backward()
            loss_sum += loss.item() * share
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        run_loss += loss_sum
        run_n += 1
        if step % tc["log_every"] == 0:
            emit({"step": step, "loss": run_loss / run_n, "lr": lr_at(step, tc), "elapsed_s": round(time.time() - t0, 1)})
            run_loss, run_n = 0.0, 0
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            res = {lang: evaluate_dev(model, d, charset, dev, limit=tc.get("eval_lines", 600)) for lang, d in dev_sets.items()}
            plain = [r["cer"] for k, r in res.items() if k not in extra_dev]
            annot = [r["cer"] for k, r in res.items() if k in extra_dev]
            score = float(np.mean(plain))
            rec = {"step": step, "dev": {k: round(v["cer"], 5) for k, v in res.items()}}
            if web_dev:  # selection weighs the synthetic dev crops and the browser-rendered ones equally
                wres = {lang: evaluate_dev(model, d, charset, dev, limit=tc.get("eval_lines", 600)) for lang, d in web_dev.items()}
                rec["dev_web"] = {k: round(v["cer"], 5) for k, v in wres.items()}
                score = 0.5 * (score + float(np.mean([r["cer"] for r in wres.values()])))
            if annot:  # plain and annotated text weigh the same
                score += float(np.mean(annot))
            emit({**rec, "dev_cer": score})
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
