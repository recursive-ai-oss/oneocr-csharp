"""Dataset loading for rendered line crops (images/<id>.png + labels.jsonl) and batching by width."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN, STD = 0.5, 0.5


def normalize(gray_u8: np.ndarray) -> np.ndarray:
    """Container input rule: x = p / 255, then (x - mean) / std."""
    return ((gray_u8.astype(np.float32) / 255.0) - MEAN) / STD


def to_input(x: torch.Tensor, device: str) -> torch.Tensor:
    """Container input rule on the device: x = p / 255, then (x - mean) / std."""
    return ((x.to(device, non_blocking=True).float() / 255.0) - MEAN) / STD


def load_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        assert im.mode == "L", f"{path}: expected 8-bit gray, got {im.mode}"
        return np.asarray(im, dtype=np.uint8)


def _resize_h(im: np.ndarray, height: int) -> np.ndarray:
    from PIL import Image

    w = max(8, round(im.shape[1] * height / im.shape[0]))
    return np.asarray(Image.fromarray(im).resize((w, height), Image.BICUBIC), dtype=np.uint8)


class LineSet:
    def __init__(self, root: str | Path, charset: list[str], limit: int | None = None, height: int | None = None, drop_unknown: bool | set = False):
        root = Path(root)
        rows = [json.loads(line) for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]
        if limit:
            rows = rows[:limit]
        index = {c: i for i, c in enumerate(charset)}
        if drop_unknown:  # a model with a small charset (the display recognizer) skips lines it cannot spell
            allowed = set(index) if drop_unknown is True else set(drop_unknown) & set(index)
            rows = [r for r in rows if all(c in allowed for c in r["text"])]
        self.rows = rows
        with ThreadPoolExecutor(16) as ex:
            self.images = list(ex.map(lambda r: load_gray(root / "images" / (r["id"] + ".png")), rows))
        if height:  # crops cut at another height (the photograph pool is 48 px) come down to the model's input height, as the page reader scales a line
            self.images = [im if im.shape[0] == height else _resize_h(im, height) for im in self.images]
        self.texts = [r["text"] for r in rows]
        self.ids = [r["id"] for r in rows]
        self.device = [r.get("device") for r in rows]  # device class of photographed displays, None for sources without one
        self.targets = [[index[c] for c in t] for t in self.texts]
        self.widths = [im.shape[1] for im in self.images]

    def __len__(self) -> int:
        return len(self.images)

    def balanced_weights(self, cap: int, other_cap: int) -> list[float]:
        """Draw weights that cap each device class at `cap` rows' worth of probability mass (rows without a class share `other_cap`), so
        the classes photographed most often do not dominate and the rarer ones (electric meters, multimeters) keep their whole share."""
        n: dict = {}
        for d in self.device:
            n[d] = n.get(d, 0) + 1
        return [min(1.0, (other_cap if d is None else cap) / n[d]) for d in self.device]

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 [B, 1, H, Wmax] padded by replicating each image's last column (paper colour); true widths. Use `to_input`."""
        wmax = max(self.widths[i] for i in idx)
        x = np.empty((len(idx), 1, self.images[idx[0]].shape[0], wmax), dtype=np.uint8)
        for k, i in enumerate(idx):
            im = self.images[i]
            x[k, 0, :, : im.shape[1]] = im
            x[k, 0, :, im.shape[1] :] = im[:, -1:]
        return torch.from_numpy(x), torch.tensor([self.widths[i] for i in idx])

    def epoch_batches(self, batch_size: int, rng: random.Random) -> list[list[int]]:
        """Width-bucketed batches: sort a shuffled pool in chunks so padding stays small."""
        order = list(range(len(self)))
        rng.shuffle(order)
        chunk = batch_size * 50
        batches = []
        for s in range(0, len(order), chunk):
            part = sorted(order[s : s + chunk], key=lambda i: self.widths[i])
            batches += [part[b : b + batch_size] for b in range(0, len(part), batch_size)]
        rng.shuffle(batches)
        return batches


class PackSet:
    """Clean 48 px lines packed by `LineGen --clean` (clean.u8 + labels.jsonl). Images stay on disk (memory-mapped); batches are
    padded with paper (255) and meant for degrade.gpu.degrade, which returns the 32 px crops."""

    epoch_batches = LineSet.epoch_batches

    def __init__(self, root: str | Path, charset: list[str], limit: int | None = None):
        root = Path(root)
        rows = [json.loads(line) for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]
        if limit:
            rows = rows[:limit]
        self.mm = np.memmap(root / "clean.u8", dtype=np.uint8, mode="r")
        index = {c: i for i, c in enumerate(charset)}
        self.texts = [r["text"] for r in rows]
        self.ids = [r["id"] for r in rows]
        self.fonts = [r["font"] for r in rows]
        self.targets = [[index[c] for c in t] for t in self.texts]
        self.widths = [r["w"] for r in rows]
        self.heights = [r["h"] for r in rows]
        self.offsets = [r["off"] for r in rows]

    def __len__(self) -> int:
        return len(self.texts)

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        wmax = max(self.widths[i] for i in idx)
        x = np.full((len(idx), 1, self.heights[idx[0]], wmax), 255, dtype=np.uint8)
        for k, i in enumerate(idx):
            h, w = self.heights[i], self.widths[i]
            x[k, 0, :, :w] = self.mm[self.offsets[i] : self.offsets[i] + h * w].reshape(h, w)
        return torch.from_numpy(x), torch.tensor([self.widths[i] for i in idx])


class ShardedPackSet(PackSet):
    """Several packs (`clean.u8` + `labels.jsonl` each, one directory per shard) read as one set. The lines are already at the model's input
    height and already photographed or degraded when they were made, so batches are used as they are (no GPU degradation)."""

    def __init__(self, roots: list[str | Path], charset: list[str], limit: int | None = None, height: int | None = None):
        self.height = height  # lines at another height are resized when a batch is read
        index = {c: i for i, c in enumerate(charset)}
        self.mms, self.shard, self.texts, self.ids, self.fonts, self.widths, self.heights, self.offsets = [], [], [], [], [], [], [], []
        for si, root in enumerate(sorted(Path(r) for r in roots)):
            rows = [json.loads(line) for line in (root / "labels.jsonl").read_text(encoding="utf-8").splitlines() if line]
            if not rows:
                continue
            self.mms.append(np.memmap(root / "clean.u8", dtype=np.uint8, mode="r"))
            self.shard += [len(self.mms) - 1] * len(rows)
            self.texts += [r["text"] for r in rows]
            self.ids += [r["id"] for r in rows]
            self.fonts += [r["font"] for r in rows]
            self.widths += [r["w"] for r in rows]
            self.heights += [r["h"] for r in rows]
            self.offsets += [r["off"] for r in rows]
        if limit:
            for k in ("shard", "texts", "ids", "fonts", "widths", "heights", "offsets"):
                setattr(self, k, getattr(self, k)[:limit])
        self.targets = [[index[c] for c in t] for t in self.texts]

    def batch(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        ims = []
        for i in idx:
            h, w = self.heights[i], self.widths[i]
            im = self.mms[self.shard[i]][self.offsets[i] : self.offsets[i] + h * w].reshape(h, w)
            ims.append(_resize_h(im, self.height) if self.height and h != self.height else im)
        wmax = max(im.shape[1] for im in ims)
        x = np.full((len(idx), 1, ims[0].shape[0], wmax), 255, dtype=np.uint8)
        for k, im in enumerate(ims):
            x[k, 0, :, : im.shape[1]] = im
        return torch.from_numpy(x), torch.tensor([im.shape[1] for im in ims])


def edit_distance(a: str | list, b: str | list) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
