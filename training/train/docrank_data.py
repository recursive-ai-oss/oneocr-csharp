# ruff: noqa: E501
"""Candidate sets for the ranker: loading `rectify cands` dumps (with the second, wider crop) and the candidate feature vector.

The feature definitions here are the contract the library's runtime implements (see the ranker contract text next to the export spec); every
quantity is computed from the picture's candidates alone (those that have a crop), in the dump's order.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from models.docrank import N_FEATURES, SIZE, SOURCE_FEATURE, SOURCES

TOLS = (0.01, 0.02, 0.05)
FAMILY = {"hough": 0, "model": 1, "guided": 2, "pale": 3}
MAX_C = 12  # default cap on scored candidates
N_NORM = 12  # feature 17 divides the candidate count by this


def tilt_deg(q: list[float]) -> float:
    """How far a quad's edges lean off the picture axes, mean over the four sides (0..45 degrees)."""
    pts = np.array(q).reshape(4, 2)
    out = []
    for k in range(4):
        d = pts[(k + 1) % 4] - pts[k]
        a = math.degrees(math.atan2(d[1], d[0])) % 90.0
        out.append(min(a, 90.0 - a))
    return float(np.mean(out))


def is_pale_meta(m: dict) -> bool:
    """Pale paper on a pale surface, from the generator's or the loader's own flag."""
    return bool(m.get("pale")) or float(m.get("pale_bg", 0) or 0) >= 0.8


def pair_dist(a: np.ndarray, b: np.ndarray, diag: float) -> float:
    """Worst corner distance as a share of the picture diagonal, best of the four cyclic corner orders (both quads clockwise)."""
    a, b = a.reshape(4, 2), b.reshape(4, 2)
    best = 1e9
    for s in range(4):
        d = np.sqrt(((a - np.roll(b, -s, axis=0)) ** 2).sum(1)).max()
        best = min(best, d)
    return float(best / diag)


def shape_features(q: np.ndarray) -> list[float]:
    """How rectangle-like a quad (corners in order, 4 x 2) is: side ratio, opposite-side length mismatch, interior angle spread, parallelism."""
    side = np.roll(q, -1, axis=0) - q  # side k: corner k -> k + 1
    ln = np.sqrt((side**2).sum(1)) + 1e-9
    ang = []
    for k in range(4):
        a, b = q[(k - 1) % 4] - q[k], q[(k + 1) % 4] - q[k]
        ang.append(math.acos(max(-1.0, min(1.0, float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))))
    dev = [abs(v - math.pi / 2) / (math.pi / 2) for v in ang]

    def para(u: np.ndarray, v: np.ndarray) -> float:  # angle between two side directions, ignoring sense, as a share of a right angle
        c = abs(float(u @ v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        return math.acos(max(-1.0, min(1.0, c))) / (math.pi / 2)

    return [
        float(ln.min() / ln.max()),
        min(1.5, max(abs(math.log(ln[0] / ln[2])), abs(math.log(ln[1] / ln[3])))) / 1.5,
        min(1.0, max(dev)),
        min(1.0, sum(dev) / 4),
        min(ang) / math.pi,
        max(ang) / math.pi,
        min(1.0, max(para(side[0], side[2]), para(side[1], side[3]))),
    ]


def picture_features(cands: list[dict], w: int, h: int) -> np.ndarray:
    """cands: the picture's candidates that have a crop (dump order; `hrank` = index among all of its hough candidates). -> [n, N_FEATURES]."""
    n = len(cands)
    diag = math.hypot(w, h)
    P = [np.array(c["corners"], dtype=np.float64) for c in cands]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = pair_dist(P[i], P[j], diag)
    areas = [
        0.5
        * abs(
            float(
                (
                    q.reshape(4, 2)[:, 0] * np.roll(q.reshape(4, 2)[:, 1], -1) - np.roll(q.reshape(4, 2)[:, 0], -1) * q.reshape(4, 2)[:, 1]
                ).sum()
            )
        )
        / (w * h)
        for q in P
    ]
    fam = [FAMILY[c["source"].split("-")[0]] for c in cands]
    hough0 = [i for i, c in enumerate(cands) if c["source"] == "hough" and c["hrank"] == 0]
    modelf = [i for i, c in enumerate(cands) if c["source"] == "model-f"]
    out = np.zeros((n, N_FEATURES), np.float32)
    for i, c in enumerate(cands):
        q = P[i].reshape(4, 2)
        f = out[i]
        f[SOURCE_FEATURE[SOURCES.index(c["source"])]] = 1.0
        if c["source"] == "hough":
            f[9] = min(c["hrank"], 3) / 3.0
            f[10] = c["hough_quality"] or 0.0
        f[11] = c["score"] if c["score"] is not None else 0.0
        x, y = q[:, 0], q[:, 1]
        area = 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        f[12] = min(1.0, area / (w * h))
        f[13] = max(-2.0, min(2.0, math.log(max(c["aspect"], 1e-3)))) / 2.0
        f[14], f[15] = float(x.mean()) / w - 0.5, float(y.mean()) / h - 0.5
        edge = np.minimum.reduce([x, w - x, y, h - y]).min() / diag
        f[16] = max(-0.25, min(0.25, edge)) * 4.0
        f[17] = n / N_NORM
        others = np.array([j for j in range(n) if j != i], dtype=int)
        d = D[i, others] if len(others) else np.zeros(0)
        f[18], f[19], f[20] = (min(1.0, float((d <= t).sum()) / 8.0) for t in (0.02, 0.05, 0.10))
        near = {fam[j] for j, dd in zip(others, d, strict=True) if dd <= 0.03}
        f[21] = min(1.0, len(near) / 3.0)
        f[22] = 1.0 if not hough0 else (0.0 if i in hough0 else min(0.2, D[i, hough0[0]]) * 5.0)
        f[23] = 1.0 if not modelf else (0.0 if i in modelf else min(0.2, D[i, modelf[0]]) * 5.0)
        f[24:31] = shape_features(q)
        area_all = [areas[j] for j in others if D[i, j] <= 0.10]
        if area_all:
            a = np.array(area_all)
            f[31] = min(1.0, areas[i] / max(a.max(), areas[i], 1e-9))
            f[32] = min(1.5, max(0.5, areas[i] / max(float(a.mean()), 1e-9))) - 1.0
            f[33] = float((a > areas[i]).mean())
            f[34] = float(np.mean([D[i, j] for j in others if D[i, j] <= 0.10])) / 0.10
    return out


class RankSet:
    """One candidate directory: candidates with a crop, tight and wide crops, features, labels, and the per-picture index."""

    def __init__(self, root: Path, max_c: int = MAX_C, pale_keep: int = 0, pale_last: bool = False):
        """`pale_keep`: how many pale-source candidates (the first in dump order) a picture offers; `pale_last` moves them behind the others, so the
        cap `max_c` drops pale candidates first. The defaults reproduce the v1 candidate list (no pale source, 12 candidates)."""
        self.root, self.name = root, root.name
        pics = {p["pic"]: p for p in map(json.loads, (root / "pics.jsonl").read_text().splitlines())}
        by_pic: dict[int, list[dict]] = {}
        hr: dict[int, int] = {}
        for ln in (root / "cands.jsonl").read_text().splitlines():
            c = json.loads(ln)
            if c["source"] == "hough":
                c["hrank"] = hr.get(c["pic"], 0)
                hr[c["pic"]] = c["hrank"] + 1
            if c["crop"] >= 0:
                by_pic.setdefault(c["pic"], []).append(c)
        self.pics = pics
        rows, feats, corners = [], [], []
        for p in sorted(pics):
            cs = by_pic.get(p, [])
            pale = [c for c in cs if c["source"] == "pale"][:pale_keep]
            rest = [c for c in cs if c["source"] != "pale"]
            if pale_last:
                cs = rest + pale
            else:  # dump order: the pale candidates sit right after the classical ones
                keep = {id(c) for c in pale}
                cs = [c for c in cs if c["source"] != "pale" or id(c) in keep]
            cs = cs[:max_c]
            if not cs:
                continue
            pi = pics[p]
            feats.append(picture_features(cs, pi["width"], pi["height"]))
            truth = pi["truth"]
            for c in cs:
                w = c["worst_corner"] if truth is not None and c["worst_corner"] is not None else 9.0
                rows.append((p, c["crop"], w, SOURCES.index(c["source"]), c.get("p") if c.get("p") is not None else -1.0))
                corners.append(c["corners"])
        a = np.array(rows, dtype=np.float64).reshape(-1, 5)
        self.pic, self.crop, self.worst, self.src = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2], a[:, 3].astype(np.int64)
        self.p = a[:, 4].astype(np.float32)  # a verifier probability written by the dump, when it ran with one
        self.feat = np.concatenate(feats) if feats else np.zeros((0, N_FEATURES), np.float32)
        self.corners = np.array(corners).reshape(-1, 8)
        self.doc_pics = sorted(k for k, p in pics.items() if p["truth"] is not None)
        self.neg_pics = sorted(k for k, p in pics.items() if p["truth"] is None)
        self.crops = np.fromfile(root / "crops.u8", np.uint8).reshape(-1, SIZE, SIZE)
        wide = root / "crops-wide.u8"
        self.wide = np.fromfile(wide, np.uint8).reshape(-1, SIZE, SIZE)
        assert len(self.wide) == len(self.crops)
        strips = root / "strips.u8"
        self.strips = np.fromfile(strips, np.uint8).reshape(-1, 4, 24, SIZE) if strips.exists() else None

    def __len__(self) -> int:
        return len(self.pic)


def threshold_for(neg_best: list[float], n_neg: int, rate: float) -> float:
    allowed = int(np.floor(rate * n_neg + 1e-9))
    s = sorted(neg_best, reverse=True)
    if allowed >= len(s):
        return 0.0
    return float(np.nextafter(s[allowed], 1.0))


def best_per_pic(cs: RankSet, prob: np.ndarray) -> dict[int, tuple[float, float, int]]:
    out: dict[int, tuple[float, float, int]] = {}
    for i in range(len(cs)):
        p = int(cs.pic[i])
        if p not in out or prob[i] > out[p][0]:
            out[p] = (float(prob[i]), float(cs.worst[i]), int(cs.src[i]))
    return out


def ceiling(cs: RankSet) -> dict:
    best = {}
    for i in range(len(cs)):
        p = int(cs.pic[i])
        best[p] = min(best.get(p, 9.0), cs.worst[i])
    return {f"s{int(t * 100)}": 100.0 * sum(1 for p in cs.doc_pics if best.get(p, 9.0) <= t) / len(cs.doc_pics) for t in TOLS}


def evaluate(dev: RankSet, neg: RankSet, pd: np.ndarray, pn: np.ndarray, rates=(0.01, 0.02)) -> dict:
    bd, bn = best_per_pic(dev, pd), best_per_pic(neg, pn)
    res: dict = {}
    for rate in rates:
        thr = threshold_for([v[0] for v in bn.values()], len(neg.neg_pics), rate)
        r: dict = {"threshold": thr}
        for t in TOLS:
            ok = sum(1 for p in dev.doc_pics if p in bd and bd[p][0] >= thr and bd[p][1] <= t)
            r[f"s{int(t * 100)}"] = 100.0 * ok / len(dev.doc_pics)
        r["false"] = sum(1 for v in bn.values() if v[0] >= thr)
        src: dict = {}
        for p in dev.doc_pics:
            s = src.setdefault(dev.pics[p]["source"], {"n": 0, "s1": 0, "s2": 0, "s5": 0})
            s["n"] += 1
            if p in bd and bd[p][0] >= thr:
                for t in TOLS:
                    s[f"s{int(t * 100)}"] += bd[p][1] <= t
        r["per_source"] = {k: {"n": v["n"], **{m: round(100.0 * v[m] / v["n"], 1) for m in ("s1", "s2", "s5")}} for k, v in src.items()}
        res[f"fp{int(rate * 100)}"] = r
    return res
