"""Document outline network `docoutline-v1`: where the four corners of a document lie in a photo.

Built to the draft spec `docs/spec/document-outline-v1.md`: a fully convolutional net over a 320 x 320 RGB canvas (the picture
scaled to a long side of 288 and centred, a 16 px margin around it), made only of the layer types the text detector already runs
(strided 3x3 convolution, depthwise-separable blocks, 1x1 convolution, nearest 2x upsample, add, ReLU, folded batch norm, global
mean, one linear layer). The backbone and top-down merge follow the page detector (Liao et al., "Real-time Scene Text Detection
with Differentiable Binarization", AAAI 2020, arXiv:1911.08947). Outputs on the stride-4 grid (80 x 80):

  * `seg`: logit that a cell lies inside the document (training: the exact quadrilateral);
  * `corner`: logit that a document corner (any of the four) lies in the cell, a CenterNet-style peak map
    (Zhou et al. 2019, "Objects as Points", arXiv:1904.07850) that has no ordering ambiguity under rotation;
  * `offset`: where in the cell the corner lies, (dx, dy) in cells from the cell centre;
  * `present`: logit that the picture holds a document that the outline describes (a page filling the frame is "absent").

`extract` is the spec's corner extraction (region component, convex hull, reduction to four vertices, snap to corner peaks) written
in numpy as the reference for the C# port.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import label

from models.dbnet import DW, conv_bn, up2

# in_ch: input planes (3 colour, plus extra re-expressions of the picture); presence: "linear" (one linear layer on the pooled last stage) or
# "mlp" (a small two-layer classifier over pooled features of three levels and the mean seg and corner probabilities, so the picture-level
# decision is made from what the map heads found, not from the backbone alone).
DEFAULT = {"canvas": 320, "margin": 16, "stem": 16, "widths": [24, 48, 96, 192], "depths": [1, 2, 2, 2], "fpn": 64, "head": 48,
           "in_ch": 3, "presence": "linear", "pres_hidden": 64, "trunk_depth": 1}  # fmt: skip
POST = {"seg_threshold": 0.5, "corner_threshold": 0.3, "present_threshold": 0.5, "min_area": 0.01}


class DocOutline(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        c = {**DEFAULT, **(cfg or {})}
        self.cfg = c
        self.stem = conv_bn(c["in_ch"], c["stem"], 3, 2)
        stages, cin = [], c["stem"]
        for w, d in zip(c["widths"], c["depths"], strict=True):
            stages.append(nn.Sequential(DW(cin, w, 2), *[DW(w, w) for _ in range(d - 1)]))
            cin = w
        self.stages = nn.ModuleList(stages)
        f = c["fpn"]
        self.lat = nn.ModuleList([nn.Conv2d(w, f, 1) for w in c["widths"]])
        self.smooth8 = DW(f, f)
        self.smooth4 = DW(f, f)
        self.trunk = DW(f, c["head"])
        self.trunk_extra = nn.ModuleList([DW(c["head"], c["head"]) for _ in range(c["trunk_depth"] - 1)])  # more refinement at the stride-4 grid, where corner offsets are read
        self.seg_out = nn.Conv2d(c["head"], 1, 1)
        self.corner_out = nn.Conv2d(c["head"], 1, 1)
        self.offset_out = nn.Conv2d(c["head"], 2, 1)
        if c["presence"] == "mlp":
            self.present_hidden = nn.Linear(c["widths"][-2] + c["widths"][-1] + c["head"] + 2, c["pres_hidden"])
            self.present = nn.Linear(c["pres_hidden"], 1)
        else:
            self.present = nn.Linear(c["widths"][-1], 1)
        with torch.no_grad():
            self.corner_out.bias.fill_(-2.2)  # corner peaks are rare: start the map low

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        feats = []
        for st in self.stages:
            h = st(h)
            feats.append(h)
        l4, l8, l16, l32 = (conv(f) for conv, f in zip(self.lat, feats, strict=True))
        p16 = l16 + up2(l32)
        p8 = self.smooth8(l8 + up2(p16))
        p4 = self.smooth4(l4 + up2(p8))
        t = self.trunk(p4)
        for blk in self.trunk_extra:
            t = blk(t)
        seg, corner = self.seg_out(t), self.corner_out(t)
        if self.cfg["presence"] == "mlp":
            v = torch.cat([feats[2].mean((2, 3)), feats[3].mean((2, 3)), t.mean((2, 3)), torch.sigmoid(seg).mean((2, 3)), torch.sigmoid(corner).mean((2, 3))], 1)
            pres = self.present(F.relu(self.present_hidden(v)))[:, 0]
        else:
            pres = self.present(feats[3].mean((2, 3)))[:, 0]
        return {"seg": seg, "corner": corner, "offset": self.offset_out(t), "present": pres}


def count_params(model: DocOutline) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            n += m.weight.numel() + m.out_channels
        elif isinstance(m, nn.Linear):
            n += m.weight.numel() + m.bias.numel()
    return n


def count_macs(model: DocOutline) -> int:
    total = 0
    hooks = []

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            total += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    was = model.training
    model.eval()
    s = model.cfg["canvas"]
    with torch.no_grad():
        model(torch.zeros(1, model.cfg["in_ch"], s, s, device=next(model.parameters()).device))
    model.train(was)
    for hk in hooks:
        hk.remove()
    return total


# ----------------------------------------------------------------------------------------------------------------- targets
def make_targets(corners_px: torch.Tensor, present: torch.Tensor, canvas: int, sigma: float = 1.0) -> dict[str, torch.Tensor]:
    """Targets on the G x G grid (G = canvas / 4) from corners [B, 4, 2] in canvas pixels and present [B].

    `seg` is the quadrilateral rasterised on cell centres (2 x 2 supersampled, so edge cells hold a fraction). A corner beyond the canvas
    is clipped to it, then its cell holds the peak (a Gaussian of `sigma` cells for `corner`) and the offset target, the corner minus
    the cell centre in cells, is supervised on that cell only. A picture with present = 0 has an empty seg and no corners.
    """
    B = corners_px.shape[0]
    G = canvas // 4
    dev = corners_px.device
    cell = torch.arange(G, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(cell, cell, indexing="ij")
    pos = corners_px.clamp(0, canvas - 1e-3) / 4.0  # cell units, cell i spans [i, i + 1)
    ci = pos.floor()  # peak cell index
    d2 = (gx[None, None] - ci[..., 0, None, None]) ** 2 + (gy[None, None] - ci[..., 1, None, None]) ** 2
    heat = torch.exp(-d2 / (2 * sigma**2)).amax(1)
    own = d2 == 0  # [B, 4, G, G]
    off = torch.zeros(B, 2, G, G, device=dev)
    wgt = own.any(1).float()
    for k in range(4):
        dx = (pos[:, k, 0] - ci[:, k, 0] - 0.5)[:, None, None]
        dy = (pos[:, k, 1] - ci[:, k, 1] - 0.5)[:, None, None]
        m = own[:, k].float()
        off[:, 0] += m * dx
        off[:, 1] += m * dy
    ss = (torch.arange(2, device=dev, dtype=torch.float32) + 0.5) / 2
    px = (gx[..., None, None] + ss[None, None, :, None]).expand(G, G, 2, 2).reshape(-1) * 4.0
    py = (gy[..., None, None] + ss[None, None, None, :]).expand(G, G, 2, 2).reshape(-1) * 4.0
    pts = torch.stack([px, py], 1)
    a = corners_px
    e = torch.roll(a, -1, 1) - a
    rel = pts[None, None] - a[:, :, None]
    cross = e[:, :, None, 0] * rel[..., 1] - e[:, :, None, 1] * rel[..., 0]
    inside = (cross >= 0).all(1) | (cross <= 0).all(1)
    seg = inside.float().view(B, G, G, 2, 2).mean((3, 4))
    pm = present.view(B, 1, 1)
    return {"seg": (seg * pm)[:, None], "corner": (heat * pm)[:, None], "offset": off, "offw": (wgt * pm)[:, None], "present": present}


def focal(pred_logit: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss (alpha 2, beta 4), normalised by the number of peaks."""
    p = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    pos = (gt >= 0.999).float()
    pl = -((1 - p) ** 2) * torch.log(p) * pos
    nl = -((1 - gt) ** 4) * (p**2) * torch.log(1 - p) * (1 - pos)
    return (pl.sum() + nl.sum()) / pos.sum().clamp(min=1.0)


def loss_fn(out: dict, tgt: dict, present_weight: float = 0.5) -> tuple[torch.Tensor, dict]:
    m = F.binary_cross_entropy_with_logits(out["seg"], tgt["seg"])
    pm = torch.sigmoid(out["seg"])
    inter = (pm * tgt["seg"]).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (pm.sum((1, 2, 3)) + tgt["seg"].sum((1, 2, 3)) + 1)
    present = tgt["present"]
    dice = (dice * present).sum() / present.sum().clamp(min=1)
    h = focal(out["corner"], tgt["corner"])
    w = tgt["offw"]
    o = (F.smooth_l1_loss(out["offset"], tgt["offset"], reduction="none", beta=0.1) * w).sum() / (w.sum() * 2).clamp(min=1)
    pr = F.binary_cross_entropy_with_logits(out["present"], present)
    total = m + dice + h + 2 * o + present_weight * pr
    return total, {"seg": m.item(), "dice": dice.item(), "corner": h.item(), "offset": o.item(), "present": pr.item()}


# ----------------------------------------------------------------------------------------------------------------- extraction
def _hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def _area(p) -> float:
    return 0.5 * abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))))


def _logit(t: float) -> float:
    return math.log(t / (1 - t))


def extract(seg: np.ndarray, corner: np.ndarray, offset: np.ndarray, present: float, cfg: dict | None = None, post: dict | None = None) -> dict | None:
    """The spec's corner extraction on one picture. seg, corner [G, G] logits, offset [2, G, G], present a logit.
    Returns {"quad": [4, 2] canvas pixels (not yet ordered), "confidence", "supported"} or None for "no document"."""
    cfg = {**DEFAULT, **(cfg or {})}
    post = {**POST, **(post or {})}
    G = seg.shape[0]
    canvas = cfg["canvas"]
    p_present = 1 / (1 + math.exp(-float(present)))
    if p_present < post["present_threshold"]:
        return None
    on = seg > _logit(post["seg_threshold"])
    lab, n = label(on)  # 4-connected
    if n == 0:
        return None
    sig = 1 / (1 + np.exp(-seg.astype(np.float64)))
    mass = np.bincount(lab.ravel(), weights=sig.ravel(), minlength=n + 1)[1:]
    win = int(np.argmax(mass)) + 1  # first on a tie (scipy labels in row-major order of first cell)
    if mass[win - 1] < post["min_area"] * G * G:
        return None
    ys, xs = np.nonzero(lab == win)
    pts = []
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        pts += [(4 * x, 4 * y), (4 * x + 4, 4 * y), (4 * x, 4 * y + 4), (4 * x + 4, 4 * y + 4)]
    hull = _hull(pts)
    while len(hull) > 4:
        best, bi = None, 0
        for i in range(len(hull)):
            tri = _area([hull[i - 1], hull[i], hull[(i + 1) % len(hull)]])
            if best is None or tri < best:
                best, bi = tri, i
        hull.pop(bi)
    if len(hull) < 4:
        return None
    cp = corner.astype(np.float64)
    thr = _logit(post["corner_threshold"])
    peaks = []
    for y, x in np.argwhere(cp > thr).tolist():  # row-major
        v = cp[y, x]
        ok = True
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if (dy or dx) and 0 <= yy < G and 0 <= xx < G:
                    u = cp[yy, xx]
                    if u > v or ((yy, xx) < (y, x) and u == v):
                        ok = False
        if ok:
            ox = float(np.clip(offset[0, y, x], -1, 1))
            oy = float(np.clip(offset[1, y, x], -1, 1))
            peaks.append(((x + 0.5 + ox) * 4.0, (y + 0.5 + oy) * 4.0, 1 / (1 + math.exp(-v)), y, x))
    radius = 0.06 * canvas
    verts = [np.array(h, dtype=np.float64) for h in hull]
    snapped: list = [None] * 4
    weight = [0.0] * 4
    used: set[int] = set()
    while True:
        best = None
        for vi, v in enumerate(verts):
            if snapped[vi] is not None:
                continue
            for pi, pk in enumerate(peaks):
                d = math.hypot(pk[0] - v[0], pk[1] - v[1])
                if pi in used or d > radius:
                    continue
                key = (-pk[2], d, pk[3], pk[4])
                if best is None or key < best[0]:
                    best = (key, vi, pi)
        if best is None:
            break
        _, vi, pi = best
        snapped[vi] = (peaks[pi][0], peaks[pi][1])
        weight[vi] = peaks[pi][2]
        used.add(pi)
    quad = np.array([snapped[i] if snapped[i] is not None else tuple(verts[i]) for i in range(4)], dtype=np.float64)
    if _area([tuple(q) for q in quad]) < post["min_area"] * canvas * canvas:
        return None
    e = np.roll(quad, -1, 0) - quad
    cr = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    if not ((cr > 0).all() or (cr < 0).all()):
        return None
    mean_seg = float(sig[lab == win].mean())
    return {"quad": quad, "confidence": p_present * mean_seg * (0.5 + 0.5 * float(np.mean(weight))), "supported": sum(1 for s in snapped if s is not None)}


def corner_error(pred: np.ndarray, truth: np.ndarray, wh: tuple[float, float]) -> tuple[float, float]:
    """(mean, max) corner distance as a fraction of the picture diagonal, over the best of the 8 cyclic and mirrored matchings.
    pred, truth: [4, 2] in picture pixels."""
    diag = math.hypot(*wh)
    best = (1e9, 1e9)
    for rev in (False, True):
        t = truth[::-1] if rev else truth
        for s in range(4):
            d = np.linalg.norm(pred - np.roll(t, s, 0), axis=1) / diag
            if d.mean() < best[0]:
                best = (float(d.mean()), float(d.max()))
    return best
