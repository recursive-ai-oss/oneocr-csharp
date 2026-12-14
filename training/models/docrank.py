# ruff: noqa: E501
"""docrank-v1: ranks the candidate outlines of one picture.

Per candidate the network reads two straightened gray crops of the same quad (the verifier's 15% margin and a 60% margin that shows the quad in
its surroundings, both 96 x 96, stacked as two channels) and a vector of candidate features (source, the finder's own score, geometry, and how
far the other candidates of the picture agree with this one; see `FEATURES`). Layers: the verifier's convolution trunk (convolution + folded
batch norm + ReLU + max-pool, a mean over the remaining columns), then `concat(trunk, features)` -> linear -> ReLU -> linear (2 classes).
Class 1 is "this candidate is the document"; a picture's answer is its best-scored candidate, kept when its probability reaches the threshold.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.crnn import BN_EPS

LABELS = ["not-document", "document"]
SIZE = 96
SOURCES = ["hough", "model-f", "model-e", "model-g", "model-g384", "guided-f", "guided-e", "guided-g", "guided-g384", "pale"]
# feature index of each source slot's one-hot: the first nine keep their v1 positions, the pale slot is appended after the v1 features
SOURCE_FEATURE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 35]
N_FEATURES = 36

DEFAULT_CONFIG = {
    "conv": [
        {"out": 16, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 32, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 64, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 96, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 128, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 128, "kernel": [3, 3], "padding": [0, 0], "pool": None},
    ],
    "strip_conv": [
        {"out": 16, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 32, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 64, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 96, "kernel": [3, 3], "padding": [0, 0], "pool": None},
    ],
    "use_strips": False,
    "side_pool": "mean",
    "in_channels": 2,
    "features": N_FEATURES,
    "hidden": 64,
    "classes": 2,
    "dropout": 0.0,
    "use_crops": True,
}


class DocRank(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = copy.deepcopy(config or DEFAULT_CONFIG)
        c = self.config
        blocks, cin = [], c["in_channels"]
        if c.get("use_crops", True):
            for k in c["conv"]:
                layers: list[nn.Module] = [
                    nn.Conv2d(cin, k["out"], tuple(k["kernel"]), padding=tuple(k["padding"]), bias=False),
                    nn.BatchNorm2d(k["out"], eps=BN_EPS),
                    nn.ReLU(inplace=True),
                ]
                if k["pool"]:
                    layers.append(nn.MaxPool2d(tuple(k["pool"])))
                blocks.append(nn.Sequential(*layers))
                cin = k["out"]
        else:
            cin = 0
        self.conv = nn.ModuleList(blocks)
        sblocks, sc = [], 1
        if c.get("use_strips"):
            for k in c["strip_conv"]:
                layers = [
                    nn.Conv2d(sc, k["out"], tuple(k["kernel"]), padding=tuple(k["padding"]), bias=False),
                    nn.BatchNorm2d(k["out"], eps=BN_EPS),
                    nn.ReLU(inplace=True),
                ]
                if k["pool"]:
                    layers.append(nn.MaxPool2d(tuple(k["pool"])))
                sblocks.append(nn.Sequential(*layers))
                sc = k["out"]
            cin += sc * (2 if c.get("side_pool") == "meanmax" else 1) * (2 if c.get("col_pool") == "meanmax" else 1)
        self.sconv = nn.ModuleList(sblocks)
        self.drop = nn.Dropout(c.get("dropout", 0.0))
        self.fc1 = nn.Linear(cin + c["features"], c["hidden"])
        self.fc2 = nn.Linear(c["hidden"], c["classes"])

    def strip_vector(self, s: torch.Tensor) -> torch.Tensor:
        """s [B,4,24,96] normalised -> [B, 96] (or 192): the strip trunk on each side, then the mean (and max) over the four sides."""
        b = s.shape[0]
        y = s.reshape(b * 4, 1, s.shape[2], s.shape[3])
        for blk in self.sconv:
            y = blk(y)
        y = _columns(y, self.config).reshape(b, 4, -1)
        if self.config.get("side_pool") == "meanmax":
            return torch.cat([y.mean(1), y.amax(1)], 1)
        return y.mean(1)

    def forward(self, x: torch.Tensor | None, feats: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        parts = []
        if self.sconv:
            parts.append(self.strip_vector(s))
        if self.conv:
            for b in self.conv:
                x = b(x)
            assert x.shape[2] == 1
            parts.append(self.drop(x.squeeze(2).mean(-1)))
        parts.append(feats)
        h = F.relu(self.fc1(torch.cat(parts, 1)))
        return self.fc2(h)


def fold_batch_norm(model: DocRank) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for i, b in enumerate(model.conv):
        conv, bn = b[0], b[1]
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        sd[f"conv.{i}.weight"] = (conv.weight.double() * scale.view(-1, 1, 1, 1)).float()
        sd[f"conv.{i}.bias"] = (bn.bias.double() - bn.running_mean.double() * scale).float()
    for i, b in enumerate(model.sconv):
        conv, bn = b[0], b[1]
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        sd[f"strip.{i}.weight"] = (conv.weight.double() * scale.view(-1, 1, 1, 1)).float()
        sd[f"strip.{i}.bias"] = (bn.bias.double() - bn.running_mean.double() * scale).float()
    for n in ("fc1", "fc2"):
        m = getattr(model, n)
        sd[f"{n}.weight"], sd[f"{n}.bias"] = m.weight.detach().float(), m.bias.detach().float()
    return {k: v.detach().cpu().float() for k, v in sd.items()}


def _columns(y: torch.Tensor, config: dict) -> torch.Tensor:
    """[N, C, 1, W] -> [N, C] (mean over the columns) or [N, 2C] (mean then max: a bad stretch of a side shows in the max)."""
    y = y.squeeze(2)
    return torch.cat([y.mean(-1), y.amax(-1)], 1) if config.get("col_pool") == "meanmax" else y.mean(-1)


def _strip_trunk(config: dict, tensors: dict[str, torch.Tensor], s: torch.Tensor, dtype, out: dict | None = None) -> torch.Tensor:
    """s [B,4,24,96] -> [B, V]: the strip convolutions on every side, the mean over columns, then the mean (and max) over the four sides."""
    b = s.shape[0]
    y = s.reshape(b * 4, 1, s.shape[-2], s.shape[-1]).to(dtype)
    for i, c in enumerate(config["strip_conv"]):
        y = F.relu(F.conv2d(y, tensors[f"strip.{i}.weight"].to(dtype), tensors[f"strip.{i}.bias"].to(dtype), padding=tuple(c["padding"])))
        if c["pool"]:
            y = F.max_pool2d(y, tuple(c["pool"]))
        if out is not None:
            out[f"strip.{i}"] = y.clone()  # [4, C, H, W] for one candidate
    y = _columns(y, config).reshape(b, 4, -1)
    v = torch.cat([y.mean(1), y.amax(1)], 1) if config.get("side_pool") == "meanmax" else y.mean(1)
    if out is not None:
        out["strips"] = v[0].clone()
    return v


def container_forward(
    config: dict,
    tensors: dict[str, torch.Tensor],
    x: torch.Tensor | None,
    feats: torch.Tensor,
    s: torch.Tensor | None,
    dtype=torch.float32,
    out: dict | None = None,
) -> torch.Tensor:
    """Logits [B, 2] from the container's tensors (folded weights, possibly fp16-rounded). With `out` (batch of one) also records each layer's
    output: `strip.<i>`, `strips`, `conv.<i>` (after ReLU and pool), `mean`, `fc1` (after ReLU)."""
    parts = []
    if config.get("use_strips"):
        parts.append(_strip_trunk(config, tensors, s, dtype, out))
    if config.get("use_crops", True):
        x = x.to(dtype)
        for i, c in enumerate(config["conv"]):
            x = F.relu(F.conv2d(x, tensors[f"conv.{i}.weight"].to(dtype), tensors[f"conv.{i}.bias"].to(dtype), padding=tuple(c["padding"])))
            if c["pool"]:
                x = F.max_pool2d(x, tuple(c["pool"]))
            if out is not None:
                out[f"conv.{i}"] = x[0].clone()
        m = x.squeeze(2).mean(-1)
        if out is not None:
            out["mean"] = m[0].clone()
        parts.append(m)
    parts.append(feats.to(dtype))
    h = F.relu(F.linear(torch.cat(parts, 1), tensors["fc1.weight"].to(dtype), tensors["fc1.bias"].to(dtype)))
    if out is not None:
        out["fc1"] = h[0].clone()
    return F.linear(h, tensors["fc2.weight"].to(dtype), tensors["fc2.bias"].to(dtype))
