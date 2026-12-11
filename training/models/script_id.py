"""script-id-v0: a tiny line classifier that tells which recognizer family should read a line.

Layers (all existing types): conv + folded batch norm + ReLU + max-pool blocks reduce a 32 px high crop to one row, the features are averaged
over the line's columns (the one reduction the layer set does not already have), and a linear layer gives the class scores. Input and
normalisation are the recognizers'; the crop is the line scaled to height 32, a vertical line turned a quarter turn counter-clockwise.
Tensors are named like the recognizers': `conv.<i>.weight/bias` (batch norm folded at export), `fc.weight/bias`.
Classes are language groups the family recognizers are trained for, each with the ISO 15924 script it routes to; scores are softmax
probabilities. Random initialisation; trained on the exact-truth line packs only.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.crnn import BN_EPS

LABELS = [
    ("latn", "Latn"), ("zh-Hans", "Hani"), ("zh-Hant", "Hani"), ("ja", "Hira"), ("ko", "Hang"), ("arab", "Arab"), ("hebr", "Hebr"),
    ("hi", "Deva"), ("bn", "Beng"), ("ta", "Taml"), ("te", "Telu"), ("gu", "Gujr"), ("pa", "Guru"), ("kn", "Knda"), ("ml", "Mlym"), ("or", "Orya"),
]  # ar, fa and ur are one class (the Arabic-script recognizer reads all three)
SEG7_LABEL = ("seg7", "Qseg")  # 0.4.0 and later: seven-segment display lines, routed to the display recognizer (script code Qseg)


def use_labels(classes: int) -> None:
    """Sets the module's class list in place to the 16 text classes (v1 models) or those plus the display class (0.4.0 and later); everything that
    imports LABELS sees the change."""
    n = 16
    del LABELS[n:]
    if classes == n + 1:
        LABELS.append(SEG7_LABEL)
    elif classes != n:
        raise ValueError(f"unknown script-identifier class count {classes}")


DEFAULT_CONFIG = {
    "conv": [
        {"out": 16, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 32, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 64, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 1]},
        {"out": 96, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 1]},
        {"out": 128, "kernel": [2, 3], "padding": [0, 1], "pool": None},
    ],
    "classes": len(LABELS),
    "input_height": 32,
}


def col_stride(config: dict) -> int:
    s = 1
    for c in config["conv"]:
        if c["pool"]:
            s *= c["pool"][1]
    return s


class ScriptID(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = copy.deepcopy(config or DEFAULT_CONFIG)
        blocks, cin = [], 1
        for c in self.config["conv"]:
            layers: list[nn.Module] = [nn.Conv2d(cin, c["out"], tuple(c["kernel"]), padding=tuple(c["padding"]), bias=False),
                                       nn.BatchNorm2d(c["out"], eps=BN_EPS), nn.ReLU(inplace=True)]
            if c["pool"]:
                layers.append(nn.MaxPool2d(tuple(c["pool"])))
            blocks.append(nn.Sequential(*layers))
            cin = c["out"]
        self.conv = nn.ModuleList(blocks)
        self.fc = nn.Linear(cin, self.config["classes"])

    def out_len(self, width: int) -> int:
        return max(1, width // col_stride(self.config))

    def forward(self, x: torch.Tensor, widths: torch.Tensor | None = None) -> torch.Tensor:
        """x [B,1,32,W] normalised; returns logits [B, classes]. Padded columns past each line's width are left out of the average."""
        for b in self.conv:
            x = b(x)
        f = x.squeeze(2)  # [B, C, T]
        if widths is None:
            return self.fc(f.mean(-1))
        t = torch.tensor([self.out_len(int(w)) for w in widths], device=f.device).clamp(max=f.shape[-1])
        mask = (torch.arange(f.shape[-1], device=f.device).view(1, -1) < t.view(-1, 1)).to(f.dtype)
        return self.fc((f * mask.unsqueeze(1)).sum(-1) / mask.sum(-1, keepdim=True))


def fold_batch_norm(model: ScriptID) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for i, b in enumerate(model.conv):
        conv, bn = b[0], b[1]
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        sd[f"conv.{i}.weight"] = (conv.weight.double() * scale.view(-1, 1, 1, 1)).float()
        sd[f"conv.{i}.bias"] = (bn.bias.double() - bn.running_mean.double() * scale).float()
    sd["fc.weight"], sd["fc.bias"] = model.fc.weight.detach().float(), model.fc.bias.detach().float()
    return {k: v.detach().cpu().float() for k, v in sd.items()}


def reference_forward(config: dict, tensors: dict[str, torch.Tensor], x: torch.Tensor, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Per-layer outputs from the container's tensors (folded weights): `conv.<i>` after ReLU and pool [C,H,W], `mean` [C], `fc` [classes]."""
    out = {}
    x = x.to(dtype)
    for i, c in enumerate(config["conv"]):
        x = F.relu(F.conv2d(x, tensors[f"conv.{i}.weight"].to(dtype), tensors[f"conv.{i}.bias"].to(dtype), padding=tuple(c["padding"])))
        if c["pool"]:
            x = F.max_pool2d(x, tuple(c["pool"]))
        out[f"conv.{i}"] = x[0].clone()
    m = x.squeeze(2).mean(-1)
    out["mean"] = m[0].clone()
    out["fc"] = F.linear(m, tensors["fc.weight"].to(dtype), tensors["fc.bias"].to(dtype))[0].clone()
    return out
