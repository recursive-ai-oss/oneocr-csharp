"""docverify-v1: a tiny classifier that says whether a straightened candidate outline is the document.

The input is the candidate's crop: the quad straightened with a 15% margin on every side, gray, 96 x 96, normalised (x/255 - 0.5) / 0.5. The
quad's own boundary is the rectangle from 11.5% to 88.5% of the crop on both axes, so a quad that is too small shows paper outside that
rectangle and one that is too large shows background inside it. An optional second input plane holds the quad's aspect ratio
(`clamp(ln(width / height), -2, 2) / 2`, constant over the plane).

Layers are the script identifier's (conv + folded batch norm + ReLU + max-pool, a mean over the remaining columns, a linear layer); the last
convolution has no padding and takes the 3 x 3 map to 1 x 1, so the column mean runs over one column. Tensors are named like the
recognizers': `conv.<i>.weight/bias`, `fc.weight/bias`. Classes: 0 not-document, 1 document.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.crnn import BN_EPS

LABELS = ["not-document", "document"]
SIZE = 96

DEFAULT_CONFIG = {
    "conv": [
        {"out": 16, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 32, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 64, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 96, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 128, "kernel": [3, 3], "padding": [1, 1], "pool": [2, 2]},
        {"out": 128, "kernel": [3, 3], "padding": [0, 0], "pool": None},
    ],
    "classes": 2,
    "aspect_channel": True,
}


def in_channels(config: dict) -> int:
    return 2 if config.get("aspect_channel") else 1


class DocVerify(nn.Module):
    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = copy.deepcopy(config or DEFAULT_CONFIG)
        blocks, cin = [], in_channels(self.config)
        for c in self.config["conv"]:
            layers: list[nn.Module] = [nn.Conv2d(cin, c["out"], tuple(c["kernel"]), padding=tuple(c["padding"]), bias=False),
                                       nn.BatchNorm2d(c["out"], eps=BN_EPS), nn.ReLU(inplace=True)]
            if c["pool"]:
                layers.append(nn.MaxPool2d(tuple(c["pool"])))
            blocks.append(nn.Sequential(*layers))
            cin = c["out"]
        self.conv = nn.ModuleList(blocks)
        self.fc = nn.Linear(cin, self.config["classes"])
        # training-time regulariser only: it is the identity in eval mode, so the exported network is unchanged
        self.drop = nn.Dropout(self.config.get("dropout", 0.0))
        # training-only auxiliary head: where the true corners lie relative to the candidate's (8 values); never exported
        self.aux = nn.Linear(cin, 8) if self.config.get("aux") else None

    def forward(self, x: torch.Tensor, with_aux: bool = False):
        """x [B,C,96,96] normalised (C = 1 or 2); returns logits [B, classes] (and the auxiliary corner offsets [B, 8] when asked)."""
        for b in self.conv:
            x = b(x)
        assert x.shape[2] == 1, "the last convolution must reach one row"
        m = self.drop(x.squeeze(2).mean(-1))
        if with_aux:
            return self.fc(m), self.aux(m)
        return self.fc(m)


def aspect_plane(aspect: torch.Tensor) -> torch.Tensor:
    """aspect [B] (width / height of the straightened quad) -> [B,1,SIZE,SIZE] constant planes."""
    v = (torch.log(aspect.clamp(min=1e-3)).clamp(-2.0, 2.0) / 2.0).view(-1, 1, 1, 1)
    return v.expand(-1, 1, SIZE, SIZE)


def make_input(crops_u8: torch.Tensor, aspect: torch.Tensor, config: dict) -> torch.Tensor:
    """crops_u8 [B,96,96] uint8 -> normalised network input."""
    x = (crops_u8.float() / 255.0 - 0.5) / 0.5
    x = x.unsqueeze(1)
    if config.get("aspect_channel"):
        x = torch.cat([x, aspect_plane(aspect.to(x.device, x.dtype))], 1)
    return x


def fold_batch_norm(model: DocVerify) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for i, b in enumerate(model.conv):
        conv, bn = b[0], b[1]
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        sd[f"conv.{i}.weight"] = (conv.weight.double() * scale.view(-1, 1, 1, 1)).float()
        sd[f"conv.{i}.bias"] = (bn.bias.double() - bn.running_mean.double() * scale).float()
    sd["fc.weight"], sd["fc.bias"] = model.fc.weight.detach().float(), model.fc.bias.detach().float()
    return {k: v.detach().cpu().float() for k, v in sd.items()}


def reference_forward(config: dict, tensors: dict[str, torch.Tensor], x: torch.Tensor, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Per-layer outputs from the container's tensors (folded weights): `conv.<i>` after ReLU and pool, `mean` [C], `fc` [classes]."""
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
