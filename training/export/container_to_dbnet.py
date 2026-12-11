"""Turns a detector container back into a training checkpoint, so a released detector can be fine-tuned.

The container holds batch norm folded into the conv weights. Every batch norm of the checkpoint becomes an exact affine map
(weight 1, bias = the folded bias, mean 0, variance 1 - eps), so the network computes what the container computes; train with
`train.freeze_bn: true` so the statistics stay put and the next export folds them back unchanged. The training-only threshold branch
(`thr*`) is not in the container and starts from the initialiser. The weights are the container's fp16 values widened to fp32.

    uv run python -m export.container_to_dbnet IN.onm OUT.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from export.dbnet import read_tensors
from models.dbnet import DBNetLite


def tname(path: str) -> str:
    """Module path -> container tensor name (the exporter names stages `stage<i>.<j>` and laterals `lat<i>`)."""
    parts = path.split(".")
    if len(parts) < 2:
        return path
    if parts[0] == "stages":
        return ".".join([f"stage{parts[1]}", *parts[2:]])
    if parts[0] == "lat":
        return ".".join([f"lat{parts[1]}", *parts[2:]])
    return path


def main() -> None:
    manifest, tensors = read_tensors(Path(sys.argv[1]))
    cfg = {k: v for k, v in manifest["config"].items() if k in DBNetLite().cfg}
    model = DBNetLite(cfg)
    t = {k: torch.from_numpy(v) for k, v in tensors.items()}
    used = set()
    for mpath, mod in model.named_modules():
        path = tname(mpath)
        if mpath.startswith("thr"):
            continue
        if isinstance(mod, nn.Sequential) and len(mod) >= 2 and isinstance(mod[0], nn.Conv2d) and isinstance(mod[1], nn.BatchNorm2d):
            conv, bn = mod[0], mod[1]
            conv.weight.data.copy_(t[f"{path}.weight"])
            bn.weight.data.fill_(1.0)
            bn.bias.data.copy_(t[f"{path}.bias"])
            bn.running_mean.data.zero_()
            bn.running_var.data.fill_(1.0 - bn.eps)
            used |= {f"{path}.weight", f"{path}.bias"}
        elif isinstance(mod, (nn.Conv2d, nn.Linear)) and f"{path}.weight" in t and not mpath.startswith("thr"):
            mod.weight.data.copy_(t[f"{path}.weight"])
            mod.bias.data.copy_(t[f"{path}.bias"])
            used |= {f"{path}.weight", f"{path}.bias"}
    missing = set(t) - used
    assert not missing, f"tensors not placed: {sorted(missing)[:5]}"
    model.eval()
    torch.save({"model": model.state_dict(), "step": 0, "best": -1.0, "config": model.cfg,
                "manifest": {"started_from": Path(sys.argv[1]).name, "name": manifest.get("name"), "version": manifest.get("version")}},
               sys.argv[2])  # fmt: skip
    # the folded checkpoint must reproduce the container's own reference forward pass
    from export.dbnet import FoldedReference

    ref = FoldedReference(manifest["config"], t)
    x = torch.randn(1, 1, 128, 160)
    with torch.no_grad():
        a, b = ref.forward(x), model(x, train_heads=False)
    print({k: float((a[k] - b[k]).abs().max()) for k in ("prob", "layout", "orient")})


if __name__ == "__main__":
    main()
