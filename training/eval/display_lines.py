"""Line-level scoring of display recognizers on display crops: CER, exact lines, decimal-point lines, empty readings, per source.

    uv run python -m eval.display_lines --crops NAME=DIR [--crops ...] --model NAME=CKPT_OR_ONM[@H] [--model ...] [--json out.json]

`empty` counts lines whose reading is empty although the reference is not; `near_square` is the subset of lines whose crop is at most 2.5 times
as wide as tall (window-sized dataset boxes, the crops the shared recognizer read as nothing). Point-exact = lines with a '.' in the reference that
are read exactly. References are the datasets' own digit boxes or the generator's inputs; nothing is written from a reading.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from data import charset as cs
from models.crnn import greedy_decode
from train.data import LineSet, edit_distance, to_input

NEAR_SQUARE = 2.5


class DevLines(LineSet):
    """A crop set read at the model's height, with each row's source and its crop's aspect (width / height) before scaling."""

    def __init__(self, root: str | Path, charset: list[str], height: int, keep: set | None = None):
        super().__init__(root, charset, height=height, drop_unknown=keep or True)
        self.src = [r.get("device") or r.get("src") or "" for r in self.rows]
        self.aspect = [w / height for w in self.widths]


@torch.no_grad()
def hypotheses(model: torch.nn.Module, data: DevLines, charset: list[str], device: str = "cuda", batch_size: int = 64, limit: int | None = None) -> list[str]:
    model.eval()
    n = min(len(data), limit or len(data))
    order = sorted(range(n), key=lambda i: data.widths[i])
    out = [""] * n
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        x, widths = data.batch(idx)
        logits = model(to_input(x, device), widths).float().cpu()
        for k, i in enumerate(idx):
            out[i] = greedy_decode(logits[k, : model.out_len(int(widths[k]))], charset)
    return out


def evaluate_display(model: torch.nn.Module, charset: list[str], data: DevLines, device: str = "cuda", limit: int | None = None) -> dict:
    hyps = hypotheses(model, data, charset, device, limit=limit)
    tot = defaultdict(lambda: defaultdict(int))
    for i, hyp in enumerate(hyps):
        ref = data.texts[i]
        for key in ("all", data.src[i]):
            t = tot[key]
            t["lines"] += 1
            t["err"] += edit_distance(hyp, ref)
            t["chars"] += len(ref)
            t["exact"] += hyp == ref
            t["dot_lines"] += "." in ref
            t["dot_exact"] += "." in ref and hyp == ref
            t["dot_dropped"] += "." in ref and "." not in hyp
            t["empty"] += hyp == "" and ref != ""
            if data.aspect[i] <= NEAR_SQUARE:
                t["near_square"] += 1
                t["near_square_empty"] += hyp == "" and ref != ""
    def summary(t) -> dict:
        return {"cer": t["err"] / max(t["chars"], 1), "exact": t["exact"] / t["lines"], "lines": t["lines"], "dot_lines": t["dot_lines"],
                "dot_exact": t["dot_exact"] / t["dot_lines"] if t["dot_lines"] else None, "dot_exact_n": t["dot_exact"], "dot_dropped": t["dot_dropped"],
                "empty": t["empty"], "near_square": t["near_square"], "near_square_empty": t["near_square_empty"]}  # fmt: skip
    res = summary(tot["all"])
    res["by_src"] = {k: summary(v) for k, v in tot.items() if k != "all"}
    return res


def load_any(spec: str):
    """NAME=PATH[@H]: a training checkpoint (.pt) or a container (.onm, folded fp16-rounded graph). Returns name, model, charset, height."""
    from eval.joint_table import load

    return load(spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", action="append", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json")
    ap.add_argument("--by-source", action="store_true")
    ap.add_argument("--keep-charset", help="score only lines this charset file can spell (same lines for every model)")
    a = ap.parse_args()
    table: dict = {}
    keep = set(cs.load(Path(a.keep_charset))) if a.keep_charset else None
    for spec in a.model:
        name, m, charset, h = load_any(spec)
        m = m.to(a.device)
        for cspec in a.crops:
            cname, cdir = cspec.split("=", 1)
            ds = DevLines(cdir, charset, h, keep)
            table.setdefault(cname, {})[name] = evaluate_display(m, charset, ds, a.device)
    names = [s.split("=")[0] for s in a.model]
    print("| set | metric | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for cname, per in table.items():
        r0 = per[names[0]]
        rows = [("CER %", lambda r: f"{100 * r['cer']:.1f}"), (f"exact % ({r0['lines']})", lambda r: f"{100 * r['exact']:.1f}"),
                (f"point exact ({r0['dot_lines']})", lambda r: f"{r['dot_exact_n']}"), ("empty", lambda r: f"{r['empty']}"),
                (f"near-square empty (/{r0['near_square']})", lambda r: f"{r['near_square_empty']}")]  # fmt: skip
        for label, f in rows:
            print(f"| {cname} | {label} | " + " | ".join(f(per[n]) for n in names) + " |")
        if a.by_source:
            for s in sorted(r0["by_src"]):
                print(f"| {cname}/{s} | CER % / point exact | " + " | ".join(f"{100 * per[n]['by_src'][s]['cer']:.1f} / {per[n]['by_src'][s]['dot_exact_n']}/{per[n]['by_src'][s]['dot_lines']}" for n in names) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
