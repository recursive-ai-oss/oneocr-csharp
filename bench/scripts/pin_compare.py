"""Document no-regression table: two pin sets read by pin_run.sh over the same dev sets, under the scorers the gates use.

    uv run python scripts/pin_compare.py --base OUT_BASE --cand OUT_CAND [--tie 0.2]

Groups and truth (roots as in pin_run.sh; the same environment variables): v4 and v5 under scorer v3.1 (CER, WER, reading order, and
recall-CER/WER on the sets whose truth is partial), fin under v3.2 (CER, WER, order, amount exact match), ms with the ms1 scorer (CER, WER where the
script has spaces, order, ECE). A cell is flagged `WORSE` when the candidate is worse than the base by more than the tie margin (0.2 percentage
points; for ECE 0.5 pp) on a gated metric. Exit status is 1 when anything is flagged. Output is a markdown table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oneocr_bench import score

HOME = Path.home()
ROOTS = {
    "v4": Path(os.environ.get("V4_ROOT", HOME / "oneocr/dev/bench-v4-dev")),
    "v5": Path(os.environ.get("V5_ROOT", HOME / "oneocr/dev/bench-v5-real-dev")),
    "fin": Path(os.environ.get("FIN_ROOT", HOME / "oneocr/dev/fin-dev-v1")),
    "ms": Path(os.environ.get("MS_ROOT", HOME / "oneocr/dev/ms-dev-v1")),
}
RECALL = ("receipts",)  # sets whose truth is partial: gated on recall-CER / recall-WER


def ms_lang(set_name: str) -> str:
    manifest = ROOTS["ms"] / "manifest.json"
    if manifest.exists():
        sets = json.loads(manifest.read_text()).get("sets", {})
        if set_name in sets and "lang" in sets[set_name]:
            return sets[set_name]["lang"]
    return set_name.split("-")[1]


def metrics(group: str, name: str, hyp: Path) -> dict[str, float | None]:
    truth = ROOTS[group] / name / "truth"
    if group == "ms":
        from oneocr_bench import ms_score

        r = ms_score.score_dir(truth, hyp, ms_lang(name), present_only=True)
        return {"cer": r["cer"], "wer": r["wer"], "order": r["order"], "ece": (r.get("ece") or {}).get("ece")}
    r = score.score_dir(truth, hyp, "ink", "v3.2" if group == "fin" else "v3.1")
    partial = any(k in name for k in RECALL)
    out = {"cer": r["cer_recall"] if partial else r["cer"], "wer": r["wer_recall"] if partial else r["wer"], "order": None if partial else r["order_err"],
           "ece": (r.get("ece") or {}).get("ece")}
    if r.get("amounts") and r["amounts"].get("amount_exact") is not None:
        out["amount"] = r["amounts"]["amount_exact"]
    return out


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--tie", type=float, default=0.2, help="percentage points")
    a = ap.parse_args()
    flagged = 0
    print("| group | set | metric | base | cand | change (pp) | |")
    print("|---|---|---|---|---|---|---|")
    for group in ("v4", "v5", "fin", "ms"):
        base_g, cand_g = Path(a.base) / group, Path(a.cand) / group
        if not base_g.is_dir() or not cand_g.is_dir():
            continue
        for d in sorted(p for p in cand_g.iterdir() if p.is_dir() and (base_g / p.name).is_dir()):
            if not (ROOTS[group] / d.name / "truth").is_dir() or not any(d.glob("*.txt")):
                continue
            mb, mc = metrics(group, d.name, base_g / d.name), metrics(group, d.name, d)
            changed = sum(1 for f in d.glob("*.txt") if (base_g / d.name / f.name).exists() and f.read_bytes() != (base_g / d.name / f.name).read_bytes())
            for k in ("cer", "wer", "order", "amount", "ece"):
                if mb.get(k) is None or mc.get(k) is None:
                    continue
                delta = 100 * (mc[k] - mb[k])
                worse = -delta if k == "amount" else delta  # amount exact match: higher is better
                tie = a.tie if k != "ece" else 2.5 * a.tie
                flag = "WORSE" if worse > tie else ""
                flagged += bool(flag)
                print(f"| {group} | {d.name} ({changed} pages changed) | {k} | {fmt(mb[k])} | {fmt(mc[k])} | {delta:+.2f} | {flag} |")
    print(f"\nflagged: {flagged}")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
