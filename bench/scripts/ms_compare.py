#!/usr/bin/env python3
"""Joins the scored hypotheses of one run with the Tesseract baseline rows into one table (CER / WER / order, ECE, ms per page).

    cd bench && python scripts/ms_compare.py --truth-root DEV_DIR --hyp HYP_ROOT [--baselines ms-dev-v1-baselines.md] [--sets ms-ja,ms-ko] [--json OUT]

Scores every set under HYP_ROOT against DEV_DIR with ms_score.score_dir (the language of a set comes from DEV_DIR/manifest.json). Spaced scripts show WER; sets of scripts written without
spaces show "-". The baseline columns are Tesseract best (stock tessdata_best, the best mode per set) from the evaluation cut.
"""
import argparse
import json
import re
from pathlib import Path


def baselines(path: Path) -> dict[str, tuple[str, str, str]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 6 and cells[0].startswith("ms-"):
            rows[cells[0]] = (cells[2], cells[3], cells[4])
    return rows


def pct(v) -> str:
    return "-" if v is None else f"{100 * v:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-root", required=True)
    ap.add_argument("--json")
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--baselines", default=str(Path(__file__).resolve().parents[1] / "ms-dev-v1-baselines.md"))
    ap.add_argument("--sets")
    a = ap.parse_args()
    from oneocr_bench.ms_score import score_dir

    sets = json.loads((Path(a.truth_root) / "manifest.json").read_text(encoding="utf-8"))["sets"]
    scores = {}
    for name, meta in sets.items():
        hd, td = Path(a.hyp) / name, Path(a.truth_root) / name / "truth"
        if hd.exists() and any(hd.glob("*.txt")):
            scores[name] = score_dir(td, hd, meta["lang"])
    if a.json:
        Path(a.json).write_text(json.dumps(scores, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    base = baselines(Path(a.baselines))
    keep = a.sets.split(",") if a.sets else None
    print("| set | ours CER % | WER % | order % | ECE | ms/page | Tesseract best CER % | WER % | order % | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in scores.items():
        if keep and not any(k in name for k in keep):
            continue
        ece = r.get("ece", {}).get("ece")
        ms = "-"
        t = Path(a.hyp) / name / "timing.json"
        if t.exists():
            ms = f"{json.loads(t.read_text())['mean_page_ms']:.0f}"
        b = base.get(name, ("-", "-", "-"))

        def num(s: str):
            return None if s in ("-", "") else float(s)

        win = "-"
        if num(b[0]) is not None:
            ok = r["cer"] * 100 <= num(b[0])
            if r["wer"] is not None and num(b[1]) is not None:
                ok = ok and r["wer"] * 100 <= num(b[1])
            ok = ok and r["order"] * 100 <= num(b[2]) if num(b[2]) is not None else ok
            win = "at or better" if ok else "behind"
        print(f"| {name} | {pct(r['cer'])} | {pct(r['wer'])} | {pct(r['order'])} | {'-' if ece is None else f'{ece:.3f}'} | {ms} | {b[0]} | {b[1]} | {b[2]} | {win} |")


if __name__ == "__main__":
    main()
