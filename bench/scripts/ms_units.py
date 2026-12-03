#!/usr/bin/env python3
"""Units of a multi-script run with their outcome, for checking and refitting confidence on the unit the scorer uses.

    cd bench && python scripts/ms_units.py --truth-root DEV_DIR --hyp RUN_DIR --out UNITS_DIR [--sets ms-zh,ms-ja]

For each set it writes UNITS_DIR/<set>.jsonl, one line per hypothesis unit (a word for spaced scripts, a line for the others, the same
unit ms_score.py bins for ECE): text, chars, raw, conf (calibrated), exact (the unit equals the truth unit it was paired with), and
prints per confidence bin the mean confidence and the accuracy, so the direction of the error is visible.
"""
import argparse
import json
from pathlib import Path

from oneocr_bench.ms_score import UNSPACED, normalize_ms
from oneocr_bench.score import word_outcomes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-root", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets")
    a = ap.parse_args()
    sets = json.loads((Path(a.truth_root) / "manifest.json").read_text(encoding="utf-8"))["sets"]
    keep = a.sets.split(",") if a.sets else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, meta in sets.items():
        hd = Path(a.hyp) / name
        if not hd.exists() or (keep and not any(k in name for k in keep)):
            continue
        lang = meta["lang"]
        spaced = lang not in UNSPACED
        rows = []
        for t in sorted((Path(a.truth_root) / name / "truth").glob("*.txt")):
            side = hd / f"{t.stem}.json"
            if not side.exists():
                continue
            units = json.loads(side.read_text()).get("words" if spaced else "lines") or []
            tl = normalize_ms(t.read_text(encoding="utf-8"), lang)
            ref = [w for ln in tl for w in ln.split()] if spaced else tl
            hyp, meta_u = [], []
            for u in units:
                toks = normalize_ms(u["text"], lang)
                for w in ([w for ln in toks for w in ln.split()] if spaced else ["".join(toks)]):
                    if w:
                        hyp.append(w)
                        meta_u.append(u)
            for w, u, st in zip(hyp, meta_u, word_outcomes(ref, hyp)):
                rows.append({"page": t.stem, "text": w, "chars": len(w), "raw": u.get("raw"), "conf": u["conf"], "exact": st == "exact"})
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        if rows:
            acc = sum(r["exact"] for r in rows) / len(rows)
            mc = sum(r["conf"] for r in rows) / len(rows)
            print(f"{name}: {len(rows)} units, accuracy {acc:.3f}, mean confidence {mc:.3f} ({'over' if mc > acc else 'under'}confident)")
            for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)):
                b = [r for r in rows if lo <= r["conf"] < hi]
                if b:
                    print(f"   conf [{lo:.2f},{hi:.2f}): n={len(b)} mean conf {sum(r['conf'] for r in b) / len(b):.3f} accuracy {sum(r['exact'] for r in b) / len(b):.3f} mean chars {sum(r['chars'] for r in b) / len(b):.1f}")


if __name__ == "__main__":
    main()
