#!/usr/bin/env python3
"""Per-line scoring of the mixed-script tune pages (`ms_sets cut --sets ms-<lang>-bilingual ...`).

    python mixed_table.py TRUTH_ROOT RUN_DIR [RUN_DIR ...]

For every truth line (marked `latin` through its block) the hypothesis line containing it with the smallest edit distance is its match; a line counts as
read by the right recognizer when its match is within 0.5 CER (a line read by the wrong family comes out as noise and misses by far).
Per set and kind it prints the share of such lines and their mean CER, and the page CER over all text in reading order (spaces removed,
NFC). One column group per run directory (`<run>/<set>/<page>.json` as written by `OneOcr.Bench ms`).
"""

import json
import sys
import unicodedata
from pathlib import Path


def norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFC", s).split())


def edit(a: str, b: str) -> int:
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def contained(a: str, b: str) -> int:
    """Edit distance of `a` to the best substring of `b` (a table cell read inside a longer line still matches)."""
    prev = [0] * (len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return min(prev)


def score_page(truth: dict, hyp: dict) -> dict:
    block_latin = {b["index"]: bool(b.get("latin")) for b in truth["blocks"]}
    hyp_lines = [norm(l["text"]) for l in hyp.get("lines", [])]
    out = {"latin": [0, 0, 0.0], "native": [0, 0, 0.0]}  # lines, right, cer sum over right
    for ln in truth["lines"]:
        t = norm(ln["text"])
        if not t:
            continue
        kind = "latin" if block_latin.get(ln["block"]) else "native"
        best = min((contained(t, h) for h in hyp_lines), default=len(t))
        cer = best / len(t)
        out[kind][0] += 1
        if cer <= 0.5:
            out[kind][1] += 1
            out[kind][2] += cer
    full_t = norm(truth["text"])
    full_h = "".join(hyp_lines)
    out["page"] = [edit(full_t, full_h), len(full_t)]
    return out


def main() -> None:
    root = Path(sys.argv[1])
    runs = [Path(r) for r in sys.argv[2:]]
    sets = sorted(d.name for d in root.glob("ms-*") if d.is_dir())
    print("| set | " + " | ".join(f"{r.name}: native right / latin right / page CER" for r in runs) + " |")
    print("|---|" + "---|" * len(runs))
    totals = [{"latin": [0, 0, 0.0], "native": [0, 0, 0.0], "page": [0, 0]} for _ in runs]
    for s in sets:
        cells = []
        for r, tot in zip(runs, totals):
            agg = {"latin": [0, 0, 0.0], "native": [0, 0, 0.0], "page": [0, 0]}
            for tf in sorted((root / s / "truth").glob("*.json")):
                hf = r / s / (tf.stem + ".json")
                if not hf.exists():
                    continue
                res = score_page(json.loads(tf.read_text()), json.loads(hf.read_text()))
                for k in ("latin", "native"):
                    for i in range(3):
                        agg[k][i] += res[k][i]
                        tot[k][i] += res[k][i]
                for i in range(2):
                    agg["page"][i] += res["page"][i]
                    tot["page"][i] += res["page"][i]
            cells.append(fmt(agg))
        print(f"| {s} | " + " | ".join(cells) + " |")
    print("| **all** | " + " | ".join(fmt(t) for t in totals) + " |")


def fmt(a: dict) -> str:
    def share(k: str) -> str:
        n, r, _ = a[k]
        return f"{100 * r / n:.0f}%" if n else "-"

    page = f"{100 * a['page'][0] / a['page'][1]:.2f}" if a["page"][1] else "-"
    return f"{share('native')} / {share('latin')} / {page}"


if __name__ == "__main__":
    main()
