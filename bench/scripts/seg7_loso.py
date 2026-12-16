"""Leave-one-source-out choice between engine forms, from the JSON files `seg7_pool.py score --json` writes.

    python bench/scripts/seg7_loso.py NAME=FILE.json [NAME=FILE.json ...] [--objective recall|exact]

For every source (dataset or uploader group) the form with the best pooled objective over all the other sources is chosen, with fewer extra lines per photo
breaking ties, and the chosen form is scored on the held-out source. The table lists the choice and the held-out numbers per source, then the pool of the
held-out scores beside every fixed form: no form is chosen on the source it is scored on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def objective(t: dict, kind: str) -> float:
    if kind == "exact":
        return t["exact"] / t["text_lines"] if t["text_lines"] else t["d50"] / max(1, t["lines"])
    return t["d50"] / max(1, t["lines"])


def merge(ts: list[dict]) -> dict:
    out: dict = {}
    for t in ts:
        for k, v in t.items():
            out[k] = out.get(k, 0) + v
    return out


def row(t: dict) -> str:
    n = max(1, t["lines"])
    s = f"recall@.5 {100 * t['d50'] / n:5.1f} extra/photo {t['extra'] / max(1, t['photos']):5.2f}"
    if t["text_lines"]:
        s += f" exact {100 * t['exact'] / t['text_lines']:5.1f} cer {100 * t['err'] / max(1, t['chars']):5.1f}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("forms", nargs="+")
    ap.add_argument("--objective", default="recall", choices=["recall", "exact"])
    a = ap.parse_args()
    forms = {f.split("=", 1)[0]: json.loads(Path(f.split("=", 1)[1]).read_text())["sources"] for f in a.forms}
    sources = sorted(s for s in next(iter(forms.values())) if next(iter(forms.values()))[s]["lines"] > 0)
    chosen_total: list[dict] = []
    print(f"{'held-out source':24s} {'chosen':10s} held-out numbers (chosen form)")
    for s in sources:
        best, best_key = None, None
        for name, src in forms.items():
            rest = merge([src[o] for o in sources if o != s])
            key = (objective(rest, a.objective), -rest["extra"] / max(1, rest["photos"]))
            if best_key is None or key > best_key:
                best, best_key = name, key
        t = forms[best][s]
        chosen_total.append(t)
        print(f"{s:24s} {best:10s} {row(t)}")
    print(f"{'LOSO pool':24s} {'':10s} {row(merge(chosen_total))}")
    for name, src in forms.items():
        print(f"{'fixed ' + name:24s} {'':10s} {row(merge([src[s] for s in sources]))}")


if __name__ == "__main__":
    main()
