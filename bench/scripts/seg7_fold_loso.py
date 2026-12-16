"""Leave-one-source-out choice between engine forms that differ in a constant, from `seg7_fold_table.py --json` files.

    python bench/scripts/seg7_fold_loso.py --fold-roots DIR FORM=FILE.json[:KEY] [FORM=FILE.json[:KEY] ...]

Only the sources that carry truth text count. A form's score on a set of sources is the exact lines over all truth lines with text there (a line that is
not found counts as not exact); a tie goes to the lower line CER. For every source the form with the best score on the other sources is chosen and
scored on the held-out source; the pooled held-out score is listed beside each fixed form.
KEY names the entry inside the file (default the form name).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-roots", required=True)
    ap.add_argument("--objective", choices=["exact", "recall"], default="exact", help="exact: exact lines over truth lines with text (text sources only); recall: detection recall @0.5 over every truth line (all sources)")
    ap.add_argument("forms", nargs="+")
    a = ap.parse_args()
    truth: dict[str, int] = {}
    for sd in Path(a.fold_roots).glob("f*/*"):
        src = sd.name.split("__")[0]
        for tp in (sd / "truth").glob("*.json"):
            truth[src] = truth.get(src, 0) + sum(1 for l in json.loads(tp.read_text())["lines"] if l.get("text"))
    recall = a.objective == "recall"
    if recall:
        truth = {}
        for sd in Path(a.fold_roots).glob("f*/*"):
            src = sd.name.split("__")[0]
            truth[src] = truth.get(src, 0) + sum(len(json.loads(tp.read_text())["lines"]) for tp in (sd / "truth").glob("*.json"))
    sources = sorted(s for s, n in truth.items() if n)
    forms: dict[str, dict] = {}
    for spec in a.forms:
        name, rest = spec.split("=", 1)
        path, _, key = rest.partition(":")
        forms[name] = json.loads(Path(path).read_text())[key or name]["sources"]

    def score(f: str, srcs: list[str]) -> tuple[float, float]:
        t = sum(truth[s] for s in srcs)
        ex = sum(forms[f].get(s, {}).get("d50" if recall else "exact", 0) for s in srcs)
        err = sum(forms[f].get(s, {}).get("err", 0) for s in srcs)
        ch = sum(forms[f].get(s, {}).get("chars", 0) for s in srcs)
        return ex / max(1, t), 0.0 if recall else err / max(1, ch)

    print("truth lines per source:", {s: truth[s] for s in sources})
    held = {"exact": 0.0, "n": 0}
    for s in sources:
        others = [x for x in sources if x != s]
        best = max(forms, key=lambda f: (round(score(f, others)[0], 6), -score(f, others)[1]))
        e, c = score(best, [s])
        held["exact"] += e * truth[s]
        held["n"] += truth[s]
        print(f"held out {s:12s} chose {best:12s} (others {100 * score(best, others)[0]:5.1f}% exact) -> held-out exact {100 * e:5.1f}% cer {100 * c:5.1f}%")
    print(f"pooled held-out exact {100 * held['exact'] / max(1, held['n']):.1f}%")
    for f in forms:
        e, c = score(f, sources)
        print(f"fixed {f:12s} exact {100 * e:5.1f}% cer {100 * c:5.1f}%  " + "  ".join(f"{s} {100 * score(f, [s])[0]:.1f}" for s in sources))


if __name__ == "__main__":
    main()
