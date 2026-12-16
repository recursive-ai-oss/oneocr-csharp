"""Fits the reporting curve of the display recognizer on page samples of real display photos.

    python3 bench/scripts/seg7_report_fit.py --script Qseg --truth SET_DIR [--truth SET_DIR ...] --hyp HYP_ROOT --out curve.json [--knots 64]

Samples are the lines `OneOcr.Bench ms` wrote for the photos (raw confidence, before any curve) paired with the truth line their box overlaps
most (IoU >= 0.5); a line that touches no truth line counts as wrong. Photos are split in two halves by a hash of their id: the curve is fitted on
one half and checked on the other (both ways), then fitted on all of them for the file. The fit is isotonic regression (pool adjacent violators) cut
down to at most `--knots` knots. The output is the `report_calibration` member of a model container (`word-mean-max-run`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from oneocr_bench.seg7_page_score import iou, norm
from oneocr_bench.seg7_real_table import box_of


def samples(truth_dirs: list[str], hyp_root: Path, paired_only: bool) -> list[tuple[str, float, int, bool]]:
    rows: list[tuple[str, float, int, bool]] = []
    for td in truth_dirs:
        td = Path(td)
        for tp in sorted((td / "truth").glob("*.json")):
            hp = hyp_root / td.name / tp.name
            if not hp.exists():
                continue
            t = json.loads(tp.read_text())
            tl = [(norm(x["text"]), box_of(x["quad"])) for x in t["lines"] if x.get("text")]
            for h in json.loads(hp.read_text()).get("lines", []):
                if not h.get("box") or "raw" not in h:
                    continue
                best, text = 0.0, None
                for tt, box in tl:
                    v = iou(h["box"], box)
                    if v > best:
                        best, text = v, tt
                paired = best >= 0.5
                if paired_only and not paired:
                    continue
                rows.append((f"{td.name}/{tp.stem}", float(h["raw"]), int(paired and norm(h["text"]) == text), paired))
    return rows


def pav(points: list[tuple[float, int]]) -> list[list[float]]:
    """Blocks [sum_y, n, x_lo, x_hi] of the non-decreasing least-squares fit; x sorted."""
    blocks: list[list[float]] = []
    for x, y in sorted(points):
        blocks.append([float(y), 1.0, x, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][3] = b[3]
    return blocks


def curve_from(points: list[tuple[float, int]], knots: int) -> dict:
    blocks = pav(points)
    # Each block is flat over its x range, so it contributes a knot at either end; the lightest neighbours merge until the knots fit.
    while len(blocks) * 2 > knots - 2:
        i = min(range(len(blocks) - 1), key=lambda k: blocks[k][1] + blocks[k + 1][1])
        blocks[i] = [blocks[i][0] + blocks[i + 1][0], blocks[i][1] + blocks[i + 1][1], blocks[i][2], blocks[i + 1][3]]
        del blocks[i + 1]
    kx: list[float] = [0.0]
    ky: list[float] = [blocks[0][0] / blocks[0][1]]
    for s_, n_, lo, hi in blocks:
        y = s_ / n_
        for x in (lo, hi):
            x = round(x, 6)
            if x > kx[-1]:
                kx.append(x)
                ky.append(max(y, ky[-1]))
    if kx[-1] < 1.0:
        kx.append(1.0)
        ky.append(ky[-1])
    return {"x": kx, "y": [round(v, 6) for v in ky]}


def apply(curve: dict, x: float) -> float:
    xs, ys = curve["x"], curve["y"]
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


def ece(rows: list[tuple[float, int]], bins: int = 15) -> float:
    if not rows:
        return 0.0
    tot = 0.0
    for b in range(bins):
        sel = [(c, k) for c, k in rows if min(int(c * bins), bins - 1) == b]
        if sel:
            tot += len(sel) * abs(sum(c for c, _ in sel) / len(sel) - sum(k for _, k in sel) / len(sel))
    return tot / len(rows)


def fold(photo: str, n: int) -> int:
    return int.from_bytes(hashlib.sha256(photo.encode()).digest()[:4], "little") % n


def half(photo: str) -> int:
    return hashlib.sha256(photo.encode()).digest()[0] & 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="Qseg")
    ap.add_argument("--truth", action="append", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--knots", type=int, default=64)
    ap.add_argument("--paired-only", action="store_true", help="fit on matched lines only (default: junk lines count as wrong)")
    a = ap.parse_args()
    rows = samples(a.truth, Path(a.hyp), a.paired_only)
    print(f"{len(rows)} lines, {sum(r[2] for r in rows)} exact, {sum(r[3] for r in rows)} paired")
    for h in (0, 1):
        fit = [(r[1], r[2]) for r in rows if half(r[0]) == h]
        held = [r for r in rows if half(r[0]) != h]
        c = curve_from(fit, a.knots)
        e_all = ece([(apply(c, r[1]), r[2]) for r in held])
        e_pair = ece([(apply(c, r[1]), r[2]) for r in held if r[3]])
        print(f"fit half {h} ({len(fit)}), held-out half ({len(held)}): ECE all {100 * e_all:.2f}  paired {100 * e_pair:.2f}")
    # Cross-validated over photos: each photo's lines are mapped by a curve fitted on the other folds, then one ECE over all of them.
    folds = 8
    cv: list[tuple[float, int]] = []
    for f in range(folds):
        fit = [(r[1], r[2]) for r in rows if fold(r[0], folds) != f]
        c = curve_from(fit, a.knots)
        cv += [(apply(c, r[1]), r[2]) for r in rows if fold(r[0], folds) == f]
    print(f"{folds}-fold cross-validated by photo: ECE {100 * ece(cv):.2f} over {len(cv)} lines")
    c = curve_from([(r[1], r[2]) for r in rows], a.knots)
    print(f"all-sample fit: ECE all {100 * ece([(apply(c, r[1]), r[2]) for r in rows]):.2f}  paired {100 * ece([(apply(c, r[1]), r[2]) for r in rows if r[3]]):.2f}  knots {len(c['x'])}")
    print(f"raw (uncalibrated) ECE all {100 * ece([(r[1], r[2]) for r in rows]):.2f}")
    Path(a.out).write_text(json.dumps({"raw": "word-mean-max-run", "scripts": {a.script: c}}))


if __name__ == "__main__":
    main()
