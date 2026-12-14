#!/usr/bin/env python3
"""Roboflow Universe document-segmentation projects (CC BY 4.0), cut into the array format of `gen.outline_scene` for the document outline model.

Each project ships a polygon of the document in every photo, drawn by its authors; the corner label is the four-vertex fit of that polygon
(convex hull, then the vertex whose removal loses the least area, until four remain). A picture is kept only when the fit covers the
polygon (IoU >= 0.93), there is exactly one document of at least 2 % of the frame, and it fills under 90 %. Nothing is labelled by us.

Licence: each project page states "This dataset is available under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)";
the project API reports the same licence field. Credit: the project authors (see THIRD-PARTY-NOTICES).

    ROBOFLOW_API_KEY=... KAGGLE_USERNAME=... KAGGLE_KEY=... python3 outline_roboflow.py fetch  --root DIR
    uv run python datasets/outline_roboflow.py make --root DIR --out OUT --eval-dir EVAL1 EVAL2 [--samples DIR]

Exclusion: the exports are re-encoded, so a content hash cannot match; every picture is compared by a 64-bit difference hash with every
evaluation photo (and with the other projects, to drop forks), and a picture within `--max-dist` bits of any is dropped. Counts are written to
the manifest. Splitting is by project: the `dev` projects are never trained on.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

LONG = 288


def cmd_fetch(a) -> None:
    m = c.load_manifest("roboflow_outline")
    root = c.data_root(a.root) / "roboflow-outline"
    key = os.environ["ROBOFLOW_API_KEY"]  # never printed or written
    for proj, info in {**m["projects"], **m.get("negatives", {})}.items():
        d = root / proj.replace("/", "__")
        if (d / "DONE").exists():
            c.log(f"{proj}: done")
            continue
        for _ in range(8):  # the export may still be generating
            with urllib.request.urlopen(f"https://api.roboflow.com/{proj}/{info['version']}/coco?api_key={key}", timeout=120) as r:
                body = json.load(r)
            if "export" in body:
                break
            time.sleep(30)
        if "export" not in body:
            raise SystemExit(f"{proj}: no export link (keys {sorted(body)})")
        d.mkdir(parents=True, exist_ok=True)
        z = d / "export.zip"
        req = urllib.request.Request(body["export"]["link"], headers={"User-Agent": c.USER_AGENT})
        with urllib.request.urlopen(req, timeout=600) as r, open(z, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        subprocess.run(["unzip", "-q", "-o", str(z), "-d", str(d)], check=True)
        z.unlink()
        (d / "SOURCE.json").write_text(json.dumps({"project": proj, **info}))
        (d / "DONE").write_text("")
        c.log(f"{proj}: fetched")


def fetch_kaggle(a) -> None:
    """Kaggle datasets through the public REST endpoint with the account in $KAGGLE_USERNAME / $KAGGLE_KEY (never printed)."""
    import base64

    m = c.load_manifest("roboflow_outline")
    root = c.data_root(a.root) / "kaggle-outline"
    auth = "Basic " + base64.b64encode(f"{os.environ['KAGGLE_USERNAME']}:{os.environ['KAGGLE_KEY']}".encode()).decode()
    for ref in m.get("kaggle", {}):
        d = root / ref.replace("/", "__")
        if (d / "DONE").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://www.kaggle.com/api/v1/datasets/download/{ref}", headers={"Authorization": auth})
        (d / "d.zip").write_bytes(urllib.request.urlopen(req, timeout=600).read())
        subprocess.run(["unzip", "-q", "-o", str(d / "d.zip"), "-d", str(d)], check=True)
        (d / "d.zip").unlink()
        (d / "DONE").write_text("")
        c.log(f"{ref}: fetched")


def dhash(im) -> int:
    import numpy as np

    g = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def quad_fit(poly):
    """Four-vertex fit of a polygon: hull, then repeatedly drop the vertex that costs the least area."""
    import numpy as np
    from scipy.spatial import ConvexHull

    pts = np.asarray(poly, dtype=np.float64)
    h = pts[ConvexHull(pts).vertices]
    while len(h) > 4:
        best, bi = 1e30, 0
        for i in range(len(h)):
            p, q, r = h[i - 1], h[i], h[(i + 1) % len(h)]
            tri = abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) / 2
            if tri < best:
                best, bi = tri, i
        h = np.delete(h, bi, 0)
    return h if len(h) == 4 else None


def order(q):
    """Top-left, top-right, bottom-right, bottom-left of a convex quad in image coordinates (y down)."""
    import numpy as np

    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]  # clockwise on screen, starting from the left-most direction
    s = q.sum(1)
    k = int(np.argmin(s))
    return np.roll(q, -k, 0)


def raster_iou(a, b, size):
    import numpy as np
    from PIL import Image, ImageDraw

    def m(p):
        im = Image.new("1", size, 0)
        ImageDraw.Draw(im).polygon([tuple(x) for x in p], fill=1)
        return np.asarray(im)

    ma, mb = m(a), m(b)
    u = (ma | mb).sum()
    return float((ma & mb).sum() / u) if u else 0.0


def plausible_page(q, W: int, H: int) -> bool:
    """A convex quadrilateral with interior angles of 55 to 125 degrees, opposite sides within 2:1 and covering 10 to 95 percent of the picture."""
    import numpy as np

    e = np.roll(q, -1, axis=0) - q
    cr = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    if not (np.all(cr > 0) or np.all(cr < 0)):
        return False
    for i in range(4):
        a, b = -e[i - 1], e[i]
        ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
        if not 55 <= ang <= 125:
            return False
    ln = np.linalg.norm(e, axis=1)
    if not (0.5 <= ln[0] / ln[2] <= 2.0 and 0.5 <= ln[1] / ln[3] <= 2.0):
        return False
    return 0.1 <= 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / (W * H) <= 0.95


def is_pale(rgb, quad) -> bool:
    """True when the document interior and a band just outside its edges have nearly the same brightness (white paper on a light table)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    h, w = rgb.shape[:2]
    inner = Image.new("L", (w, h), 0)
    ImageDraw.Draw(inner).polygon([tuple(p) for p in quad], fill=255)
    outer = inner.filter(ImageFilter.MaxFilter(2 * max(3, int(0.06 * max(w, h))) + 1))
    mi, mo = np.asarray(inner) > 0, np.asarray(outer) > 0
    ring = mo & ~mi
    if mi.sum() < 50 or ring.sum() < 50:
        return False
    g = rgb.astype(np.float32).mean(2)
    return bool(abs(g[mi].mean() - g[ring].mean()) < 28)


def cmd_make(a) -> None:
    import numpy as np
    from PIL import Image

    m = c.load_manifest("roboflow_outline")
    root = c.data_root(a.root) / "roboflow-outline"
    banned: list[int] = [int(x) for f in a.eval_hashes for x in Path(f).read_text().split()]
    for d in a.eval_dir:
        for f in sorted(Path(d).glob("*.jpg")):
            banned.append(dhash(Image.open(f)))
    banned_arr = np.array(banned, dtype=np.uint64)
    c.log(f"{len(banned)} evaluation photos hashed")
    stats: dict = {}
    seen: list[tuple[int, str]] = []
    out: dict = {"train": [], "dev": []}

    def popcount(x):
        return np.array([bin(int(v)).count("1") for v in np.atleast_1d(x)])

    seen_arr = np.zeros(0, dtype=np.uint64)
    for proj, info in m["projects"].items():
        d = root / proj.replace("/", "__")
        st = stats.setdefault(proj, {"images": 0, "kept": 0, "no_single_doc": 0, "bad_fit": 0, "eval_near_dup": 0, "fork_dup": 0, "decode": 0})
        for js in sorted(d.glob("*/_annotations.coco.json")):
            coco = json.loads(js.read_text())
            anns: dict[int, list] = {}
            for an in coco["annotations"]:
                anns.setdefault(an["image_id"], []).append(an)
            for im in coco["images"]:
                st["images"] += 1
                try:
                    img = Image.open(js.parent / im["file_name"]).convert("RGB")
                except OSError:
                    st["decode"] += 1
                    continue
                W0, H0 = img.size
                big = [x for x in anns.get(im["id"], []) if x.get("segmentation") and x["area"] >= 0.02 * W0 * H0]
                if len(big) != 1 or len(big[0]["segmentation"]) != 1:
                    st["no_single_doc"] += 1
                    continue
                poly = np.array(big[0]["segmentation"][0], dtype=np.float64).reshape(-1, 2)
                if len(poly) < 4:
                    st["no_single_doc"] += 1
                    continue
                q = quad_fit(poly)
                if q is None or raster_iou(poly, q, (W0, H0)) < 0.93:
                    st["bad_fit"] += 1
                    continue
                q = order(q)
                area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / (W0 * H0)
                if not 0.02 <= area < 0.9:
                    st["no_single_doc"] += 1
                    continue
                h = np.uint64(dhash(img))
                if len(banned_arr) and (popcount(banned_arr ^ h).min() <= a.max_dist):
                    st["eval_near_dup"] += 1
                    continue
                if len(seen_arr) and popcount(seen_arr ^ h).min() <= 4:
                    st["fork_dup"] += 1
                    continue
                seen_arr = np.append(seen_arr, h)
                s = LONG / max(W0, H0)
                w, hh = max(1, round(W0 * s)), max(1, round(H0 * s))
                arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
                arr[:hh, :w] = np.asarray(img.resize((w, hh), Image.LANCZOS))
                split = info["split"]
                pale = is_pale(arr[:hh, :w], q * np.array([w / W0, hh / H0]))
                out[split].append((arr, (q / np.array([W0, H0])).astype(np.float32), {"pale": pale,
                    "scene": "real", "source": "roboflow:" + proj, "doc_kind": "document", "size": [w, hh], "presence": 1.0, "area": round(float(area), 4), "visible": round(float(area), 4)}))  # fmt: skip
                st["kept"] += 1
    # real pictures with no document: scene sets (desks, keyboards, office items); a picture whose annotations name a document-like class is dropped
    import re

    bad = re.compile(m.get("negative_label_words", "paper"), re.I)
    negs: dict = {"train": [], "dev": []}
    for proj, info in m.get("negatives", {}).items():
        d = root / proj.replace("/", "__")
        st = stats.setdefault(proj, {"images": 0, "kept": 0, "document_class": 0, "eval_near_dup": 0, "fork_dup": 0, "decode": 0})
        kept = 0
        for js in sorted(d.glob("*/_annotations.coco.json")):
            coco = json.loads(js.read_text())
            names = {c_["id"]: c_["name"] for c_ in coco.get("categories", [])}
            has_bad = {x["image_id"] for x in coco["annotations"] if bad.search(names.get(x["category_id"], ""))}
            for im in coco["images"]:
                st["images"] += 1
                if im["id"] in has_bad:
                    st["document_class"] += 1
                    continue
                if kept >= a.neg_cap:
                    continue
                try:
                    img = Image.open(js.parent / im["file_name"]).convert("RGB")
                except OSError:
                    st["decode"] += 1
                    continue
                h = np.uint64(dhash(img))
                if len(banned_arr) and popcount(banned_arr ^ h).min() <= a.max_dist:
                    st["eval_near_dup"] += 1
                    continue
                if len(seen_arr) and popcount(seen_arr ^ h).min() <= 4:
                    st["fork_dup"] += 1
                    continue
                seen_arr = np.append(seen_arr, h)
                W0, H0 = img.size
                s_ = LONG / max(W0, H0)
                w, hh = max(1, round(W0 * s_)), max(1, round(H0 * s_))
                arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
                arr[:hh, :w] = np.asarray(img.resize((w, hh), Image.LANCZOS))
                negs[info["split"]].append((arr, np.zeros((4, 2), np.float32), {"scene": "real_negative", "source": "roboflow:" + proj, "doc_kind": None, "size": [w, hh], "presence": 0.0}))
                st["kept"] += 1
                kept += 1
    for ref, info in m.get("kaggle_negatives", {}).items():  # Kaggle scene sets: every picture, evenly thinned to the cap
        d = root.parent / "kaggle-outline" / ref.replace("/", "__")
        files = sorted(x for x in d.rglob("*") if x.suffix.lower() in (".jpg", ".jpeg", ".png"))
        st = stats.setdefault(ref, {"images": len(files), "kept": 0, "eval_near_dup": 0, "fork_dup": 0, "decode": 0})
        step = max(1, len(files) // info["cap"])
        for f in files[::step][: info["cap"]]:
            try:
                img = Image.open(f).convert("RGB")
            except OSError:
                st["decode"] += 1
                continue
            h = np.uint64(dhash(img))
            if len(banned_arr) and popcount(banned_arr ^ h).min() <= a.max_dist:
                st["eval_near_dup"] += 1
                continue
            if len(seen_arr) and popcount(seen_arr ^ h).min() <= 4:
                st["fork_dup"] += 1
                continue
            seen_arr = np.append(seen_arr, h)
            W0, H0 = img.size
            s_ = LONG / max(W0, H0)
            w, hh = max(1, round(W0 * s_)), max(1, round(H0 * s_))
            arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
            arr[:hh, :w] = np.asarray(img.resize((w, hh), Image.LANCZOS))
            negs[info["split"]].append((arr, np.zeros((4, 2), np.float32), {"scene": "real_negative", "source": "kaggle:" + ref, "doc_kind": None, "size": [w, hh], "presence": 0.0}))
            st["kept"] += 1
    out["train_neg"], out["dev_neg"] = negs["train"], negs["dev"]
    # Kaggle dataset-document-scanner (MIT): phone photos with the dataset's own four corners per picture (annotations/*/*.json)
    for ref, info in m.get("kaggle", {}).items():
        d = root.parent / "kaggle-outline" / ref.replace("/", "__")
        st = stats.setdefault(ref, {"images": 0, "kept": 0, "no_single_doc": 0, "bad_fit": 0, "eval_near_dup": 0, "fork_dup": 0, "decode": 0})
        for js in sorted(d.glob("dataset/annotations/*/*.json")):
            an = json.loads(js.read_text())
            st["images"] += 1
            img_path = next(iter((d / "dataset").glob(f"**/{an['filename']}")), None)
            if not an.get("has_document") or img_path is None or len(an.get("corners", [])) != 4:
                st["no_single_doc"] += 1
                continue
            img = Image.open(img_path).convert("RGB")
            W0, H0 = img.size
            q = order(np.array(an["corners"], dtype=np.float64))
            area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / (W0 * H0)
            h = np.uint64(dhash(img))
            if not 0.02 <= area < 0.9:
                st["no_single_doc"] += 1
                continue
            if len(banned_arr) and (popcount(banned_arr ^ h).min() <= a.max_dist):
                st["eval_near_dup"] += 1
                continue
            if len(seen_arr) and popcount(seen_arr ^ h).min() <= 4:
                st["fork_dup"] += 1
                continue
            seen_arr = np.append(seen_arr, h)
            s = LONG / max(W0, H0)
            w, hh = max(1, round(W0 * s)), max(1, round(H0 * s))
            arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
            arr[:hh, :w] = np.asarray(img.resize((w, hh), Image.LANCZOS))
            out[info["split"]].append((arr, (q / np.array([W0, H0])).astype(np.float32), {
                "scene": "real", "source": "kaggle:" + ref, "doc_kind": "document", "size": [w, hh], "presence": 1.0, "area": round(float(area), 4), "visible": round(float(area), 4)}))  # fmt: skip
            st["kept"] += 1
    # Kaggle phone photos of pages with one YOLO polygon (four points) per picture. The class is the page's text direction, not a document type.
    # The polygon is the dataset's own label; it is kept only when it is a plausible page quadrilateral (convex, right-ish angles, opposite
    # sides of similar length), which drops the open-book spreads whose polygon is a loose triangle-like shape. Held out by shooting session.
    import re

    for ref, info in m.get("kaggle_polygons", {}).items():
        d = root.parent / "kaggle-outline" / ref.replace("/", "__") / "raw_data"
        st = stats.setdefault(ref, {"images": 0, "kept": 0, "no_single_doc": 0, "bad_fit": 0, "eval_near_dup": 0, "fork_dup": 0, "decode": 0, "groups": {}})
        for img_path in sorted((d / "images").glob("*.jpg")):
            st["images"] += 1
            lf = d / "labels" / (img_path.stem + ".txt")
            rows = [ln.split() for ln in lf.read_text().strip().splitlines()] if lf.exists() else []
            if len(rows) != 1 or len(rows[0]) != 9:
                st["no_single_doc"] += 1
                continue
            try:
                img = Image.open(img_path).convert("RGB")
            except OSError:
                st["decode"] += 1
                continue
            W0, H0 = img.size
            q = order(np.array([float(v) for v in rows[0][1:]]).reshape(4, 2) * np.array([W0, H0]))
            if not plausible_page(q, W0, H0):
                st["bad_fit"] += 1
                continue
            area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / (W0 * H0)
            h = np.uint64(dhash(img))
            if len(banned_arr) and popcount(banned_arr ^ h).min() <= a.max_dist:
                st["eval_near_dup"] += 1
                continue
            if len(seen_arr) and popcount(seen_arr ^ h).min() <= 4:
                st["fork_dup"] += 1
                continue
            seen_arr = np.append(seen_arr, h)
            mt = re.search(r"IMG_(\d{8})|(\d{4}-\d{2}-\d{2})|photo_(\d{9})", img_path.name)
            grp = next((g for g in mt.groups() if g), "other") if mt else "other"
            split = "dev" if grp == info.get("dev_group") else "train"
            st["groups"][grp] = st["groups"].get(grp, 0) + 1
            s_ = LONG / max(W0, H0)
            w, hh = max(1, round(W0 * s_)), max(1, round(H0 * s_))
            arr = np.full((LONG, LONG, 3), 128, dtype=np.uint8)
            arr[:hh, :w] = np.asarray(img.resize((w, hh), Image.LANCZOS))
            qn = (q / np.array([W0, H0])).astype(np.float32)
            out[split].append((arr, qn, {"pale": is_pale(arr[:hh, :w], q * np.array([w / W0, hh / H0])), "scene": "real", "source": "kaggle:" + ref, "group": grp,
                "doc_kind": "paper", "size": [w, hh], "presence": 1.0, "area": round(float(area), 4), "visible": round(float(area), 4)}))  # fmt: skip
            st["kept"] += 1
    for split, items in out.items():
        d = Path(a.out) / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "images.npy", np.stack([x[0] for x in items]))
        np.save(d / "corners.npy", np.stack([x[1] for x in items]))
        with open(d / "meta.jsonl", "w") as f:
            for x in items:
                f.write(json.dumps(x[2]) + "\n")
        (d / "manifest.json").write_text(json.dumps({"source": "roboflow universe projects (CC BY 4.0)", "split": split, "n": len(items), "max_dist": a.max_dist,
                                                      "stats": stats, "size": LONG}, indent=1))  # fmt: skip
        c.log(f"{split}: {len(items)}")
    print(json.dumps(stats, indent=1))
    if a.samples:
        from PIL import ImageDraw

        Path(a.samples).mkdir(parents=True, exist_ok=True)
        for split, items in out.items():
            for i in range(0, len(items), max(1, len(items) // 16)):
                arr, q, mt = items[i]
                w, hh = mt["size"]
                im = Image.fromarray(arr[:hh, :w])
                ImageDraw.Draw(im).polygon([tuple(p) for p in (q * np.array([w, hh]))], outline=(255, 0, 0))
                im.save(Path(a.samples) / f"{split}-{i}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--root")
    mk = sub.add_parser("make")
    mk.add_argument("--root")
    mk.add_argument("--out", required=True)
    mk.add_argument("--eval-dir", nargs="*", default=[])
    mk.add_argument("--eval-hashes", nargs="*", default=[], help="files of precomputed difference hashes of evaluation photos, one integer per line")
    mk.add_argument("--max-dist", type=int, default=10)
    mk.add_argument("--samples")
    mk.add_argument("--neg-cap", type=int, default=400, help="most real no-document pictures kept per project")
    a = ap.parse_args()
    {"fetch": lambda x: (cmd_fetch(x), fetch_kaggle(x)), "make": cmd_make}[a.cmd](a)


if __name__ == "__main__":
    main()
