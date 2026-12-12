"""Device photos inside generated pages: a manual page with a photo of the device, an invoice or a receipt with a meter or scale photo.

The photos are scenes of gen/seg7_scene.py (a library directory with `images/` and `truth/`, built by `gen.seg7_joint scenes`). A page
places one as a figure; the browser's own geometry gives the figure's box, the display lines and the glass window inside it are carried
through the same box scaling and the same degradation homography as the page's words, and land in the page truth as `displays`
(a member the page-model reader ignores):

    displays: [{id, window: quad, lines: [{text, role, quad}], ignore: [quad]}]
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAPTIONS = {
    "prose": ["Figure {n}. The display of the unit after start-up.", "Fig. {n}. Reading shown on the device.", "Figure {n}. Front panel with the display lit.",
              "Figure {n}. Example of the measurement display.", "Fig. {n}. The display in normal operation."],
    "invoice": ["Meter reading at the time of billing", "Photo of the meter display", "Reading taken on site", "Display at handover"],
    "receipt": ["Scale display", "Reading", "Weight shown on the scale", "Temperature at pickup"],
}


@dataclass
class Device:
    id: str
    path: Path
    size: tuple[int, int]
    truth: dict


class Library:
    def __init__(self, root: str | Path):
        root = Path(root)
        self.items: list[Device] = []
        for tf in sorted((root / "truth").glob("*.json")):
            t = json.loads(tf.read_text(encoding="utf-8"))
            img = root / "images" / t["image"]
            if img.exists():
                self.items.append(Device(t["id"], img, (t["size"][0], t["size"][1]), t))
        if not self.items:
            raise FileNotFoundError(f"no device scenes in {root}")
        self.by_id = {d.id: d for d in self.items}

    def pick(self, rng: random.Random) -> Device:
        return self.items[rng.randrange(len(self.items))]


def figure_html(ctx, max_w: float, kind: str, caption_block) -> str:
    """A device photo as a figure with a caption, or "" when the page set has no device library. `caption_block(text)` wraps a caption in the
    page kind's own text-block markup (so its words are part of the page truth)."""
    lib = getattr(ctx, "devices", None)
    if lib is None:
        return ""
    d = lib.pick(ctx.rng)
    w = int(max(120, min(max_w, d.size[0] * ctx.rng.uniform(0.55, 1.0))))
    h = int(w * d.size[1] / d.size[0])
    cap = ""
    if ctx.rng.random() < 0.8:
        cap = caption_block(ctx.rng.choice(CAPTIONS[kind]).format(n=ctx.rng.randint(1, 12)))
    img = f'<img data-dev="{d.id}" data-reg="figure" data-dl="Picture" data-box src="{d.path.as_uri()}" style="display:block;width:{w}px;height:{h}px;margin:.4em auto"/>'
    return f"<figure style='margin:.6em 0'>{img}{cap}</figure>"


def map_displays(devs: list[dict], lib: Library, css_size: tuple[float, float], img_size: tuple[int, int], H: np.ndarray) -> list[dict]:
    """Display truth in final-image pixels. `devs` are the browser's boxes of the photos (css px), `css_size` the page's css size, `img_size` the
    clean render's size in pixels, `H` the 3x3 homography of the degradation (clean pixels -> final pixels)."""
    sx, sy = img_size[0] / css_size[0], img_size[1] / css_size[1]
    out = []
    for dv in devs:
        d = lib.by_id[dv["id"]]
        l, t, r, b = dv["r"]
        kx, ky = (r - l) * sx / d.size[0], (b - t) * sy / d.size[1]

        def pts(q):
            p = np.array([[l * sx + u * kx, t * sy + v * ky, 1.0] for u, v in q], dtype=np.float64) @ H.T
            return [[round(float(a), 2), round(float(c), 2)] for a, c in p[:, :2] / p[:, 2:3]]

        tr = d.truth
        quad = lambda b4: [[b4[0], b4[1]], [b4[2], b4[1]], [b4[2], b4[3]], [b4[0], b4[3]]]  # noqa: E731
        out.append({"id": d.id, "window": pts(tr["window_quad"]), "lines": [{"text": ln["text"], "role": ln["role"], "quad": pts(ln["quad"])} for ln in tr["lines"]],
                    "ignore": [pts(quad(b4)) for b4 in tr["ignore"]]})
    return out
