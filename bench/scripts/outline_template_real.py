"""Builds the templates and the field truth for the real-photo template check (OneOcr.Bench rectify tpl).

The photographs are the specimen cards of the real outline set (MIDV-2020 types alb_id and fin_id). The dataset's own annotation of the
template images gives, per document, every field's value and its box on the card image, so the truth is dataset-provided. One template
per type is written from document 00: the field boxes of the annotation, and anchors from the printed headings.

    outline_template_real.py ANNOTATIONS_DIR OUT_DIR PHOTO_INDEX.json
"""
import json, sys
from pathlib import Path

ANCHORS = {
    # the large printed texts that are the same on every card, with their boxes as shares of the card (read off the card image of document
    # 00 of the dataset's template archive with the library's own reading, and off a straightened photograph for the headings). The small
    # field labels are not used: on these photographs they are a few pixels high.
    "alb_id": [("Shqiptare/Albanian", [0.329, 0.363, 0.586, 0.403])],
    "fin_id": [("Henkilokortti Identitetskort Identity card", [0.245, 0.125, 0.87, 0.17])],
}
FIELDS = {"alb_id": ["surname", "name", "number", "birth_date", "id_number"], "fin_id": ["surname", "name", "number", "birth_date"]}
SIZE = {"alb_id": (2167, 1360), "fin_id": (931, 584)}

ann_dir, out_dir, index = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))
out_dir.mkdir(parents=True, exist_ok=True)
templates, truth = [], {}
for t, names in FIELDS.items():
    meta = json.load(open(ann_dir / f"{t}.json"))["_via_img_metadata"]
    by_file = {int(v["filename"].split(".")[0]): v for v in meta.values()}
    w, h = SIZE[t]
    regions = {r["region_attributes"]["field_name"]: r for r in by_file[0]["regions"]}
    fields = []
    for n in names:
        s = dict(regions[n]["shape_attributes"])
        # the box of document 00 is as wide as its own value; the template takes the widest box of that field over all documents of the type
        s["width"] = max(next(r for r in v["regions"] if r["region_attributes"]["field_name"] == n)["shape_attributes"]["width"] for v in by_file.values())
        fields.append({"name": n, "box": [round(s["x"] / w, 4), round(s["y"] / h, 4), round((s["x"] + s["width"]) / w, 4), round((s["y"] + s["height"]) / h, 4)], "margin": 0.5})
    templates.append({"type": t, "name": "front", "aspectRatio": round(w / h, 4), "anchors": [{"text": a, "box": b} for a, b in ANCHORS[t]], "fields": fields})
    for rec in index:
        if rec["id"].startswith(f"midv_{t}_") and rec["corners"]:
            i = int(rec["id"].rsplit("_", 1)[1])
            vals = {r["region_attributes"]["field_name"]: r["region_attributes"]["value"] for r in by_file[i]["regions"]}
            truth[rec["id"]] = {"_type": t, **{n: vals[n] for n in names}}
json.dump({"format": "oneocr.template", "version": 1, "templates": templates}, open(out_dir / "templates-real.json", "w"), indent=1)
json.dump(truth, open(out_dir / "truth-real.json", "w"), indent=1)
print(len(truth), "photographs")
