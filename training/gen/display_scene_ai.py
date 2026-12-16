#!/usr/bin/env python3
"""Generated photographs of devices in real-looking surroundings, with several known readouts per device.

    python3 -m gen.display_scene_ai prompts --start 0 --n 5            # print prompts
    python3 -m gen.display_scene_ai generate --start 0 --n 40 --ledger L.jsonl --cap 3.0 --out DIR

The display finder misses small secondary readouts of a device that sits far from the camera among other things. Pictures that show exactly
that are hard to find, so they are generated: each picture is requested from a prompt that names the device, its surroundings, how far it
is, and every readout it shows with the exact characters. The prompt is the only source of truth for what the display says; the picture is
kept or dropped afterwards by comparison with that string (label/scene_chain.py) and the text is never read from the image.

The image service is called through `IMAGE_API_BASE` (an endpoint accepting `{"prompt", "outputPath", "model", "quality", "size"}` and
answering with a JSON object that holds the call's cost). Every call is written to the ledger file before and after, and the run stops when
the ledger's total reaches `--cap` (dollars), so spend never exceeds it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the service route and model come from the environment: IMAGE_API_PATH (route under IMAGE_API_BASE) and IMAGE_API_MODEL
PROVIDER = os.environ.get("IMAGE_API_PATH", "")
PARAMS = {"model": os.environ.get("IMAGE_API_MODEL", ""), "quality": "low", "size": "1024x1024"}


def r_time(r):
    return f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}"


def r_ms(r):
    return f"{r.randint(0, 59):02d}:{r.randint(0, 59):02d}"


def r_t1(r, lo=-9, hi=45):
    return f"{r.randint(lo * 10, hi * 10) / 10:.1f}"


def r_int(lo, hi):
    return lambda r: f"{r.randint(lo, hi)}"


def r_dec(lo, hi, d):
    return lambda r: f"{r.randint(int(lo * 10**d), int(hi * 10**d)) / 10**d:.{d}f}"


# device -> (description, kind of display, [(role, generator)], surroundings)
DEVICES = {
    "weather station": (
        "a desktop weather station with a clock",
        ["the time", "the indoor temperature in degrees", "the humidity in percent"],
        [r_time, lambda r: r_t1(r, 10, 32), r_int(20, 90)],
        ["on a bookshelf", "on a kitchen windowsill", "on a living room side table", "on an office desk next to a monitor"],
    ),
    "treadmill": (
        "a gym treadmill console",
        ["the elapsed time", "the distance", "the speed", "the calories", "the pulse"],
        [r_ms, r_dec(0.1, 9.9, 2), r_dec(3, 14, 1), r_int(10, 700), r_int(70, 180)],
        ["in a gym with rows of machines", "in a basement home gym", "in a crowded fitness studio"],
    ),
    "gas pump": (
        "a gas pump",
        ["the total sale", "the gallons", "the price per gallon"],
        [r_dec(5, 95, 2), r_dec(1, 25, 3), r_dec(2.5, 5.9, 3)],
        ["at a busy gas station in daylight", "at a gas station canopy at dusk", "at a rural gas station"],
    ),
    "car dashboard": (
        "a car instrument cluster",
        ["the speed", "the odometer", "the trip meter", "the clock"],
        [r_int(5, 130), lambda r: f"{r.randint(1000, 299999)}", r_dec(0, 99, 1), r_time],
        ["seen from the back seat through the steering wheel", "photographed from the passenger seat", "in a parked car at night"],
    ),
    "thermostat": (
        "a programmable wall thermostat",
        ["the set temperature", "the room temperature", "the time"],
        [r_int(60, 78), r_int(58, 82), r_time],
        ["on a hallway wall with a coat rack nearby", "on a living room wall above a sofa", "on a cluttered basement wall"],
    ),
    "lab balance": (
        "a laboratory analytical balance",
        ["the mass in grams", "the stable-reading counter"],
        [r_dec(0.1, 220, 4), r_int(1, 99)],
        ["on a lab bench among glassware and notebooks", "in a teaching laboratory with bottles around", "under a fume hood"],
    ),
    "pH meter": (
        "a benchtop pH meter",
        ["the pH", "the temperature in degrees"],
        [r_dec(1, 13, 2), lambda r: r_t1(r, 10, 40)],
        ["on a lab bench with beakers", "in a teaching lab next to a sink", "on a cluttered research bench"],
    ),
    "patient monitor": (
        "a hospital vital-signs monitor",
        ["the heart rate", "the oxygen saturation", "the temperature in degrees"],
        [r_int(48, 140), r_int(88, 100), lambda r: r_t1(r, 35, 40)],
        ["on a hospital bedside stand", "in a clinic room next to a bed", "on a cart in a ward corridor"],
    ),
    "oven": (
        "an oven control panel with a clock",
        ["the clock", "the timer", "the temperature"],
        [r_time, r_ms, r_int(150, 260)],
        ["in a home kitchen with utensils nearby", "in a restaurant kitchen", "in a small apartment kitchen"],
    ),
    "energy monitor": (
        "a plug-in power meter",
        ["the power in watts", "the voltage", "the current in amps"],
        [r_int(5, 2300), r_dec(110, 125, 1), r_dec(0.05, 15, 2)],
        ["plugged into a wall outlet behind a desk", "on a workshop power strip", "in a garage near tools"],
    ),
    "cooking thermometer": (
        "a two-probe cooking thermometer",
        ["the first probe", "the second probe", "the timer"],
        [r_int(30, 250), r_int(30, 250), r_ms],
        ["beside a grill on a patio table", "on a kitchen counter among spices", "next to a stove"],
    ),
    "bike computer": (
        "a bicycle computer",
        ["the speed", "the distance", "the ride time", "the cadence"],
        [r_dec(0, 45, 1), r_dec(0, 99, 2), r_ms, r_int(40, 120)],
        ["on handlebars outdoors", "on a bicycle in a garage", "on a handlebar on a street"],
    ),
    "fridge display": (
        "a refrigerator door temperature display",
        ["the fridge temperature", "the freezer temperature"],
        [r_int(1, 8), lambda r: f"-{r.randint(10, 24)}"],
        ["on a kitchen refrigerator with magnets and papers", "on a stainless fridge in an office kitchen"],
    ),
    "kitchen scale": (
        "a kitchen scale",
        ["the weight in grams", "the tare"],
        [r_int(1, 4999), r_int(0, 400)],
        ["on a counter with a bowl and flour", "on a crowded baking table"],
    ),
}
KINDS = [
    "red seven-segment LED",
    "green seven-segment LED",
    "grey-green seven-segment LCD",
    "blue-white seven-segment VFD",
    "seven-segment LCD with faint ghost segments",
    "amber seven-segment LED",
]
DISTANCE = [
    "photographed from about three metres away, the device occupies a small part of the frame",
    "photographed from across the room, the device is small in the frame and the display text is small",
    "photographed from two metres away at a slight angle",
    "a casual phone photo from a distance, with the device in the middle third of the picture",
    "photographed from one metre away, the whole scene visible",
]
LIGHT = [
    "in dim light",
    "in bright daylight",
    "under fluorescent light with a little glare on the screen",
    "in warm evening light",
    "with soft shadows",
    "with slight motion blur",
]
CLUTTER = [
    "Printed labels, stickers and handwritten notes are nearby.",
    "Other objects with printed text are in the frame.",
    "Signs and printed packaging are visible around it.",
    "Several unrelated objects fill the surroundings.",
]
NEGATIVE_SCENES = [
    "a kitchen counter with food packaging, a printed recipe card and a cookbook",
    "a workshop wall with printed safety signs, tool boxes and labelled shelves",
    "a hospital corridor with printed notices on a bulletin board and a hand sanitiser dispenser",
    "a gym wall with printed posters and an exercise schedule, and mats on the floor",
    "a laboratory shelf of labelled bottles and printed warning signs",
    "an office desk with paper documents, sticky notes and a keyboard",
    "a convenience store shelf with price labels and product packaging",
    "a car interior seen from the back seat, printed stickers on the dashboard, an analogue dial cluster",
    "a garden shed wall with printed seed packets and an analogue thermometer",
    "a street scene with shop signs, printed menus on a window and an analogue clock",
]


def spec(i: int) -> dict:
    """Deterministic request i: the device, surroundings, camera and every readout's role and exact characters."""
    r = random.Random(104729 * i + 13)
    if r.random() < 0.12:
        scene = r.choice(NEGATIVE_SCENES)
        prompt = (
            f"A casual phone photo of {scene}, {r.choice(LIGHT)}. There is no electronic or digital display with glowing digits anywhere "
            f"in the picture; text appears only as printed ink or labels. {r.choice(CLUTTER)}"
        )
        return {"i": i, "device": None, "readouts": [], "prompt": prompt}
    dev = r.choice(list(DEVICES))
    desc, roles, gens, surrounds = DEVICES[dev]
    k = r.randint(2, len(roles)) if len(roles) > 2 else len(roles)
    idx = sorted(r.sample(range(len(roles)), k))
    readouts = [{"role": roles[j], "text": gens[j](r)} for j in idx]
    kind = r.choice(KINDS)
    items = "; ".join(f'{ro["role"]}: "{ro["text"]}"' for ro in readouts)
    prompt = (
        f"A casual phone photo of {desc} {r.choice(surrounds)}, {r.choice(DISTANCE)}, {r.choice(LIGHT)}. "
        f"The device has a {kind} display that shows exactly these separate numeric readouts, each drawn clearly with the digits and "
        f"punctuation as written, and no other numbers on the display: {items}. "
        f"Every readout is a separate group of digits at a different place on the display. {r.choice(CLUTTER)}"
    )
    return {"i": i, "device": dev, "readouts": readouts, "prompt": prompt}


lock = threading.Lock()


def spent(ledger: Path) -> float:
    if not ledger.exists():
        return 0.0
    tot = 0.0
    for line in ledger.read_text().splitlines():
        if line:
            tot += json.loads(line).get("cost", 0.0) or 0.0
    return tot


def call(base: str, body: dict) -> dict:
    r = subprocess.run(
        ["curl", "-s", "-m", "280", "-X", "POST", f"{base}/{PROVIDER}", "-H", "Content-Type: application/json", "-d", json.dumps(body)],
        capture_output=True,
        text=True,
    )
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"raw": r.stdout[:300]}


def one(i: int, out: Path, ledger: Path, cap: float, base: str, params: dict, reserve: float, inflight: list[float]) -> None:
    sp = spec(i)
    png = out / "images" / f"sc{i:06d}.png"
    if png.exists():
        return
    png.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        # worst case: every call still running has not been charged yet
        if spent(ledger) + reserve * (1 + sum(1 for _ in inflight)) > cap:
            return
        inflight.append(reserve)
        with open(ledger, "a") as f:
            f.write(json.dumps({"event": "start", "i": i, "t": time.time(), "cost": 0.0}) + "\n")
    j = call(base, {"prompt": sp["prompt"], "outputPath": str(png), **params})
    cost = j.get("cost")
    if isinstance(cost, dict):
        cost = cost.get("total") or cost.get("usd") or next(iter(cost.values()), 0)
    cost = float(cost or 0)
    ok = png.exists()
    with lock:
        inflight.pop()
        with open(ledger, "a") as f:
            f.write(
                json.dumps(
                    {
                        "event": "end",
                        "i": i,
                        "cost": cost,
                        "ok": ok,
                        "t": time.time(),
                        "params": params,
                        "err": None if ok else str(j)[:300],
                    }
                )
                + "\n"
            )
    if ok:
        (png.with_suffix(".json")).write_text(json.dumps(sp))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prompts", "generate"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--ledger")
    ap.add_argument("--cap", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", default=PARAMS["size"])
    ap.add_argument("--reserve", type=float, default=0.04, help="assumed worst-case cost of a call not yet charged")
    a = ap.parse_args()
    if a.cmd == "prompts":
        for i in range(a.start, a.start + a.n):
            print(json.dumps(spec(i), ensure_ascii=False))
        return
    base = os.environ["IMAGE_API_BASE"]
    params = {**PARAMS, "size": a.size}
    out, ledger = Path(a.out), Path(a.ledger)
    inflight: list[float] = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i in range(a.start, a.start + a.n):
            ex.submit(one, i, out, ledger, a.cap, base, params, a.reserve, inflight)
    print("ledger total", round(spent(ledger), 4))


if __name__ == "__main__":
    main()
