#!/usr/bin/env python3
"""Prompts for generated device photos: a grid of separate photographs, each of a named device whose display must show exact characters.

    python3 -m gen.display_ai_prompts --index 1000 [--grid 3]

The readouts are drawn here from a seed, so the intended text of every cell is known before any image exists; the image model only
has to draw it. Images that do not show the intended characters are dropped afterwards (see gen/display_ai.py); the string is never
re-read from the image. A sheet's index seeds everything, so a prompt can be rebuilt from its index.
"""

from __future__ import annotations

import argparse
import json
import random


def r_glucose(r):
    return f"{r.randint(55, 350)}"  # noqa: E704


def r_bp(r):
    return f"{r.randint(95, 180)} / {r.randint(55, 110)} / {r.randint(48, 105)}"  # noqa: E704


def r_temp(r):
    return f"{r.randint(350, 399) / 10:.1f}"  # noqa: E704


def r_scale(r):
    return f"{r.randint(30, 1100) / 10:.1f}"  # noqa: E704


def r_clock(r):
    return f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}"  # noqa: E704


def r_therm(r):
    return f"{r.randint(55, 85)}"  # noqa: E704


def r_multi(r):
    return r.choice([f"{r.randint(1, 999) / 10:.1f}", f"{r.randint(100, 1999) / 100:.2f}", f"{r.randint(10, 9999) / 10:.1f}"])  # noqa: E704


def r_meter(r):
    return f"{r.randint(0, 99999):05d}.{r.randint(0, 9)}"  # noqa: E704


def r_pump(r):
    return f"{r.randint(1, 99)}.{r.randint(0, 99):02d}"  # noqa: E704


def r_micro(r):
    return f"{r.randint(0, 59)}:{r.randint(0, 59):02d}"  # noqa: E704


def r_neg(r):
    return f"-{r.randint(1, 40)}.{r.randint(0, 9)}"  # noqa: E704


DEVICES = {
    "glucose meter": (r_glucose, "a blood glucose meter", "mg/dL"),
    "blood pressure monitor": (r_bp, "an upper-arm blood pressure monitor", ""),
    "digital thermometer": (r_temp, "a handheld digital thermometer", "°C"),
    "kitchen scale": (r_scale, "a kitchen scale", "g"),
    "bathroom scale": (r_scale, "a bathroom scale", "kg"),
    "alarm clock": (r_clock, "a digital alarm clock", ""),
    "thermostat": (r_therm, "a wall thermostat", "°F"),
    "multimeter": (r_multi, "a handheld multimeter", "V"),
    "electric meter": (r_meter, "an electricity meter", "kWh"),
    "fuel pump": (r_pump, "a gas pump", "$"),
    "microwave": (r_micro, "a microwave oven control panel", ""),
    "freezer thermometer": (r_neg, "a fridge/freezer digital thermometer", "°C"),
}
KINDS = [
    "a seven-segment LCD",
    "a seven-segment red LED",
    "a seven-segment green LED",
    "a seven-segment blue-white VFD",
    "a seven-segment LCD with grey ghost segments",
]
SCENES = [
    "on a kitchen counter",
    "held in a hand",
    "on a wooden desk",
    "on a bathroom floor",
    "on a workbench",
    "on a bedside table",
    "mounted on a wall",
    "on a table in dim light",
]
CAMERAS = [
    "straight-on",
    "slightly angled from the left",
    "slightly angled from above",
    "taken at a distance",
    "close-up",
    "with some glare on the screen",
    "in dim indoor light",
    "in bright daylight",
    "with slight motion blur",
    "tilted a few degrees",
]
POSITIONS = {
    3: [f"{r} row, {c} column" for r in ("top", "middle", "bottom") for c in ("left", "middle", "right")],
    4: [f"row {r}, column {c}" for r in (1, 2, 3, 4) for c in (1, 2, 3, 4)],
}


def cell(i: int):
    r = random.Random(7919 * i + 5)
    device = r.choice(list(DEVICES))
    return device, DEVICES[device][0](r)


def sheet(index: int, g: int = 3) -> tuple[list[tuple[str, str]], str]:
    """(device, intended readout) per cell in reading order, and the prompt for a g x g sheet."""
    cells = [cell(index * 16 + k) for k in range(g * g)]
    lines = []
    for k, (device, value) in enumerate(cells):
        r = random.Random(31 * index + k)
        unit = DEVICES[device][2]
        unit_part = f", unit label {unit} printed beside it" if unit and r.random() < 0.6 else ""
        lines.append(
            f"{POSITIONS[g][k]}: a casual photo of {DEVICES[device][1]} {r.choice(SCENES)}, {r.choice(CAMERAS)}; "
            f'{r.choice(KINDS)} display showing exactly "{value}"{unit_part}'
        )
    prompt = (
        f"A {g} by {g} grid of {g * g} separate square photographs with thick white borders between them, a different device in each. "
        + "; ".join(lines)
        + ". In every photo the display shows only the stated characters, nothing else; "
        "digits large, sharp and clearly legible."
    )
    return cells, prompt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--grid", type=int, default=3)
    a = ap.parse_args()
    cells, prompt = sheet(a.index, a.grid)
    print(json.dumps({"cells": cells, "prompt": prompt}, indent=1, ensure_ascii=False))
