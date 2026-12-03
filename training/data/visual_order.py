"""Logical-order text to the order a line is drawn in (print order, left to right), for right-to-left recognizer labels.

A CTC recognizer reads a crop left to right and can only emit characters in the order their ink appears. Pack labels are in
logical (reading) order, so for a line with right-to-left letters the label is first put into print order, and the reading
engine turns the recognizer's output back into logical order with the same rules (UAX #9, https://unicode.org/reports/tr9/).

This is a compact implementation of the parts of UAX #9 that lines of text need: weak-type resolution (W1-W7), neutrals (N1-N2),
implicit levels (I1-I2), reordering (L2) and glyph mirroring (L4). Explicit embeddings and isolates (X1-X10) and paired-bracket
resolution (N0) are left out: the generators' lines contain none of the former, and brackets resolve as neutrals (sometimes at a
different level than N0 would give; the mirrored glyph is still the one the shaper draws at that level).
"""

from __future__ import annotations

import unicodedata

_STRONG_R = {"R", "AL"}


def _classes(text: str) -> list[str]:
    return [unicodedata.bidirectional(c) or "L" for c in text]


def paragraph_level(text: str) -> int:
    """Base direction from the first strong letter (rule P2/P3): 1 when it is right to left."""
    for c in _classes(text):
        if c in _STRONG_R:
            return 1
        if c == "L":
            return 0
    return 0


def resolve_levels(text: str, base: int) -> list[int]:
    cls = _classes(text)
    n = len(cls)
    sos = "R" if base else "L"
    # W1: non-spacing marks take the class of the previous character
    for i, c in enumerate(cls):
        if c == "NSM":
            cls[i] = cls[i - 1] if i else sos
    # W2: European numbers after Arabic letters become Arabic numbers
    last = sos
    for i, c in enumerate(cls):
        if c in ("L", "R", "AL"):
            last = c
        elif c == "EN" and last == "AL":
            cls[i] = "AN"
    # W3: Arabic letters are right to left
    cls = ["R" if c == "AL" else c for c in cls]
    # W4: a single separator between two numbers of the same kind joins them
    for i in range(1, n - 1):
        if cls[i] == "ES" and cls[i - 1] == "EN" and cls[i + 1] == "EN":
            cls[i] = "EN"
        elif cls[i] == "CS" and cls[i - 1] == cls[i + 1] and cls[i - 1] in ("EN", "AN"):
            cls[i] = cls[i - 1]
    # W5: a run of European terminators next to a European number becomes European numbers
    i = 0
    while i < n:
        if cls[i] == "ET":
            j = i
            while j < n and cls[j] == "ET":
                j += 1
            if (i > 0 and cls[i - 1] == "EN") or (j < n and cls[j] == "EN"):
                for k in range(i, j):
                    cls[k] = "EN"
            i = j
        else:
            i += 1
    # W6: remaining separators and terminators are neutral
    cls = ["ON" if c in ("ES", "ET", "CS") else c for c in cls]
    # W7: European numbers after a strong left-to-right letter are left to right
    last = sos
    for i, c in enumerate(cls):
        if c in ("L", "R"):
            last = c
        elif c == "EN" and last == "L":
            cls[i] = "L"
    # N1/N2: a run of neutrals takes the direction of its neighbours when they agree (numbers count as right to left), else the base
    def strong(c: str) -> str | None:
        if c == "L":
            return "L"
        if c in ("R", "EN", "AN"):
            return "R"
        return None

    neutral = {"B", "S", "WS", "ON", "BN", "LRE", "LRO", "RLE", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"}
    out = list(cls)
    i = 0
    while i < n:
        if cls[i] in neutral:
            j = i
            while j < n and cls[j] in neutral:
                j += 1
            before = strong(cls[i - 1]) if i else ("R" if base else "L")
            after = strong(cls[j]) if j < n else ("R" if base else "L")
            d = before if before == after and before else ("R" if base else "L")
            for k in range(i, j):
                out[k] = d
            i = j
        else:
            i += 1
    # I1/I2: implicit levels
    levels = []
    for c in out:
        if base == 0:
            levels.append(0 if c == "L" else 1 if c == "R" else 2)
        else:
            levels.append(1 if c == "R" else 2)
    return levels


def reorder(text: str, rtl: bool | None = None) -> str:
    """Print order of a logical-order line (L2), with mirrored characters at odd levels (L4). Pure left-to-right text is returned as is."""
    if all(ord(c) < 0x590 for c in text):
        return text  # no right-to-left letter can occur below U+0590
    base = paragraph_level(text) if rtl is None else int(rtl)
    levels = resolve_levels(text, base)
    if max(levels, default=0) == 0:
        return text
    order = list(range(len(text)))
    for lev in range(max(levels), 0, -1):
        i = 0
        while i < len(order):
            if levels[order[i]] >= lev:
                j = i
                while j < len(order) and levels[order[j]] >= lev:
                    j += 1
                order[i:j] = order[i:j][::-1]
                i = j
            else:
                i += 1
    out = []
    for k in order:
        c = text[k]
        if levels[k] % 2 == 1 and unicodedata.mirrored(c):
            c = _MIRROR.get(c, c)
        out.append(c)
    return "".join(out)


_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "<": ">", ">": "<", "«": "»", "»": "«", "‹": "›", "›": "‹"}
