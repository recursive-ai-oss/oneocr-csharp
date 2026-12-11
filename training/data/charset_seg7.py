"""Charset of the seven-segment display recognizer (`charset-seg7-v1.txt`): the characters a segment display can show, as ordinary Unicode.

Same file format as every charset (line 1 `<blank>`, then one entry per line, code point order, the space first). Never reordered once a model
ships against it; a change becomes `charset-seg7-v2.txt`.

    uv run python -m data.charset_seg7        # writes data/charset-seg7-v1.txt
"""

from __future__ import annotations

from pathlib import Path

BLANK = "<blank>"
# digits, the 52 letters (a 14-segment display can show every capital; a 7-segment one the subset it can), and the marks displays use
CHARS = " .+-/0123456789:=ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz\u00b0"


def build() -> list[str]:
    chars = sorted(set(CHARS))
    assert chars[0] == " " and len(chars) == len(CHARS)
    return [BLANK, *chars]


if __name__ == "__main__":
    out = Path(__file__).with_name("charset-seg7-v1.txt")
    out.write_text("\n".join(build()) + "\n", encoding="utf-8")
    print(f"{out}: {len(build())} classes")
