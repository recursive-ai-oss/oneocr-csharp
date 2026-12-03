"""Union charset of the Arabic-script and Hebrew family charsets, for the joint right-to-left recognizer candidate.

  uv run python -m data.charset_arhe    # writes data/charset-arhe-v1.txt

The Arabic charset's classes keep their order (so a model trained on either charset lines up on the shared block); the Hebrew classes
the Arabic file does not have follow, in the Hebrew file's order.
"""

from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    arab = [x for x in (HERE / "charset-arab-v1.txt").read_text(encoding="utf-8").split("\n") if x != ""]
    hebr = [x for x in (HERE / "charset-hebr-v1.txt").read_text(encoding="utf-8").split("\n") if x != ""]
    # the space class is the line `' '`, which the empty-line filter above keeps (it is not empty)
    out = arab + [c for c in hebr if c not in set(arab)]
    (HERE / "charset-arhe-v1.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(arab), len(hebr), len(out))


if __name__ == "__main__":
    main()
