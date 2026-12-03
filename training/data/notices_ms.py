"""Prints the font table of THIRD-PARTY-NOTICES for the multi-script data (family, licence, files, use, copyright), from fonts_ms.yaml.

    python data/notices_ms.py > fonts-table.md
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def main() -> None:
    fonts = yaml.safe_load((HERE / "fonts_ms.yaml").read_text(encoding="utf-8"))["fonts"]
    fams: dict[str, dict] = defaultdict(lambda: {"files": 0, "splits": set()})
    for f in fonts:
        e = fams[f["family"]]
        e["files"] += 1
        e["splits"].add(f["split"])
        e["licence"] = f["license"]
        e["copyright"] = " ".join(str(f.get("copyright") or "").split()).replace("|", "/")
    print("| Family | Licence | Files | Use | Copyright |")
    print("|---|---|---|---|---|")
    for name in sorted(fams):
        e = fams[name]
        use = "+".join(s for s in ("train", "dev", "sealed") if s in e["splits"])
        print(f"| {name} | {e['licence']} | {e['files']} | {use} | {e['copyright']} |")
    print(f"\n{len(fams)} families, {sum(e['files'] for e in fams.values())} files.")


if __name__ == "__main__":
    main()
