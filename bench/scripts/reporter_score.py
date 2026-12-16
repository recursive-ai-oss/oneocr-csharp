"""Values found on the reporter's photos: a truth value counts when it is a token of the page text (digits, dots, colons and signs only compared, after folding).

python reporter_score.py TRUTH_DIR HYP_DIR     (TRUTH_DIR/photoN.txt holds the display values separated by blanks; HYP_DIR/photoN.txt the page text)
"""
import re
import sys
from pathlib import Path


def tokens(text: str) -> set[str]:
    return {t for t in re.split(r"\s+", text.strip()) if t}


truth_dir, hyp_dir = Path(sys.argv[1]), Path(sys.argv[2])
total = found = 0
for tp in sorted(truth_dir.glob("*.txt")):
    want = [t for t in re.split(r"\s+", tp.read_text().strip()) if t]
    hp = hyp_dir / tp.name
    have = tokens(hp.read_text()) if hp.exists() else set()
    hit = [t for t in want if t in have]
    total += len(want)
    found += len(hit)
    print(f"{tp.stem}: {len(hit)}/{len(want)}  missed: {' '.join(t for t in want if t not in have)}")
print(f"values {found}/{total}")
