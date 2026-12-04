"""Where an Indic line recognizer goes wrong: character errors by kind of mark, the commonest confusions and the syllables that fail most.

    uv run python -m eval.indic_errors --checkpoint best.pt --dev DIR [--langs te,kn,gu] [--json OUT.json] [--md OUT.md]

Reads the materialised dev crops (eval.ms_lines) of a language, decodes greedily and aligns every hypothesis to its reference with the
Levenshtein edit script. Each reference character is classified by what it is in the script (consonant, dependent vowel sign, virama,
anusvara or visarga or candrabindu, independent vowel, digit, space, other); a deleted or substituted reference character is an error of
its class. A conjunct consonant is a consonant that follows a virama. Words are scored by the same alignment: a word is wrong when any
of its characters differ, and the table says which kind of mark the first wrong character was. Everything is computed on dev crops (dev
fonts, dev articles) only.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from eval.ms_lines import DevSet, hyps_of, load_model
from models.crnn import input_height

VIRAMA = {0x094D, 0x09CD, 0x0A4D, 0x0ACD, 0x0B4D, 0x0BCD, 0x0C4D, 0x0CCD, 0x0D4D}
NASAL = {0x0902, 0x0903, 0x0901, 0x0982, 0x0983, 0x0981, 0x0A02, 0x0A01, 0x0A03, 0x0A82, 0x0A83, 0x0A81, 0x0B02, 0x0B03, 0x0B01, 0x0B82,
         0x0C02, 0x0C03, 0x0C01, 0x0C82, 0x0C83, 0x0D02, 0x0D03, 0x0D01}  # fmt: skip


VOWEL_LETTERS = {"A", "AA", "I", "II", "U", "UU", "E", "EE", "AI", "O", "OO", "AU", "AE", "SHORT E", "SHORT O", "CANDRA E", "CANDRA O", "CANDRA A"}


def kind(c: str, prev: str | None) -> str:
    o = ord(c)
    if c == " ":
        return "space"
    if o in VIRAMA:
        return "virama"
    if o in NASAL:
        return "anusvara/visarga"
    cat = unicodedata.category(c)
    if cat in ("Mc", "Mn"):
        return "vowel sign" if "VOWEL SIGN" in unicodedata.name(c, "") else "other mark"
    if cat == "Nd":
        return "digit"
    if cat == "Lo":
        suffix = unicodedata.name(c, "").split("LETTER ")[-1]
        if suffix in VOWEL_LETTERS or suffix.startswith("VOCALIC"):
            return "independent vowel"
        return "conjunct consonant" if prev is not None and ord(prev) in VIRAMA else "consonant"
    return "other"


def analyse(refs: list[str], hyps: list[str]) -> dict:
    tot: Counter = Counter()
    dele: Counter = Counter()
    sub: Counter = Counter()
    ins: Counter = Counter()
    pairs: Counter = Counter()
    clusters: Counter = Counter()
    cluster_err: Counter = Counter()
    word_first: Counter = Counter()
    words = wrong = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        kinds = [kind(c, ref[i - 1] if i else None) for i, c in enumerate(ref)]
        tot.update(kinds)
        bad = [False] * len(ref)
        for op in Levenshtein.opcodes(ref, hyp):
            if op.tag == "delete":
                for i in range(op.src_start, op.src_end):
                    dele[kinds[i]] += 1
                    bad[i] = True
                    pairs[(ref[i], "")] += 1
            elif op.tag == "replace":
                n = op.src_end - op.src_start
                m = op.dest_end - op.dest_start
                for k in range(n):
                    i = op.src_start + k
                    sub[kinds[i]] += 1
                    bad[i] = True
                    pairs[(ref[i], hyp[op.dest_start + k] if k < m else "")] += 1
                if m > n:
                    ins["other"] += m - n
            elif op.tag == "insert":
                ins[kind(hyp[op.dest_start], None)] += op.dest_end - op.dest_start
        # syllable-like clusters: a consonant with everything attached to it up to the next independent consonant not behind a virama
        start = 0
        for i in range(1, len(ref) + 1):
            if i == len(ref) or (kinds[i] in ("consonant", "independent vowel", "space", "digit", "other")):
                seg = ref[start:i]
                if seg.strip():
                    clusters[seg] += 1
                    if any(bad[start:i]):
                        cluster_err[seg] += 1
                start = i
        # words
        pos = 0
        for w in ref.split(" "):
            if w:
                words += 1
                if any(bad[pos:pos + len(w)]):
                    wrong += 1
                    first = next(i for i in range(pos, pos + len(w)) if bad[i])
                    word_first[kinds[first]] += 1
            pos += len(w) + 1
        # words wholly lost to insertions/splits are counted through the line CER below
    n_ref = sum(tot.values())
    err = sum(dele.values()) + sum(sub.values())
    by_kind = {k: {"chars": tot[k], "deleted": dele[k], "substituted": sub[k], "error_rate": (dele[k] + sub[k]) / tot[k] if tot[k] else 0.0,
                   "share_of_errors": (dele[k] + sub[k]) / max(1, err)} for k in tot}  # fmt: skip
    return {"chars": n_ref, "errors_ref_side": err, "inserted": sum(ins.values()), "cer": Levenshtein.distance("".join(hyps), "".join(refs)) / max(1, n_ref),
            "by_kind": by_kind, "inserted_by_kind": dict(ins), "words": words, "wrong_words": wrong,
            "word_error_first_kind": dict(word_first),
            "top_pairs": [[a, b, n] for (a, b), n in pairs.most_common(25)],
            "worst_clusters": [[s, clusters[s], cluster_err[s]] for s, _ in cluster_err.most_common(25)]}  # fmt: skip


def markdown(res: dict) -> str:
    out = []
    for lang, r in res.items():
        out.append(f"### {lang}: {r['chars']} chars, ref-side errors {r['errors_ref_side']}, inserted {r['inserted']}, wrong words {r['wrong_words']}/{r['words']}\n")
        out.append("| kind | chars | deleted | substituted | error rate % | share of errors % |\n|---|---|---|---|---|---|")
        for k, v in sorted(r["by_kind"].items(), key=lambda kv: -kv[1]["share_of_errors"]):
            out.append(f"| {k} | {v['chars']} | {v['deleted']} | {v['substituted']} | {100 * v['error_rate']:.2f} | {100 * v['share_of_errors']:.1f} |")
        out.append("\nwrong words by kind of first wrong character: " + ", ".join(f"{k} {n}" for k, n in sorted(r["word_error_first_kind"].items(), key=lambda kv: -kv[1])))
        out.append("\ncommonest confusions (reference -> read, count): " + ", ".join(f"{a}→{b or '∅'} {n}" for a, b, n in r["top_pairs"][:15]))
        out.append("\nworst syllables (syllable, seen, wrong): " + ", ".join(f"{s} {n}/{e}" for s, n, e in r["worst_clusters"][:15]) + "\n")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--langs", default="te,kn,gu")
    ap.add_argument("--json")
    ap.add_argument("--md")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    model, ck = load_model(a.checkpoint)
    charset = ck["charset"]
    res = {}
    for lang in a.langs.split(","):
        data = DevSet(Path(a.dev) / lang, charset, input_height(model.config), a.limit)
        hyps = hyps_of(model, data, charset)
        # three views: all lines, then the crops that were degraded lightly and heavily
        res[lang] = analyse(data.logical[: len(hyps)], hyps)
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = markdown(res)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
