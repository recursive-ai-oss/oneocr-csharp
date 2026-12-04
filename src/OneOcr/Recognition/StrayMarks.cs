using System.Text;

namespace OneOcr.Recognition;

/// <summary>
/// Drops symbols that a recognizer for ideographs read from the annotation marks between the glyphs.
/// Some pages set a pronunciation guide (bopomofo, ruby) as small stacks of symbols beside every ideograph. They are real ink but no character
/// of the text, and a line recognizer trained on plain lines reads each stack as one stray symbol or letter between two ideographs. Such a
/// line is recognizable by its density of strays: one for a good share of its ideographs, where plain lines have none. The rule needs three of
/// them and 15 % as many as there are ideographs and kana, in stretches of one or two between two glyphs, and it only takes characters that no CJK text uses between two glyphs: ASCII symbols
/// and lone Latin letters, Latin-1 symbols, currency signs, geometric shapes, half-width forms. Digits, spaces, the CJK and full-width punctuation
/// and the characters of any script stay, and so does anything touching a digit, a letter run or a space. Specified in docs/spec/detector-v1.md,
/// "Annotation marks".
/// </summary>
internal static class StrayMarks
{
    /// <summary>A line needs at least this many strays ...</summary>
    internal static int MinStrays = 3;

    /// <summary>... and at least this share of the number of ideographs and kana.</summary>
    internal static double MinShare = 0.15;

    /// <summary>Whether a charset entry is a stray candidate: a single character that CJK text does not use between glyphs.</summary>
    internal static bool IsStrayEntry(string entry)
    {
        Rune.DecodeFromUtf16(entry, out Rune r, out int used);
        if (used != entry.Length)
        {
            return false;
        }

        int c = r.Value;
        return (c is >= 0x21 and <= 0x7E && "!#$%&*+:;=?@^_`|~".Contains((char)c))
            || c is >= 0x61 and <= 0x7A
            || (c is >= 0xA1 and <= 0xBF && c != 0xB7 && c is not (0xB2 or 0xB3 or 0xB9)) || c is 0xD7 or 0xF7
            || c is 0x2020 or 0x2021 or 0x2030 or 0x2031
            || c is >= 0x20A0 and <= 0x20CF
            || c is >= 0x2580 and <= 0x25FF
            || c is >= 0x301D and <= 0x301F
            || c is >= 0xFF61 and <= 0xFFDC
            || c is >= 0xFFE0 and <= 0xFFEE;
    }

    /// <summary>The longest stretch of stray candidates in a row that still counts as the marks of one glyph.</summary>
    internal const int MaxStretch = 2;

    /// <summary>Removes the stray runs from a line's runs when the line has enough of them; returns whether it did.</summary>
    internal static bool Drop(List<CharRun> runs, bool[] stray, bool[] glyph)
    {
        int glyphs = 0;
        for (int i = 0; i < runs.Count; i++)
        {
            if (glyph[runs[i].Class])
            {
                glyphs++;
            }
        }

        if (glyphs == 0 || runs.Count < MinStrays + glyphs - 1)
        {
            return false;
        }

        // A stretch of up to two candidates between two glyphs (or a glyph and an end of the line) is the mark of a glyph; a longer stretch is a
        // Latin word, a rule or a leader, and a candidate touching a digit, a space or another script is part of something else.
        var drop = new bool[runs.Count];
        int found = 0;
        for (int i = 0; i < runs.Count;)
        {
            if (!stray[runs[i].Class])
            {
                i++;
                continue;
            }

            int j = i;
            while (j < runs.Count && stray[runs[j].Class])
            {
                j++;
            }

            if (j - i <= MaxStretch && (i == 0 || glyph[runs[i - 1].Class]) && (j == runs.Count || glyph[runs[j].Class]))
            {
                for (int k = i; k < j; k++)
                {
                    drop[k] = true;
                }

                found += j - i;
            }

            i = j;
        }

        if (found < MinStrays || found < MinShare * glyphs)
        {
            return false;
        }

        int kept = 0;
        for (int i = 0; i < runs.Count; i++)
        {
            if (!drop[i])
            {
                runs[kept++] = runs[i];
            }
        }

        runs.RemoveRange(kept, runs.Count - kept);
        return true;
    }
}
