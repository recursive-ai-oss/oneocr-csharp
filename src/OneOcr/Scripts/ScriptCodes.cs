using System.Text;

namespace OneOcr.Scripts;

/// <summary>
/// ISO 15924 script codes as the library uses them: which script a character belongs to, which scripts a language is written in, and how
/// each script runs and breaks into words. Everything here is a table lookup by code point, so it gives the same answer on every platform.
/// </summary>
internal static class ScriptCodes
{
    public const string Latin = "Latn", Greek = "Grek", Cyrillic = "Cyrl", Arabic = "Arab", Hebrew = "Hebr", Han = "Hani", Hiragana = "Hira", Katakana = "Kana",
        Hangul = "Hang", Devanagari = "Deva", Bengali = "Beng", Gurmukhi = "Guru", Gujarati = "Gujr", Oriya = "Orya", Tamil = "Taml", Telugu = "Telu",
        Kannada = "Knda", Malayalam = "Mlym", Thai = "Thai", Common = "Zyyy";

    /// <summary>
    /// The code the display recognizer and the identifier's display class use for lines of seven-segment and similar segmented displays. It is a
    /// private-use code, not an ISO 15924 script: what such a display shows is ordinary digits, Latin capitals and symbols, but its glyphs look
    /// nothing like print, so the line needs a recognizer of its own.
    /// </summary>
    public const string Display = "Qseg";

    /// <summary>The empty stretch, in em, that ends a word of a script written without spaces (OnePDF cuts text layers at the same bound).</summary>
    public const double CjkWordGapEm = 0.6;

    /// <summary>What a model without a <c>scripts</c> member covers.</summary>
    public static readonly string[] LatinFamily = [Latin, Greek, Cyrillic];

    /// <summary>The script of a code point: the script of its block for letters and marks, <see cref="Common"/> for digits, punctuation and symbols.</summary>
    public static string Of(Rune r)
    {
        int v = r.Value;
        if (v < 0x80)
        {
            return (v is >= 'A' and <= 'Z') || (v is >= 'a' and <= 'z') ? Latin : Common;
        }

        // Ranges are listed by first code point; the table is short enough for a linear scan, which only runs on non-ASCII text.
        foreach ((int from, int to, string script) in Blocks)
        {
            if (v >= from && v <= to)
            {
                return script;
            }
        }

        return Rune.IsLetter(r) ? Latin : Common;
    }

    // Blocks that carry a script, by code point. Latin-script blocks (Latin-1 letters, Latin Extended, IPA, Latin Extended Additional) fall
    // through to the default for a letter.
    private static readonly (int From, int To, string Script)[] Blocks =
    [
        (0x0370, 0x03FF, Greek), (0x1F00, 0x1FFF, Greek),
        (0x0400, 0x052F, Cyrillic), (0x1C80, 0x1C8F, Cyrillic), (0x2DE0, 0x2DFF, Cyrillic), (0xA640, 0xA69F, Cyrillic),
        (0x0590, 0x05FF, Hebrew), (0xFB1D, 0xFB4F, Hebrew),
        (0x0600, 0x06FF, Arabic), (0x0750, 0x077F, Arabic), (0x08A0, 0x08FF, Arabic), (0xFB50, 0xFDFF, Arabic), (0xFE70, 0xFEFF, Arabic),
        (0x0900, 0x097F, Devanagari), (0xA8E0, 0xA8FF, Devanagari),
        (0x0980, 0x09FF, Bengali),
        (0x0A00, 0x0A7F, Gurmukhi),
        (0x0A80, 0x0AFF, Gujarati),
        (0x0B00, 0x0B7F, Oriya),
        (0x0B80, 0x0BFF, Tamil),
        (0x0C00, 0x0C7F, Telugu),
        (0x0C80, 0x0CFF, Kannada),
        (0x0D00, 0x0D7F, Malayalam),
        (0x0E00, 0x0E7F, Thai),
        (0x1100, 0x11FF, Hangul), (0x3130, 0x318F, Hangul), (0xA960, 0xA97F, Hangul), (0xAC00, 0xD7FF, Hangul),
        (0x3040, 0x309F, Hiragana), (0x1B001, 0x1B11F, Hiragana),
        (0x30A0, 0x30FF, Katakana), (0x31F0, 0x31FF, Katakana), (0xFF66, 0xFF9F, Katakana),
        (0x2E80, 0x2FDF, Han), (0x3005, 0x3007, Han), (0x3021, 0x3029, Han), (0x3038, 0x303B, Han), (0x3400, 0x4DBF, Han), (0x4E00, 0x9FFF, Han),
        (0xF900, 0xFAFF, Han), (0x20000, 0x323AF, Han),
    ];

    /// <summary>The script that has the most letters in <paramref name="text"/>, or <paramref name="fallback"/> when it has none. Ties go to the script met first.</summary>
    public static string Dominant(string text, string fallback = Latin)
    {
        // A word has at most a few scripts; three slots are enough, and a fourth script is counted with the third.
        string?[] names = new string?[3];
        Span<int> counts = stackalloc int[3];
        foreach (Rune r in text.EnumerateRunes())
        {
            if (!Rune.IsLetter(r))
            {
                continue;
            }

            string s = Of(r);
            if (s == Common)
            {
                continue;
            }

            int slot = 0;
            while (slot < 2 && names[slot] is not null && names[slot] != s)
            {
                slot++;
            }

            names[slot] ??= s;
            counts[slot]++;
        }

        int best = -1;
        for (int i = 0; i < 3; i++)
        {
            if (names[i] is not null && (best < 0 || counts[i] > counts[best]))
            {
                best = i;
            }
        }

        return best < 0 ? fallback : names[best]!;
    }

    /// <summary>Whether text in the script runs right to left.</summary>
    public static bool IsRightToLeft(string script) => script is Arabic or Hebrew;

    /// <summary>Whether the script is written without spaces between words.</summary>
    public static bool IsUnspaced(string script) => script is Han or Hiragana or Katakana or Thai;

    /// <summary>Whether lines in the script may be set vertically (top to bottom, columns from right to left).</summary>
    public static bool CanBeVertical(string script) => script is Han or Hiragana or Katakana or Hangul;

    /// <summary>Whether a code point is set one em wide: ideographs, kana, Hangul syllables and the CJK and full-width punctuation and forms.</summary>
    public static bool IsFullWidth(Rune r)
    {
        int v = r.Value;
        if (v is >= 0x3000 and <= 0x303F or >= 0xFF00 and <= 0xFF60 or >= 0xFFE0 and <= 0xFFE6)
        {
            return true;
        }

        string script = Of(r);
        return script is Han or Hiragana or Katakana or Hangul;
    }

    /// <summary>Whether a code point is one of the characters written without spaces (ideographs, kana, Thai).</summary>
    public static bool IsUnspaced(Rune r) => Of(r) is Han or Hiragana or Katakana or Thai;

    /// <summary>
    /// The scripts a BCP 47 language tag is written in: its explicit script subtag when it has one, else the language's usual script.
    /// A tag this table does not know is taken as written in the Latin family. Returns null for a tag that is not well formed.
    /// </summary>
    public static string[]? ForLanguage(string tag)
    {
        if (string.IsNullOrWhiteSpace(tag) || tag.Length > 64)
        {
            return null;
        }

        string[] parts = tag.Split('-', '_');
        string language = parts[0].ToLowerInvariant();
        if (language.Length is < 2 or > 8)
        {
            return null;
        }

        foreach (char ch in language)
        {
            if (ch is < 'a' or > 'z')
            {
                return null;
            }
        }

        // "und-Arab" and "zh-Hant-TW": a four-letter alphabetic subtag after the language is the script.
        for (int i = 1; i < parts.Length; i++)
        {
            string p = parts[i];
            if (p.Length == 4 && p.All(char.IsAsciiLetter))
            {
                string code = char.ToUpperInvariant(p[0]) + p[1..].ToLowerInvariant();
                return FromScriptSubtag(code);
            }
        }

        string region = parts.Length > 1 && parts[1].Length == 2 ? parts[1].ToUpperInvariant() : string.Empty;
        return language switch
        {
            "zh" or "yue" or "wuu" or "cmn" => [Han],
            "ja" => [Han, Hiragana, Katakana],
            "ko" => [Hangul, Han],
            "ar" or "fa" or "ur" or "ps" or "ug" or "ckb" or "sd" or "arz" => [Arabic],
            "pa" when region is "PK" => [Arabic],
            "he" or "iw" or "yi" => [Hebrew],
            "hi" or "mr" or "ne" or "sa" or "kok" or "mai" => [Devanagari],
            "bn" or "as" => [Bengali],
            "pa" => [Gurmukhi],
            "gu" => [Gujarati],
            "or" => [Oriya],
            "ta" => [Tamil],
            "te" => [Telugu],
            "kn" => [Kannada],
            "ml" => [Malayalam],
            "th" => [Thai],
            "el" => [Greek, Latin],
            "ru" or "uk" or "bg" or "sr" or "mk" or "be" or "kk" or "mn" or "tg" or "ky" => [Cyrillic, Latin],
            _ => [Latin],
        };
    }

    private static string[] FromScriptSubtag(string code) => code switch
    {
        "Hans" or "Hant" or "Hanb" => [Han],
        "Jpan" => [Han, Hiragana, Katakana],
        "Kore" => [Hangul, Han],
        "Latn" or "Grek" or "Cyrl" or "Arab" or "Hebr" or "Hani" or "Hira" or "Kana" or "Hang" or "Deva" or "Beng" or "Guru" or "Gujr" or "Orya" or "Taml"
            or "Telu" or "Knda" or "Mlym" or "Thai" => [code],
        _ => [Latin],
    };

    /// <summary>Whether <paramref name="code"/> is shaped like an ISO 15924 code (a capital and three lower-case ASCII letters).</summary>
    public static bool IsWellFormed(string code) =>
        code is { Length: 4 } && code[0] is >= 'A' and <= 'Z' && code[1] is >= 'a' and <= 'z' && code[2] is >= 'a' and <= 'z' && code[3] is >= 'a' and <= 'z';
}
