using System.Text;
using OneOcr.Recognition;
using OneOcr.Unicode;

namespace OneOcr.Scripts;

/// <summary>
/// Turns a line a recognizer read in print order (left to right across the page) into logical order: the order the text is typed,
/// read and searched in. Only lines that hold right-to-left letters change; every other line is returned as it is.
/// </summary>
internal static class LogicalOrder
{
    /// <summary>The paragraph direction of a line: right to left when it has more strong right-to-left letters than strong left-to-right ones.</summary>
    public static bool IsRightToLeft(string text)
    {
        int rtl = 0, ltr = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            BidiClass c = Bidi.GetClass(r.Value);
            if (Bidi.IsRtl(c))
            {
                rtl++;
            }
            else if (c == BidiClass.L)
            {
                ltr++;
            }
        }

        return rtl > ltr;
    }

    /// <summary>The line in logical order, with each word's box and characters kept on the ink they came from.</summary>
    /// <param name="line">The recognizer's words, left to right as printed.</param>
    /// <param name="rightToLeft">Whether the line's paragraph direction is right to left (see <see cref="IsRightToLeft"/>).</param>
    /// <returns><paramref name="line"/> itself when no word has a right-to-left letter.</returns>
    public static LineWords Apply(LineWords line, out bool rightToLeft)
    {
        rightToLeft = false;
        if (line.Words.Count == 0)
        {
            return line;
        }

        bool any = false;
        foreach (RecognizedWord w in line.Words)
        {
            if (BidiText.HasRightToLeft(w.Text))
            {
                any = true;
                break;
            }
        }

        if (!any)
        {
            return line;
        }

        // The line as one string with single spaces, and for each code point the word it came from.
        var visual = new List<int>();
        var wordOf = new List<int>();
        for (int i = 0; i < line.Words.Count; i++)
        {
            if (i > 0)
            {
                visual.Add(' ');
                wordOf.Add(-1);
            }

            foreach (Rune r in line.Words[i].Text.EnumerateRunes())
            {
                visual.Add(r.Value);
                wordOf.Add(i);
            }
        }

        string joined = BidiText.FromCodePoints(visual.ToArray());
        rightToLeft = IsRightToLeft(joined);
        int[] logical = BidiText.Reorder(visual.ToArray(), rightToLeft, out int[] source);

        // Cut the logical text at its spaces; each piece is a word whose extent is that of the printed words its characters came from.
        var words = new List<RecognizedWord>(line.Words.Count);
        var text = new StringBuilder();
        int k = 0;
        while (k < logical.Length)
        {
            if (logical[k] == ' ' && wordOf[source[k]] < 0)
            {
                k++;
                continue;
            }

            int start = k;
            while (k < logical.Length && !(logical[k] == ' ' && wordOf[source[k]] < 0))
            {
                k++;
            }

            words.Add(MakeWord(line, logical, source, wordOf, start, k, text));
        }

        return new LineWords(BidiText.FromCodePoints(logical), line.RawConfidence, words);
    }

    private static RecognizedWord MakeWord(LineWords line, int[] logical, int[] source, List<int> wordOf, int start, int end, StringBuilder text)
    {
        text.Clear();
        float x0 = float.MaxValue, x1 = float.MinValue;
        double confidence = 0, raw = 0;
        int weight = 0;
        var sources = new List<int>(2);
        var counts = new List<int>(2);
        for (int k = start; k < end; k++)
        {
            text.Append(char.ConvertFromUtf32(logical[k]));
            int w = wordOf[source[k]];
            int at = sources.IndexOf(w);
            if (at < 0)
            {
                sources.Add(w);
                counts.Add(1);
            }
            else
            {
                counts[at]++;
            }
        }

        for (int i = 0; i < sources.Count; i++)
        {
            RecognizedWord src = line.Words[sources[i]];
            x0 = Math.Min(x0, src.X0);
            x1 = Math.Max(x1, src.X1);
            confidence += src.Confidence * (double)counts[i];
            raw += src.RawConfidence * (double)counts[i];
            weight += counts[i];
        }

        string word = text.ToString();
        string? code = line.Words[sources[0]].ScriptCode;
        code = ScriptCodes.Dominant(word, code ?? ScriptCodes.Common);

        // A word whose characters all come from one printed word in their printed order (a number or a Latin word inside a right-to-left line)
        // keeps its characters, each on the extent of the step run it came from. Reversed words have no character list: the characters
        // would run against the left-to-right order the boxes of a word are built in.
        RecognizedWord first = line.Words[sources[0]];
        if (sources.Count == 1 && first.Chars.Count == first.Characters && first.Chars.Count == CountRunes(first.Text) && counts[0] == first.Chars.Count)
        {
            int origin = source[start] - FirstOf(wordOf, sources[0]);
            bool inOrder = true;
            for (int k = start; k < end && inOrder; k++)
            {
                inOrder = source[k] - FirstOf(wordOf, sources[0]) == origin + (k - start);
            }

            if (inOrder)
            {
                var list = new List<RecognizedChar>(end - start);
                for (int j = 0; j < end - start; j++)
                {
                    list.Add(first.Chars[origin + j] with { Text = char.ConvertFromUtf32(logical[start + j]) });
                }

                return new RecognizedWord(word, first.X0, first.X1, first.Confidence, first.RawConfidence, first.Script, list.Count, list, code);
            }
        }

        return new RecognizedWord(word, x0, x1, (float)(confidence / weight), (float)(raw / weight), first.Script, 0, [], code);
    }

    private static int FirstOf(List<int> wordOf, int word) => wordOf.IndexOf(word);

    private static int CountRunes(string s)
    {
        int n = 0;
        foreach (Rune unused in s.EnumerateRunes())
        {
            _ = unused;
            n++;
        }

        return n;
    }
}
