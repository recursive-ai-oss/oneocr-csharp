using OneOcr.Decoding;

namespace OneOcr.Layout;

/// <summary>The thresholds of <see cref="JunkFilter"/>.</summary>
/// <param name="MaxConfidence">A word is a candidate only when its calibrated confidence is below this.</param>
/// <param name="RelativeHeight">... and its line's ink is shorter than this fraction of the page's reference line height.</param>
/// <param name="MaxHeight">... and shorter than this many pixels (text taller than this is never removed for being small).</param>
/// <param name="AnchorConfidence">A line is a reference line when its mean word confidence is at least this.</param>
/// <param name="TinyHeight">Lines under this many pixels (and under the relative limit) are specks, not text: their words need <paramref name="TinyConfidence"/> to stay.</param>
/// <param name="TinyConfidence">The confidence a word in a tiny line needs to be kept.</param>
/// <param name="MinAnchorLines">Pages with fewer reference lines are left alone: there is no text to be small against.</param>
/// <param name="SpeckPageMin">Dots and ticks are only dropped on a page with at least this many of them: a dusty page has many, a clean page has none or a stray one.</param>
/// <param name="SpeckConfidence">A word made only of dots, commas, quotes, colons and similar marks is a speck read as text when its confidence is below this. 0 turns the rule off.</param>
/// <param name="ControlConfidence">A line that is one short letter-and-bracket word such as <c>O</c>, <c>L]</c> or <c>D</c> is a radio button or checkbox read as text when its confidence is below this. 0 turns the rule off.</param>
/// <param name="ControlBracketGap">A checkbox read with a closing bracket (<c>D]</c>, <c>Dl]</c>) at the start or end of a line is a control when it is separated from its neighbour by at least this many heights of its own (a plain letter needs half a height).</param>
/// <param name="StrokeConfidence">A single narrow letter, digit or bracket read below this confidence is a stroke (a table rule's edge, a stem) read as a character. 0 turns the rule off.</param>
/// <param name="CleanPageShare">The stroke and contained-fragment rules apply only to a page where at least this share of the characters is in words read with confidence of 0.9 or more: on a clean page a lone narrow character read without confidence is nearly always a stroke, while on a photo of a receipt or a noisy scan thin real characters (<c>1</c>, <c>I</c>, <c>T</c>) are read with little confidence too.</param>
/// <param name="StrokeAspect">A stroke is at most this wide, as a fraction of its height.</param>
/// <param name="ContainedFraction">A word of at most <paramref name="ContainedMaxLength"/> characters whose box lies at least this much inside the box of a longer word is a fragment of that word read twice. 0 turns the rule off.</param>
/// <param name="ContainedMaxLength">The longest word the contained-fragment rule may drop.</param>
/// <param name="RepeatFraction">A word whose letters and digits are part of another word's, and whose box lies at least this much inside that word's box, is the same ink read twice (the detector boxed a stretch of a line a second time) and goes; of two identical readings the less confident goes. 0 turns the rule off.</param>
/// <param name="SmallNumberDigits">A word that is only digits and number punctuation (<c>.,:/-+()%</c> and currency signs) with at least this many digits is kept in a small or tiny line whatever its confidence: on a photo of a statement the amounts and dates are printed that small, and grain is not read as a number. 0 turns the rule off.</param>
/// <param name="SmallNumberPageMin">... but only on a page where at least this many such words are found: a table of amounts has many, grain makes one or two.</param>
/// <param name="AccentConfidence">A word read with an accent or dot under a letter is a candidate for <see cref="StrayAccents"/> only when its confidence is below this. 0 turns the rule off.</param>
/// <param name="AccentMargin">... and the plain spelling must be at least this many quarter-bits (four per doubling) more frequent than the accented one.</param>
/// <param name="AccentPageShare">The rule applies only to a page on which at most this share of the words holding letters has an accented letter.</param>
/// <param name="SliverWidth">On a page with lines of other scripts, a word of one or two characters narrower than this fraction of the page's line height is a thin stroke (a rule's edge, a stem of a glyph) read as a character, unless every character is one that is itself a thin stem (<c>1</c>, <c>l</c>, <c>|</c>, Arabic alef, Hebrew vav, danda). 0 turns the rule off.</param>
/// <param name="SliverHeight">... but only when it is at least this fraction of the line height tall: the short narrow glyphs of Arabic script (waw, dal, reh) are words of their own and thin on a low-resolution scan, and a stroke cut from a rule is tall.</param>
/// <param name="SpeckHeight">... and a word of one or two characters shorter than this fraction of the line height and narrower than <paramref name="SpeckWidth"/> of it is a dot or a piece of a glyph read as a letter, whatever its confidence. 0 turns the rule off.</param>
/// <param name="SpeckWidth">See <paramref name="SpeckHeight"/>.</param>
/// <param name="ThinWidth">A word of one or two Hebrew or Arabic-script characters narrower than this fraction of the line height is a hairline, not a letter (the narrowest letters, alef and waw, are wider on a 300 dpi page, and the stems are exempt anyway), so it goes when it is at least <paramref name="ThinHeight"/> of that height tall, whatever its confidence. 0 turns the rule off.</param>
/// <param name="ThinHeight">See <paramref name="ThinWidth"/>.</param>
internal sealed record JunkParameters(
    float MaxConfidence = 0.5f,
    double RelativeHeight = 0.6,
    int MaxHeight = 12,
    float AnchorConfidence = 0.9f,
    int MinAnchorLines = 3,
    int TinyHeight = 8,
    float TinyConfidence = 0.99f,
    float SpeckConfidence = 0.9f,
    int SpeckPageMin = 3,
    float ControlConfidence = 0.9f,
    double ControlBracketGap = 0.2,
    float StrokeConfidence = 0.2f,
    double StrokeAspect = 0.5,
    double ContainedFraction = 0.6,
    int ContainedMaxLength = 1,
    double RepeatFraction = 0.6,
    double CleanPageShare = 0.95,
    int SmallNumberDigits = 2,
    int SmallNumberPageMin = 3,
    float AccentConfidence = 0.97f,
    int AccentMargin = 12,
    double AccentPageShare = 0.12,
    double SliverWidth = 0.2,
    double SliverHeight = 0.45,
    double SpeckHeight = 0.25,
    double SpeckWidth = 0.4,
    double ThinWidth = 0.1,
    double ThinHeight = 0.3);

/// <summary>
/// Removes detections that are noise read as text: specks, scan grain and edges that the detector cut as tiny lines and the
/// recognizer read as a few unsure characters. A word goes only when it is both unsure and small next to the page's own text,
/// so small print that is read with confidence stays, and so does anything on a page where all the text is small.
/// </summary>
internal static class JunkFilter
{
    /// <summary>A strip read for a script beyond Latin that holds only marks, or one or two characters, and whose words are all under this confidence is grain.</summary>
    internal const float GrainConfidence = 0.9f;

    /// <summary>The same for a strip of one or two characters with a letter in it: a lone glyph read from a speck is never confident.</summary>
    internal const float FragmentConfidence = 0.5f;

    /// <summary>
    /// Whether a strip read by a family recognizer is grain of a scanned page: only punctuation and symbols with no confident word, or at
    /// most two characters none of them confident. The recognizer has to read specks as something. A line of real text has a letter or
    /// digit and more than two characters, or is read with confidence.
    /// </summary>
    internal static bool IsMarkOnlyStrip(OrderStrip strip)
    {
        if (strip.Words.Count == 0)
        {
            return false;
        }

        bool letters = false;
        int length = 0;
        float best = 0;
        foreach (OcrWord word in strip.Words)
        {
            best = Math.Max(best, word.Confidence);
            foreach (System.Text.Rune rune in word.Text.EnumerateRunes())
            {
                length++;
                letters |= System.Text.Rune.IsLetterOrDigit(rune);
            }
        }

        return letters ? length <= 2 && best < FragmentConfidence : best < GrainConfidence;
    }

    /// <summary>
    /// Drops noise words from <paramref name="strips"/>: the unsure words of small lines, and lone dots and ticks that are unsure.
    /// Entries become null when no word is left. Returns how many words were dropped.
    /// </summary>
    public static int Apply(OrderStrip?[] strips, JunkParameters p)
        => Apply(strips, p, null, out _);

    /// <summary>
    /// Like <see cref="Apply(OrderStrip?[], JunkParameters)"/>, and with word frequencies also takes stray accents off letters (see
    /// <see cref="StrayAccents"/>); <paramref name="accents"/> is the number of words that changed.
    /// </summary>
    public static int Apply(OrderStrip?[] strips, JunkParameters p, WordFrequencyModel? frequencies, out int accents)
    {
        accents = frequencies is not null && p.AccentConfidence > 0 ? StrayAccents.Apply(strips, p, frequencies) : 0;
        int dropped = DropSmall(strips, p);
        if (p.SpeckConfidence > 0)
        {
            dropped += DropSpecks(strips, p.SpeckConfidence, p.SpeckPageMin);
        }

        if (p.ControlConfidence > 0)
        {
            dropped += DropControls(strips, p.ControlConfidence, p.ControlBracketGap);
        }

        if ((p.StrokeConfidence > 0 || p.ContainedFraction > 0) && ConfidentShare(strips) >= p.CleanPageShare)
        {
            if (p.StrokeConfidence > 0)
            {
                dropped += DropWords(strips, "stroke", w => IsStroke(w, p.StrokeConfidence, p.StrokeAspect));
            }

            if (p.ContainedFraction > 0)
            {
                dropped += DropContained(strips, p.ContainedFraction, p.ContainedMaxLength);
            }
        }

        // Unlike the rules above this one is safe on any page: a reading that is a run of another word's letters and lies inside its box
        // is a repeat whatever the page's quality.
        if (p.RepeatFraction > 0)
        {
            dropped += DropRepeats(strips, p.RepeatFraction, "repeat");
        }

        return dropped;
    }

    // Dust, grain and stray ink are read as dots and ticks. Such a mark on its own is a word to the layout and to the text, and it
    // is nearly never one in the truth: a real full stop or comma is read with its word. Dashes, bullets and separators such as
    // the middle dot are not in the set, since they are words of their own on real pages.
    private static int DropSpecks(OrderStrip?[] strips, float below, int pageMin)
    {
        int found = 0;
        foreach (OrderStrip? s in strips)
        {
            if (s is not null)
            {
                foreach (OcrWord w in s.Words)
                {
                    found += w.Confidence < below && IsSpeck(w.Text) ? 1 : 0;
                }
            }
        }

        if (found < pageMin)
        {
            return 0;
        }

        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            OrderStrip? s = strips[i];
            if (s is null)
            {
                continue;
            }

            List<OcrWord>? kept = null;
            for (int k = 0; k < s.Words.Count; k++)
            {
                OcrWord w = s.Words[k];
                if (w.Confidence < below && IsSpeck(w.Text))
                {
                    kept ??= new List<OcrWord>(s.Words.Take(k));
                    dropped++;
                    Trace("speck", w);
                }
                else
                {
                    kept?.Add(w);
                }
            }

            if (kept is not null)
            {
                strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept };
            }
        }

        return dropped;
    }

    // Radio buttons and checkboxes are drawn rings and squares. The detector finds them as lines of their own and the recognizer
    // reads a ring as O, a box as L], D or [], with little confidence. They are controls, not text: a line that is only such a
    // glyph read without confidence goes. Real single letters on a line of their own (a grade, a column label) are read with
    // confidence, and a word such as "Do" has a letter outside the set.
    private const string ControlFirst = "OQLDCE\u0413[]";
    private const string ControlSecond = "])[lI|";

    private static int DropControls(OrderStrip?[] strips, float below, double bracketGap)
    {
        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            if (strips[i] is not { } s || s.Words.Count == 0)
            {
                continue;
            }

            List<OcrWord>? kept = null;
            for (int k = 0; k < s.Words.Count; k++)
            {
                if (IsControlWord(s.Words, k, below, bracketGap))
                {
                    kept ??= new List<OcrWord>(s.Words.Take(k));
                    dropped++;
                    Trace("control", s.Words[k]);
                }
                else
                {
                    kept?.Add(s.Words[k]);
                }
            }

            if (kept is not null)
            {
                strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept };
            }
        }

        return dropped;
    }

    // The glyph is alone on its line, or it stands at one end of the line with a gap to its neighbour of at least half its own
    // height (a form's control sits apart from its label; a real letter in running text is a word space away).
    private static bool IsControlWord(IReadOnlyList<OcrWord> words, int k, float below, double bracketGap)
    {
        OcrWord w = words[k];
        if (!(w.Confidence < below) || !IsControl(w.Text))
        {
            return false;
        }

        if (words.Count == 1)
        {
            return true;
        }

        // A box read with its closing bracket is shaped like nothing else on a page; it needs less room than a lone letter.
        double height = w.Box.Bottom - w.Box.Top;
        double needed = (w.Text[^1] is ']' or ')' ? bracketGap : 0.5) * height;
        if (k == 0)
        {
            return words[1].Box.Left - w.Box.Right >= needed;
        }

        return k == words.Count - 1 && w.Box.Left - words[k - 1].Box.Right >= needed;
    }

    // One glyph, two (a box and its bracket) or three (a box with a stray stroke inside, read as <c>Dl]</c>).
    private static bool IsControl(string text) =>
        text.Length is 1 or 2 && ControlFirst.Contains(text[0]) && (text.Length == 1 || ControlSecond.Contains(text[1]))
        || text.Length == 3 && ControlFirst.Contains(text[0]) && "lI|1".Contains(text[1]) && text[2] is ']' or ')';

    // The share of the page's characters that sit in words read with confidence of 0.9 or more (0 for a page without text).
    private static double ConfidentShare(OrderStrip?[] strips)
    {
        long sure = 0, all = 0;
        foreach (OrderStrip? s in strips)
        {
            if (s is null)
            {
                continue;
            }

            foreach (OcrWord w in s.Words)
            {
                all += w.Text.Length;
                sure += w.Confidence >= 0.9f ? w.Text.Length : 0;
            }
        }

        return all == 0 ? 0 : (double)sure / all;
    }

    // A table rule's edge, a letter's stem or a page-edge line is cut by the detector as a thin line of its own and the recognizer reads
    // it as one narrow character ("1", "I", "l", "]") with the lowest confidence it gives. Real narrow characters (a lone "I" or "1")
    // are read with confidence. Dashes, dots and bullets are not strokes: they are wide, and real separators.
    private static bool IsStroke(OcrWord w, float below, double aspect)
    {
        if (w.Text.Length != 1 || !(w.Confidence < below) || !(char.IsLetterOrDigit(w.Text[0]) || w.Text[0] is '[' or ']' or '(' or ')' or '|'))
        {
            return false;
        }

        double height = w.Box.Bottom - w.Box.Top;
        return height > 0 && w.Box.Right - w.Box.Left <= aspect * height;
    }

    // Words are removed where <paramref name="drop"/> says so; strips left without words become null. Returns the number dropped.
    private static int DropWords(OrderStrip?[] strips, string rule, Func<OcrWord, bool> drop)
    {
        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            if (strips[i] is not { } s)
            {
                continue;
            }

            List<OcrWord>? kept = null;
            for (int k = 0; k < s.Words.Count; k++)
            {
                if (drop(s.Words[k]))
                {
                    kept ??= new List<OcrWord>(s.Words.Take(k));
                    dropped++;
                    Trace(rule, s.Words[k]);
                }
                else
                {
                    kept?.Add(s.Words[k]);
                }
            }

            if (kept is not null)
            {
                strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept };
            }
        }

        return dropped;
    }

    private static void Trace(string rule, OcrWord w)
    {
        if (StageTrace.On)
        {
            StageTrace.Add("junk-drop:" + rule, w.Box, w.Text, w.Confidence);
        }
    }

    private const int GridCell = 128;

    // A short word that lies inside a longer word's box is the same ink read twice: the detector cut a stem or a letter of the word as
    // a line of its own ("p" over "perfect", "(" over "(with"). Two printed words never share a box like that, so the fragment goes.
    // The longer words are found through a coarse grid, so a page costs one pass however many words it has.
    private static int DropContained(OrderStrip?[] strips, double fraction, int maxLength)
    {
        var all = new List<OcrWord>();
        foreach (OrderStrip? s in strips)
        {
            if (s is not null)
            {
                all.AddRange(s.Words);
            }
        }

        var grid = new Dictionary<long, List<int>>();
        bool any = false;
        for (int i = 0; i < all.Count; i++)
        {
            OcrWord w = all[i];
            any |= w.Text.Length <= maxLength;
            if (w.Text.Length < 2)
            {
                continue;
            }

            ForCells(w.Box, (cx, cy) =>
            {
                long key = (cx << 32) ^ (uint)cy;
                if (!grid.TryGetValue(key, out List<int>? cell))
                {
                    grid[key] = cell = [];
                }

                cell.Add(i);
            });
        }

        if (!any)
        {
            return 0;
        }

        var doomed = new HashSet<OcrWord>(ReferenceEqualityComparer.Instance);
        for (int i = 0; i < all.Count; i++)
        {
            OcrWord w = all[i];
            double area = (w.Box.Right - w.Box.Left) * (w.Box.Bottom - w.Box.Top);
            if (w.Text.Length > maxLength || !(area > 0))
            {
                continue;
            }

            bool inside = false;
            ForCells(w.Box, (cx, cy) =>
            {
                if (inside || !grid.TryGetValue((cx << 32) ^ (uint)cy, out List<int>? cell))
                {
                    return;
                }

                foreach (int j in cell)
                {
                    OcrWord o = all[j];
                    if (j == i || o.Text.Length <= w.Text.Length)
                    {
                        continue;
                    }

                    double iw = Math.Min(w.Box.Right, o.Box.Right) - Math.Max(w.Box.Left, o.Box.Left);
                    double ih = Math.Min(w.Box.Bottom, o.Box.Bottom) - Math.Max(w.Box.Top, o.Box.Top);
                    if (iw > 0 && ih > 0 && iw * ih >= fraction * area)
                    {
                        inside = true;
                        return;
                    }
                }
            });
            if (inside)
            {
                doomed.Add(w);
            }
        }

        return doomed.Count == 0 ? 0 : DropWords(strips, "contained", doomed.Contains);
    }

    /// <summary>
    /// The repeat rule alone, for pages with lines of other scripts: the rest of the noise rules know Latin spelling and sizes and are not shown
    /// those strips, but a stretch of a line the detector boxed twice is the same ink read twice in any script. Returns how many words went.
    /// </summary>
    internal static int DropRepeatedReadings(OrderStrip?[] strips, JunkParameters p)
        => p.RepeatFraction > 0 ? DropRepeats(strips, p.RepeatFraction, "repeat-other") : 0;

    // A stretch of a line that the detector boxed a second time is read again: "firea" and "arn" over "firearms.", a second "in" over
    // "in". The repeat is made of letters and digits that are a run of the longer word's, and sits inside its box; two printed words
    // never do both. Of equal readings the less confident one goes (the later one on a tie).
    private static int DropRepeats(OrderStrip?[] strips, double fraction, string rule)
    {
        var all = new List<OcrWord>();
        foreach (OrderStrip? s in strips)
        {
            if (s is not null)
            {
                all.AddRange(s.Words);
            }
        }

        var keys = new string[all.Count];
        var grid = new Dictionary<long, List<int>>();
        for (int i = 0; i < all.Count; i++)
        {
            keys[i] = Letters(all[i].Text);
            if (keys[i].Length < 2)
            {
                continue;
            }

            ForCells(all[i].Box, (cx, cy) =>
            {
                long key = (cx << 32) ^ (uint)cy;
                if (!grid.TryGetValue(key, out List<int>? cell))
                {
                    grid[key] = cell = [];
                }

                cell.Add(i);
            });
        }

        var doomed = new HashSet<OcrWord>(ReferenceEqualityComparer.Instance);
        for (int i = 0; i < all.Count; i++)
        {
            OcrWord w = all[i];
            double area = (w.Box.Right - w.Box.Left) * (w.Box.Bottom - w.Box.Top);
            if (keys[i].Length < 2 || !(area > 0))
            {
                continue;
            }

            bool repeat = false;
            ForCells(w.Box, (cx, cy) =>
            {
                if (repeat || !grid.TryGetValue((cx << 32) ^ (uint)cy, out List<int>? cell))
                {
                    return;
                }

                foreach (int j in cell)
                {
                    OcrWord o = all[j];
                    if (j == i || keys[j].Length < keys[i].Length || !keys[j].Contains(keys[i], StringComparison.Ordinal))
                    {
                        continue;
                    }

                    if (keys[j].Length == keys[i].Length && (o.Confidence < w.Confidence || (o.Confidence == w.Confidence && j > i)))
                    {
                        continue;
                    }

                    double iw = Math.Min(w.Box.Right, o.Box.Right) - Math.Max(w.Box.Left, o.Box.Left);
                    double ih = Math.Min(w.Box.Bottom, o.Box.Bottom) - Math.Max(w.Box.Top, o.Box.Top);
                    if (iw > 0 && ih > 0 && iw * ih >= fraction * area)
                    {
                        repeat = true;
                        return;
                    }
                }
            });
            if (repeat)
            {
                doomed.Add(w);
            }
        }

        return doomed.Count == 0 ? 0 : DropWords(strips, rule, doomed.Contains);
    }

    // The word's letters and digits, case-folded: what two readings of the same ink share even when the marks around them differ.
    // Combining marks stay: in Indic, Arabic and Hebrew scripts the vowel signs are part of the word ("है" is a consonant and a sign,
    // and without the sign it would be one letter and never match its own repeat).
    private static string Letters(string text)
    {
        var chars = new char[text.Length];
        int n = 0;
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c) || char.GetUnicodeCategory(c) is System.Globalization.UnicodeCategory.NonSpacingMark or System.Globalization.UnicodeCategory.SpacingCombiningMark)
            {
                chars[n++] = char.ToLowerInvariant(c);
            }
        }

        return new string(chars, 0, n);
    }

    private static void ForCells(OcrBox box, Action<long, long> visit)
    {
        long x0 = (long)Math.Floor(box.Left / GridCell), x1 = (long)Math.Floor(box.Right / GridCell);
        long y0 = (long)Math.Floor(box.Top / GridCell), y1 = (long)Math.Floor(box.Bottom / GridCell);
        for (long cx = x0; cx <= x1; cx++)
        {
            for (long cy = y0; cy <= y1; cy++)
            {
                visit(cx, cy);
            }
        }
    }

    private const string SpeckMarks = ".,:;'\"`\u00B4\u2018\u2019\u201C\u201D";

    private static bool IsSpeck(string text)
    {
        if (text.Length == 0)
        {
            return false;
        }

        foreach (char c in text)
        {
            if (!SpeckMarks.Contains(c))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// The noise rule for a page that has lines read for other scripts. The reference height is the median of the confidently read strips of every
    /// script, and a word under <see cref="JunkParameters.MaxConfidence"/> in a strip shorter than <see cref="JunkParameters.RelativeHeight"/> of it goes, with no
    /// absolute height cap: the cap of <see cref="DropSmall"/> suits small Latin print, but on a page set in large type (a 300 dpi page of Arabic at 60 px) the
    /// dots, hamza and stray marks that the detector cut from the line are 20 to 40 px tall and are read, unsure, as Latin or Cyrillic letters.
    /// Latin-only pages never take this path.
    /// </summary>
    public static int DropSmallOnOtherScriptPage(OrderStrip?[] strips, JunkParameters p)
    {
        var anchors = new List<int>();
        foreach (OrderStrip? s in strips)
        {
            if (s is not null && s.Words.Count > 0 && MeanConfidence(s) >= p.AnchorConfidence)
            {
                anchors.Add((int)Math.Round(Thickness(s)));
            }
        }

        if (anchors.Count < p.MinAnchorLines)
        {
            return 0;
        }

        anchors.Sort();
        double limit = p.RelativeHeight * anchors[anchors.Count / 2];
        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            OrderStrip? s = strips[i];
            if (s is null || Thickness(s) >= limit)
            {
                continue;
            }

            var kept = new List<OcrWord>(s.Words.Count);
            foreach (OcrWord w in s.Words)
            {
                if (w.Confidence >= p.MaxConfidence)
                {
                    kept.Add(w);
                }
                else
                {
                    Trace("small-other-script", w);
                }
            }

            if (kept.Count == s.Words.Count)
            {
                continue;
            }

            dropped += s.Words.Count - kept.Count;
            strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept, Vertical = s.Vertical, NonLatin = s.NonLatin };
        }

        return dropped;
    }

    /// <summary>
    /// The noise rule for words read by a recognizer for other scripts. The detector cuts thin strokes, dots and pieces of glyphs out of clean
    /// pages (the edge of a table rule, the dot of an Arabic letter, a speck beside a Korean line), and a recognizer has to read them as
    /// something, often with high confidence, as a word of its own inside the line or row they sit in. The Latin rules that would drop them do not
    /// look at these strips (they know Latin spelling and letter sizes). Geometric rules decide, against the median height of the page's text strips
    /// (those of horizontal text with at least three characters, at least <see cref="JunkParameters.MinAnchorLines"/> of them): a word of one or
    /// two characters that is narrower than <see cref="JunkParameters.SliverWidth"/> and at least <see cref="JunkParameters.SliverHeight"/> of that height is a stroke unless it reads as a glyph that is a
    /// stem itself; one that is shorter than <see cref="JunkParameters.SpeckHeight"/> and narrower than <see cref="JunkParameters.SpeckWidth"/> of it is a
    /// speck. Numbers, captions and list markers are wider than a quarter of a line height, so they stay.
    /// </summary>
    public static int DropSlivers(OrderStrip?[] strips, JunkParameters p)
    {
        if (p.SliverWidth <= 0 && p.SpeckHeight <= 0)
        {
            return 0;
        }

        var heights = new List<double>();
        foreach (OrderStrip? s in strips)
        {
            if (s is { Vertical: false } && CharacterCount(s) >= 3)
            {
                heights.Add(Thickness(s));
            }
        }

        if (heights.Count < p.MinAnchorLines)
        {
            return 0;
        }

        heights.Sort();
        double reference = heights[heights.Count / 2];
        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            if (strips[i] is not { NonLatin: true, Vertical: false } s || s.Words.Count == 0)
            {
                continue;
            }

            var kept = new List<OcrWord>(s.Words.Count);
            foreach (OcrWord w in s.Words)
            {
                if (IsSliver(w, p, reference, InsideTextLine(s, w, reference)))
                {
                    Trace("sliver", w);
                }
                else
                {
                    kept.Add(w);
                }
            }

            if (kept.Count == s.Words.Count)
            {
                continue;
            }

            dropped += s.Words.Count - kept.Count;
            strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept, Vertical = s.Vertical, NonLatin = s.NonLatin };
        }

        return dropped;
    }

    // Whether the word is one of the glyphs of a line of text: its strip holds at least three characters and another word of it lies within a line height.
    // The box of a word is the ink inside the stretch the recognizer aligned to it, and a script written in square blocks (ideographs, kana, Hangul) shows
    // a short stretch at the end of a line: the last block can come out as a stem or a corner of itself.
    private static bool InsideTextLine(OrderStrip s, OcrWord w, double reference)
    {
        if (CharacterCount(s) < 3)
        {
            return false;
        }

        foreach (OcrWord o in s.Words)
        {
            if (ReferenceEquals(o, w))
            {
                continue;
            }

            double gap = Math.Max(o.Box.Left - w.Box.Right, w.Box.Left - o.Box.Right);
            if (gap <= reference)
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsSliver(OcrWord w, JunkParameters p, double reference, bool insideTextLine)
    {
        int characters = 0;
        bool allStems = true, letters = false, ideograph = false, blocks = true, rtl = true;
        foreach (System.Text.Rune rune in w.Text.EnumerateRunes())
        {
            if (System.Text.Rune.IsWhiteSpace(rune))
            {
                continue;
            }

            ideograph |= IsIdeographOrKana(rune);
            blocks &= IsIdeographOrKana(rune) || IsHangul(rune) || rune.Value is 0x3001 or 0x3002 or 0xFF0C or 0xFF0E;

            characters++;
            letters |= System.Text.Rune.IsLetterOrDigit(rune);
            rtl &= IsHebrewOrArabic(rune);
            allStems &= IsStem(rune);
        }

        // Marks alone (hyphens, commas, bullets, dashes) stand beside words as they are; grain read as a mark is IsMarkOnlyStrip's.
        if (!letters)
        {
            return false;
        }

        // A confidently read block of a line of such text is a glyph of that line, whatever size its box came out.
        if (insideTextLine && blocks && w.Confidence >= GrainConfidence)
        {
            return false;
        }

        double width = w.Box.Right - w.Box.Left, height = w.Box.Bottom - w.Box.Top;
        if (characters <= 2)
        {
            if (p.SpeckHeight > 0 && height < p.SpeckHeight * reference && width < p.SpeckWidth * reference)
            {
                return true;
            }

            if (p.ThinWidth > 0 && rtl && width < p.ThinWidth * reference && height >= p.ThinHeight * reference && !allStems)
            {
                return true;
            }

            // A thin ideograph or kana (a one-stroke character, a narrow glyph on a low-resolution scan) is a word of its own, never a stroke.
            if (p.SliverWidth > 0 && width < p.SliverWidth * reference && height >= p.SliverHeight * reference && !allStems && !ideograph)
            {
                return true;
            }
        }

        return false;
    }

    private static int CharacterCount(OrderStrip s)
    {
        int n = 0;
        foreach (OcrWord w in s.Words)
        {
            foreach (System.Text.Rune rune in w.Text.EnumerateRunes())
            {
                if (!System.Text.Rune.IsWhiteSpace(rune))
                {
                    n++;
                }
            }
        }

        return n;
    }

    // Glyphs that are a thin vertical stem or a small mark of their own: digit one, l, I, bars, Arabic alef and Arabic-Indic one, the Arabic-script letters that do not join to the next letter (waw, dal, reh, zain: words of their own, narrow in every font), Hebrew vav and final nun, danda, the Hangul vowel i.
    private const string Stems = "1lI|!\u00A6.,:;'\u2019\u0627\u0623\u0625\u0622\u0671\u0648\u0624\u062F\u0630\u0631\u0632\u0698\u0661\u06F1\u05D5\u05DF\u05C0\u0964\u0965\u3163\u4E28\uFF5C\uFF01";

    private static bool IsIdeographOrKana(System.Text.Rune rune) =>
        rune.Value is >= 0x3040 and <= 0x30FF or >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or >= 0xF900 and <= 0xFAFF or >= 0x20000 and <= 0x2FA1F;

    private static bool IsHebrewOrArabic(System.Text.Rune rune) =>
        rune.Value is >= 0x0590 and <= 0x06FF or >= 0x0750 and <= 0x077F or >= 0x08A0 and <= 0x08FF or >= 0xFB1D and <= 0xFDFF or >= 0xFE70 and <= 0xFEFF;

    private static bool IsHangul(System.Text.Rune rune) =>
        rune.Value is >= 0xAC00 and <= 0xD7A3 or >= 0x1100 and <= 0x11FF or >= 0x3130 and <= 0x318F;

    private static bool IsStem(System.Text.Rune rune) => rune.IsBmp && Stems.Contains((char)rune.Value);

    // The extent across the line: a vertical strip's width, otherwise its height.
    private static double Thickness(OrderStrip s) => s.Vertical ? s.Box.Right - s.Box.Left : s.Box.Bottom - s.Box.Top;

    // Drops the unsure words of small lines (entries become null when no word is left). The reference height is the median ink
    // height of the lines that were read with high confidence.
    // For tuning from the benchmark: replace the small-number rule's digit count and page minimum (null keeps the parameters').
    internal static int? SmallNumberDigitsOverride, SmallNumberPageMinOverride;

    private static int DropSmall(OrderStrip?[] strips, JunkParameters p)
    {
        p = p with { SmallNumberDigits = SmallNumberDigitsOverride ?? p.SmallNumberDigits, SmallNumberPageMin = SmallNumberPageMinOverride ?? p.SmallNumberPageMin };
        var anchors = new List<int>();
        foreach (OrderStrip? s in strips)
        {
            if (s is not null && s.Words.Count > 0 && MeanConfidence(s) >= p.AnchorConfidence)
            {
                anchors.Add((int)Math.Round(s.Box.Bottom - s.Box.Top));
            }
        }

        if (anchors.Count < p.MinAnchorLines)
        {
            return 0;
        }

        anchors.Sort();
        double reference = anchors[anchors.Count / 2];
        double relative = p.RelativeHeight * reference;
        double limit = Math.Min(relative, p.MaxHeight);
        double tiny = Math.Min(relative, p.TinyHeight);
        // Small numbers are kept only where there are several: a statement's columns of amounts and dates, not the one stray run of digits
        // that grain or a rule makes on a page of ordinary text.
        int numbers = 0;
        if (p.SmallNumberDigits > 0)
        {
            foreach (OrderStrip? s in strips)
            {
                if (s is not null && s.Box.Bottom - s.Box.Top < limit)
                {
                    float bar = s.Box.Bottom - s.Box.Top < tiny ? Math.Max(p.MaxConfidence, p.TinyConfidence) : p.MaxConfidence;
                    foreach (OcrWord w in s.Words)
                    {
                        numbers += w.Confidence < bar && IsNumber(w.Text, p.SmallNumberDigits) ? 1 : 0;
                    }
                }
            }
        }

        bool keepNumbers = numbers >= p.SmallNumberPageMin;
        int dropped = 0;
        for (int i = 0; i < strips.Length; i++)
        {
            OrderStrip? s = strips[i];
            if (s is null || s.Box.Bottom - s.Box.Top >= limit)
            {
                continue;
            }

            var kept = new List<OcrWord>(s.Words.Count);
            float bar = s.Box.Bottom - s.Box.Top < tiny ? Math.Max(p.MaxConfidence, p.TinyConfidence) : p.MaxConfidence;
            foreach (OcrWord w in s.Words)
            {
                if (w.Confidence >= bar || (keepNumbers && IsNumber(w.Text, p.SmallNumberDigits)))
                {
                    kept.Add(w);
                }
                else
                {
                    Trace(bar > p.MaxConfidence ? "small-tiny" : "small", w);
                }
            }

            if (kept.Count == s.Words.Count)
            {
                continue;
            }

            dropped += s.Words.Count - kept.Count;
            strips[i] = kept.Count == 0 ? null : new OrderStrip { Leaf = s.Leaf, Box = s.Box, Size = s.Size, Words = kept };
        }

        return dropped;
    }

    // Amounts, dates and account numbers: digits with the punctuation that joins them. Specks and grain read as text come out as dots,
    // single marks or letters; a run of several digits is nearly always printed (measured on small-text captures: see the page spec).
    private static bool IsNumber(string text, int minDigits)
    {
        if (minDigits <= 0)
        {
            return false;
        }

        int digits = 0;
        foreach (char c in text)
        {
            if (c is >= '0' and <= '9')
            {
                digits++;
            }
            else if (!NumberMarks.Contains(c))
            {
                return false;
            }
        }

        return digits >= minDigits;
    }

    private const string NumberMarks = ".,:/-+()%$€£¥";

    private static double MeanConfidence(OrderStrip s)
    {
        double sum = 0;
        foreach (OcrWord w in s.Words)
        {
            sum += w.Confidence;
        }

        return sum / s.Words.Count;
    }
}
