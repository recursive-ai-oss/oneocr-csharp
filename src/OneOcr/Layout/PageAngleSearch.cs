using System.Globalization;

namespace OneOcr.Layout;

/// <summary>
/// The page angle search: a page whose first reading is weak (photographs taken with the camera turned by 10 to 30 degrees, beyond
/// what the skew estimate and the per-line tilt reading handle) is read again at a few whole-page angles, and the angle whose reading
/// holds the most confidently read text wins. Pages that read well never get here, so they pay nothing.
/// </summary>
internal static class PageAngleSearch
{
    // Slopes (tan of the angle times 1024, rounded) of the angles the search tries, in steps of 5 degrees: index i is (i + 1) * 5 degrees.
    // A table, so that no trigonometry is evaluated at run time.
    private static readonly int[] Slopes = [90, 181, 274, 373, 477, 591, 717];

    /// <summary>A word counts as confidently read at or above this calibrated confidence.</summary>
    internal static float ConfidentWord = 0.9f;

    /// <summary>The first reading is weak (full search) when the share of its characters in confidently read words is under this.</summary>
    internal static double WeakShare = 0.6;

    /// <summary>
    /// A reading whose confident share is under this but not under <see cref="WeakShare"/> is a doubtful reading (a photograph turned by a
    /// few degrees reads mostly right and still loses lines). It gets the light search: only the angles of 10 degrees either way, and a
    /// finer step around the one that wins.
    /// </summary>
    internal static double DoubtShare = 0.9;

    /// <summary>A reading at another angle replaces the first one only when its score is at least this many times the first one's.</summary>
    internal static double Margin = 1.1;

    /// <summary>Largest angle tried, in steps of 5 degrees (6 = 30 degrees).</summary>
    internal static int MaxStep = 6;

    /// <summary>Coarse step in units of 5 degrees (2 = 10 degrees).</summary>
    internal static int CoarseStep = 2;

    /// <summary>
    /// A small picture with few words whose first reading is weak may simply be turned by a quarter (a card or a label photographed upside down): it is read in the other three
    /// quarter turns. The first reading must hold at most this many words; larger pages are searched by angle only, as before.
    /// </summary>
    internal static int TurnMaxWords = 40;

    /// <summary>A quarter turn replaces the first reading only when its score is at least this many times the first one's (a clear margin: turning garbage gives garbage).</summary>
    internal static double TurnMargin = 2.0;

    /// <summary>... and its score is at least this (two or three confidently read words), so two weak readings of noise are never told apart.</summary>
    internal static double TurnFloor = 10;

    /// <summary>... and at least this share of its characters are in confidently read words: the turned page reads as text, not merely better than a bad reading.</summary>
    internal static double TurnShare = 0.6;

    /// <summary>Whether a reading of a few words that is weak enough for the full angle search is also a candidate for the quarter turns.</summary>
    internal static bool TurnTrigger(OcrPage first) => first.Words.Count <= TurnMaxWords;

    // The share of the characters of a reading that are in confidently read words.
    private static double ConfidentShare(OcrPage page)
    {
        long all = 0, sure = 0;
        foreach (OcrWord w in page.Words)
        {
            if (!w.FromTile)
            {
                all += w.Text.Length;
                if (w.Confidence >= ConfidentWord)
                {
                    sure += w.Text.Length;
                }
            }
        }

        return all == 0 ? 0 : (double)sure / all;
    }

    /// <summary>Whether a quarter-turned reading is clearly the page and the first reading was not: see <see cref="TurnMargin"/>, <see cref="TurnFloor"/> and <see cref="TurnShare"/>.</summary>
    internal static bool TurnAccepts(OcrPage first, OcrPage turned) =>
        Score(turned) >= TurnFloor && Score(turned) >= Score(first) * TurnMargin && ConfidentShare(turned) >= TurnShare;

    /// <summary>How many pages the quarter-turn search has been run on, and on how many it turned the page (counted for the tuning and identity runs).</summary>
    internal static int TurnSearches, TurnTaken;

    /// <summary>Receives one line per reading made by the search (used to tune it).</summary>
    internal static Action<string>? Trace;

    /// <summary>When true, every page is searched (used to tune the trigger).</summary>
    internal static bool Always;

    /// <summary>
    /// The score of a reading: the sum over its confidently read words (calibrated confidence at or above <see cref="ConfidentWord"/>)
    /// of confidence times character count, accumulated in reading order in double precision.
    /// </summary>
    public static double Score(OcrPage page) => Score(page, ConfidentWord);

    /// <summary>The confidence a word needs to count when quarter turns of a page with a device display are compared: readouts are short and the base recognizer is less sure of them.</summary>
    internal static float QuarterWord = 0.5f;

    /// <summary>
    /// The score used to compare quarter turns of a page with a device display: like <see cref="Score(OcrPage)"/> at <see cref="QuarterWord"/>,
    /// but only words that hold a digit count. A readout is made of digits; a printed caption beside it ("Quad Display", a unit, a brand)
    /// is read with high confidence in the turn where it is upright, and must not outweigh the readout in the turn where the display is.
    /// </summary>
    internal static double QuarterScore(OcrPage page)
    {
        double sum = 0;
        foreach (OcrWord w in page.Words)
        {
            if (!w.FromTile && w.Confidence >= QuarterWord && IsReadoutWord(w.Text))
            {
                sum += (double)w.Confidence * w.Text.Length;
            }
        }

        return sum;
    }

    /// <summary>
    /// When a page with a device display already has readout words in its display regions, another quarter turn or angle replaces that reading only if it reads more readout words
    /// (<see cref="DisplayScore(OcrPage)"/>) on top of the ordinary score; the score over every word of the page alone cannot decide there, because a turned reading of the printed text
    /// around a display, or of its noise, outweighs a few digits and takes the display away.
    /// </summary>
    internal static bool DisplayGuard = true;

    /// <summary>A readout word counts in <see cref="DisplayScore(OcrPage)"/> when its raw confidence is at least this: the reporting curve of a display line is low for readings that are right, so the calibrated value would hide readouts; 0 uses <see cref="QuarterWord"/> on the calibrated one.</summary>
    internal static float DisplayRaw = 0.9f;

    /// <summary>
    /// The score of the readouts of a page: the sum of confidence times length over the words that hold a digit, lie (by their centre) in a display region and are read with raw confidence of at least <see cref="DisplayRaw"/>.
    /// </summary>
    internal static double DisplayScore(OcrPage page)
    {
        double sum = 0;
        foreach (OcrWord w in page.Words)
        {
            if (w.FromTile || !IsReadoutWord(w.Text) || (DisplayRaw > 0 ? w.RawConfidence < DisplayRaw : w.Confidence < QuarterWord))
            {
                continue;
            }

            double cx = (w.Box.Left + w.Box.Right) / 2, cy = (w.Box.Top + w.Box.Bottom) / 2;
            foreach (OcrRegion r in page.Regions)
            {
                if (r.Role == OcrRegionRole.Display && cx >= r.Box.Left && cx <= r.Box.Right && cy >= r.Box.Top && cy <= r.Box.Bottom)
                {
                    sum += (double)w.Confidence * w.Text.Length;
                    break;
                }
            }
        }

        return sum;
    }

    /// <summary>
    /// The readouts of a page as <see cref="DisplayScore(OcrPage)"/> counts them: their score, and the lowest calibrated confidence among them (1 when there are none).
    /// </summary>
    internal static (double Score, float MinConfidence) DisplayReadouts(OcrPage page)
    {
        double sum = 0;
        float min = 1;
        foreach (OcrWord w in page.Words)
        {
            if (w.FromTile || !IsReadoutWord(w.Text) || (DisplayRaw > 0 ? w.RawConfidence < DisplayRaw : w.Confidence < QuarterWord))
            {
                continue;
            }

            double cx = (w.Box.Left + w.Box.Right) / 2, cy = (w.Box.Top + w.Box.Bottom) / 2;
            foreach (OcrRegion r in page.Regions)
            {
                if (r.Role == OcrRegionRole.Display && cx >= r.Box.Left && cx <= r.Box.Right && cy >= r.Box.Top && cy <= r.Box.Bottom)
                {
                    sum += (double)w.Confidence * w.Text.Length;
                    min = Math.Min(min, w.Confidence);
                    break;
                }
            }
        }

        return (sum, min);
    }

    private static bool IsMixedReadout(string text)
    {
        bool digit = false, letter = false;
        foreach (char c in text)
        {
            digit |= c is >= '0' and <= '9';
            letter |= c is (>= 'A' and <= 'Z') or (>= 'a' and <= 'z');
        }

        return digit && letter && !IsReadoutWord(text);
    }

    private static bool InDisplay(OcrPage page, OcrWord w)
    {
        double cx = (w.Box.Left + w.Box.Right) / 2, cy = (w.Box.Top + w.Box.Bottom) / 2;
        foreach (OcrRegion r in page.Regions)
        {
            if (r.Role == OcrRegionRole.Display && cx >= r.Box.Left && cx <= r.Box.Right && cy >= r.Box.Top && cy <= r.Box.Bottom)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Whether a word looks like part of a readout: it holds a digit, and no more than one letter for every two digits (a unit such as the C of 25C passes).
    /// A seven-segment readout turned upside down reads as short words that mix a digit and a letter (97 as L6, 75 as 5L) with high confidence, and
    /// those must not outscore the digits read the right way up.
    /// </summary>
    internal static bool IsReadoutWord(string text)
    {
        int digits = 0, letters = 0;
        foreach (char c in text)
        {
            if (c is >= '0' and <= '9')
            {
                digits++;
            }
            else if (c is (>= 'A' and <= 'Z') or (>= 'a' and <= 'z'))
            {
                letters++;
            }
        }

        return digits > 0 && letters * 2 <= digits;
    }

    private static double Score(OcrPage page, float minConfidence)
    {
        double sum = 0;
        foreach (OcrWord w in page.Words)
        {
            if (!w.FromTile && w.Confidence >= minConfidence)
            {
                sum += (double)w.Confidence * w.Text.Length;
            }
        }

        return sum;
    }

    /// <summary>Whether the reading is weak enough to look for a better angle: little of its text is confidently read.</summary>
    public static bool IsWeak(OcrPage page, out double share)
    {
        long all = 0, sure = 0;
        bool hasDisplay = page.Regions.Any(r => r.Role == OcrRegionRole.Display);
        foreach (OcrWord w in page.Words)
        {
            if (w.FromTile)
            {
                continue;
            }

            all += w.Text.Length;
            // A word of a display that mixes digits and letters (97 turned upside down reads as L6) is not a sure reading, however confident the recognizer is.
            if (w.Confidence >= ConfidentWord && !(hasDisplay && IsMixedReadout(w.Text) && InDisplay(page, w)))
            {
                sure += w.Text.Length;
            }
        }

        share = all == 0 ? 0 : (double)sure / all;
        Trace?.Invoke(string.Create(CultureInfo.InvariantCulture, $"weak? share {share:0.####} chars {all} words {page.Words.Count}"));
        return Always || share < DoubtShare;
    }

    /// <summary>Whether a reading with this confident share gets the light search instead of the full one.</summary>
    public static bool IsLight(double share) => !Always && share >= WeakShare;

    /// <summary>
    /// Whether a page that read as no words at all has enough ink for text to be there: at least 0.2% of its pixels on the ink side of
    /// the page's binarization. A blank or flat page is not searched, since turning it cannot give it words.
    /// </summary>
    public static bool HasInk(SearchSource source)
    {
        ReadOnlySpan<byte> bytes = Kernels.PixelSpans.AsBytes(source.Pixels.AsSpan(0, source.Width * source.Height));
        (int threshold, bool inkIsBright) = LineFinder.Binarize(bytes);
        if (threshold < 0)
        {
            return false;
        }

        long ink = 0;
        foreach (byte b in bytes)
        {
            if (inkIsBright ? b > threshold : b <= threshold)
            {
                ink++;
            }
        }

        return ink * 500 >= bytes.Length;
    }

    /// <summary>
    /// Searches coarse to fine. <paramref name="readAt"/> reads the page turned by a slope (as <see cref="PageFrame"/> uses it) and
    /// returns the page in the input frame, or null when that angle cannot be read (its canvas would exceed the pixel limit).
    /// </summary>
    /// <returns>The winning page and its angle in degrees (null for the first reading when it stays).</returns>
    public static (OcrPage Page, int? AngleDegrees) Search(OcrPage first, Func<int, OcrPage?> readAt, CancellationToken cancellationToken, bool light = false, Func<int, OcrPage?>? readQuarter = null) =>
        Search(first, (angle, _) => readAt(angle), light, readQuarter is null ? null : (quarter, _) => readQuarter(quarter), 1, 1, cancellationToken);

    /// <summary>
    /// The search with readings that may run side by side. Every reading of a phase (the three quarter turns, the coarse angles, the two fine ones) is wanted whatever the others
    /// score, so with <paramref name="outerReads"/> above 1 the readings of a phase are made together, each with its share of the <paramref name="degree"/> threads, and the winner is then
    /// chosen over them in the same order as one by one: the result is the same as a serial search. Readings are never made for a phase that the earlier one ended.
    /// With <paramref name="tilts"/> false only the quarter turns are tried.
    /// </summary>
    public static (OcrPage Page, int? AngleDegrees) Search(
        OcrPage first, Func<int, int, OcrPage?> readAt, bool light, Func<int, int, OcrPage?>? readQuarter, int degree, int outerReads, CancellationToken cancellationToken, bool textQuarters = false, bool tilts = true)
    {
        // Reads one phase: lazily and in order when serial, else all at once.
        Func<int, OcrPage?> Phase(int[] arguments, Func<int, int, OcrPage?> read)
        {
            int outer = Math.Min(Math.Min(arguments.Length, Math.Max(1, degree)), outerReads);
            if (outer <= 1 || StageTrace.On)
            {
                return i =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    return read(arguments[i], Math.Max(1, degree));
                };
            }

            var pages = new OcrPage?[arguments.Length];
            int inner = Math.Max(1, degree / outer);
            ParallelRun.For(arguments.Length, outer, i => pages[i] = read(arguments[i], inner), cancellationToken);
            return i => pages[i];
        }

        int maxStep = light ? CoarseStep : MaxStep;
        // On a page with a device display that already reads as one, a turned reading must also keep at least as many readout words (see DisplayGuard).
        double firstDisplay = DisplayGuard && readQuarter is not null ? DisplayScore(first) : 0;
        bool guard = firstDisplay > 0;
        double threshold = Score(first) * Margin;
        Trace?.Invoke(string.Create(CultureInfo.InvariantCulture, $"first {Score(first):0.##}{(guard ? $" display {DisplayScore(first):0.##}" : string.Empty)}"));
        OcrPage best = first;
        int bestStep = 0;
        if (readQuarter is not null)
        {
            // A page with a device display on it may simply lie on its side: the three other quarter turns are read first, and a winner ends the search.
            // The same holds for a small picture of a few words that reads badly (textQuarters), judged by the score of every confidently read word.
            int quarter = 0;
            if (textQuarters)
            {
                Interlocked.Increment(ref TurnSearches);
            }

            double quarterThreshold = textQuarters ? 0 : QuarterScore(first) * Margin;
            Func<int, OcrPage?> quarters = Phase([1, 2, 3], readQuarter);
            for (int q = 1; q <= 3; q++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                OcrPage? page = quarters(q - 1);
                Trace?.Invoke(string.Create(CultureInfo.InvariantCulture, $"quarter {q} {(page is null ? -1 : textQuarters ? Score(page) : QuarterScore(page)):0.##}"));
                if (textQuarters)
                {
                    if (page is not null && TurnAccepts(first, page) && Score(page) > quarterThreshold)
                    {
                        quarterThreshold = Score(page);
                        best = page;
                        quarter = q;
                    }

                    continue;
                }

                if (page is not null && QuarterScore(page) > quarterThreshold && (!guard || DisplayScore(page) > firstDisplay))
                {
                    quarterThreshold = QuarterScore(page);
                    best = page;
                    quarter = q;
                }
            }

            if (quarter != 0)
            {
                if (textQuarters)
                {
                    Interlocked.Increment(ref TurnTaken);
                }

                return (best, 90 * quarter);
            }
        }

        if (!tilts)
        {
            return (best, null);
        }

        // Ties go to the smaller angle and, between the two signs, to the positive one: candidates are tried in that order and replace the best only when strictly better.
        var coarse = new List<int>();
        for (int step = CoarseStep; step <= maxStep; step += CoarseStep)
        {
            coarse.Add(Slopes[step - 1]);
            coarse.Add(-Slopes[step - 1]);
        }

        Func<int, OcrPage?> coarseReads = Phase([.. coarse], readAt);
        int coarseIndex = 0;
        for (int step = CoarseStep; step <= maxStep; step += CoarseStep)
        {
            for (int sign = 1; sign >= -1; sign -= 2)
            {
                cancellationToken.ThrowIfCancellationRequested();
                OcrPage? page = coarseReads(coarseIndex++);
                Trace?.Invoke(string.Create(CultureInfo.InvariantCulture, $"{sign * step * 5} {(page is null ? -1 : Score(page)):0.##}"));
                if (page is not null && Score(page) > threshold && (!guard || DisplayScore(page) > firstDisplay))
                {
                    threshold = Score(page);
                    best = page;
                    bestStep = sign * step;
                }
            }
        }

        if (bestStep != 0)
        {
            // One finer step either side of the coarse winner.
            int center = bestStep;
            var fine = new List<int>();
            foreach (int next in new[] { center + 1, center - 1 })
            {
                int fineMag = Math.Abs(next);
                if (!(fineMag < 1 || fineMag > maxStep + 1 || fineMag > Slopes.Length || (next < 0) != (center < 0)))
                {
                    fine.Add(Math.Sign(next) * Slopes[fineMag - 1]);
                }
            }

            Func<int, OcrPage?> fineReads = Phase([.. fine], readAt);
            int fineIndex = 0;
            foreach (int next in new[] { center + 1, center - 1 })
            {
                int mag = Math.Abs(next);
                if (mag < 1 || mag > maxStep + 1 || mag > Slopes.Length || (next < 0) != (center < 0))
                {
                    continue;
                }

                cancellationToken.ThrowIfCancellationRequested();
                OcrPage? page = fineReads(fineIndex++);
                Trace?.Invoke(string.Create(CultureInfo.InvariantCulture, $"{next * 5} {(page is null ? -1 : Score(page)):0.##}"));
                if (page is not null && Score(page) > threshold && (!guard || DisplayScore(page) > firstDisplay))
                {
                    threshold = Score(page);
                    best = page;
                    bestStep = next;
                }
            }
        }

        return (best, bestStep == 0 ? null : bestStep * 5);
    }

    public static OcrDiagnostic Note(int degrees) =>
        Diag.Info(OcrDiagnosticCodes.AngleSearched, string.Create(CultureInfo.InvariantCulture, $"The first reading was weak, so the page was read at several angles; it was turned by {degrees} degrees to read it."));
}
