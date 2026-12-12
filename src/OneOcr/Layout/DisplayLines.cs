using OneImage;
using OneOcr.Detection;

namespace OneOcr.Layout;

/// <summary>
/// The display lines of a page and how they join the ordinary reading. A display look (see <see cref="OcrOptions.ReadDisplays"/>) reads a page that the ordinary
/// reading is unsure of with the display detector and recognizer; its blocks are kept when every line was read as text of a display, and are put among the
/// ordinary blocks by their top edge. A block of the ordinary reading that lies under a display line and was read less surely than it is dropped, which is what
/// becomes of the marks the ordinary reading made of the display's segments.
/// </summary>
internal static class DisplayLines
{
    /// <summary>
    /// The confidence the display detector's orientation head needs to turn a page for the display look. The head is trained on text and is less sure of a display (0.75 to 0.8 on
    /// a panel photographed sideways); nothing is lost by a wrong turn, since a display line is kept only when the identifier and the display recognizer both confirm it.
    /// </summary>
    internal static float TurnConfidence = 0.5f;

    /// <summary>The canvas sizes, as multiples of the page, the display look detects in besides the page itself (see <see cref="MultiScaleDetector"/>).</summary>
    internal static int[] CanvasFactors = [2];

    /// <summary>The probability of the display class that names a line a display line (see <see cref="DisplayCandidateIdentifier"/>).</summary>
    internal static float CandidateProbability = 0.5f;

    /// <summary>Receives one line of text per step of a display look; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<string>? Trace;

    /// <summary>
    /// The most words the ordinary reading may have found on a page for it to be given a display look. A panel holds a few values (at most 24 words in the development
    /// photographs, 61 in the longest clean one); a page of text the reading is unsure of has hundreds, and the columns of figures on a poor scan look like a display to the identifier.
    /// </summary>
    internal static int MaxOrdinaryWords = 40;

    /// <summary>
    /// A page with no more words than this is given the display look even when the ordinary reading is sure of them: a panel's printed labels (<c>Date:</c>, <c>Temp:</c>) read with
    /// confidence while its large digits go unfound. A display line is kept only when the identifier and the display recognizer confirm it, so a page this empty loses nothing but time.
    /// </summary>
    internal static int SparseWords = 12;

    /// <summary>How many times surer, by <see cref="Score"/>, a reading of a turned page must be than the reading of the page as it stands to replace it.</summary>
    internal static double TurnMargin = 1.0;

    /// <summary>Whether the boxes of one reading that the detector cut apart are joined before the lines are read (see <see cref="DisplayRowMerger"/>).</summary>
    internal static bool JoinRows = true;

    /// <summary>The confidence under which an ordinary line on a page that holds a display is dropped.</summary>
    internal const double JunkConfidence = 0.5;

    /// <summary>The fewest characters a display line may have; a lone character is as likely a speck read as a digit, but a panel can show a single digit, and requiring two costs those.</summary>
    internal static int MinLineLength = 1;

    /// <summary>The confidence a legend read by the ordinary recognizer needs to be kept.</summary>
    internal static double LegendConfidence = 0.9;

    /// <summary>The share of an ordinary line's box a display line must cover for the display reading to replace it.</summary>
    internal static double ReplaceShare = 0.3;

    /// <summary>The confidence a reading of a union of boxes needs to replace the readings of the boxes it joins.</summary>
    internal static double UnionConfidence = 0.85;

    /// <summary>
    /// Decides between the reading of each union of boxes (see <see cref="DisplayRowMerger"/>) and the readings of the boxes it joins. A union read with confidence at least
    /// <see cref="UnionConfidence"/> replaces the lines that lie in it; a union read less surely is dropped, which leaves the parts as they were read.
    /// </summary>
    public static OcrPage ResolveUnions(OcrPage page, List<(double Left, double Top, double Right, double Bottom)> unions)
    {
        if (unions.Count == 0)
        {
            return page;
        }

        var lines = new List<OcrLine>();
        foreach (OcrBlock b in page.Blocks)
        {
            lines.AddRange(b.Lines);
        }

        var drop = new HashSet<OcrLine>(ReferenceEqualityComparer.Instance);
        foreach (var u in unions)
        {
            OcrLine? read = null;
            double best = 0;
            foreach (OcrLine l in lines)
            {
                double share = Overlap(l.Box.Left, l.Box.Top, l.Box.Right, l.Box.Bottom, u.Left, u.Top, u.Right, u.Bottom);
                double area = (l.Box.Right - l.Box.Left) * (l.Box.Bottom - l.Box.Top), cover = (u.Right - u.Left) * (u.Bottom - u.Top);
                double iou = area + cover - share <= 0 ? 0 : share / (area + cover - share);
                if (iou > best)
                {
                    best = iou;
                    read = l;
                }
            }

            if (read is null || best < 0.5)
            {
                continue;
            }

            Trace?.Invoke(FormattableString.Invariant($"  union {u.Left:F0},{u.Top:F0} read '{read.Text}' conf {read.Confidence:F2}"));
            if (read.Confidence < UnionConfidence)
            {
                drop.Add(read);
                continue;
            }

            foreach (OcrLine l in lines)
            {
                if (l == read || drop.Contains(l))
                {
                    continue;
                }

                double area = (l.Box.Right - l.Box.Left) * (l.Box.Bottom - l.Box.Top);
                if (area > 0 && Overlap(l.Box.Left, l.Box.Top, l.Box.Right, l.Box.Bottom, read.Box.Left, read.Box.Top, read.Box.Right, read.Box.Bottom) / area >= 0.6)
                {
                    drop.Add(l);
                }
            }
        }

        if (drop.Count == 0)
        {
            return page;
        }

        var blocks = new List<OcrBlock>();
        foreach (OcrBlock b in page.Blocks)
        {
            List<OcrLine> keep = [.. b.Lines.Where(l => !drop.Contains(l))];
            if (keep.Count == b.Lines.Count)
            {
                blocks.Add(b);
            }
            else if (keep.Count > 0)
            {
                OcrBox box = keep[0].Box;
                foreach (OcrLine l in keep)
                {
                    box = OcrBox.Union(box, l.Box);
                }

                blocks.Add(b with { Lines = keep, Box = box });
            }
        }

        return new OcrPage(page.Index, page.Width, page.Height, page.UnitsPerInch, blocks, page.Regions, page.Tables, page.KeyValues, page.Diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    private static double Overlap(double l1, double t1, double r1, double b1, double l2, double t2, double r2, double b2)
    {
        double w = Math.Min(r1, r2) - Math.Max(l1, l2), h = Math.Min(b1, b2) - Math.Max(t1, t2);
        return w > 0 && h > 0 ? w * h : 0;
    }

    /// <summary>The blocks of <paramref name="page"/> every line of which is a confident, substantial reading of a display; null when none is.</summary>
    public static OcrPage? Keep(OcrPage page)
    {
        var kept = new List<OcrBlock>();
        foreach (OcrBlock block in page.Blocks)
        {
            bool all = block.Lines.Count > 0;
            foreach (OcrLine line in block.Lines)
            {
                all &= line.Words.Count > 0 && line.Text.Length >= MinLineLength && line.Confidence >= ScriptRouting.VerifyConfidence && ScriptRouting.IsConfirmedDisplayReading(AsWords(line));
            }

            if (all)
            {
                kept.Add(block);
            }
        }

        return kept.Count == 0 ? null : new OcrPage(page.Index, page.Width, page.Height, page.UnitsPerInch, kept, null, null, null, null, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    /// <summary>
    /// How surely the page's lines were read, in characters: each line's confidence times its length, summed over lines of at least two characters. A turned-over
    /// display reads as a few stray one-character lines, which would otherwise add up to as much as the true reading; they count only when there is nothing longer.
    /// </summary>
    public static double Score(OcrPage page)
    {
        double longer = 0, any = 0;
        foreach (OcrBlock block in page.Blocks)
        {
            foreach (OcrLine line in block.Lines)
            {
                // A display shows digits and a few symbols; a letter counts for a quarter, which settles a display read upside down (7-segment 5, 2, 0 and 8 turn
                // into digits, 7 and 4 into letters), and spaces count for nothing. Confidence counts twice: a line the display recognizer was unsure of is as likely
                // a speck as a reading.
                double v = 0;
                foreach (char c in line.Text)
                {
                    v += char.IsLetter(c) ? 0.25 : char.IsWhiteSpace(c) ? 0 : 1;
                }

                v *= line.Confidence * line.Confidence;
                any += v;
                if (line.Text.Length >= 2)
                {
                    longer += v;
                }
            }
        }

        return longer > 0 ? longer : any * 0.01;
    }

    private static Recognition.LineWords AsWords(OcrLine line) =>
        new(line.Text, line.Confidence, [.. line.Words.Select(static w => new Recognition.RecognizedWord(w.Text, 0, 0, (float)w.Confidence, (float)w.Confidence, Model.OcrScript.Latin, w.Text.Length, []))]);

    /// <summary>The display blocks with the blocks of <paramref name="legends"/> that were read with confidence added.</summary>
    public static OcrPage AddLegends(OcrPage shown, OcrPage legends)
    {
        List<OcrBlock> blocks = [.. shown.Blocks];
        foreach (OcrBlock block in legends.Blocks)
        {
            if (block.Lines.Count > 0 && block.Lines.All(static l => l.Words.Count > 0 && l.Confidence >= LegendConfidence))
            {
                blocks.Add(block);
            }
        }

        return new OcrPage(shown.Index, shown.Width, shown.Height, shown.UnitsPerInch, blocks, null, null, null, null, shown.ToPdf, shown.Orientation, shown.SkewDegrees, shown.VerticalUnitsPerInch);
    }

    /// <summary>The ordinary reading with the display blocks of <paramref name="shown"/> added.</summary>
    public static OcrPage Merge(OcrPage main, OcrPage shown)
    {
        List<OcrBlock> blocks = [.. main.Blocks];
        if (main.Tables.Count == 0 && main.KeyValues.Count == 0)
        {
            // The page was given a look because the ordinary reading was unsure of it, so what it read with less than half confidence, or under a display line, is the
            // segments, glare and casing of the panel read as text.
            blocks.RemoveAll(b => b.Lines.Count > 0 && b.Lines.All(l => l.Confidence < JunkConfidence || IsCovered(l, shown)));
        }

        foreach (OcrBlock block in shown.Blocks)
        {
            int at = blocks.FindIndex(b => b.Box.Top > block.Box.Top);
            blocks.Insert(at < 0 ? blocks.Count : at, block);
        }

        return new OcrPage(main.Index, main.Width, main.Height, main.UnitsPerInch, blocks, main.Regions, main.Tables, main.KeyValues, main.Diagnostics, main.ToPdf, main.Orientation, main.SkewDegrees, main.VerticalUnitsPerInch);
    }

    // Whether a display line covers at least ReplaceShare of the line's box and was read with more confidence.
    private static bool IsCovered(OcrLine line, OcrPage shown)
    {
        double area = Math.Max(1e-9, line.Box.Width * line.Box.Height);
        foreach (OcrBlock block in shown.Blocks)
        {
            foreach (OcrLine other in block.Lines)
            {
                double w = Math.Min(line.Box.Right, other.Box.Right) - Math.Max(line.Box.Left, other.Box.Left);
                double h = Math.Min(line.Box.Bottom, other.Box.Bottom) - Math.Max(line.Box.Top, other.Box.Top);
                if (w > 0 && h > 0 && (w * h) / area >= ReplaceShare && other.Confidence > line.Confidence)
                {
                    return true;
                }
            }
        }

        return false;
    }
}

/// <summary>An orientation decision that is made: the page is turned by the given multiple of 90 degrees clockwise.</summary>
internal sealed class FixedOrientation(int degrees) : IOrientationDetector
{
    public int Detect(OrientationInput page, CancellationToken cancellationToken) => degrees;
}

/// <summary>
/// A detector that also looks at the page set in a larger canvas. The network always sees the page scaled to the same long side, so the digits of a display that fills a small
/// photograph come out far larger than the text it was trained on and are not found; the same page centred in a canvas two or three times its size shows them at a scale it knows.
/// Lines found only in a larger canvas are added to those of the page itself (a line already found there, overlapping it by at least a third, is not), and everything
/// else in the result (regions, orientation) is the page's own.
/// </summary>
internal sealed class MultiScaleDetector(IPageDetector inner, int[] canvasFactors) : IPageDetector
{
    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        PageDetection own = inner.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
        List<DetectedLine> lines = [.. own.Lines];
        byte background = Background(page[..(width * height)]);
        foreach (int factor in canvasFactors)
        {
            cancellationToken.ThrowIfCancellationRequested();
            long wide = (long)width * factor, tall = (long)height * factor;
            if (wide * tall > 1L << 26)
            {
                continue;
            }

            int cw = (int)wide, ch = (int)tall, ox = (cw - width) / 2, oy = (ch - height) / 2;
            Gray8[] canvas = pixels.Rent(wide * tall);
            try
            {
                canvas.AsSpan(0, cw * ch).Fill(new Gray8(background));
                for (int y = 0; y < height; y++)
                {
                    page.Slice(y * width, width).CopyTo(canvas.AsSpan(((oy + y) * cw) + ox, width));
                }

                PageDetection seen = inner.Detect(canvas.AsSpan(0, cw * ch), cw, ch, pixels, resizers, degree, cancellationToken);
                foreach (DetectedLine l in seen.Lines)
                {
                    double left = Math.Max(0, l.Left - ox), top = Math.Max(0, l.Top - oy), right = Math.Min(width, l.Right - ox), bottom = Math.Min(height, l.Bottom - oy);
                    if (right - left < 2 || bottom - top < 2 || l.Vertical || IsFound(lines, left, top, right, bottom))
                    {
                        continue;
                    }

                    lines.Add(l with { Left = left, Top = top, Right = right, Bottom = bottom, Axis = null });
                }
            }
            finally
            {
                pixels.Return(canvas);
            }
        }

        return lines.Count == own.Lines.Count ? own : own.WithLines(lines);
    }

    // The most common gray level: what a display's panel is, and so what the canvas around it should be.
    private static byte Background(ReadOnlySpan<Gray8> page)
    {
        Span<int> counts = stackalloc int[256];
        foreach (byte g in OneOcr.Kernels.PixelSpans.AsBytes(page))
        {
            counts[g]++;
        }

        int best = 0;
        for (int i = 1; i < 256; i++)
        {
            if (counts[i] > counts[best])
            {
                best = i;
            }
        }

        return (byte)best;
    }

    private static bool IsFound(List<DetectedLine> lines, double left, double top, double right, double bottom)
    {
        double area = (right - left) * (bottom - top);
        foreach (DetectedLine l in lines)
        {
            double w = Math.Min(right, l.Right) - Math.Max(left, l.Left), h = Math.Min(bottom, l.Bottom) - Math.Max(top, l.Top);
            if (w > 0 && h > 0 && w * h >= area / 3)
            {
                return true;
            }
        }

        return false;
    }
}

/// <summary>
/// A detector that joins the pieces of one display reading that the detector boxed apart. The digits of a large panel are far taller than the text the detector learned, and
/// a readout comes back in parts: a box for each pair of digits, one that holds only the top half of a digit, a lone decimal point. A seven-segment <c>1</c> also leaves a digit
/// cell empty on its left, so the gap inside a number can be as wide as a digit. Boxes of similar height that overlap on a row, with a gap of at most <see cref="MaxGap"/> of the
/// taller one, are replaced by their union; marks much smaller than the digits are not linked but fall inside the union when they lie between its parts.
/// </summary>
internal sealed class DisplayRowMerger(IPageDetector inner) : IPageDetector
{
    /// <summary>The widest gap between two boxes of one reading, in heights of the taller box.</summary>
    internal static double MaxGap = 0.6;

    /// <summary>The share of the shorter box's height that two boxes of one reading must overlap on, vertically.</summary>
    internal static double MinOverlap = 0.5;

    /// <summary>The least height, as a share of the taller box, a box needs to be joined: smaller marks are decimal points, colons and specks.</summary>
    internal static double MinHeightShare = 0.35;

    /// <summary>The smallest box height, in pixels, that is joined; below it a box is text of an ordinary size, which the page's own reading already finds.</summary>
    internal static double MinHeight = 24;

    /// <summary>The unions of boxes found by the last <see cref="Detect"/>, as the boxes they were added with (left, top, right, bottom).</summary>
    internal List<(double Left, double Top, double Right, double Bottom)> Unions { get; } = [];

    /// <summary>The least area of a union, as a multiple of its largest member's, for it to be a second candidate.</summary>
    internal static double MinAdded = 1.25;

    /// <summary>The tallest a union of boxes may be, as a multiple of its tallest member: a reading is one row, and boxes that chain across rows are not.</summary>
    internal static double MaxGrowth = 1.3;

    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        PageDetection found = inner.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
        Unions.Clear();
        List<DetectedLine> lines = found.Lines;
        var order = new List<int>();
        for (int i = 0; i < lines.Count; i++)
        {
            order.Add(i);
        }

        // Left to right, each box joins the first row it fits, tested against the row's union so far.
        order.Sort((x, y) => lines[x].Left.CompareTo(lines[y].Left));
        var rows = new List<(double Left, double Top, double Right, double Bottom, double Tallest, float Score, List<int> Members)>();
        foreach (int i in order)
        {
            DetectedLine l = lines[i];
            double h = l.Bottom - l.Top;
            bool joined = false;
            if (!l.Vertical && h >= MinHeight)
            {
                for (int r = 0; r < rows.Count && !joined; r++)
                {
                    var row = rows[r];
                    double rowHeight = row.Bottom - row.Top, tall = Math.Max(rowHeight, h), small = Math.Min(rowHeight, h);
                    double overlap = Math.Min(row.Bottom, l.Bottom) - Math.Max(row.Top, l.Top);
                    double gap = l.Left - row.Right;
                    double top = Math.Min(row.Top, l.Top), bottom = Math.Max(row.Bottom, l.Bottom);
                    if (small >= MinHeightShare * tall && overlap >= MinOverlap * small && gap <= MaxGap * tall && bottom - top <= MaxGrowth * Math.Max(row.Tallest, h))
                    {
                        row.Members.Add(i);
                        rows[r] = (row.Left, top, Math.Max(row.Right, l.Right), bottom, Math.Max(row.Tallest, h), Math.Max(row.Score, l.Score), row.Members);
                        joined = true;
                    }
                }
            }

            if (!joined)
            {
                rows.Add((l.Left, l.Top, l.Right, l.Bottom, h, l.Score, [i]));
            }
        }

        if (rows.All(static r => r.Members.Count < 2))
        {
            return found;
        }

        // The parts stay: a union is only a second candidate, and the reading decides between them (see DisplayLines.ResolveUnions).
        var merged = new List<DetectedLine>(lines);
        foreach (var row in rows)
        {
            if (row.Members.Count < 2)
            {
                continue;
            }

            double largest = 0;
            foreach (int k in row.Members)
            {
                largest = Math.Max(largest, (lines[k].Right - lines[k].Left) * (lines[k].Bottom - lines[k].Top));
            }

            if ((row.Right - row.Left) * (row.Bottom - row.Top) < MinAdded * largest)
            {
                // The union is the largest box and a little more: nothing to decide.
                continue;
            }

            DisplayLines.Trace?.Invoke(FormattableString.Invariant($"  union of {row.Members.Count} boxes {row.Left:F0},{row.Top:F0},{row.Right:F0},{row.Bottom:F0}"));
            Unions.Add((row.Left, row.Top, row.Right, row.Bottom));
            merged.Add(new DetectedLine(row.Left, row.Top, row.Right, row.Bottom, row.Score));
        }

        return found.WithLines(merged);
    }
}

/// <summary>
/// The identifier as the display look uses it: a line is named a display line when the identifier gives the display class at least <see cref="DisplayLines.CandidateProbability"/>,
/// not only when it is the identifier's best answer. Digits in a panel photographed in poor light look like print to a model trained on clean panels (a real photo of large
/// light digits scored 0.2 for the display class and 0.56 for Latin); the look runs only on pages the ordinary reading is unsure of and keeps a line only when the display
/// recognizer reads it with confidence, so a doubtful identification costs nothing but the reading.
/// </summary>
internal sealed class DisplayCandidateIdentifier(LineScriptIdentifier inner) : IScriptIdentifier
{
    public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
    {
        float[] p = inner.Probabilities(gray, width, height);
        if (p.Length == 0)
        {
            return new ScriptGuess(null, 0f);
        }

        int best = 0, display = -1;
        for (int i = 0; i < p.Length; i++)
        {
            if (p[i] > p[best])
            {
                best = i;
            }

            if (inner.ClassScripts[i] == Scripts.ScriptCodes.Display)
            {
                display = i;
            }
        }

        DisplayLines.Trace?.Invoke(FormattableString.Invariant($"  p(display) {(display >= 0 ? p[display] : 0):F3} best {inner.ClassScripts[best]} {p[best]:F3} w {width}"));
        if (display >= 0 && p[display] >= DisplayLines.CandidateProbability)
        {
            return new ScriptGuess(Scripts.ScriptCodes.Display, Math.Max(p[display], ScriptRouting.DecisiveConfidence));
        }

        return new ScriptGuess(inner.ClassScripts[best], p[best]);
    }
}

/// <summary>
/// A detector that takes the printed legend off the end of a display line. A panel often prints a word beside its digits (<c>AM</c>, <c>°C</c>, <c>kg</c>), and the
/// detector boxes the digits and the legend as one line, which the display recognizer then reads as segments. A legend is told from the segment run by the ink alone: a
/// gap and then ink that is clearly lower than the digits (a digit is the tallest thing on the line, letters of a legend are around half of it). Thin bars and dots (a minus
/// sign, a decimal point, a colon) are lower still, and stay with the digits. The cut-off pieces are kept in <see cref="Legends"/>, for the caller to read with the
/// ordinary recognizer; a line with nothing to cut off is returned as it was.
/// </summary>
internal sealed class LegendCutter(IPageDetector inner) : IPageDetector
{
    /// <summary>The smallest empty stretch before a legend, in heights of the line.</summary>
    internal static double MinGap = 0.08;

    /// <summary>The legend's ink height must lie between these shares of the digits' height.</summary>
    internal static double MinRatio = 0.30, MaxRatio = 0.75;

    /// <summary>The legend's ink width, in heights of the line, at least.</summary>
    internal static double MinWidth = 0.5;

    /// <summary>Whether the cut is made. Without it a legend such as <c>AM</c> is read by the display recognizer as segments and can turn into a wrong character beside the digits.</summary>
    internal static bool Enabled = true;

    /// <summary>The boxes cut off the lines of the latest detection, in the page's pixels.</summary>
    public List<DetectedLine> Legends { get; } = [];

    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        PageDetection seen = inner.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
        Legends.Clear();
        if (!Enabled)
        {
            return seen;
        }

        var lines = new List<DetectedLine>(seen.Lines.Count);
        foreach (DetectedLine line in seen.Lines)
        {
            lines.Add(line.Vertical ? line : Cut(page, width, height, line));
        }

        return seen.WithLines(lines);
    }

    private DetectedLine Cut(ReadOnlySpan<Gray8> page, int width, int height, DetectedLine line)
    {
        int x0 = Math.Clamp((int)Math.Floor(line.Left), 0, width - 1), y0 = Math.Clamp((int)Math.Floor(line.Top), 0, height - 1);
        int x1 = Math.Clamp((int)Math.Ceiling(line.Right), x0 + 1, width), y1 = Math.Clamp((int)Math.Ceiling(line.Bottom), y0 + 1, height);
        int w = x1 - x0, h = y1 - y0;
        if (w < 4 * 2 || h < 8)
        {
            return line;
        }

        var crop = new byte[w * h];
        for (int y = 0; y < h; y++)
        {
            OneOcr.Kernels.PixelSpans.AsBytes(page.Slice(((y0 + y) * width) + x0, w)).CopyTo(crop.AsSpan(y * w, w));
        }

        (int threshold, bool bright) = LineFinder.Binarize(crop);
        var top = new int[w];
        var bottom = new int[w];
        for (int x = 0; x < w; x++)
        {
            top[x] = -1;
            for (int y = 0; y < h; y++)
            {
                bool ink = bright ? crop[(y * w) + x] > threshold : crop[(y * w) + x] <= threshold;
                if (ink)
                {
                    if (top[x] < 0)
                    {
                        top[x] = y;
                    }

                    bottom[x] = y;
                }
            }
        }

        // Runs of columns with ink, split where at least MinGap of the line's height is empty.
        int gapMin = Math.Max(2, (int)Math.Round(MinGap * h));
        var runs = new List<(int From, int To, int Top, int Bottom)>();
        int start = -1, last = -1, rt = int.MaxValue, rb = -1;
        for (int x = 0; x < w; x++)
        {
            if (top[x] < 0)
            {
                continue;
            }

            if (start >= 0 && x - last - 1 >= gapMin)
            {
                runs.Add((start, last, rt, rb));
                start = -1;
                rt = int.MaxValue;
                rb = -1;
            }

            if (start < 0)
            {
                start = x;
            }

            last = x;
            rt = Math.Min(rt, top[x]);
            rb = Math.Max(rb, bottom[x]);
        }

        if (start >= 0)
        {
            runs.Add((start, last, rt, rb));
        }

        if (runs.Count < 2)
        {
            return line;
        }

        // The legend is the last run (or the first), lower than the tallest of the rest by a marked step.
        int from = 0, to = w - 1;
        int tallest = 0;
        for (int i = 0; i < runs.Count; i++)
        {
            tallest = Math.Max(tallest, runs[i].Bottom - runs[i].Top + 1);
        }

        (int From, int To, int Top, int Bottom) end = runs[^1], begin = runs[0];
        if (IsLegend(end, tallest, h))
        {
            to = runs[^2].To;
            AddLegend(x0, y0, end, h);
        }
        else if (IsLegend(begin, tallest, h))
        {
            from = runs[1].From;
            AddLegend(x0, y0, begin, h);
        }
        else
        {
            return line;
        }

        return line with { Left = x0 + from, Right = x0 + to + 1, Axis = null };
    }

    private static bool IsLegend((int From, int To, int Top, int Bottom) run, int tallest, int h)
    {
        double height = run.Bottom - run.Top + 1, width = run.To - run.From + 1;
        return height >= MinRatio * tallest && height <= MaxRatio * tallest && width >= MinWidth * h;
    }

    private void AddLegend(int x0, int y0, (int From, int To, int Top, int Bottom) run, int h)
    {
        int pad = Math.Max(1, h / 10);
        Legends.Add(new DetectedLine(x0 + run.From - pad, y0 + run.Top - pad, x0 + run.To + 1 + pad, y0 + run.Bottom + 1 + pad, 1f, null));
    }
}

/// <summary>A detector that finds exactly the lines it is given.</summary>
internal sealed class FixedLinesDetector(List<DetectedLine> lines) : IPageDetector
{
    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken) =>
        new() { Lines = [.. lines], Regions = [], Quarter = 0, OrientationConfidence = 0f };
}
