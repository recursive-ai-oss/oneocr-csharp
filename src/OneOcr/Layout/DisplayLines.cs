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

    /// <summary>The confidence under which an ordinary line on a page that holds a display is dropped.</summary>
    internal const double JunkConfidence = 0.5;

    /// <summary>The share of an ordinary line's box a display line must cover for the display reading to replace it.</summary>
    internal static double ReplaceShare = 0.3;

    /// <summary>The blocks of <paramref name="page"/> every line of which is a confident, substantial reading of a display; null when none is.</summary>
    public static OcrPage? Keep(OcrPage page)
    {
        var kept = new List<OcrBlock>();
        foreach (OcrBlock block in page.Blocks)
        {
            bool all = block.Lines.Count > 0;
            foreach (OcrLine line in block.Lines)
            {
                all &= line.Words.Count > 0 && line.Confidence >= ScriptRouting.VerifyConfidence && ScriptRouting.IsConfirmedDisplayReading(AsWords(line));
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
                // A display shows mostly digits; a letter counts for half, which settles a display read upside down (7-segment 5, 2, 0 and 8 turn into digits,
                // and the rest into letters).
                double v = 0;
                foreach (char c in line.Text)
                {
                    v += char.IsLetter(c) ? 0.5 : 1;
                }

                v *= line.Confidence;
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
