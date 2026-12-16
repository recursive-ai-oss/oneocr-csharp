using OneImage;
using OneOcr.Kernels;
using OneOcr.Recognition;

namespace OneOcr.Layout;

/// <summary>The page handed to an orientation detector.</summary>
/// <param name="Pixels">8-bit grayscale, row-major; the first <c>Width * Height</c> entries.</param>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Degree">Most threads the detector may use.</param>
/// <param name="Evidence">Where a detector may leave what it computed, so the reader need not compute it again; null when nobody wants it.</param>
internal readonly record struct OrientationInput(Gray8[] Pixels, int Width, int Height, int Degree, OrientationEvidence? Evidence = null);

/// <summary>What an orientation detector found out on the way, for the steps after it.</summary>
internal sealed class OrientationEvidence
{
    /// <summary>The page detector's reading of the page as given to <see cref="IOrientationDetector.Detect"/>, when that is what decided.</summary>
    public Detection.PageDetection? Detection { get; set; }

    /// <summary>Whether the classical decision examined the page (which erases ruling lines from its pixels), so anything measured on the pixels before that is stale.</summary>
    public bool PixelsMayHaveChanged { get; set; }

    /// <summary>The page finder's strips on the page as given, when the classical decision already found them (ruling lines are then erased from those pixels, as the reader would).</summary>
    public FoundStrips? Strips { get; set; }
}

/// <summary>The page finder's result on one page: the strips and the binarization they came from.</summary>
internal sealed record FoundStrips(List<StripLine> Strips, int Threshold, bool InkIsBright)
{
    /// <summary>The ruled tables on the page as it was before the finder erased their rules.</summary>
    public List<RuleGrid> Grids { get; init; } = [];
}

/// <summary>
/// Decides how far a page must be turned clockwise to stand upright. This is the seam where a learned orientation head can replace
/// the classical decision: it only has to return 0, 90, 180 or 270.
/// </summary>
internal interface IOrientationDetector
{
    /// <summary>Clockwise degrees (0, 90, 180 or 270) to turn the page so its text reads upright; 0 when there is no evidence.</summary>
    int Detect(OrientationInput page, CancellationToken cancellationToken);
}

/// <summary>
/// The orientation decision without a learned model. First, which way the lines run: the ink is projected as for skew estimation
/// on the page and on the page turned a quarter, and the direction with the sharper profile (lines of text) is horizontal; this
/// holds at any tilt up to 15 degrees. Second, which way is up: up to eight of the longest lines are read as they are and turned
/// half way round, and the reading the recognizer is more sure of wins (upside-down text reads as noise with low confidence). If
/// neither reading is sure, the other line direction is tried too and the most confident of the four wins.
/// </summary>
internal sealed class ClassicalOrientation : IOrientationDetector
{
    // The reading turned half way round must beat the upright one by this much mean confidence to win.
    private const double FlipMargin = 0.05;

    // One profile this many times as sharp as the other decides the line direction without a reading.
    private const double DecisiveRatio = 3.0;

    // A sideways page whose profile is this many times sharper needs no confident reading to be turned.
    private const double StrongRatio = 6.0;

    // A reading turned half way round must itself be at least this confident to win.
    private const double SureConfidence = 0.75;

    // When the profiles do not decide, the other direction wins only by reading this much more confidently.
    private const double AxisMargin = 0.15;

    // Another recognizer's reading of the page as given must be at least this confident to count against a quarter turn.
    private const double MinOtherConfidence = 0.5;

    // Turning half way round needs most of the sample lines (by length) to read better that way.
    private const double TurnedShareNeeded = 0.6;

    private const int SampleLines = 8;

    // Lines shorter than this carry no usable ascender profile; above must be at least this many tenths of below.
    private const int MinBiasHeight = 10;
    private const int AscenderRatioTenths = 14;

    // Early exit: when the first QuickLines lines all read better upright, and read at least QuickSure confidently, the page is upright.
    private const int QuickLines = 3;
    private const double QuickSure = 0.85;

    // Whether an installed recognizer reads text set top to bottom. A page of vertical columns has the sharper profile on the turned page,
    // like a sideways page of horizontal text, and the Latin recognizer reads neither; with such a recognizer a page that is made of columns
    // of stacked characters stays as it is.
    private readonly bool _readsVertical;
    private readonly LineRecognizer _recognizer;
    private readonly BufferPool<Gray8> _pixels;
    private readonly BufferPool<byte> _masks;
    private readonly ResizerPool _resizers;
    private readonly OcrLimits _limits;

    // The other installed recognizers; they can overrule a half turn the first one asks for (see Sample).
    private readonly IReadOnlyList<LineRecognizer> _others;

    public ClassicalOrientation(LineRecognizer recognizer, BufferPool<Gray8> pixels, BufferPool<byte> masks, ResizerPool resizers, OcrLimits limits, bool readsVertical = false, IReadOnlyList<LineRecognizer>? others = null)
    {
        _others = others ?? [];
        _readsVertical = readsVertical;
        _recognizer = recognizer;
        _pixels = pixels;
        _masks = masks;
        _resizers = resizers;
        _limits = limits;
    }

    public int Detect(OrientationInput page, CancellationToken cancellationToken) => Detect(page, null, cancellationToken);

    /// <summary>As <see cref="Detect(OrientationInput, CancellationToken)"/>, noting the evidence in <paramref name="trace"/>.</summary>
    internal int Detect(OrientationInput page, List<string>? trace, CancellationToken cancellationToken)
    {
        int count = checked(page.Width * page.Height);
        ReadOnlySpan<byte> bytes = PixelSpans.AsBytes(page.Pixels.AsSpan(0, count));
        (int threshold, bool inkIsBright) = LineFinder.Binarize(bytes);
        if (threshold < 0)
        {
            return 0;
        }

        SkewEstimate flat, sideways;
        using (InkGrid upright = InkGrid.Build(bytes, page.Width, page.Height, threshold, inkIsBright))
        {
            flat = SkewEstimator.Estimate(upright);
            sideways = SkewEstimator.EstimateTurned(upright);
        }

        if (flat.Sharpness == 0 && sideways.Sharpness == 0)
        {
            return 0;
        }

        // Lines run along the direction with the much sharper profile. When the profiles are close (photographs, receipts, forms), the
        // upright direction is assumed and the other one is believed only if the recognizer reads it far better.
        double ratio = sideways.Contrast / flat.Contrast;
        if (_readsVertical && ratio >= DecisiveRatio && ColumnFinder.PageIsVertical(bytes, page.Width, page.Height, threshold, inkIsBright))
        {
            trace?.Add($"axis 0: the page is set in vertical columns (contrast flat {flat.Contrast:F2} sideways {sideways.Contrast:F2})");
            return 0;
        }

        int first = ratio >= DecisiveRatio ? 1 : 0;
        if (ratio <= 1 / DecisiveRatio && PagePreparation.ActedSlope(flat) == 0 && AscendersAbove(page, cancellationToken))
        {
            // Ordinary upright prose: no need to read anything.
            trace?.Add($"axis 0: ascenders above (contrast flat {flat.Contrast:F2} sideways {sideways.Contrast:F2})");
            return 0;
        }

        Reading firstReading = Read(page, first, PagePreparation.ActedSlope(first == 1 ? sideways : flat), cancellationToken);
        trace?.Add($"axis {first}: upright {firstReading.Upright:F3} turned {firstReading.Turned:F3} share {firstReading.TurnedShare:F2} (contrast flat {flat.Contrast:F2} sideways {sideways.Contrast:F2})");
        if (ratio >= DecisiveRatio || ratio <= 1 / DecisiveRatio)
        {
            // Vertical structure alone (a photographed edge, a long vertical rule) is not sideways text: unless the profile is
            // overwhelming or the recognizer reads the turned page with confidence, the page stays as it is.
            return first == 1 && ratio < StrongRatio && firstReading.Best < SureConfidence ? 0 : firstReading.Degrees(first);
        }

        // The other direction wins only by reading AxisMargin better than this one, which a reading above 1 - AxisMargin cannot be beaten
        // by; skipping that read (and the turned copy of the page it needs) changes nothing.
        if (firstReading.Best > 1 - AxisMargin)
        {
            return firstReading.Degrees(0);
        }

        Reading otherReading = Read(page, 1, PagePreparation.ActedSlope(sideways), cancellationToken);
        trace?.Add($"axis 1: upright {otherReading.Upright:F3} turned {otherReading.Turned:F3} share {otherReading.TurnedShare:F2}");
        int degrees = otherReading.Best >= SureConfidence && otherReading.Best > firstReading.Best + AxisMargin ? otherReading.Degrees(1) : firstReading.Degrees(0);
        if (degrees % 180 != 0 && OtherRecognizerReadsAsGiven(page, flat, sideways, cancellationToken))
        {
            // The first recognizer reads text of a script it does not know as confident noise in either direction, a sideways page included.
            trace?.Add("axis 0: another recognizer reads the page as it is far better than turned");
            return firstReading.Degrees(0);
        }

        return degrees;
    }

    // Whether an installed recognizer other than the first reads the page as given clearly better than turned a quarter: then the first one's preference
    // for the turned page (profiles that do not decide the line direction) is noise from a script it cannot read, and the page stays as it is.
    private bool OtherRecognizerReadsAsGiven(OrientationInput page, SkewEstimate flat, SkewEstimate sideways, CancellationToken cancellationToken)
    {
        foreach (LineRecognizer other in _others)
        {
            Reading asGiven = Read(page, 0, PagePreparation.ActedSlope(flat), cancellationToken, other);
            if (asGiven.Best < MinOtherConfidence)
            {
                continue;
            }

            Reading turnedQuarter = Read(page, 1, PagePreparation.ActedSlope(sideways), cancellationToken, other);
            if (asGiven.Best > turnedQuarter.Best + AxisMargin)
            {
                return true;
            }
        }

        return false;
    }

    // Latin, Greek and Cyrillic text has more ink above its x-height band (ascenders, capitals, accents) than below it (descenders).
    // When the page's lines show that by a clear margin, the page stands upright and the recognizer need not read it turned
    // half way round. Anything else (digits, capitals only, scripts without the asymmetry, upside-down text) returns false and is
    // decided by reading.
    private bool AscendersAbove(OrientationInput page, CancellationToken cancellationToken)
    {
        // The reader would find exactly these strips (and erase the same ruling lines) on this page, so they are handed on. The ruled
        // tables are found first: the finder erases their rules.
        List<RuleGrid> grids = [];
        if (page.Evidence is not null)
        {
            (int level, bool bright) = LineFinder.Binarize(page.Pixels, page.Width * page.Height, page.Degree);
            grids = TableRules.Find(PixelSpans.AsBytes(page.Pixels.AsSpan(0, page.Width * page.Height)), page.Width, page.Height, level, bright);
        }

        List<StripLine> strips = StripFinder.Find(
            page.Pixels, page.Width, page.Height, _limits.LineCandidateCap, _masks, page.Degree, out _, out int threshold, out bool inkIsBright);
        if (page.Evidence is { } evidence)
        {
            evidence.Strips = new FoundStrips(strips, threshold, inkIsBright) { Grids = grids };
        }

        if (threshold < 0)
        {
            return false;
        }

        long above = 0, below = 0, total = 0;
        int[] rows = [];
        foreach (StripLine strip in strips)
        {
            cancellationToken.ThrowIfCancellationRequested();
            LineBox b = strip.Box;
            if (b.Height < MinBiasHeight || b.Width < 3 * b.Height)
            {
                continue;
            }

            if (rows.Length < b.Height)
            {
                rows = new int[b.Height];
            }

            int max = 0;
            for (int y = 0; y < b.Height; y++)
            {
                ReadOnlySpan<byte> row = PixelSpans.AsBytes(page.Pixels.AsSpan(((b.Y + y) * page.Width) + b.X, b.Width));
                int n = 0;
                foreach (byte v in row)
                {
                    if (inkIsBright ? v > threshold : v <= threshold)
                    {
                        n++;
                    }
                }

                rows[y] = n;
                max = Math.Max(max, n);
            }

            // The body band: the rows holding at least half as much ink as the densest row.
            int top = 0, bottom = b.Height - 1;
            while (rows[top] * 2 < max)
            {
                top++;
            }

            while (rows[bottom] * 2 < max)
            {
                bottom--;
            }

            for (int y = 0; y < b.Height; y++)
            {
                total += rows[y];
                if (y < top)
                {
                    above += rows[y];
                }
                else if (y > bottom)
                {
                    below += rows[y];
                }
            }
        }

        // Enough ink must lie outside the body bands to mean something, and above must clearly outweigh below.
        return above + below >= total / 20 && above * 10 >= below * AscenderRatioTenths;
    }

    // Mean confidence of the sample lines read as they are and turned half way round.
    private readonly record struct Reading(double Upright, double Turned, double TurnedShare)
    {
        public double Best => Math.Max(Upright, Turned);

        public int Degrees(int quarter) => Turned > Upright + FlipMargin && Turned >= SureConfidence && TurnedShare >= TurnedShareNeeded ? ((quarter * 90) + 180) % 360 : quarter * 90;
    }

    // Turns the page by `quarter` quarter turns and straightens it by `slope`, then reads sample lines upright and half way round.
    private Reading Read(OrientationInput page, int quarter, int slope, CancellationToken cancellationToken, LineRecognizer? only = null)
    {
        var frame = new PageFrame(page.Width, page.Height, quarter, slope);
        Gray8[]? turned = null, straight = null;
        try
        {
            Gray8[] pixels = page.Pixels;
            int width = page.Width, height = page.Height;
            if (quarter != 0)
            {
                turned = PageOrientation.Rotate(page.Pixels.AsSpan(0, width * height), width, height, quarter, _pixels, out _, out _);
                pixels = turned;
                (width, height) = (frame.TurnedWidth, frame.TurnedHeight);
            }

            if (slope != 0)
            {
                straight = _pixels.Rent((long)frame.DeskewedWidth * frame.DeskewedHeight);
                byte background = PageRotation.Background(PixelSpans.AsBytes(pixels.AsSpan(0, width * height)));
                PageRotation.Deskew(pixels, width, height, frame.Sin, frame.Cos, background, straight, frame.DeskewedWidth, frame.DeskewedHeight, page.Degree, cancellationToken);
                pixels = straight;
                (width, height) = (frame.DeskewedWidth, frame.DeskewedHeight);
            }

            return only is null ? Sample(pixels, width, height, page.Degree, cancellationToken) : Sample(only, pixels, width, height, page.Degree, cancellationToken);
        }
        finally
        {
            _pixels.Return(turned);
            _pixels.Return(straight);
        }
    }

    // Mean character-weighted confidence of up to SampleLines of the longest lines, as they are and turned half way round.
    private Reading Sample(Gray8[] pixels, int width, int height, int degree, CancellationToken cancellationToken)
    {
        Reading best = Sample(_recognizer, pixels, width, height, degree, cancellationToken);
        if (_others.Count == 0 || best.Degrees(0) == 0)
        {
            return best;
        }

        // The first recognizer asks for a half turn. It reads text in a script it does not know as confident noise, upside down as well as
        // upright, so a half turn stands only when no other recognizer reads the page upright better than this one reads it turned.
        foreach (LineRecognizer other in _others)
        {
            Reading r = Sample(other, pixels, width, height, degree, cancellationToken);
            if (r.Upright > best.Turned && r.Upright > r.Turned)
            {
                return r;
            }
        }

        return best;
    }

    private Reading Sample(LineRecognizer recognizer, Gray8[] pixels, int width, int height, int degree, CancellationToken cancellationToken)
    {
        int count = width * height;
        // The page finder's own strips: ruling lines and columns are handled as they are when the page is read, so a table does not
        // turn into a few long junk lines.
        List<StripLine> strips = StripFinder.Find(pixels, width, height, _limits.LineCandidateCap, _masks, degree, out _, out _, out _, eraseRules: false);
        var lines = new List<LineBox>(strips.Count);
        foreach (StripLine strip in strips)
        {
            lines.Add(strip.Box);
        }

        // The biggest strips are text lines; thin fragments of ruling lines (common after a page was turned and resampled) are many but small.
        // Their median height is the scale: the sample keeps strips of about that height.
        var candidates = new List<LineBox>();
        foreach (LineBox l in lines)
        {
            // Lines too wide for the model once scaled are no evidence.
            if (l.Width >= 3 * l.Height && Math.Ceiling((double)l.Width * recognizer.InputHeight / Math.Max(1, l.Height)) <= _limits.MaxLineWidth / 2)
            {
                candidates.Add(l);
            }
        }

        // Biggest first; ties keep page order.
        LineBox[] bySize = [.. candidates.Select((l, i) => (l, i)).OrderByDescending(t => (long)t.l.Width * t.l.Height).ThenBy(t => t.i).Select(t => t.l).Take(3 * SampleLines)];
        int typical = LinePreprocessor.TypicalHeight(bySize);
        LineBox[] picked = [.. bySize.Where(l => (10 * l.Height >= 6 * typical) && (10 * l.Height <= 17 * typical)).Take(SampleLines)];
        int modelHeight = recognizer.InputHeight;
        var weights = new double[picked.Length];
        var up = new double[picked.Length];
        var down = new double[picked.Length];
        var votes = new double[picked.Length];
        // A few lines first: when every one of them reads better upright, and well, the rest would only repeat that.
        int first = Math.Min(picked.Length, QuickLines);
        ReadLines(0, first);
        Reading quick = Summarize(first);
        if (picked.Length > first && quick.Upright >= QuickSure && quick.TurnedShare == 0)
        {
            return quick;
        }

        ReadLines(first, picked.Length);
        return Summarize(picked.Length);

        void ReadLines(int from, int to)
        {
            ParallelRun.For(to - from, degree, k =>
            {
                int n = from + k;
                LineBox crop = LinePreprocessor.CropBox(picked[n], typical, width, height);
                Gray8[] pixelsOfLine = LinePreprocessor.Prepare(PixelSpans.AsBytes(pixels.AsSpan(0, count)), width, crop, modelHeight, _pixels, _resizers, out int cropWidth);
                try
                {
                    int size = cropWidth * modelHeight;
                    byte[] a = PixelSpans.AsBytes(pixelsOfLine.AsSpan(0, size)).ToArray();
                                RecognizedLine readUp = recognizer.Recognize(a, cropWidth, 1, cancellationToken);
                    Array.Reverse(a);
                    RecognizedLine readDown = recognizer.Recognize(a, cropWidth, 1, cancellationToken);
                    // Weighted by the longer reading, so a line that reads as nothing either way adds no evidence.
                    double w = Math.Max(readUp.Text.Length, readDown.Text.Length);
                    weights[n] = w;
                    up[n] = readUp.Confidence * w;
                    down[n] = readDown.Confidence * w;
                    votes[n] = readDown.Confidence > readUp.Confidence ? w : 0;
                }
                finally
                {
                    _pixels.Return(pixelsOfLine);
                }
            }, cancellationToken);
        }

        Reading Summarize(int lines)
        {
            double total = 0, sumUp = 0, sumDown = 0, sumVotes = 0;
            for (int n = 0; n < lines; n++)
            {
                total += weights[n];
                sumUp += up[n];
                sumDown += down[n];
                sumVotes += votes[n];
            }

            return total == 0 ? new Reading(0, 0, 0) : new Reading(sumUp / total, sumDown / total, sumVotes / total);
        }
    }
}
