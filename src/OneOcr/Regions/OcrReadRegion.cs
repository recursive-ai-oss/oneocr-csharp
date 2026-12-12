namespace OneOcr;

/// <summary>
/// A part of an image to read on its own, given in the pixels of the image (top-left origin, y down). The part is a rectangle or a
/// parallelogram (a rectangle that may be turned or sheared; the template reader uses one for a field on a page that sits a little
/// askew). Different from <see cref="OcrRegion"/>, which is a layout region found on a page.
/// </summary>
/// <remarks>
/// A region does not look for context: a crop that cuts through a word reads that part of the word. Leave a few pixels of margin
/// around the text you want, as you would for any crop. Hints change how the part is read; the defaults read it exactly as
/// <see cref="OcrEngine.Ocr(OneImage.Image, OcrOptions?, CancellationToken)"/> reads an image of that size.
/// </remarks>
public sealed record OcrReadRegion
{
    /// <summary>A rectangular region.</summary>
    /// <param name="box">The rectangle in image pixels. It may reach beyond the image (the result says so and reads the part inside).</param>
    /// <param name="name">A label carried to the result; null for none.</param>
    /// <exception cref="ArgumentException">A coordinate is not finite, or the box is empty or inside out.</exception>
    public OcrReadRegion(OcrBox box, string? name = null)
        : this(new OcrQuad(new OcrPoint(box.Left, box.Top), new OcrPoint(box.Right, box.Top), new OcrPoint(box.Right, box.Bottom), new OcrPoint(box.Left, box.Bottom)), name)
    {
    }

    /// <summary>A region that is a parallelogram: corner 0 is the top-left of the part as it should read, corner 1 the top-right, corner 3 the bottom-left.</summary>
    /// <param name="quad">The corners in image pixels, clockwise from the top-left. Corner 2 is not used for the reading: the part is the parallelogram that corners 0, 1 and 3 span (no perspective).</param>
    /// <param name="name">A label carried to the result; null for none.</param>
    /// <exception cref="ArgumentException">A coordinate is not finite, or the part has no area.</exception>
    public OcrReadRegion(OcrQuad quad, string? name = null)
    {
        OcrPoint[] points = [quad.P0, quad.P1, quad.P2, quad.P3];
        foreach (OcrPoint p in points)
        {
            if (!double.IsFinite(p.X) || !double.IsFinite(p.Y))
            {
                throw new ArgumentException("A region coordinate is not finite.", nameof(quad));
            }
        }

        double along = Math.Sqrt(Sq(quad.P1.X - quad.P0.X) + Sq(quad.P1.Y - quad.P0.Y));
        double down = Math.Sqrt(Sq(quad.P3.X - quad.P0.X) + Sq(quad.P3.Y - quad.P0.Y));
        double area = ((quad.P1.X - quad.P0.X) * (quad.P3.Y - quad.P0.Y)) - ((quad.P1.Y - quad.P0.Y) * (quad.P3.X - quad.P0.X));
        if (!(along > 0) || !(down > 0) || !(area > 0))
        {
            throw new ArgumentException("The region is empty, inside out or has no area: corners 0, 1 and 3 must run clockwise from the top-left.", nameof(quad));
        }

        Quad = quad;
        Name = name;
    }

    /// <summary>A label carried to the result; null for none.</summary>
    public string? Name { get; init; }

    /// <summary>The corners in image pixels, clockwise from the top-left of the part as it should read.</summary>
    public OcrQuad Quad { get; }

    /// <summary>
    /// The smallest axis-aligned box that holds the region.
    /// </summary>
    public OcrBox Bounds
    {
        get
        {
            double[] xs = [Quad.P0.X, Quad.P1.X, Quad.P2.X, Quad.P3.X];
            double[] ys = [Quad.P0.Y, Quad.P1.Y, Quad.P2.Y, Quad.P3.Y];
            return new OcrBox(xs.Min(), ys.Min(), xs.Max(), ys.Max());
        }
    }

    /// <summary>True when the region is an upright rectangle (read by cropping, with no resampling).</summary>
    public bool IsAxisAligned =>
        Quad.P0.Y == Quad.P1.Y && Quad.P1.X == Quad.P2.X && Quad.P2.Y == Quad.P3.Y && Quad.P3.X == Quad.P0.X && Quad.P1.X > Quad.P0.X && Quad.P3.Y > Quad.P0.Y;

    /// <summary>
    /// When true, the part is one line of text: its words are put in order across the part (left to right, or right to left when a line is
    /// right-to-left) and joined with spaces, wherever the page reader put its line breaks. The words, lines and boxes are as read. Default false.
    /// </summary>
    public bool SingleLine { get; init; }

    /// <summary>
    /// A blank margin added around the part before it is read, in image pixels, filled with the part's own background (its most common gray).
    /// Text that runs close to the edge of a tight crop is read worse than text with room around it, so a field cut tightly from a form reads
    /// better with a margin. Boxes still come back in image pixels. 0 (the default) reads the part exactly as cut, which is what a crop saved
    /// and read on its own gives.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, not finite, or above 1,024.</exception>
    public double Margin
    {
        get;
        init => field = double.IsFinite(value) && value >= 0 && value <= 1024 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Margin must be between 0 and 1,024 pixels.");
    }

    /// <summary>
    /// Treat the part as a field of a form rather than a page: a single line read with confidence is enough to tell how big the text is, so
    /// small unsure marks next to it (specks, a bit of a neighbouring line cut by the crop) are dropped as noise. On a whole page that rule
    /// waits for three confident lines; a tight crop of one field never has them. Has no effect with <see cref="OcrOptions.DropNoise"/> off.
    /// Templates set it for their fields. Default false (the part is read exactly as the crop alone is).
    /// </summary>
    public bool DropSpecks { get; init; }

    /// <summary>Languages for this region, as <see cref="OcrOptions.Languages"/>; null to use the call's options.</summary>
    public IReadOnlyList<string>? Languages { get; init; }

    /// <summary>Overrides <see cref="OcrOptions.ReadDisplays"/> for this region (set it to read a lone seven-segment readout); null to use the call's options.</summary>
    public bool? ReadDisplays { get; init; }

    private static double Sq(double v) => v * v;
}

/// <summary>What one region of an image read as.</summary>
/// <remarks>
/// <see cref="Page"/> holds the words, lines and blocks the page reader found in the region, with every box and quad in the pixels of the
/// whole image (not of the crop); its <see cref="OcrPage.Width"/> and <see cref="OcrPage.Height"/> are those of the whole image.
/// </remarks>
public sealed class OcrRegionResult
{
    internal OcrRegionResult(OcrReadRegion region, OcrPage page, string text, float confidence, OcrBox? readBox, IReadOnlyList<OcrDiagnostic> diagnostics)
    {
        Region = region;
        Page = page;
        Text = text;
        Confidence = confidence;
        ReadBox = readBox;
        Diagnostics = diagnostics;
    }

    /// <summary>The region as asked.</summary>
    public OcrReadRegion Region { get; }

    /// <summary>The region's <see cref="OcrReadRegion.Name"/>.</summary>
    public string? Name => Region.Name;

    /// <summary>The page reader's result for the region, in image coordinates.</summary>
    public OcrPage Page { get; }

    /// <summary>
    /// The text: lines in reading order joined with <c>\n</c> (a space for a region with <see cref="OcrReadRegion.SingleLine"/>); empty when the
    /// region held no text or lay outside the image.
    /// </summary>
    public string Text { get; }

    /// <summary>The mean calibrated confidence of the words read, weighted by their length; 0 when there are none.</summary>
    public float Confidence { get; }

    /// <summary>The part of the image that was read: the region clipped to the image; null when the region lay wholly outside it.</summary>
    public OcrBox? ReadBox { get; }

    /// <summary>The words of the region, in reading order.</summary>
    public IReadOnlyList<OcrWord> Words => Page.Words;

    /// <summary>Notes about this region: it reached beyond the image, or lay outside it (see <see cref="OcrDiagnosticCodes"/>). The page's own notes are in <see cref="OcrPage.Diagnostics"/>.</summary>
    public IReadOnlyList<OcrDiagnostic> Diagnostics { get; }
}
