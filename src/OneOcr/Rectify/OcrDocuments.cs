using OneImage;
using OneOcr.Rectify;

namespace OneOcr;

/// <summary>How <see cref="OcrEngine.ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/> and <see cref="OcrEngine.OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/> treat a card or sheet lying in a larger photo.</summary>
public enum OcrDocumentRectification
{
    /// <summary>
    /// Look for the outline of a document in the image first (a few milliseconds). With a confident outline that is not the whole image, the
    /// document is straightened and read; a template read falls back to reading the image as it is when no template matches the straightened
    /// document. With no confident outline the image is read as it is, with no note added. This is the default.
    /// </summary>
    Auto = 0,

    /// <summary>Never look for an outline: the image is read exactly as <see cref="OcrEngine.Ocr(Image, OcrOptions?, CancellationToken)"/> reads it.</summary>
    Off = 1,
}

/// <summary>How readily the search with the trained candidate ranker returns an outline. It changes nothing for the classical search alone (no models installed, or <see cref="OcrDocumentFindOptions.UseBundledModels"/> false).</summary>
public enum OcrDocumentFindMode
{
    /// <summary>The ranker file's own operating point: an outline only when the best candidate is very likely the document. Almost no picture without a document gets an outline. This is the default.</summary>
    Strict = 0,

    /// <summary>
    /// A lower probability threshold (see <see cref="OcrDocumentFindOptions.Mode"/>): outlines for more pictures that hold a document, in exchange for some outlines on pictures that hold none, the way a confidence threshold works.
    /// The threshold is tuned for the ranker that ships with the models package; with another ranker set <see cref="OcrDocumentFindOptions.RankerThreshold"/> instead.
    /// </summary>
    Permissive = 1,
}

/// <summary>Tunes the search for a document's outline.</summary>
public sealed record OcrDocumentFindOptions
{
    /// <summary>The least confidence an outline needs to be returned, 0 to 1. Default 0.6. A value of 0 returns the best candidate whatever its support.</summary>
    public double MinConfidence { get; init; } = 0.6;

    /// <summary>
    /// The document's width divided by its height when it is known (for example 85.6 / 53.98 for an ID-1 card), or null to estimate it from
    /// the outline (Zhang and He, 2007). A known ratio gives an undistorted result even when the estimate is off.
    /// </summary>
    public double? AspectRatio { get; init; }

    /// <summary>
    /// A trained outline model to use, or null (the default). With a <see cref="Ranker"/> it is the first of the outline models the ranker is given; without one the search is the model's
    /// own: it decides whether a document is there and gives a first outline, and the classical search places it. With neither this nor <see cref="Ranker"/>, the models that ship
    /// with <c>RecursiveAI.OneOcr.Models</c> are used when that package carries them (see <see cref="UseBundledModels"/>).
    /// </summary>
    public OcrDocumentOutlineModel? Model { get; init; }

    /// <summary>
    /// Further outline models for the ranker (<see cref="Model"/> comes first). Each model adds its own outline and the classical search seeded with it to the candidates. Used only with a
    /// <see cref="Ranker"/>. Null or empty (the default) adds none.
    /// </summary>
    public IReadOnlyList<OcrDocumentOutlineModel>? ExtraModels { get; init; }

    /// <summary>
    /// A trained candidate ranker, or null (the default). With a ranker the search proposes the classical finder's four best quadrilaterals and, for <see cref="Model"/> and each of
    /// <see cref="ExtraModels"/> in that order, the model's outline whatever its confidence and the classical search seeded with it; the i-th model takes the ranker's i-th model slot (so give the
    /// models in the order the ranker was trained with, at most as many as it has slots). The ranker scores every candidate and the best one is returned, provided its probability reaches
    /// <see cref="RankerThreshold"/> (else no outline). The outline's <see cref="OcrDocumentQuad.Confidence"/> is then that probability, and <see cref="MinConfidence"/> is not used.
    /// </summary>
    public OcrDocumentRanker? Ranker { get; init; }

    /// <summary>The ranker's probability threshold, 0 to 1, or null for the file's own (<see cref="OcrDocumentRanker.Threshold"/>; <see cref="OcrDocumentRanker.StrictThreshold"/> is the stricter point). Ignored without a ranker.</summary>
    public double? RankerThreshold { get; init; }

    /// <summary>
    /// How readily a ranked search returns an outline: <see cref="OcrDocumentFindMode.Strict"/> (the default) uses <see cref="StrictRankerThreshold"/> with the models that ship in the models package and the ranker
    /// file's own threshold with a ranker you pass, <see cref="OcrDocumentFindMode.Permissive"/> a lower, fixed one (probability <see cref="PermissiveRankerThreshold"/>, never above the strict one).
    /// An explicit <see cref="RankerThreshold"/> wins over the mode. Ignored without a ranker.
    /// </summary>
    public OcrDocumentFindMode Mode { get; init; } = OcrDocumentFindMode.Strict;

    /// <summary>The probability threshold of <see cref="OcrDocumentFindMode.Strict"/> for the models and ranker that ship with the models package: the lowest probability that gave at most one false outline on the pooled evaluation pictures without a document.</summary>
    public const double StrictRankerThreshold = 0.85305;

    /// <summary>The probability threshold of <see cref="OcrDocumentFindMode.Permissive"/> for the models and ranker that ship with the models package: the lowest probability that gave at most twelve false outlines on the same pictures.</summary>
    public const double PermissiveRankerThreshold = 0.03135;

    /// <summary>
    /// Whether to use the outline models and ranker that ship with <c>RecursiveAI.OneOcr.Models</c> when <see cref="Model"/>, <see cref="ExtraModels"/> and <see cref="Ranker"/> are all unset. Default true. A build of the models
    /// package without them, and false here, both give the classical search alone, with <see cref="MinConfidence"/> as the least confidence.
    /// </summary>
    public bool UseBundledModels { get; init; } = true;

    internal void Validate()
    {
        if (!(MinConfidence >= 0 && MinConfidence <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(MinConfidence), MinConfidence, "MinConfidence must be between 0 and 1.");
        }

        if (RankerThreshold is double rt && !(rt > 0 && rt < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(RankerThreshold), rt, "RankerThreshold must be between 0 and 1.");
        }

        if (!Enum.IsDefined(Mode))
        {
            throw new ArgumentOutOfRangeException(nameof(Mode), Mode, "Mode is not a defined OcrDocumentFindMode.");
        }

        if (AspectRatio is double a && !(double.IsFinite(a) && a > 0.02 && a < 50))
        {
            throw new ArgumentOutOfRangeException(nameof(AspectRatio), a, "AspectRatio must be between 0.02 and 50.");
        }
    }
}

/// <summary>
/// The outline of a document in an image (a convex quadrilateral) and the plane projection between the image and the upright document.
/// Created by <see cref="OcrDocuments.Find(Image, OcrDocumentFindOptions?, CancellationToken)"/> or <see cref="OcrDocuments.Quad(Image, OcrQuad, double?)"/>.
/// </summary>
public sealed class OcrDocumentQuad
{
    internal OcrDocumentQuad(OcrQuad corners, double confidence, int width, int height, Homography toImage, Homography toDocument)
    {
        Corners = corners;
        Confidence = confidence;
        Width = width;
        Height = height;
        ToImageMap = toImage;
        ToDocumentMap = toDocument;
    }

    internal Homography ToImageMap { get; }

    internal Homography ToDocumentMap { get; }

    /// <summary>The corners in image pixels, clockwise from the top-left of the document as it stands in the image (the first side is the one closest to horizontal).</summary>
    public OcrQuad Corners { get; }

    /// <summary>How well the image supports the outline, 0 to 1: the colour step across its four sides. 1 for an outline given by the caller.</summary>
    public double Confidence { get; }

    /// <summary>The width in pixels of the upright document: the longer of its two horizontal sides, so no part of it is shrunk.</summary>
    public int Width { get; }

    /// <summary>The height in pixels of the upright document.</summary>
    public int Height { get; }

    /// <summary>The upright document's width divided by its height.</summary>
    public double AspectRatio => (double)Width / Height;

    /// <summary>Moves a point of the upright document (pixels, origin top-left, y down) to image pixels.</summary>
    /// <param name="point">The point in the upright document.</param>
    /// <returns>The point in the image.</returns>
    public OcrPoint ToImage(OcrPoint point) => ToImageMap.Apply(point);

    /// <summary>Moves a point of the image to the upright document's pixels. A point behind the camera's plane gives a meaningless result; those are far outside the image.</summary>
    /// <param name="point">The point in image pixels.</param>
    /// <returns>The point in the upright document.</returns>
    public OcrPoint ToDocument(OcrPoint point) => ToDocumentMap.Apply(point);

    /// <summary>The area of the outline as a fraction of the image's.</summary>
    internal double AreaFraction(int imageWidth, int imageHeight)
    {
        OcrQuad q = Corners;
        double a = Math.Abs(((q.P0.X * q.P1.Y) - (q.P1.X * q.P0.Y)) + ((q.P1.X * q.P2.Y) - (q.P2.X * q.P1.Y)) + ((q.P2.X * q.P3.Y) - (q.P3.X * q.P2.Y)) + ((q.P3.X * q.P0.Y) - (q.P0.X * q.P3.Y))) / 2;
        return a / ((double)imageWidth * imageHeight);
    }
}

/// <summary>A document straightened out of an image.</summary>
public sealed class OcrRectifiedDocument
{
    internal OcrRectifiedDocument(OcrDocumentQuad quad, Image image)
    {
        Quad = quad;
        Image = image;
    }

    /// <summary>The outline the document was cut along, and the map between the image and the upright document.</summary>
    public OcrDocumentQuad Quad { get; }

    /// <summary>The upright document, <see cref="OcrDocumentQuad.Width"/> by <see cref="OcrDocumentQuad.Height"/> pixels, in colour (bilinear resampling).</summary>
    public Image Image { get; }
}

/// <summary>The result of reading a document that lies in a larger image: the page in pixels of the original image.</summary>
public sealed class OcrDocumentResult
{
    internal OcrDocumentResult(OcrDocumentQuad? quad, OcrRectifiedDocument? rectified, OcrPage page, IReadOnlyList<OcrDiagnostic> diagnostics)
    {
        Quad = quad;
        Rectified = rectified;
        Page = page;
        Diagnostics = diagnostics;
    }

    /// <summary>The outline that was used, or null when the whole image was read as it is.</summary>
    public OcrDocumentQuad? Quad { get; }

    /// <summary>The straightened document that was read, or null when the whole image was read as it is.</summary>
    public OcrRectifiedDocument? Rectified { get; }

    /// <summary>
    /// The page that was read, with every box and quad in pixels of the original image. A box is the upright box around its corners; the quad
    /// of each word, line and block holds the corners the projection gives, so text in a tilted photo has its true shape. <see cref="OcrPage.Width"/> and
    /// <see cref="OcrPage.Height"/> are the original image's.
    /// </summary>
    public OcrPage Page { get; }

    /// <summary>Notes: the outline that was used, or why it was not.</summary>
    public IReadOnlyList<OcrDiagnostic> Diagnostics { get; }

    /// <summary>The text of the page, as <see cref="OcrPage.ToText()"/> gives it.</summary>
    public string Text => Page.ToText();
}

/// <summary>
/// Finds the outline of a card or sheet lying in a larger photo and straightens it. Local: classical geometry on the pixels, plus the small outline models and candidate ranker of the models package when it carries them. No network.
/// </summary>
public static class OcrDocuments
{
    /// <summary>
    /// Looks for the outline of one document in the image: the convex quadrilateral whose four sides have the strongest colour step across them.
    /// The image is averaged down to at most 480 pixels on a side first, lines are found with a Hough transform, and the best quadrilateral that four of them
    /// make is refitted to the edge pixels along its sides. Deterministic and the same on every platform. A picture that is only a document, or has no
    /// clear outline, gives null. When the models package carries the outline models and the ranker and the options name none (see <see cref="OcrDocumentFindOptions.UseBundledModels"/>), the classical search's best candidates and the models' outlines are ranked by the learned ranker instead, with <see cref="OcrDocumentQuad.Confidence"/> its probability.
    /// </summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels the search.</param>
    /// <returns>The outline with its confidence, or null when no outline reaches <see cref="OcrDocumentFindOptions.MinConfidence"/> or the outline would be the whole image.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged.</exception>
    public static OcrDocumentQuad? Find(Image image, OcrDocumentFindOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        options ??= new OcrDocumentFindOptions();
        options.Validate();
        int frames = ImageGuard.Run(() => image.FrameCount);
        if (frames > 1)
        {
            throw new ArgumentException("The image has more than one frame; pass a single frame.", nameof(image));
        }

        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        FoundOutline? found;
        double minConfidence = options.MinConfidence;
        OcrDocumentRanker? ranker = options.Ranker;
        bool shipped = false;
        var engines = new List<OutlineEngine>();
        if (ranker is null && options.Model is null && options.ExtraModels is null && options.UseBundledModels && BundledDocumentModels.Get() is { } bundled)
        {
            ranker = bundled.Ranker;
            shipped = true;
            engines.AddRange(bundled.Outlines.Select(m => m.Engine));
        }
        else
        {
            if (options.Model is { } first)
            {
                engines.Add(first.Engine);
            }

            if (options.ExtraModels is { } extra)
            {
                engines.AddRange(extra.Select(m => m.Engine));
            }
        }

        if (ranker is not null)
        {
            found = OutlineSelection.FindRanked(image, width, height, engines, ranker.Engine, (float)(options.RankerThreshold ?? RankerThresholdFor(options.Mode, ranker, shipped)), cancellationToken);
            minConfidence = 0;
        }
        else
        {
            found = OutlineSelection.Find(image, width, height, options.Model?.Engine, cancellationToken);
        }

        if (found is not { } f || f.Confidence < minConfidence)
        {
            return null;
        }

        return DocumentGeometry.Create(f.Corners, f.Confidence, width, height, options.AspectRatio, OcrLimits.Default, scaleToLimit: true, out _);
    }

    // The shipped models and ranker take the library's two operating points; a ranker the caller passes takes its own file's threshold (Strict) or the lower of that and the permissive point.
    private static double RankerThresholdFor(OcrDocumentFindMode mode, OcrDocumentRanker ranker, bool shipped)
    {
        double strict = shipped ? OcrDocumentFindOptions.StrictRankerThreshold : ranker.Threshold;
        return mode == OcrDocumentFindMode.Permissive ? Math.Min(strict, OcrDocumentFindOptions.PermissiveRankerThreshold) : strict;
    }

    /// <summary>Makes an outline from four corners the caller knows (for example from a preview the user tapped on).</summary>
    /// <param name="image">The image the corners lie in; its size sets where the camera's centre is taken to be.</param>
    /// <param name="corners">The corners in image pixels, clockwise from the top-left of the document as it should read.</param>
    /// <param name="aspectRatio">The document's width divided by its height when known, else null to estimate it.</param>
    /// <returns>The outline, with confidence 1.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException">The corners are not finite, do not form a convex quadrilateral that runs clockwise, or have a side shorter than 2 pixels, an angle outside 20 to 160 degrees, or an area under 16 pixels.</exception>
    /// <exception cref="OcrLimitException">The straightened document would have more than <see cref="OcrLimits.MaxImagePixels"/> pixels.</exception>
    public static OcrDocumentQuad Quad(Image image, OcrQuad corners, double? aspectRatio = null)
    {
        ArgumentNullException.ThrowIfNull(image);
        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        OcrDocumentQuad? q = DocumentGeometry.Create(corners, 1, width, height, aspectRatio, OcrLimits.Default, scaleToLimit: false, out string? why);
        return q ?? throw new ArgumentException(why ?? "The corners are not a usable outline.", nameof(corners));
    }

    /// <summary>Straightens the document: the pixels inside the outline are resampled to an upright rectangle of <see cref="OcrDocumentQuad.Width"/> by <see cref="OcrDocumentQuad.Height"/> pixels.</summary>
    /// <param name="image">The image the outline was found in; one frame.</param>
    /// <param name="quad">The outline.</param>
    /// <param name="cancellationToken">Cancels the resampling.</param>
    /// <returns>The document and the outline.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> or <paramref name="quad"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">The image has more than <see cref="OcrLimits.MaxImagePixels"/> pixels.</exception>
    public static OcrRectifiedDocument Rectify(Image image, OcrDocumentQuad quad, CancellationToken cancellationToken = default) =>
        Rectify(image, quad, OcrLimits.Default, cancellationToken);

    internal static OcrRectifiedDocument Rectify(Image image, OcrDocumentQuad quad, OcrLimits limits, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(quad);
        int frames = ImageGuard.Run(() => image.FrameCount);
        if (frames > 1)
        {
            throw new ArgumentException("The image has more than one frame; pass a single frame.", nameof(image));
        }

        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        if ((long)width * height > limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), limits.MaxImagePixels, (long)width * height);
        }

        if ((long)quad.Width * quad.Height > limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), limits.MaxImagePixels, (long)quad.Width * quad.Height);
        }

        return new OcrRectifiedDocument(quad, DocumentWarp.Warp(image, width, height, quad, cancellationToken));
    }

    /// <summary>Finds the outline and straightens it in one call.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options for the search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels the work.</param>
    /// <returns>The straightened document, or null when no outline was found.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="image"/> has more than one frame.</exception>
    public static OcrRectifiedDocument? FindAndRectify(Image image, OcrDocumentFindOptions? options = null, CancellationToken cancellationToken = default)
    {
        OcrDocumentQuad? quad = Find(image, options, cancellationToken);
        return quad is null ? null : Rectify(image, quad, cancellationToken);
    }
}
