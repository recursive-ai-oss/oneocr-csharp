using OneImage;
using OneOcr.Rectify;
using OneOcr.Templates;

namespace OneOcr;

public sealed partial class OcrEngine
{
    // A template read uses an outline only when it is this well supported and leaves a visible margin: an outline that is nearly the whole image
    // says the picture already is the document.
    private const double TemplateOutlineConfidence = 0.6, TemplateOutlineMaxArea = 0.9;

    /// <summary>
    /// Reads a document that lies in a larger image, such as a card or a receipt on a table. The outline of the document is found
    /// (<see cref="OcrDocuments.Find(Image, OcrDocumentFindOptions?, CancellationToken)"/>), the document is straightened, the straightened picture
    /// is read like any page, and every box, quad and confidence of the page is carried back into pixels of the original image. A box is the
    /// upright box around the projection of the element's corners, and the quad holds the corners themselves, so tilted text keeps its shape.
    /// When no outline is found the whole image is read as it is, with a note (<see cref="OcrDiagnosticCodes.DocumentNotFound"/>).
    /// </summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="Options"/>. <see cref="OcrOptions.Rectification"/> does not apply: this call always looks for an outline.</param>
    /// <param name="findOptions">Options for the outline search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The page in original pixels, with the outline and the straightened document when one was used.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException">An option is out of range, or <paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">An image limit is exceeded.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged.</exception>
    public OcrDocumentResult OcrDocument(Image image, OcrOptions? options = null, OcrDocumentFindOptions? findOptions = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        options ??= _options;
        options.Validate();
        RequireOneFrame(image);
        OcrDocumentQuad? quad = OcrDocuments.Find(image, findOptions, cancellationToken);
        if (quad is null)
        {
            OcrPage whole = Ocr(image, options, cancellationToken);
            var note = Diag.Info(OcrDiagnosticCodes.DocumentNotFound, "No document outline was found in the image, so it was read as it is.");
            return new OcrDocumentResult(null, null, whole, [note]);
        }

        return OcrDocument(image, quad, options, cancellationToken);
    }

    /// <summary>Reads the document inside an outline that was found or given: see <see cref="OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image the outline belongs to; one frame.</param>
    /// <param name="quad">The outline, from <see cref="OcrDocuments.Find(Image, OcrDocumentFindOptions?, CancellationToken)"/> or <see cref="OcrDocuments.Quad(Image, OcrQuad, double?)"/>.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The page in original pixels.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> or <paramref name="quad"/> is null.</exception>
    /// <exception cref="ArgumentException">An option is out of range, or <paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">An image limit is exceeded.</exception>
    public OcrDocumentResult OcrDocument(Image image, OcrDocumentQuad quad, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(quad);
        options ??= _options;
        options.Validate();
        RequireOneFrame(image);
        OcrRectifiedDocument rectified = OcrDocuments.Rectify(image, quad, _limits, cancellationToken);
        OcrPage read = Ocr(rectified.Image, options, cancellationToken);
        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        var note = Diag.Info(OcrDiagnosticCodes.DocumentRectified, string.Create(System.Globalization.CultureInfo.InvariantCulture, $"The page was read from the document outline found in the image (confidence {quad.Confidence:0.00}) straightened to {quad.Width} x {quad.Height} pixels."));
        OcrPage moved = PageProjection.Apply(read, quad.ToImage, width, height, [note]);
        return new OcrDocumentResult(quad, rectified, moved, [note]);
    }

    /// <summary>Like <see cref="OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="image">The image; keep it alive until the task completes.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="Options"/>.</param>
    /// <param name="findOptions">Options for the outline search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The page in original pixels.</returns>
    public Task<OcrDocumentResult> OcrDocumentAsync(Image image, OcrOptions? options = null, OcrDocumentFindOptions? findOptions = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => OcrDocument(image, options, findOptions, cancellationToken), cancellationToken);

    // A template read on the straightened document, with the results carried back into image pixels. Null when there is no confident outline (notUsed stays null),
    // or when no template matches the straightened document (notUsed says so): the caller then reads the image as it is.
    private OcrTemplateResult? ReadTemplateOnDocument(Image image, OcrTemplateSet templates, OcrOptions options, CancellationToken cancellationToken, out OcrDiagnostic? notUsed)
    {
        notUsed = null;
        OcrDocumentQuad? quad = OcrDocuments.Find(image, new OcrDocumentFindOptions { MinConfidence = TemplateOutlineConfidence, Model = options.DocumentOutlineModel, Ranker = options.DocumentRanker, ExtraModels = options.DocumentExtraModels, Mode = options.DocumentFindMode }, cancellationToken);
        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        if (quad is null || quad.AreaFraction(width, height) > TemplateOutlineMaxArea)
        {
            return null;
        }

        OcrRectifiedDocument rectified = OcrDocuments.Rectify(image, quad, _limits, cancellationToken);
        OcrTemplateResult inner = ReadTemplateIn(rectified.Image, templates, options, cancellationToken);
        if (!inner.IsMatch)
        {
            notUsed = Diag.Info(OcrDiagnosticCodes.DocumentNotUsed, "A document outline was found in the image, but no template matched the straightened document, so the image was read as it is.");
            return null;
        }

        var note = Diag.Info(OcrDiagnosticCodes.DocumentRectified, string.Create(System.Globalization.CultureInfo.InvariantCulture, $"The template was read from the document outline found in the image (confidence {quad.Confidence:0.00}) straightened to {quad.Width} x {quad.Height} pixels; boxes are in image pixels."));
        Func<OcrPoint, OcrPoint> map = quad.ToImage;
        var fields = new List<OcrRegionResult>(inner.Fields.Count);
        foreach (OcrRegionResult f in inner.Fields)
        {
            OcrReadRegion r = f.Region;
            OcrQuad mapped = new(map(r.Quad.P0), map(r.Quad.P1), map(r.Quad.P2), map(r.Quad.P3));
            var region = new OcrReadRegion(mapped, r.Name) { SingleLine = r.SingleLine, Languages = r.Languages, DropSpecks = r.DropSpecks, Margin = r.Margin };
            OcrBox? readBox = f.ReadBox is { } rb ? PageProjection.BoundsOf(rb, map) : null;
            fields.Add(new OcrRegionResult(region, PageProjection.Apply(f.Page, map, width, height, []), f.Text, f.Confidence, readBox, f.Diagnostics));
        }

        OcrPage page = PageProjection.Apply(inner.Page, map, width, height, [note]);
        return new OcrTemplateResult(inner.Template, inner.Score, inner.Scores, inner.Alignment, fields, page, [.. inner.Diagnostics, note], quad);
    }
}
