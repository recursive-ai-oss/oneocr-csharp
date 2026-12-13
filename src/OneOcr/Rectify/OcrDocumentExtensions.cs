using OneImage;

namespace OneOcr;

/// <summary>
/// Finding, straightening and reading a document that lies in a larger image, as extension methods on images. The overloads without an
/// engine use <see cref="OcrEngine.Default"/> where they read text; finding and straightening need no engine.
/// </summary>
public static class OcrDocumentExtensions
{
    /// <summary>Finds the outline of a document in the image. See <see cref="OcrDocuments.Find(Image, OcrDocumentFindOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options for the search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels the search.</param>
    /// <returns>The outline, or null when none is confident enough.</returns>
    public static OcrDocumentQuad? FindDocument(this Image image, OcrDocumentFindOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrDocuments.Find(image, options, cancellationToken);

    /// <summary>Finds the outline of a document and straightens it. See <see cref="OcrDocuments.FindAndRectify(Image, OcrDocumentFindOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options for the search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels the work.</param>
    /// <returns>The straightened document, or null when no outline is confident enough.</returns>
    public static OcrRectifiedDocument? RectifyDocument(this Image image, OcrDocumentFindOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrDocuments.FindAndRectify(image, options, cancellationToken);

    /// <summary>Reads a document that lies in the image with <see cref="OcrEngine.Default"/>. See <see cref="OcrEngine.OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="findOptions">Options for the outline search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The page in pixels of <paramref name="image"/>.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static OcrDocumentResult OcrDocument(this Image image, OcrOptions? options = null, OcrDocumentFindOptions? findOptions = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.OcrDocument(image, options, findOptions, cancellationToken);

    /// <summary>Reads a document that lies in the image with the given engine. See <see cref="OcrEngine.OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="findOptions">Options for the outline search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The page in pixels of <paramref name="image"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static OcrDocumentResult OcrDocument(this Image image, OcrEngine engine, OcrOptions? options = null, OcrDocumentFindOptions? findOptions = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.OcrDocument(image, options, findOptions, cancellationToken);
    }

    /// <summary>Like <see cref="OcrDocument(Image, OcrOptions?, OcrDocumentFindOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="image">The image; keep it alive until the task completes.</param>
    /// <param name="options">Options for the page read; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="findOptions">Options for the outline search; null for the defaults.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The page in pixels of <paramref name="image"/>.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static Task<OcrDocumentResult> OcrDocumentAsync(this Image image, OcrOptions? options = null, OcrDocumentFindOptions? findOptions = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.OcrDocumentAsync(image, options, findOptions, cancellationToken);
}
