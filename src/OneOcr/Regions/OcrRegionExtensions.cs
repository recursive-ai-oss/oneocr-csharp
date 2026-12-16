using OneImage;

namespace OneOcr;

/// <summary>
/// Reading parts of an image and reading a page against templates, as extension methods on images. The overloads without an engine use
/// <see cref="OcrEngine.Default"/>; each has an <c>Async</c> twin that runs the same code on a thread-pool thread.
/// </summary>
public static class OcrRegionExtensions
{
    /// <summary>Reads parts of the image with <see cref="OcrEngine.Default"/>. See <see cref="OcrEngine.OcrRegions(Image, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options for every region; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>One result per region, in order, with boxes in image pixels.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static IReadOnlyList<OcrRegionResult> OcrRegions(this Image image, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.OcrRegions(image, regions, options, cancellationToken);

    /// <summary>Reads parts of the image with the given engine. See <see cref="OcrEngine.OcrRegions(Image, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options for every region; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>One result per region, in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static IReadOnlyList<OcrRegionResult> OcrRegions(this Image image, OcrEngine engine, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.OcrRegions(image, regions, options, cancellationToken);
    }

    /// <summary>Like <see cref="OcrRegions(Image, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same results.</summary>
    /// <param name="image">The image; keep it alive until the task completes.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options for every region; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>One result per region, in order.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static Task<IReadOnlyList<OcrRegionResult>> OcrRegionsAsync(this Image image, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.OcrRegionsAsync(image, regions, options, cancellationToken);

    /// <summary>Like <see cref="OcrRegions(Image, OcrEngine, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same results.</summary>
    /// <param name="image">The image; keep it alive until the task completes.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options for every region; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>One result per region, in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static Task<IReadOnlyList<OcrRegionResult>> OcrRegionsAsync(this Image image, OcrEngine engine, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.OcrRegionsAsync(image, regions, options, cancellationToken);
    }

    /// <summary>Reads the page against a set of templates with <see cref="OcrEngine.Default"/>. See <see cref="OcrEngine.ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The page image; one frame.</param>
    /// <param name="templates">The templates.</param>
    /// <param name="options">Options for the page and every field; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>The match and its fields.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static OcrTemplateResult ReadTemplate(this Image image, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.ReadTemplate(image, templates, options, cancellationToken);

    /// <summary>Reads the page against a set of templates with the given engine. See <see cref="OcrEngine.ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="image">The page image; one frame.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="templates">The templates.</param>
    /// <param name="options">Options for the page and every field; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>The match and its fields.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static OcrTemplateResult ReadTemplate(this Image image, OcrEngine engine, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.ReadTemplate(image, templates, options, cancellationToken);
    }

    /// <summary>Like <see cref="ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="image">The page image; keep it alive until the task completes.</param>
    /// <param name="templates">The templates.</param>
    /// <param name="options">Options for the page and every field; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>The match and its fields.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static Task<OcrTemplateResult> ReadTemplateAsync(this Image image, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.ReadTemplateAsync(image, templates, options, cancellationToken);

    /// <summary>Like <see cref="ReadTemplate(Image, OcrEngine, OcrTemplateSet, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="image">The page image; keep it alive until the task completes.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="templates">The templates.</param>
    /// <param name="options">Options for the page and every field; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>The match and its fields.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static Task<OcrTemplateResult> ReadTemplateAsync(this Image image, OcrEngine engine, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.ReadTemplateAsync(image, templates, options, cancellationToken);
    }

    /// <summary>Builds a template from this reference image with <see cref="OcrEngine.Default"/>. See <see cref="OcrEngine.BuildTemplate(Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="reference">The reference image; one frame, straight and cropped to the document.</param>
    /// <param name="fields">The fields, in pixels of the reference.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The template and the build report.</returns>
    /// <exception cref="InvalidOperationException">No default engine is configured.</exception>
    public static OcrTemplateBuildResult BuildTemplate(this Image reference, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default) =>
        OcrEngine.Default.BuildTemplate(reference, fields, options, ocrOptions, cancellationToken);

    /// <summary>Builds a template from this reference image with the given engine. See <see cref="OcrEngine.BuildTemplate(Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>.</summary>
    /// <param name="reference">The reference image; one frame, straight and cropped to the document.</param>
    /// <param name="engine">The engine to use.</param>
    /// <param name="fields">The fields, in pixels of the reference.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading; null for the engine's <see cref="OcrEngine.Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The template and the build report.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    public static OcrTemplateBuildResult BuildTemplate(this Image reference, OcrEngine engine, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(engine);
        return engine.BuildTemplate(reference, fields, options, ocrOptions, cancellationToken);
    }
}
