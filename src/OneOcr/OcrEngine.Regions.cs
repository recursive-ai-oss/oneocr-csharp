using OneImage;
using OneOcr.Regions;
using OneOcr.Templates;

namespace OneOcr;

public sealed partial class OcrEngine
{
    /// <summary>
    /// Reads parts of an image, each on its own. Every region is cut out, read by the page reader exactly as <see cref="Ocr(Image, OcrOptions?, CancellationToken)"/>
    /// reads an image of that size (so orientation, deskew and everything else in <paramref name="options"/> apply to the part), and
    /// the words, lines and boxes are carried back into the pixels of <paramref name="image"/>. An upright rectangle is read by cropping
    /// the image, so its text is the text of the crop read alone; a turned region is first resampled to upright with bilinear
    /// interpolation (bit-identical on every platform). Regions may overlap and may repeat; results come back in the order given.
    /// </summary>
    /// <param name="image">The image; one frame.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options applied to every region; null for the engine's <see cref="Options"/>. A region's own hints override <see cref="OcrOptions.Languages"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>One result per region, in order; empty for no regions. A region that reaches beyond the image is read where it lies inside it, a region wholly outside gives an empty result, and a note on the result says so; neither throws.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/>, <paramref name="regions"/> or a region is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range, or <paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">There are more regions than <see cref="OcrLimits.MaxRegionsPerCall"/>, or a region would be larger than <see cref="OcrLimits.MaxImagePixels"/> once cut out. Both are checked before any pixel is copied.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged.</exception>
    public IReadOnlyList<OcrRegionResult> OcrRegions(Image image, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(regions);
        options ??= _options;
        options.Validate();
        RequireOneFrame(image);
        var list = new List<OcrReadRegion>();
        foreach (OcrReadRegion region in regions)
        {
            ArgumentNullException.ThrowIfNull(region, nameof(regions));
            if (list.Count >= _limits.MaxRegionsPerCall)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxRegionsPerCall), _limits.MaxRegionsPerCall, list.Count + 1L);
            }

            list.Add(region);
        }

        int width = ImageGuard.Run(() => image.Width), height = ImageGuard.Run(() => image.Height);
        // Every region's cut-out size is known from its corners: check them all before the first pixel is copied.
        foreach (OcrReadRegion region in list)
        {
            RegionCut.Plan(region, width, height, _limits);
        }

        var results = new List<OcrRegionResult>(list.Count);
        foreach (OcrReadRegion region in list)
        {
            cancellationToken.ThrowIfCancellationRequested();
            results.Add(ReadRegion(image, width, height, region, options, cancellationToken));
        }

        return results;
    }

    /// <summary>Like <see cref="OcrRegions(Image, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same results.</summary>
    /// <param name="image">The image; keep it alive until the task completes.</param>
    /// <param name="regions">The parts to read, in image pixels.</param>
    /// <param name="options">Options applied to every region; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>One result per region, in order.</returns>
    public Task<IReadOnlyList<OcrRegionResult>> OcrRegionsAsync(Image image, IEnumerable<OcrReadRegion> regions, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => OcrRegions(image, regions, options, cancellationToken), cancellationToken);

    private OcrRegionResult ReadRegion(Image image, int width, int height, OcrReadRegion region, OcrOptions options, CancellationToken cancellationToken)
    {
        RegionCut cut = RegionCut.Plan(region, width, height, _limits);
        var notes = new List<OcrDiagnostic>();
        if (cut.IsOutside)
        {
            notes.Add(Diag.Warn(OcrDiagnosticCodes.RegionOutside, $"The region{Named(region)} lies outside the {width} x {height} image, so nothing was read."));
            OcrPage empty = new(0, width, height, options.Dpi ?? 72, [], diagnostics: notes);
            return new OcrRegionResult(region, empty, "", 0, null, notes);
        }

        if (cut.IsClipped)
        {
            notes.Add(Diag.Info(OcrDiagnosticCodes.RegionClipped, $"The region{Named(region)} reaches beyond the {width} x {height} image; the part inside was read."));
        }

        Image crop = cut.Crop(image, cancellationToken);
        OcrOptions use = region is { Languages: null, DropSpecks: false } ? options : options.WithHints(region.Languages ?? options.Languages, region.DropSpecks);
        OcrPage read = Ocr(crop, use, cancellationToken);
        OcrPage moved = PageTransform.Apply(read, cut.CropToImage, width, height, []);
        string text = region.SingleLine ? OneLine(moved) : moved.ToText();
        return new OcrRegionResult(region, moved, text, MeanConfidence(moved), cut.ReadBox, notes);
    }

    // The words of the part across it, in the direction its lines read (a right-to-left line makes the whole part right to left), joined with spaces.
    private static string OneLine(OcrPage page)
    {
        bool rtl = page.Blocks.SelectMany(b => b.Lines).Any(l => l.IsRightToLeft);
        IEnumerable<OcrWord> words = page.Words.Where(w => w.Text.Length > 0);
        double Centre(OcrWord w) => (w.Box.Left + w.Box.Right) / 2;
        return string.Join(' ', (rtl ? words.OrderByDescending(Centre) : words.OrderBy(Centre)).Select(w => w.Text));
    }

    private static string Named(OcrReadRegion region) => region.Name is null ? "" : $" '{region.Name}'";

    private static float MeanConfidence(OcrPage page)
    {
        double sum = 0, weight = 0;
        foreach (OcrWord w in page.Words)
        {
            sum += w.Confidence * w.Text.Length;
            weight += w.Text.Length;
        }

        return weight == 0 ? 0 : (float)(sum / weight);
    }

    /// <summary>
    /// Reads a page against a set of templates: the page is read once, every template is scored on how well its anchors (printed labels, with
    /// small tolerance for misreads) are found where it expects them, the best template at or above <see cref="OcrTemplateSet.MinScore"/> is
    /// picked, its frame is placed on the image from the anchors that were found (shift, scale and a small turn), and each of its fields is read
    /// through <see cref="OcrRegions(Image, IEnumerable{OcrReadRegion}, OcrOptions?, CancellationToken)"/>. When no template reaches the minimum
    /// nothing is read from fields and the result has no template: the library never guesses.
    /// </summary>
    /// <param name="image">The page image; one frame.</param>
    /// <param name="templates">The templates, one or more per document type.</param>
    /// <param name="options">Options for the page read and every field; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines.</param>
    /// <returns>The match and, when there is one, the fields' results.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> or <paramref name="templates"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range, or <paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">The set has more templates, a template more fields or anchors, than the <see cref="Limits"/> allow (checked before the page is read), or an image limit is exceeded.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged.</exception>
    public OcrTemplateResult ReadTemplate(Image image, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(templates);
        options ??= _options;
        options.Validate();
        RequireOneFrame(image);
        CheckTemplateLimits(templates);
        if (options.Rectification == OcrDocumentRectification.Auto)
        {
            OcrTemplateResult? onDocument = ReadTemplateOnDocument(image, templates, options, cancellationToken, out OcrDiagnostic? notUsed);
            OcrTemplateResult asIs = ReadTemplateIn(image, templates, options, cancellationToken);
            if (onDocument is null)
            {
                return notUsed is null ? asIs : asIs.WithNote(notUsed);
            }

            // A false outline (a part of a document that already fills the frame) must never cost anything: both reads are scored by their anchors
            // and the straightened one is kept only when it fits the template at least a little better than the image as it is.
            if (asIs.IsMatch && asIs.Score > onDocument.Score - RectifiedScoreMargin)
            {
                return asIs.WithNote(Diag.Info(OcrDiagnosticCodes.DocumentNotUsed, "A document outline was found in the image, but the image as it is fits the template as well as the straightened document, so it was read as it is."));
            }

            return onDocument;
        }

        return ReadTemplateIn(image, templates, options, cancellationToken);
    }

    // How much better (anchor score) the straightened read must be than the image as it is.
    private const double RectifiedScoreMargin = 0.02;

    // The template read on an image as it is: the page is read once, the best template is placed by its anchors and its fields are read.
    private OcrTemplateResult ReadTemplateIn(Image image, OcrTemplateSet templates, OcrOptions options, CancellationToken cancellationToken, OcrPage? alreadyRead = null)
    {
        OcrPage page = alreadyRead ?? Ocr(image, options, cancellationToken);
        TemplateMatch match = TemplateMatcher.Match(page, templates, page.Width, page.Height);
        var ordered = match.Fits.OrderByDescending(f => f.Score).ThenBy(f => f.Index).ToList();
        var scores = ordered.Select(f => new OcrTemplateScore(f.Template.DocumentType, f.Template.Name, f.Score, f.AnchorsFound, f.Template.Anchors.Count)).ToList();
        var notes = new List<OcrDiagnostic>();
        if (match.Truncated)
        {
            notes.Add(Diag.Warn(OcrDiagnosticCodes.AnchorSearchTruncated, "The page has so much text that the anchor search stopped at its work bound; anchors it had not reached count as not found."));
        }

        if (ordered.Count == 0 || ordered[0].Score < templates.MinScore)
        {
            double best = ordered.Count == 0 ? 0 : ordered[0].Score;
            notes.Add(Diag.Info(OcrDiagnosticCodes.TemplateNotMatched, string.Create(System.Globalization.CultureInfo.InvariantCulture, $"No template reached the minimum score {templates.MinScore:0.##} (the best was {best:0.##}), so no field was read.")));
            return new OcrTemplateResult(null, best, scores, null, [], page, notes);
        }

        TemplateFit chosen = ordered[0];
        if (ordered.Count > 1 && ordered[1].Score >= templates.MinScore && chosen.Score - ordered[1].Score < 0.05
            && !string.Equals(ordered[1].Template.DocumentType, chosen.Template.DocumentType, StringComparison.Ordinal))
        {
            notes.Add(Diag.Warn(OcrDiagnosticCodes.TemplateAmbiguous, $"'{ordered[1].Template.DocumentType}/{ordered[1].Template.Name}' scored almost the same as the template picked, '{chosen.Template.DocumentType}/{chosen.Template.Name}'."));
        }

        // The field boxes drawn on the frame, moved by the placement the anchors gave.
        Affine frameToPixels = chosen.FrameToPixels;
        var regions = new List<OcrReadRegion>(chosen.Template.Fields.Count);
        foreach (OcrTemplateField f in chosen.Template.Fields)
        {
            OcrBox b = f.Box;
            OcrPoint Corner(double u, double v) => frameToPixels.Apply(new OcrPoint(u * chosen.FrameWidth, v));
            var quad = new OcrQuad(Corner(b.Left, b.Top), Corner(b.Right, b.Top), Corner(b.Right, b.Bottom), Corner(b.Left, b.Bottom));
            double heightPixels = Math.Sqrt(Math.Pow(quad.P3.X - quad.P0.X, 2) + Math.Pow(quad.P3.Y - quad.P0.Y, 2));
            regions.Add(new OcrReadRegion(quad, f.Name) { SingleLine = f.SingleLine, Languages = f.Languages, DropSpecks = true, Margin = Math.Min(1024, f.Margin * heightPixels) });
        }

        IReadOnlyList<OcrRegionResult> fields = OcrRegions(image, regions, options, cancellationToken);
        var alignment = frameToPixels.After(new Affine(chosen.FrameWidth, 0, 0, 1, 0, 0));
        return new OcrTemplateResult(chosen.Template, chosen.Score, scores, new OcrMatrix(alignment.A, alignment.B, alignment.C, alignment.D, alignment.E, alignment.F), fields, page, notes);
    }

    /// <summary>Like <see cref="ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="image">The page image; keep it alive until the task completes.</param>
    /// <param name="templates">The templates.</param>
    /// <param name="options">Options for the page read and every field; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between regions and lines; the task then ends as cancelled.</param>
    /// <returns>The match and its fields.</returns>
    public Task<OcrTemplateResult> ReadTemplateAsync(Image image, OcrTemplateSet templates, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => ReadTemplate(image, templates, options, cancellationToken), cancellationToken);

    private void CheckTemplateLimits(OcrTemplateSet set)
    {
        if (set.Templates.Count > _limits.MaxTemplatesPerSet)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxTemplatesPerSet), _limits.MaxTemplatesPerSet, set.Templates.Count);
        }

        foreach (OcrTemplate t in set.Templates)
        {
            if (t.Fields.Count > _limits.MaxTemplateFields)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxTemplateFields), _limits.MaxTemplateFields, t.Fields.Count);
            }

            if (t.Anchors.Count > _limits.MaxTemplateAnchors)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxTemplateAnchors), _limits.MaxTemplateAnchors, t.Anchors.Count);
            }
        }
    }
}
