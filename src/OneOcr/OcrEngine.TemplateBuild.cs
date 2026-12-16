using System.Globalization;
using OneImage;
using OneOcr.Templates;

namespace OneOcr;

public sealed partial class OcrEngine
{
    /// <summary>
    /// Builds a template from one reference image. The reference is read once; the fields are the boxes you give (in pixels of the reference),
    /// and the printed labels that tell the layout apart and place it on another page are picked for you: lines outside every field box, read
    /// with confidence, mostly letters, and unique on the page under the same matching <see cref="ReadTemplate(Image, OcrTemplateSet, OcrOptions?, CancellationToken)"/>
    /// uses; a title-like line first, then others spread over the page (see <c>docs/spec/template-v1.md</c>, "Building a template from a reference"). The
    /// template is then read back against the reference, and the result says whether it matches and what each field reads.
    /// The reference should be straight and cropped to the document's edges (its shape is the template's aspect ratio unless you give one); it is read as it is, with no outline search.
    /// </summary>
    /// <param name="reference">The reference image; one frame.</param>
    /// <param name="fields">The fields, in pixels of the reference; at least one, names unique.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading the reference and, in the check, the fields; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The template and the report. Problems that leave a usable template (few anchors, a reference that does not match, an empty field) are diagnostics on the result unless <see cref="OcrTemplateBuildOptions.Strict"/> is set.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="reference"/>, <paramref name="fields"/> or a field is null.</exception>
    /// <exception cref="ArgumentException">There is no field, a field name repeats or lies wholly outside the image, an option is out of range, the reference has more than one frame, the set in <see cref="OcrTemplateBuildOptions.Against"/> already has a template of this type and name, or, with <see cref="OcrTemplateBuildOptions.Strict"/>, the build raised a warning.</exception>
    /// <exception cref="OcrLimitException">There are more fields than <see cref="OcrLimits.MaxTemplateFields"/>, a name is longer than <see cref="OcrLimits.MaxTemplateTextLength"/>, <see cref="OcrTemplateBuildOptions.MaxAnchors"/> is above <see cref="OcrLimits.MaxTemplateAnchors"/> (all checked before the reference is read), or an image limit is exceeded.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged.</exception>
    public OcrTemplateBuildResult BuildTemplate(Image reference, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(fields);
        options ??= new OcrTemplateBuildOptions();
        options.Validate(_limits);
        ocrOptions ??= _options;
        ocrOptions.Validate();
        RequireOneFrame(reference);
        var list = new List<OcrReferenceField>();
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (OcrReferenceField f in fields)
        {
            ArgumentNullException.ThrowIfNull(f, nameof(fields));
            if (list.Count >= _limits.MaxTemplateFields)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxTemplateFields), _limits.MaxTemplateFields, list.Count + 1L);
            }

            if (f.Name.Length > _limits.MaxTemplateTextLength)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxTemplateTextLength), _limits.MaxTemplateTextLength, f.Name.Length);
            }

            if (!names.Add(f.Name))
            {
                throw new ArgumentException($"The field name '{f.Name}' is used twice.", nameof(fields));
            }

            list.Add(f);
        }

        if (list.Count == 0)
        {
            throw new ArgumentException("A template needs at least one field.", nameof(fields));
        }

        if (options.DocumentType.Length > _limits.MaxTemplateTextLength || options.Name.Length > _limits.MaxTemplateTextLength)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxTemplateTextLength), _limits.MaxTemplateTextLength, Math.Max(options.DocumentType.Length, options.Name.Length));
        }

        OcrPage page = Ocr(reference, ocrOptions, cancellationToken);
        return BuildFrom(reference, page, list, options, ocrOptions, cancellationToken);
    }

    /// <summary>Like <see cref="BuildTemplate(Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>, decoding an image file. A resolution the file declares is used unless <paramref name="ocrOptions"/> sets one.</summary>
    /// <param name="path">The reference image file.</param>
    /// <param name="fields">The fields, in pixels of the reference.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The template and the report.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null (and as for the <see cref="Image"/> overload).</exception>
    /// <exception cref="OcrFormatException">The data is damaged or in a format the image library does not read.</exception>
    /// <exception cref="IOException">The file cannot be read.</exception>
    public OcrTemplateBuildResult BuildTemplate(string path, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(path);
        ocrOptions ??= _options;
        ocrOptions.Validate();
        (double, double)? declared = null;
        if (ocrOptions.Dpi is null)
        {
            using FileStream file = File.OpenRead(path);
            declared = ImageDensity.TryReadPair(ReadPrefix(file));
        }

        Image image = ImageGuard.Run(() => Image.Load(path, ImageGuard.LoadOptionsFor(_limits), cancellationToken));
        return BuildTemplate(image, fields, options, ocrOptions.WithDeclaredDpi(declared), cancellationToken);
    }

    /// <summary>Like <see cref="BuildTemplate(Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>, decoding image bytes. A resolution the data declares is used unless <paramref name="ocrOptions"/> sets one.</summary>
    /// <param name="data">The encoded reference image.</param>
    /// <param name="fields">The fields, in pixels of the reference.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The template and the report.</returns>
    /// <exception cref="OcrFormatException">The data is damaged or in a format the image library does not read.</exception>
    public OcrTemplateBuildResult BuildTemplate(ReadOnlyMemory<byte> data, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default)
    {
        ocrOptions ??= _options;
        ocrOptions.Validate();
        (double, double)? declared = ocrOptions.Dpi is null ? ImageDensity.TryReadPair(data.Span) : null;
        Image image = ImageGuard.Run(() => Image.Load(data, ImageGuard.LoadOptionsFor(_limits), cancellationToken));
        return BuildTemplate(image, fields, options, ocrOptions.WithDeclaredDpi(declared), cancellationToken);
    }

    /// <summary>Like <see cref="BuildTemplate(Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same result.</summary>
    /// <param name="reference">The reference image; keep it alive until the task completes.</param>
    /// <param name="fields">The fields, in pixels of the reference.</param>
    /// <param name="options">What the template is called and how anchors are chosen; null for the defaults.</param>
    /// <param name="ocrOptions">Options for reading; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The template and the report.</returns>
    public Task<OcrTemplateBuildResult> BuildTemplateAsync(Image reference, IEnumerable<OcrReferenceField> fields, OcrTemplateBuildOptions? options = null, OcrOptions? ocrOptions = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => BuildTemplate(reference, fields, options, ocrOptions, cancellationToken), cancellationToken);

    private OcrTemplateBuildResult BuildFrom(
        Image reference, OcrPage page, List<OcrReferenceField> fields, OcrTemplateBuildOptions options, OcrOptions ocrOptions, CancellationToken cancellationToken)
    {
        double width = page.Width, height = page.Height;
        double aspect = options.AspectRatio ?? (width / height);
        var notes = new List<OcrDiagnostic>();

        // Field boxes in the template's page-relative frame; a box that reaches past the edge is cut to it.
        var templateFields = new List<OcrTemplateField>(fields.Count);
        foreach (OcrReferenceField f in fields)
        {
            OcrBox b = f.Bounds;
            double l = Math.Clamp(b.Left / width, 0, 1), t = Math.Clamp(b.Top / height, 0, 1), r = Math.Clamp(b.Right / width, 0, 1), bo = Math.Clamp(b.Bottom / height, 0, 1);
            if (!(l < r && t < bo))
            {
                throw new ArgumentException($"The field '{f.Name}' lies outside the {width:0} x {height:0} reference image.", nameof(fields));
            }

            if (l != b.Left / width || t != b.Top / height || r != b.Right / width || bo != b.Bottom / height)
            {
                notes.Add(Diag.Info(OcrDiagnosticCodes.TemplateFieldOverText, string.Create(CultureInfo.InvariantCulture, $"The field '{f.Name}' reaches beyond the reference image; the template keeps the part inside.")));
            }

            templateFields.Add(new OcrTemplateField(f.Name, new OcrBox(l, t, r, bo)) { SingleLine = f.SingleLine, Margin = f.Margin, Languages = f.Languages });
        }

        TemplateBuilder.Choice choice = TemplateBuilder.Choose(page, [.. fields.Select(f => f.Bounds)], options, aspect, _limits.MaxTemplateTextLength, options.EffectiveMaxAnchors(_limits));
        foreach (string label in choice.Straddled.Distinct(StringComparer.Ordinal))
        {
            notes.Add(Diag.Info(OcrDiagnosticCodes.TemplateFieldOverText, $"A field box cuts through the printed text '{label}'. The field will read part of it, and the text is not used as an anchor."));
        }

        var anchors = new List<OcrTemplateAnchor>(choice.Anchors.Count);
        var report = new List<OcrTemplateBuildAnchor>(choice.Anchors.Count);
        foreach (TemplateBuilder.Chosen c in choice.Anchors)
        {
            OcrBox b = c.Text.Box;
            double l = Math.Clamp(b.Left / width, 0, 1), t = Math.Clamp(b.Top / height, 0, 1), r = Math.Clamp(b.Right / width, 0, 1), bo = Math.Clamp(b.Bottom / height, 0, 1);
            if (!(l < r && t < bo))
            {
                continue;
            }

            double weight = c.IsTitle ? 3 : 1;
            anchors.Add(new OcrTemplateAnchor(c.Text.Value, new OcrBox(l, t, r, bo)) { Weight = weight });
            report.Add(new OcrTemplateBuildAnchor(c.Text.Value, b, c.Text.Confidence, weight, c.IsTitle));
        }

        if (anchors.Count < options.MinAnchors)
        {
            notes.Add(Diag.Warn(OcrDiagnosticCodes.TemplateFewAnchors, string.Create(CultureInfo.InvariantCulture, $"Only {anchors.Count} printed text(s) qualify as anchors on the reference ({choice.EligibleCount} passed the checks before the spread), fewer than the {options.MinAnchors} wanted. The template may not place itself well on a shifted or scaled page.")));
        }
        else if (anchors.Count < 2 || choice.SpreadIsPoor)
        {
            notes.Add(Diag.Warn(OcrDiagnosticCodes.TemplateFewAnchors, "The anchors are too few or too close together to tell the page's scale and turn; the template can only be placed by shift."));
        }

        var template = new OcrTemplate(options.DocumentType, options.Name, templateFields, anchors, aspect);
        OcrTemplateBuildCheck? check = null;
        if (options.SelfCheck)
        {
            OcrTemplateSet set = options.Against is { } existing ? existing.With(template) : new OcrTemplateSet([template]);
            CheckTemplateLimits(set);
            OcrTemplateResult read = ReadTemplateIn(reference, set, ocrOptions, cancellationToken, page);
            bool ours = ReferenceEquals(read.Template, template);
            double score = read.Scores.FirstOrDefault(s => s.DocumentType == template.DocumentType && s.Name == template.Name)?.Score ?? 0;
            var readFields = new List<OcrTemplateBuildField>();
            if (ours)
            {
                foreach (OcrReferenceField f in fields)
                {
                    OcrRegionResult? r = read.Field(f.Name);
                    string text = r?.Text ?? "";
                    readFields.Add(new OcrTemplateBuildField(f.Name, f.Bounds, text, r?.Confidence ?? 0));
                    if (text.Trim().Length == 0)
                    {
                        notes.Add(Diag.Warn(OcrDiagnosticCodes.TemplateFieldEmpty, $"The field '{f.Name}' read nothing on the reference image. Check its box."));
                    }
                }
            }
            else
            {
                string why = read.Template is null
                    ? string.Create(CultureInfo.InvariantCulture, $"it scored {score:0.00}, under the set's minimum {set.MinScore:0.##}")
                    : $"the template '{read.DocumentType}/{read.TemplateName}' of the set matched it better";
                notes.Add(Diag.Warn(OcrDiagnosticCodes.TemplateCheckFailed, $"The reference image does not match the new template: {why}."));
            }

            check = new OcrTemplateBuildCheck(ours, score, readFields);
        }

        if (options.Strict && notes.Any(n => n.Severity >= OcrDiagnosticSeverity.Warning))
        {
            throw new ArgumentException("The template could not be built reliably: " + string.Join(" ", notes.Where(n => n.Severity >= OcrDiagnosticSeverity.Warning).Select(n => n.Message)), nameof(options));
        }

        return new OcrTemplateBuildResult(template, report, check, page, notes, options.Against);
    }
}
