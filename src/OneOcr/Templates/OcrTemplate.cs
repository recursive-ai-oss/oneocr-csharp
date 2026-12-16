using System.Globalization;

namespace OneOcr;

/// <summary>
/// One field of a template: a named part of the page, given as a box in page-relative coordinates (0 to 1 of the page's width and
/// height, top-left origin, y down), so the same template works at any resolution.
/// </summary>
public sealed class OcrTemplateField
{
    /// <summary>Creates a field.</summary>
    /// <param name="name">The field's name, unique within its template; not empty.</param>
    /// <param name="box">The box in page-relative coordinates: 0 ≤ left &lt; right ≤ 1 and 0 ≤ top &lt; bottom ≤ 1.</param>
    /// <exception cref="ArgumentException">The name is empty, or the box is outside the page or empty.</exception>
    public OcrTemplateField(string name, OcrBox box)
    {
        Name = TemplateChecks.Name(name, nameof(name));
        Box = TemplateChecks.RelativeBox(box, nameof(box));
    }

    /// <summary>The field's name.</summary>
    public string Name { get; }

    /// <summary>The box in page-relative coordinates.</summary>
    public OcrBox Box { get; }

    /// <summary>Join everything read in the field into one line (see <see cref="OcrReadRegion.SingleLine"/>). Default false.</summary>
    public bool SingleLine { get; init; }

    /// <summary>
    /// A blank margin read around the field, as a fraction of the field's height (see <see cref="OcrReadRegion.Margin"/>). Default 0.5; 0 reads the field exactly as cut.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, not finite, or above 4.</exception>
    public double Margin
    {
        get;
        init => field = double.IsFinite(value) && value >= 0 && value <= 4 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Margin must be between 0 and 4.");
    } = 0.5;

    /// <summary>Languages for the field (see <see cref="OcrOptions.Languages"/>); null to use the call's options.</summary>
    public IReadOnlyList<string>? Languages { get; init; }
}

/// <summary>
/// Fixed text that tells a document type or layout apart and pins the template to the page: a caption, a heading or a printed label.
/// With a <see cref="Box"/> the anchor also fixes where the template sits on a page that is shifted, scaled or turned a little.
/// </summary>
public sealed class OcrTemplateAnchor
{
    /// <summary>Creates an anchor.</summary>
    /// <param name="text">The printed text, one line of it; compared without case, spaces and punctuation, and with a small tolerance for misread letters. Not empty.</param>
    /// <param name="box">Where the text sits, in page-relative coordinates; null when only its presence matters (such an anchor scores a template but does not align it).</param>
    /// <exception cref="ArgumentException">The text holds no letters or digits, or the box is outside the page or empty.</exception>
    public OcrTemplateAnchor(string text, OcrBox? box = null)
    {
        Text = TemplateChecks.Name(text, nameof(text));
        if (TemplateText.Normalize(text).Length == 0)
        {
            throw new ArgumentException("An anchor needs at least one letter or digit.", nameof(text));
        }

        Box = box is { } b ? TemplateChecks.RelativeBox(b, nameof(box)) : null;
    }

    /// <summary>The printed text.</summary>
    public string Text { get; }

    /// <summary>Where the text sits in page-relative coordinates, or null.</summary>
    public OcrBox? Box { get; }

    /// <summary>How much this anchor counts towards the template's score, relative to the others. Positive and finite. Default 1.</summary>
    public double Weight
    {
        get;
        init => field = double.IsFinite(value) && value > 0 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Weight must be positive and finite.");
    } = 1;
}

/// <summary>
/// A named set of fields for one kind of page: <see cref="DocumentType"/> says what the page is (several templates may share a type, such
/// as the two faces of a card or the layouts of different issuers), <see cref="Name"/> says which layout. Immutable.
/// </summary>
public sealed class OcrTemplate
{
    /// <summary>Creates a template.</summary>
    /// <param name="documentType">What the page is, for example <c>"id-card"</c>; not empty.</param>
    /// <param name="name">Which layout of that type, unique within its type; not empty.</param>
    /// <param name="fields">The fields to read; at least one, names unique.</param>
    /// <param name="anchors">The fixed texts that identify the layout; null or empty to match on <paramref name="aspectRatio"/> alone.</param>
    /// <param name="aspectRatio">The page's width divided by its height as the template was drawn, or null. It also sets the frame the field boxes are drawn in, so give it when the template is drawn on a page that may be photographed with margins.</param>
    /// <param name="aspectTolerance">How far a page's aspect ratio may differ from <paramref name="aspectRatio"/> before the score drops, as a fraction (0.1 is 10 %).</param>
    /// <exception cref="ArgumentException">A name is empty, field names repeat, there are no fields, or the aspect ratio is not positive and finite.</exception>
    public OcrTemplate(
        string documentType, string name, IEnumerable<OcrTemplateField> fields, IEnumerable<OcrTemplateAnchor>? anchors = null, double? aspectRatio = null, double aspectTolerance = 0.1)
    {
        ArgumentNullException.ThrowIfNull(fields);
        DocumentType = TemplateChecks.Name(documentType, nameof(documentType));
        Name = TemplateChecks.Name(name, nameof(name));
        OcrTemplateField[] fieldList = [.. fields];
        if (fieldList.Length == 0 || fieldList.Any(f => f is null))
        {
            throw new ArgumentException("A template needs at least one field.", nameof(fields));
        }

        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (OcrTemplateField f in fieldList)
        {
            if (!seen.Add(f.Name))
            {
                throw new ArgumentException($"The field name '{f.Name}' is used twice.", nameof(fields));
            }
        }

        OcrTemplateAnchor[] anchorList = anchors is null ? [] : [.. anchors];
        if (anchorList.Any(a => a is null))
        {
            throw new ArgumentException("An anchor is null.", nameof(anchors));
        }

        if (aspectRatio is { } ratio && !(double.IsFinite(ratio) && ratio > 0))
        {
            throw new ArgumentException("The aspect ratio must be positive and finite.", nameof(aspectRatio));
        }

        if (!(double.IsFinite(aspectTolerance) && aspectTolerance > 0 && aspectTolerance <= 10))
        {
            throw new ArgumentException("The aspect tolerance must be above 0 and at most 10.", nameof(aspectTolerance));
        }

        Fields = fieldList;
        Anchors = anchorList;
        AspectRatio = aspectRatio;
        AspectTolerance = aspectTolerance;
    }

    /// <summary>What the page is.</summary>
    public string DocumentType { get; }

    /// <summary>Which layout of the type.</summary>
    public string Name { get; }

    /// <summary>The fields, in the order they are read and returned.</summary>
    public IReadOnlyList<OcrTemplateField> Fields { get; }

    /// <summary>The identifying texts.</summary>
    public IReadOnlyList<OcrTemplateAnchor> Anchors { get; }

    /// <summary>Width divided by height of the page as drawn, or null.</summary>
    public double? AspectRatio { get; }

    /// <summary>The tolerated relative difference of the aspect ratio.</summary>
    public double AspectTolerance { get; }
}

/// <summary>Several templates, any number per document type, and the score a match must reach. Immutable.</summary>
public sealed class OcrTemplateSet
{
    /// <summary>The score a template must reach to be picked, unless the set says otherwise.</summary>
    public const double DefaultMinScore = 0.6;

    /// <summary>Creates a set.</summary>
    /// <param name="templates">The templates; (document type, name) pairs must be unique.</param>
    /// <param name="minScore">The lowest score, above 0 and at most 1, with which a template is picked; a page whose best template scores less matches none.</param>
    /// <exception cref="ArgumentException">A pair of document type and name repeats, or <paramref name="minScore"/> is out of range.</exception>
    public OcrTemplateSet(IEnumerable<OcrTemplate> templates, double minScore = DefaultMinScore)
    {
        ArgumentNullException.ThrowIfNull(templates);
        OcrTemplate[] list = [.. templates];
        var seen = new HashSet<(string, string)>();
        foreach (OcrTemplate t in list)
        {
            ArgumentNullException.ThrowIfNull(t, nameof(templates));
            if (!seen.Add((t.DocumentType, t.Name)))
            {
                throw new ArgumentException($"The template '{t.DocumentType}/{t.Name}' is in the set twice.", nameof(templates));
            }
        }

        if (!(double.IsFinite(minScore) && minScore > 0 && minScore <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minScore), minScore, "The minimum score must be above 0 and at most 1.");
        }

        Templates = list;
        MinScore = minScore;
    }

    /// <summary>The templates, in the order given.</summary>
    public IReadOnlyList<OcrTemplate> Templates { get; }

    /// <summary>The lowest score with which a template is picked.</summary>
    public double MinScore { get; }

    /// <summary>The set with one more template at the end.</summary>
    /// <param name="template">The template to add.</param>
    /// <returns>A new set with the same minimum score; this set is not changed.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="template"/> is null.</exception>
    /// <exception cref="ArgumentException">The set already has a template of the same type and name.</exception>
    public OcrTemplateSet With(OcrTemplate template)
    {
        ArgumentNullException.ThrowIfNull(template);
        return new OcrTemplateSet([.. Templates, template], MinScore);
    }

    /// <summary>The templates of one document type.</summary>
    /// <param name="documentType">The type.</param>
    /// <returns>Those templates, in set order.</returns>
    public IReadOnlyList<OcrTemplate> OfType(string documentType) => [.. Templates.Where(t => string.Equals(t.DocumentType, documentType, StringComparison.Ordinal))];

    /// <summary>Reads a set from <c>oneocr.template</c> JSON (see <c>docs/spec/template-v1.md</c>).</summary>
    /// <param name="json">The UTF-8 bytes.</param>
    /// <param name="limits">The limits to apply; null for <see cref="OcrLimits.Default"/>.</param>
    /// <returns>The set.</returns>
    /// <exception cref="OcrFormatException">The data is not a valid template document.</exception>
    /// <exception cref="OcrLimitException">The document, or a count in it, exceeds <paramref name="limits"/>.</exception>
    public static OcrTemplateSet Parse(ReadOnlySpan<byte> json, OcrLimits? limits = null) => OcrTemplateJson.Read(json, limits ?? OcrLimits.Default);

    /// <summary>Reads a set from <c>oneocr.template</c> JSON text.</summary>
    /// <param name="json">The JSON text.</param>
    /// <param name="limits">The limits to apply; null for <see cref="OcrLimits.Default"/>.</param>
    /// <returns>The set.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="json"/> is null.</exception>
    /// <exception cref="OcrFormatException">The text is not a valid template document.</exception>
    /// <exception cref="OcrLimitException">The document, or a count in it, exceeds <paramref name="limits"/>.</exception>
    public static OcrTemplateSet Parse(string json, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(json);
        return OcrTemplateJson.Read(System.Text.Encoding.UTF8.GetBytes(json), limits ?? OcrLimits.Default);
    }

    /// <summary>Reads a set from a file, checking its size against <see cref="OcrLimits.MaxTemplateJsonBytes"/> before reading it.</summary>
    /// <param name="path">The file.</param>
    /// <param name="limits">The limits to apply; null for <see cref="OcrLimits.Default"/>.</param>
    /// <returns>The set.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null.</exception>
    /// <exception cref="OcrFormatException">The file is not a valid template document.</exception>
    /// <exception cref="OcrLimitException">The file, or a count in it, exceeds <paramref name="limits"/>.</exception>
    /// <exception cref="IOException">The file cannot be read.</exception>
    public static OcrTemplateSet Load(string path, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(path);
        limits ??= OcrLimits.Default;
        using FileStream file = File.OpenRead(path);
        if (file.Length > limits.MaxTemplateJsonBytes)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxTemplateJsonBytes), limits.MaxTemplateJsonBytes, file.Length);
        }

        byte[] data = new byte[(int)file.Length];
        file.ReadExactly(data);
        return OcrTemplateJson.Read(data, limits);
    }

    /// <summary>Writes the set as <c>oneocr.template</c> JSON; reading it back gives an equal set.</summary>
    /// <param name="indented">Whether to indent the output.</param>
    /// <returns>The JSON text.</returns>
    public string ToJson(bool indented = true) => OcrTemplateJson.Write(this, indented);
}

/// <summary>How well one template fit a page.</summary>
/// <param name="DocumentType">The template's type.</param>
/// <param name="Name">The template's name.</param>
/// <param name="Score">From 0 (no sign of it) to 1 (every anchor found where expected, the shape as drawn).</param>
/// <param name="AnchorsFound">How many of its anchors were found on the page.</param>
/// <param name="AnchorCount">How many anchors it has.</param>
public sealed record OcrTemplateScore(string DocumentType, string Name, double Score, int AnchorsFound, int AnchorCount);

/// <summary>The outcome of reading a page against a set of templates.</summary>
public sealed class OcrTemplateResult
{
    internal OcrTemplateResult(
        OcrTemplate? template, double score, IReadOnlyList<OcrTemplateScore> scores, OcrMatrix? alignment, IReadOnlyList<OcrRegionResult> fields, OcrPage page, IReadOnlyList<OcrDiagnostic> diagnostics,
        OcrDocumentQuad? document = null)
    {
        Document = document;
        Template = template;
        Score = score;
        Scores = scores;
        Alignment = alignment;
        Fields = fields;
        Page = page;
        Diagnostics = diagnostics;
    }

    /// <summary>The template picked, or null when no template reached the set's minimum score. Nothing is read from the page then.</summary>
    public OcrTemplate? Template { get; }

    /// <summary>True when a template was picked.</summary>
    public bool IsMatch => Template is not null;

    /// <summary>The picked template's type, or null.</summary>
    public string? DocumentType => Template?.DocumentType;

    /// <summary>The picked template's name, or null.</summary>
    public string? TemplateName => Template?.Name;

    /// <summary>The picked template's score, or the best score when none was picked (0 for an empty set).</summary>
    public double Score { get; }

    /// <summary>Every template's score, best first (ties in set order).</summary>
    public IReadOnlyList<OcrTemplateScore> Scores { get; }

    /// <summary>
    /// The map from the template's page-relative coordinates (0 to 1) to image pixels that the anchors gave, in the convention of
    /// <see cref="OcrMatrix"/>; null when no template was picked. Without enough anchors with boxes it is the template's frame laid over the
    /// whole image.
    /// </summary>
    public OcrMatrix? Alignment { get; }

    /// <summary>The fields of the picked template, in template order; empty when none was picked. Boxes in each are in image pixels.</summary>
    public IReadOnlyList<OcrRegionResult> Fields { get; }

    /// <summary>The whole page as read to find the anchors, in image pixels.</summary>
    public OcrPage Page { get; }

    /// <summary>Notes about the match: no template reached the minimum, two came close, a field reached beyond the image.</summary>
    public IReadOnlyList<OcrDiagnostic> Diagnostics { get; }

    /// <summary>
    /// The document outline the template was read on, or null when the image was read as it is. When it is set, <see cref="Alignment"/> maps to pixels of the
    /// straightened document (<see cref="OcrDocumentQuad.ToImage(OcrPoint)"/> moves them to the image), while <see cref="Fields"/> and <see cref="Page"/> are in image pixels.
    /// </summary>
    public OcrDocumentQuad? Document { get; }

    internal OcrTemplateResult WithNote(OcrDiagnostic note) =>
        new(Template, Score, Scores, Alignment, Fields, Page, [.. Diagnostics, note], Document);

    /// <summary>One field's result by name.</summary>
    /// <param name="name">The field's name.</param>
    /// <returns>The result, or null when no template was picked or it has no such field.</returns>
    public OcrRegionResult? Field(string name) => Fields.FirstOrDefault(f => string.Equals(f.Name, name, StringComparison.Ordinal));

    /// <summary>One field's text by name.</summary>
    /// <param name="name">The field's name.</param>
    /// <returns>The text, or null when no template was picked or it has no such field.</returns>
    public string? Text(string name) => Field(name)?.Text;
}

internal static class TemplateChecks
{
    public static string Name(string value, string parameter)
    {
        ArgumentNullException.ThrowIfNull(value, parameter);
        if (value.Trim().Length == 0)
        {
            throw new ArgumentException("A name or text must not be empty.", parameter);
        }

        return value;
    }

    public static OcrBox RelativeBox(OcrBox box, string parameter)
    {
        bool ok = double.IsFinite(box.Left) && double.IsFinite(box.Top) && double.IsFinite(box.Right) && double.IsFinite(box.Bottom)
            && box.Left >= 0 && box.Top >= 0 && box.Right <= 1 && box.Bottom <= 1 && box.Left < box.Right && box.Top < box.Bottom;
        return ok
            ? box
            : throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"A template box must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1; got ({box.Left}, {box.Top}, {box.Right}, {box.Bottom})."), parameter);
    }
}

/// <summary>Text as the anchor search compares it.</summary>
internal static class TemplateText
{
    // Letters and digits only, lower-cased by their invariant mapping: spacing, punctuation and case differ between a printed label and what is read.
    public static string Normalize(string text)
    {
        var sb = new System.Text.StringBuilder(text.Length);
        foreach (System.Text.Rune r in text.EnumerateRunes())
        {
            if (System.Text.Rune.IsLetterOrDigit(r))
            {
                sb.Append(System.Text.Rune.ToLowerInvariant(r).ToString());
            }
        }

        return sb.ToString();
    }
}
