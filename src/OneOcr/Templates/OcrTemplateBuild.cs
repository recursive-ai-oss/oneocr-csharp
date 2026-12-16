using System.Globalization;

namespace OneOcr;

/// <summary>
/// A field of a template as it is drawn on a reference image: a name and a box in the pixels of that image. The builder
/// (<see cref="OcrEngine.BuildTemplate(OneImage.Image, IEnumerable{OcrReferenceField}, OcrTemplateBuildOptions?, OcrOptions?, CancellationToken)"/>)
/// turns it into an <see cref="OcrTemplateField"/> in page-relative coordinates.
/// </summary>
public sealed record OcrReferenceField
{
    /// <summary>A field given as an upright rectangle.</summary>
    /// <param name="name">The field's name, unique within the template; not empty.</param>
    /// <param name="box">The rectangle in pixels of the reference image (top-left origin, y down). Draw it around where the value is printed, with a little room; the reader adds its own margin.</param>
    /// <exception cref="ArgumentException">The name is empty, a coordinate is not finite, or the box is empty or inside out.</exception>
    public OcrReferenceField(string name, OcrBox box)
        : this(name, new OcrQuad(new OcrPoint(box.Left, box.Top), new OcrPoint(box.Right, box.Top), new OcrPoint(box.Right, box.Bottom), new OcrPoint(box.Left, box.Bottom)))
    {
    }

    /// <summary>A field given as four corners, clockwise from the top-left; the template keeps the smallest upright box that holds them.</summary>
    /// <param name="name">The field's name, unique within the template; not empty.</param>
    /// <param name="quad">The corners in pixels of the reference image.</param>
    /// <exception cref="ArgumentException">The name is empty, a coordinate is not finite, or the corners have no area.</exception>
    public OcrReferenceField(string name, OcrQuad quad)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (name.Trim().Length == 0)
        {
            throw new ArgumentException("A field name must not be empty.", nameof(name));
        }

        double[] xs = [quad.P0.X, quad.P1.X, quad.P2.X, quad.P3.X], ys = [quad.P0.Y, quad.P1.Y, quad.P2.Y, quad.P3.Y];
        if (xs.Concat(ys).Any(v => !double.IsFinite(v)))
        {
            throw new ArgumentException("A field coordinate is not finite.", nameof(quad));
        }

        Bounds = new OcrBox(xs.Min(), ys.Min(), xs.Max(), ys.Max());
        if (!(Bounds.Width > 0) || !(Bounds.Height > 0))
        {
            throw new ArgumentException($"The field '{name}' has no area.", nameof(quad));
        }

        Name = name;
    }

    /// <summary>The field's name.</summary>
    public string Name { get; }

    /// <summary>The smallest upright box that holds the field, in pixels of the reference image.</summary>
    public OcrBox Bounds { get; }

    /// <summary>Join everything read in the field into one line (see <see cref="OcrTemplateField.SingleLine"/>). Default false.</summary>
    public bool SingleLine { get; init; }

    /// <summary>A blank margin read around the field, as a fraction of its height (see <see cref="OcrTemplateField.Margin"/>). Default 0.5.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, not finite, or above 4.</exception>
    public double Margin
    {
        get;
        init => field = double.IsFinite(value) && value >= 0 && value <= 4 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "Margin must be between 0 and 4.");
    } = 0.5;

    /// <summary>Languages for the field (see <see cref="OcrTemplateField.Languages"/>); null to use the call's options.</summary>
    public IReadOnlyList<string>? Languages { get; init; }
}

/// <summary>How a template is built from a reference image. Every property has a default that suits a clean card or form.</summary>
public sealed class OcrTemplateBuildOptions
{
    /// <summary>What the page is, for example <c>"id-card"</c>. Default <c>"document"</c>.</summary>
    public string DocumentType { get; init; } = "document";

    /// <summary>Which layout of that type; unique within the type. Default <c>"reference"</c>.</summary>
    public string Name { get; init; } = "reference";

    /// <summary>
    /// The page's width divided by its height as the template should expect it. Null (the default) uses the reference image's own shape,
    /// which is right when the reference is cropped to the card or sheet. Give it when the reference is a little larger or smaller than the
    /// document it shows.
    /// </summary>
    public double? AspectRatio { get; init; }

    /// <summary>The fewest anchors the builder wants. When fewer qualify the template is still built, with a warning (<see cref="OcrDiagnosticCodes.TemplateFewAnchors"/>). Default 3; 0 up to MaxAnchors.</summary>
    public int MinAnchors { get; init; } = 3;

    /// <summary>The most anchors the builder picks, 1 to <see cref="OcrLimits.MaxTemplateAnchors"/>. Null (the default) picks up to 6, or fewer when the limit is lower.</summary>
    public int? MaxAnchors { get; init; }

    /// <summary>
    /// The fewest letters and digits a printed text needs to serve as an anchor. A very short text has no room for a misread letter, so it is
    /// matched exactly. Default 4.
    /// </summary>
    public int MinAnchorCharacters { get; init; } = 4;

    /// <summary>The lowest mean confidence of an anchor's words, from 0 to 1. Default 0.9.</summary>
    public double MinConfidence { get; init; } = 0.9;

    /// <summary>
    /// When false (the default), text that lies inside or overlaps a field box is never an anchor: it is what the field reads, and it differs from
    /// one document to the next. Set it to true only to let such text count.
    /// </summary>
    public bool AllowAnchorsOverFields { get; init; }

    /// <summary>When true (the default), the finished template is read back against the reference image and the result says whether it matches and what each field reads.</summary>
    public bool SelfCheck { get; init; } = true;

    /// <summary>
    /// Templates the new one will be used with. The self-check then runs against them too, so a layout that another template matches better is reported. Null for the new template alone.
    /// </summary>
    public OcrTemplateSet? Against { get; init; }

    /// <summary>
    /// When true, a build with a warning (too few anchors, a reference that does not match its own template, an empty field) throws
    /// <see cref="ArgumentException"/> instead of returning the result with the diagnostics. Default false.
    /// </summary>
    public bool Strict { get; init; }

    // The number of anchors to pick at most: the option, or 6 within the limit.
    internal int EffectiveMaxAnchors(OcrLimits limits) => MaxAnchors ?? Math.Min(6, limits.MaxTemplateAnchors);

    internal void Validate(OcrLimits limits)
    {
        if (MaxAnchors is { } most)
        {
            if (most < 1)
            {
                throw new ArgumentException("The option MaxAnchors must be at least 1.");
            }

            if (most > limits.MaxTemplateAnchors)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxTemplateAnchors), limits.MaxTemplateAnchors, most);
            }
        }

        if (MinAnchors < 0 || MinAnchors > EffectiveMaxAnchors(limits))
        {
            throw new ArgumentException("The option MinAnchors must be between 0 and MaxAnchors.");
        }

        if (MinAnchorCharacters < 1)
        {
            throw new ArgumentException("The option MinAnchorCharacters must be at least 1.");
        }

        if (!(double.IsFinite(MinConfidence) && MinConfidence >= 0 && MinConfidence <= 1))
        {
            throw new ArgumentException("The option MinConfidence must be between 0 and 1.");
        }

        if (AspectRatio is { } ratio && !(double.IsFinite(ratio) && ratio > 0))
        {
            throw new ArgumentException("The option AspectRatio must be positive and finite.");
        }

        ArgumentNullException.ThrowIfNull(DocumentType);
        ArgumentNullException.ThrowIfNull(Name);
    }
}

/// <summary>One anchor the builder picked: the printed text, where it sits on the reference image, and how it was judged.</summary>
/// <param name="Text">The printed text, as read.</param>
/// <param name="Box">Where it sits, in pixels of the reference image.</param>
/// <param name="Confidence">The mean confidence of its words.</param>
/// <param name="Weight">The weight it has in the template: 3 for a title-like line, 1 otherwise.</param>
/// <param name="IsTitle">True when it was taken as the page's title (large, near the top, alone on its row).</param>
public sealed record OcrTemplateBuildAnchor(string Text, OcrBox Box, double Confidence, double Weight, bool IsTitle);

/// <summary>What one field read when the finished template was read back against the reference image.</summary>
/// <param name="Name">The field's name.</param>
/// <param name="Box">The field's box in pixels of the reference image.</param>
/// <param name="Text">What the template reader read in it; empty when nothing was read.</param>
/// <param name="Confidence">The mean confidence of what was read, 0 when nothing was.</param>
public sealed record OcrTemplateBuildField(string Name, OcrBox Box, string Text, double Confidence);

/// <summary>The outcome of reading the new template back against its own reference image.</summary>
/// <param name="IsMatch">True when the reference matched the new template and no other template of <see cref="OcrTemplateBuildOptions.Against"/>.</param>
/// <param name="Score">The new template's score on the reference, from 0 to 1.</param>
/// <param name="Fields">What each field read, in template order; empty when the reference did not match.</param>
public sealed record OcrTemplateBuildCheck(bool IsMatch, double Score, IReadOnlyList<OcrTemplateBuildField> Fields);

/// <summary>A template built from a reference image, with the report on how it was built.</summary>
public sealed class OcrTemplateBuildResult
{
    internal OcrTemplateBuildResult(
        OcrTemplate template, IReadOnlyList<OcrTemplateBuildAnchor> anchors, OcrTemplateBuildCheck? check, OcrPage reference, IReadOnlyList<OcrDiagnostic> diagnostics, OcrTemplateSet? against)
    {
        Template = template;
        Anchors = anchors;
        Check = check;
        Reference = reference;
        Diagnostics = diagnostics;
        _against = against;
    }

    private readonly OcrTemplateSet? _against;

    /// <summary>The template. Put it in a set (<see cref="AddTo"/>), and save the set with <see cref="OcrTemplateSet.ToJson(bool)"/>.</summary>
    public OcrTemplate Template { get; }

    /// <summary>The anchors that were picked, in the order of the template's anchors.</summary>
    public IReadOnlyList<OcrTemplateBuildAnchor> Anchors { get; }

    /// <summary>The fields the template has, as drawn (page-relative boxes); the same as <c>Template.Fields</c>.</summary>
    public IReadOnlyList<OcrTemplateField> Fields => Template.Fields;

    /// <summary>The read-back against the reference image, or null when <see cref="OcrTemplateBuildOptions.SelfCheck"/> was off.</summary>
    public OcrTemplateBuildCheck? Check { get; }

    /// <summary>The reference image as read once by the engine; the anchors were taken from it.</summary>
    public OcrPage Reference { get; }

    /// <summary>Notes about the build: too few anchors, a reference that does not match its template, an empty field, a field over printed text.</summary>
    public IReadOnlyList<OcrDiagnostic> Diagnostics { get; }

    /// <summary>True when no diagnostic of severity <see cref="OcrDiagnosticSeverity.Warning"/> or higher was raised.</summary>
    public bool IsReliable => Diagnostics.All(d => d.Severity < OcrDiagnosticSeverity.Warning);

    /// <summary>Adds the template to a set.</summary>
    /// <param name="set">The set to add to; null for the set that was given as <see cref="OcrTemplateBuildOptions.Against"/>, or a new set with this template alone.</param>
    /// <returns>A new set with the same minimum score and the template added at the end; <paramref name="set"/> itself is not changed.</returns>
    /// <exception cref="ArgumentException">The set already has a template of the same type and name.</exception>
    public OcrTemplateSet AddTo(OcrTemplateSet? set = null) => (set ?? _against) is { } s ? s.With(Template) : new OcrTemplateSet([Template]);

    /// <summary>The report as plain text: the anchors, the fields with their read-back, and the diagnostics.</summary>
    /// <returns>The text.</returns>
    public string Describe()
    {
        var sb = new System.Text.StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"{Template.DocumentType}/{Template.Name}: {Anchors.Count} anchors, {Template.Fields.Count} fields\n");
        foreach (OcrTemplateBuildAnchor a in Anchors)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  anchor '{a.Text}' weight {a.Weight:0.##} conf {a.Confidence:0.00}{(a.IsTitle ? " (title)" : "")}\n");
        }

        if (Check is { } c)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  reference {(c.IsMatch ? "matches" : "does not match")}, score {c.Score:0.00}\n");
            foreach (OcrTemplateBuildField f in c.Fields)
            {
                sb.Append(CultureInfo.InvariantCulture, $"  field {f.Name}: '{f.Text}'\n");
            }
        }

        foreach (OcrDiagnostic d in Diagnostics)
        {
            sb.Append(CultureInfo.InvariantCulture, $"  {d.Severity} {d.Code}: {d.Message}\n");
        }

        return sb.ToString();
    }
}
