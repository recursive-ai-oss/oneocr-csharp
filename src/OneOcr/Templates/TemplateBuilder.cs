namespace OneOcr.Templates;

/// <summary>
/// Chooses the anchors of a template from a reference page that has been read once. An anchor is a printed line (or a part of a line
/// that stands apart from the rest of its row) that
/// is outside every field box, is read with confidence, has letters rather than digits, and is the only text on the page the template
/// matcher would take for it. Among those, a title-like line goes first (large, near the top, alone on its row) and the others are added
/// by farthest-point choice over the page, so the anchors that place the template on another page are spread out and the fit is well conditioned.
/// </summary>
internal static class TemplateBuilder
{
    // A gap wider than this many line heights splits a line into separate printed texts (two labels on one row).
    private const double SplitGap = 1.5;
    // A text must be this much taller than the median line to be a title, and lie in the top part of the page.
    private const double TitleHeightRatio = 1.25, TitleTopFraction = 0.3;
    // A text that is at least this much inside a field is the field's value, not a label cut by the field.
    private const double InsideShare = 0.8;
    // Texts that overlap a field by more than this share of their own area are not anchors.
    private const double OverlapShare = 0.02;
    // Once the wanted number is reached, an anchor closer than this to the others (in page heights) adds no support to the fit.
    private const double MinSeparation = 0.12;
    // A fit needs anchors that are not all in one corner: their farthest pair must span this share of the frame's diagonal.
    private const double MinSpan = 0.25;
    private const double MinWordConfidence = 0.6;

    internal sealed record Text(string Value, OcrBox Box, double Confidence, double MinWordConfidence, string Normalized);

    internal sealed record Chosen(Text Text, bool IsTitle, double Quality);

    internal sealed record Choice(IReadOnlyList<Chosen> Anchors, IReadOnlyList<string> Straddled, int EligibleCount, bool SpreadIsPoor);

    public static Choice Choose(OcrPage page, IReadOnlyList<OcrBox> fieldBoxes, OcrTemplateBuildOptions options, double aspect, int maxTextLength, int maxAnchors)
    {
        List<Text> texts = Texts(page);
        double medianHeight = texts.Count == 0 ? 1 : Median(texts.Select(t => t.Box.Height));
        var finder = new TemplateMatcher.Finder(page);
        var straddled = new List<string>();
        var eligible = new List<Chosen>();
        foreach (Text t in texts)
        {
            if (!LooksLikeLabel(t, options, maxTextLength))
            {
                continue;
            }

            double share = fieldBoxes.Count == 0 ? 0 : fieldBoxes.Max(f => Overlap(t.Box, f));
            if (share > OverlapShare && !options.AllowAnchorsOverFields)
            {
                // Mostly inside a field: its value. Partly inside: a printed label that the field box cuts through.
                if (share < InsideShare)
                {
                    straddled.Add(t.Value);
                }

                continue;
            }

            if (!IsUnique(t, finder))
            {
                continue;
            }

            double ratio = t.Box.Height / medianHeight;
            bool title = ratio >= TitleHeightRatio && Centre(t.Box).Y <= TitleTopFraction * page.Height && IsAlone(t, texts);
            double quality = t.Confidence * Math.Min(1, t.Normalized.Length / 10.0) * (1 + (0.5 * Math.Clamp(ratio - 1, 0, 1)));
            eligible.Add(new Chosen(t, title, quality));
        }

        var picked = new List<Chosen>();
        Chosen? top = eligible.Where(c => c.IsTitle).OrderByDescending(c => c.Text.Box.Height * (1 - (Centre(c.Text.Box).Y / page.Height))).ThenBy(c => c.Text.Value, StringComparer.Ordinal).FirstOrDefault();
        if (top is not null)
        {
            picked.Add(top);
        }

        // Farthest-point choice in the template's frame (page height 1, width the aspect ratio), weighed by how good each reading is.
        OcrPoint F(Chosen c) => Frame(c.Text.Box, page, aspect);
        while (picked.Count < maxAnchors)
        {
            Chosen? best = null;
            double bestValue = -1, bestDistance = 0;
            foreach (Chosen c in eligible)
            {
                if (picked.Contains(c))
                {
                    continue;
                }

                double d = picked.Count == 0 ? Distance(F(c), new OcrPoint(aspect / 2, 0.5)) : picked.Min(p => Distance(F(c), F(p)));
                double value = d * c.Quality;
                if (value > bestValue)
                {
                    best = c;
                    bestValue = value;
                    bestDistance = d;
                }
            }

            if (best is null || (picked.Count >= options.MinAnchors && bestDistance < MinSeparation))
            {
                break;
            }

            picked.Add(best);
        }

        // Reading order, so the template (and its JSON) does not depend on the order the choice was made in.
        picked = [.. picked.OrderBy(c => c.Text.Box.Top).ThenBy(c => c.Text.Box.Left)];
        double span = 0;
        foreach (Chosen a in picked)
        {
            foreach (Chosen b in picked)
            {
                span = Math.Max(span, Distance(F(a), F(b)));
            }
        }

        bool poor = picked.Count >= 2 && span < MinSpan * Math.Sqrt((aspect * aspect) + 1);
        return new Choice(picked, straddled, eligible.Count, poor);
    }

    private static List<Text> Texts(OcrPage page)
    {
        var result = new List<Text>();
        foreach (OcrBlock block in page.Blocks)
        {
            foreach (OcrLine line in block.Lines)
            {
                List<OcrWord> words = [.. line.Words.Where(w => TemplateText.Normalize(w.Text).Length > 0)];
                if (words.Count == 0 || line.IsVertical)
                {
                    continue;
                }

                var groups = new List<List<OcrWord>> { new() };
                if (line.IsRightToLeft)
                {
                    groups[0].AddRange(words);
                }
                else
                {
                    // Words in reading order; a wide empty stretch between two of them starts a new text.
                    double height = line.Box.Height;
                    for (int i = 0; i < words.Count; i++)
                    {
                        if (i > 0 && words[i].Box.Left - words[i - 1].Box.Right > SplitGap * height)
                        {
                            groups.Add([]);
                        }

                        groups[^1].Add(words[i]);
                    }
                }

                foreach (List<OcrWord> g in groups)
                {
                    OcrBox box = g[0].Box;
                    double sum = 0, weight = 0, min = 1;
                    foreach (OcrWord w in g)
                    {
                        box = OcrBox.Union(box, w.Box);
                        sum += w.Confidence * w.Text.Length;
                        weight += w.Text.Length;
                        min = Math.Min(min, w.Confidence);
                    }

                    string value = string.Join(' ', g.Select(w => w.Text));
                    result.Add(new Text(value, box, weight == 0 ? 0 : sum / weight, min, TemplateText.Normalize(value)));
                }
            }
        }

        return result;
    }

    // Letters, enough of them, confidently read; digits make a text value-like (a date, an amount, a number), and those differ between documents.
    private static bool LooksLikeLabel(Text t, OcrTemplateBuildOptions o, int maxTextLength)
    {
        if (t.Value.Length > maxTextLength || t.Normalized.Length < o.MinAnchorCharacters || t.Confidence < o.MinConfidence || t.MinWordConfidence < MinWordConfidence)
        {
            return false;
        }

        int letters = 0, digits = 0;
        foreach (System.Text.Rune r in t.Normalized.EnumerateRunes())
        {
            if (System.Text.Rune.IsDigit(r))
            {
                digits++;
            }
            else
            {
                letters++;
            }
        }

        return letters >= 3 && digits <= 0.25 * (letters + digits);
    }

    // Under the matcher the template will be read with: no other run of the page may match the text.
    private static bool IsUnique(Text t, TemplateMatcher.Finder finder)
    {
        List<(OcrBox Box, double Similarity)> found = finder.Find(t.Value);
        if (finder.Truncated)
        {
            return false;
        }

        foreach ((OcrBox box, _) in found)
        {
            // Runs that sit on the text itself (the text, or part of it with a neighbour) are the text, not another one.
            double inter = Intersection(box, t.Box);
            double smaller = Math.Min(Area(box), Area(t.Box));
            if (!(smaller > 0) || inter / smaller < 0.3)
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsAlone(Text t, List<Text> all)
    {
        foreach (Text o in all)
        {
            if (ReferenceEquals(o, t))
            {
                continue;
            }

            double top = Math.Max(o.Box.Top, t.Box.Top), bottom = Math.Min(o.Box.Bottom, t.Box.Bottom);
            if (bottom - top > 0.3 * Math.Min(o.Box.Height, t.Box.Height))
            {
                return false;
            }
        }

        return true;
    }

    private static OcrPoint Frame(OcrBox box, OcrPage page, double aspect) => new(((box.Left + box.Right) / 2 / page.Width) * aspect, (box.Top + box.Bottom) / 2 / page.Height);

    private static OcrPoint Centre(OcrBox b) => new((b.Left + b.Right) / 2, (b.Top + b.Bottom) / 2);

    private static double Distance(OcrPoint a, OcrPoint b) => Math.Sqrt(((a.X - b.X) * (a.X - b.X)) + ((a.Y - b.Y) * (a.Y - b.Y)));

    private static double Area(OcrBox b) => Math.Max(0, b.Width) * Math.Max(0, b.Height);

    private static double Intersection(OcrBox a, OcrBox b) =>
        Math.Max(0, Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left)) * Math.Max(0, Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top));

    // The share of the text's own area that lies inside the field.
    private static double Overlap(OcrBox text, OcrBox field) => Area(text) > 0 ? Intersection(text, field) / Area(text) : 0;

    private static double Median(IEnumerable<double> values)
    {
        double[] v = [.. values.Order()];
        return v.Length == 0 ? 1 : v[v.Length / 2];
    }
}
