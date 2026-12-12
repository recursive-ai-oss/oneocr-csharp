namespace OneOcr.Regions;

/// <summary>
/// An affine map of page coordinates: <c>x' = A*x + C*y + E</c>, <c>y' = B*x + D*y + F</c>. Used to carry what was read in a crop back
/// into the coordinates of the image the crop came from.
/// </summary>
internal readonly record struct Affine(double A, double B, double C, double D, double E, double F)
{
    public static Affine Translation(double dx, double dy) => new(1, 0, 0, 1, dx, dy);

    public bool IsTranslation => A == 1 && B == 0 && C == 0 && D == 1;

    public OcrPoint Apply(OcrPoint p) => new((A * p.X) + (C * p.Y) + E, (B * p.X) + (D * p.Y) + F);

    /// <summary>This map after <paramref name="first"/>.</summary>
    public Affine After(Affine first) => new(
        (A * first.A) + (C * first.B), (B * first.A) + (D * first.B),
        (A * first.C) + (C * first.D), (B * first.C) + (D * first.D),
        (A * first.E) + (C * first.F) + E, (B * first.E) + (D * first.F) + F);
}

/// <summary>Moves a page that was read from a crop into the coordinates of the whole image.</summary>
internal static class PageTransform
{
    public static OcrPage Apply(OcrPage page, Affine t, double width, double height, IReadOnlyList<OcrDiagnostic> extraDiagnostics)
    {
        var blocks = new List<OcrBlock>(page.Blocks.Count);
        foreach (OcrBlock b in page.Blocks)
        {
            blocks.Add(b with { Box = Box(b.Box, t), Quad = Quad(b.Quad, b.Box, t), Lines = [.. b.Lines.Select(l => Line(l, t))] });
        }

        var regions = page.Regions.Select(r => r with { Box = Box(r.Box, t), Quad = Quad(r.Quad, r.Box, t) }).ToList();
        var tables = page.Tables.Select(tb => tb with
        {
            Box = Box(tb.Box, t),
            Quad = Quad(tb.Quad, tb.Box, t),
            Cells = [.. tb.Cells.Select(c => c with { Box = Box(c.Box, t) })],
        }).ToList();
        var pairs = page.KeyValues.Select(k => k with { Box = Box(k.Box, t) }).ToList();
        return new OcrPage(
            page.Index, width, height, page.UnitsPerInch, blocks, regions, tables, pairs, [.. page.Diagnostics, .. extraDiagnostics], page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    private static OcrLine Line(OcrLine l, Affine t) =>
        l with { Box = Box(l.Box, t), Quad = Quad(l.Quad, l.Box, t), Words = [.. l.Words.Select(w => Word(w, t))] };

    private static OcrWord Word(OcrWord w, Affine t) =>
        w with { Box = Box(w.Box, t), Quad = Quad(w.Quad, w.Box, t), Chars = [.. w.Chars.Select(c => c with { Box = Box(c.Box, t), Quad = Quad(c.Quad, c.Box, t) })] };

    // The box of the moved box: the smallest upright box around its moved corners (the box itself when the map is a shift).
    private static OcrBox Box(OcrBox b, Affine t)
    {
        if (t.IsTranslation)
        {
            return new OcrBox(b.Left + t.E, b.Top + t.F, b.Right + t.E, b.Bottom + t.F);
        }

        OcrQuad q = Corners(b, t);
        double l = Math.Min(Math.Min(q.P0.X, q.P1.X), Math.Min(q.P2.X, q.P3.X)), r = Math.Max(Math.Max(q.P0.X, q.P1.X), Math.Max(q.P2.X, q.P3.X));
        double top = Math.Min(Math.Min(q.P0.Y, q.P1.Y), Math.Min(q.P2.Y, q.P3.Y)), bottom = Math.Max(Math.Max(q.P0.Y, q.P1.Y), Math.Max(q.P2.Y, q.P3.Y));
        return new OcrBox(l, top, r, bottom);
    }

    // After a shift a quad moves with its box; after a turn every element gets the quad of its moved corners, so that the text's own frame is not lost.
    private static OcrQuad? Quad(OcrQuad? q, OcrBox b, Affine t)
    {
        if (t.IsTranslation)
        {
            return q is { } s ? new OcrQuad(Shift(s.P0, t), Shift(s.P1, t), Shift(s.P2, t), Shift(s.P3, t)) : null;
        }

        return q is { } own
            ? new OcrQuad(t.Apply(own.P0), t.Apply(own.P1), t.Apply(own.P2), t.Apply(own.P3))
            : Corners(b, t);
    }

    private static OcrPoint Shift(OcrPoint p, Affine t) => new(p.X + t.E, p.Y + t.F);

    private static OcrQuad Corners(OcrBox b, Affine t) =>
        new(t.Apply(new OcrPoint(b.Left, b.Top)), t.Apply(new OcrPoint(b.Right, b.Top)), t.Apply(new OcrPoint(b.Right, b.Bottom)), t.Apply(new OcrPoint(b.Left, b.Bottom)));
}
