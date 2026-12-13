namespace OneOcr.Rectify;

/// <summary>
/// Carries a page read from a straightened document back into the pixels of the original photo. A plane projection does not keep axis-aligned
/// boxes, so every element's quad becomes the projection of its own corners (its own quad when it had one, else its box), and its box is the
/// upright box around that quad.
/// </summary>
internal static class PageProjection
{
    public static OcrPage Apply(OcrPage page, Func<OcrPoint, OcrPoint> map, double width, double height, IReadOnlyList<OcrDiagnostic> extraDiagnostics)
    {
        var blocks = new List<OcrBlock>(page.Blocks.Count);
        foreach (OcrBlock b in page.Blocks)
        {
            OcrQuad q = QuadOf(b.Quad, b.Box, map);
            blocks.Add(b with { Box = Bounds(q), Quad = q, Lines = [.. b.Lines.Select(l => Line(l, map))] });
        }

        var regions = page.Regions.Select(r => { OcrQuad q = QuadOf(r.Quad, r.Box, map); return r with { Box = Bounds(q), Quad = q }; }).ToList();
        var tables = page.Tables.Select(tb =>
        {
            OcrQuad q = QuadOf(tb.Quad, tb.Box, map);
            return tb with { Box = Bounds(q), Quad = q, Cells = [.. tb.Cells.Select(c => c with { Box = Bounds(QuadOf(null, c.Box, map)) })] };
        }).ToList();
        var pairs = page.KeyValues.Select(k => k with { Box = Bounds(QuadOf(null, k.Box, map)) }).ToList();
        return new OcrPage(
            page.Index, width, height, page.UnitsPerInch, blocks, regions, tables, pairs, [.. page.Diagnostics, .. extraDiagnostics], page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    public static OcrBox BoundsOf(OcrBox box, Func<OcrPoint, OcrPoint> map) => Bounds(QuadOf(null, box, map));

    private static OcrLine Line(OcrLine l, Func<OcrPoint, OcrPoint> map)
    {
        OcrQuad q = QuadOf(l.Quad, l.Box, map);
        return l with { Box = Bounds(q), Quad = q, Words = [.. l.Words.Select(w => Word(w, map))] };
    }

    private static OcrWord Word(OcrWord w, Func<OcrPoint, OcrPoint> map)
    {
        OcrQuad q = QuadOf(w.Quad, w.Box, map);
        return w with
        {
            Box = Bounds(q),
            Quad = q,
            Chars = [.. w.Chars.Select(c => { OcrQuad cq = QuadOf(c.Quad, c.Box, map); return c with { Box = Bounds(cq), Quad = cq }; })],
        };
    }

    private static OcrQuad QuadOf(OcrQuad? own, OcrBox box, Func<OcrPoint, OcrPoint> map) =>
        own is { } q
            ? new OcrQuad(map(q.P0), map(q.P1), map(q.P2), map(q.P3))
            : new OcrQuad(map(new OcrPoint(box.Left, box.Top)), map(new OcrPoint(box.Right, box.Top)), map(new OcrPoint(box.Right, box.Bottom)), map(new OcrPoint(box.Left, box.Bottom)));

    private static OcrBox Bounds(OcrQuad q)
    {
        double l = Math.Min(Math.Min(q.P0.X, q.P1.X), Math.Min(q.P2.X, q.P3.X)), r = Math.Max(Math.Max(q.P0.X, q.P1.X), Math.Max(q.P2.X, q.P3.X));
        double t = Math.Min(Math.Min(q.P0.Y, q.P1.Y), Math.Min(q.P2.Y, q.P3.Y)), b = Math.Max(Math.Max(q.P0.Y, q.P1.Y), Math.Max(q.P2.Y, q.P3.Y));
        return new OcrBox(l, t, r, b);
    }
}
