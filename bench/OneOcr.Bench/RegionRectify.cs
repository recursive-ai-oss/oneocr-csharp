using OneImage;
using OneOcr;
using OneOcr.Regions;

// Bench-only: reads a page, then for each display region found by the detector looks for a panel outline in a margin-padded crop of that region,
// straightens the crop, reads it again and replaces the blocks the first reading had inside the region with what the second one read.
internal static class RegionRectify
{
    public static OcrPage Read(OcrEngine engine, Image whole, OcrOptions options, double minConfidence)
    {
        OcrPage page = engine.Ocr(whole, options);
        var regions = page.Regions.Where(static r => r.Role == OcrRegionRole.Display).ToList();
        if (regions.Count == 0)
        {
            return page;
        }

        List<OcrBlock> blocks = [.. page.Blocks];
        foreach (OcrRegion region in regions)
        {
            double w = region.Box.Right - region.Box.Left, h = region.Box.Bottom - region.Box.Top;
            double m = 0.35 * Math.Max(w, h);
            int x0 = (int)Math.Max(0, Math.Floor(region.Box.Left - m)), y0 = (int)Math.Max(0, Math.Floor(region.Box.Top - m));
            int x1 = (int)Math.Min(page.Width, Math.Ceiling(region.Box.Right + m)), y1 = (int)Math.Min(page.Height, Math.Ceiling(region.Box.Bottom + m));
            if (x1 - x0 < 24 || y1 - y0 < 24)
            {
                continue;
            }

            Image crop = whole.Crop(x0, y0, x1 - x0, y1 - y0);
            OcrDocumentQuad? quad = OcrDocuments.Find(crop, new OcrDocumentFindOptions { MinConfidence = minConfidence });
            if (quad is null)
            {
                continue;
            }

            OcrPage read = engine.OcrDocument(crop, quad, options).Page;
            OcrPage moved = PageTransform.Apply(read, Affine.Translation(x0, y0), page.Width, page.Height, []);
            if (moved.Blocks.Count == 0)
            {
                continue;
            }

            blocks.RemoveAll(b =>
            {
                double cx = (b.Box.Left + b.Box.Right) / 2, cy = (b.Box.Top + b.Box.Bottom) / 2;
                return cx >= region.Box.Left && cx <= region.Box.Right && cy >= region.Box.Top && cy <= region.Box.Bottom;
            });
            blocks.AddRange(moved.Blocks);
        }

        return new OcrPage(page.Index, page.Width, page.Height, page.UnitsPerInch, blocks, page.Regions, page.Tables, page.KeyValues, page.Diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }
}
