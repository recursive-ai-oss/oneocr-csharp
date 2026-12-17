namespace OneOcr.Layout;

/// <summary>
/// Readouts inside a display region are separate things: two numbers of a device that stand on one row (a temperature and a time) are
/// two readings, not the cells of one line. A line of a block whose centre lies in a <see cref="OcrRegionRole.Display"/> region is split
/// at its cell starts, one line per cell, each with the box of its words. Words, their order and the page text's words are unchanged.
/// </summary>
internal static class DisplayLines
{
    public static OcrPage Split(OcrPage page)
    {
        List<OcrBox>? regions = null;
        foreach (OcrRegion r in page.Regions)
        {
            if (r.Role == OcrRegionRole.Display)
            {
                (regions ??= []).Add(r.Box);
            }
        }

        if (regions is null)
        {
            return page;
        }

        List<OcrBlock>? blocks = null;
        for (int i = 0; i < page.Blocks.Count; i++)
        {
            OcrBlock b = page.Blocks[i];
            if (b.IsTable || !b.Lines.Any(static l => l.Cells.Count > 1) || !InAny(regions, b.Box))
            {
                continue;
            }

            var lines = new List<OcrLine>(b.Lines.Count + 2);
            foreach (OcrLine line in b.Lines)
            {
                if (line.Cells.Count < 2)
                {
                    lines.Add(line);
                    continue;
                }

                for (int c = 0; c < line.Cells.Count; c++)
                {
                    int from = line.Cells[c], to = c + 1 < line.Cells.Count ? line.Cells[c + 1] : line.Words.Count;
                    if (from < 0 || to > line.Words.Count || from >= to)
                    {
                        continue;
                    }

                    OcrWord[] words = [.. line.Words.Skip(from).Take(to - from)];
                    OcrBox box = words[0].Box;
                    double weighted = 0;
                    int chars = 0;
                    foreach (OcrWord w in words)
                    {
                        box = OcrBox.Union(box, w.Box);
                        weighted += (double)w.Confidence * w.Text.Length;
                        chars += w.Text.Length;
                    }

                    lines.Add(line with { Words = words, Cells = [0], Text = string.Join(' ', words.Select(static w => w.Text)), Box = box, Quad = null, Confidence = chars == 0 ? line.Confidence : (float)(weighted / chars) });
                }
            }

            blocks ??= [.. page.Blocks];
            blocks[i] = b with { Lines = lines };
        }

        return blocks is null ? page : new OcrPage(
            page.Index, page.Width, page.Height, page.UnitsPerInch, blocks, page.Regions, page.Tables, page.KeyValues, page.Diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    /// <summary>
    /// Drops stray one-character lines on a page that has a device display: inside a display region, a one-character line next to a longer
    /// line of the same region; outside the regions, a one-character line when some region holds a longer readout. A region's only line
    /// is always kept, longer lines are never touched (a small line may be a second readout), and pages without a display region are untouched.
    /// </summary>
    public static OcrPage DropJunk(OcrPage page)
    {
        List<OcrBox> regions = [];
        foreach (OcrRegion r in page.Regions)
        {
            if (r.Role == OcrRegionRole.Display)
            {
                regions.Add(r.Box);
            }
        }

        if (regions.Count == 0)
        {
            return page;
        }

        // Per region: whether it holds a line of two or more characters.
        var longer = new bool[regions.Count];
        bool anyReadout = false;
        foreach (OcrBlock b in page.Blocks)
        {
            foreach (OcrLine line in b.Lines)
            {
                int r = RegionOf(regions, line.Box);
                if (r >= 0 && CharCount(line) >= 2)
                {
                    longer[r] = true;
                    anyReadout = true;
                }
            }
        }

        List<OcrBlock>? blocks = null;
        HashSet<int>? emptied = null;
        for (int i = 0; i < page.Blocks.Count; i++)
        {
            OcrBlock b = page.Blocks[i];
            if (b.IsTable)
            {
                continue;
            }

            List<OcrLine>? kept = null;
            for (int k = 0; k < b.Lines.Count; k++)
            {
                OcrLine line = b.Lines[k];
                int r = RegionOf(regions, line.Box);
                bool drop = (CharCount(line) == 1 && (r >= 0 ? longer[r] : anyReadout)) || DisplayFallback.IsJunk(line, r >= 0);
                if (drop && kept is null)
                {
                    kept = [.. b.Lines.Take(k)];
                }

                if (!drop)
                {
                    kept?.Add(line);
                }
            }

            if (kept is null)
            {
                continue;
            }

            blocks ??= [.. page.Blocks];
            if (kept.Count == 0)
            {
                (emptied ??= []).Add(i);
            }
            else
            {
                OcrBox box = kept[0].Box;
                foreach (OcrLine l in kept)
                {
                    box = OcrBox.Union(box, l.Box);
                }

                blocks[i] = b with { Lines = kept, Box = box, Quad = null };
            }
        }

        if (blocks is null)
        {
            return page;
        }

        IReadOnlyList<OcrRegion> regionsOut = page.Regions;
        if (emptied is not null)
        {
            // The blocks after a dropped one move up: the regions' block indices follow them, and a region loses the blocks that are gone.
            int[] moved = new int[page.Blocks.Count];
            int next = 0;
            for (int i = 0; i < moved.Length; i++)
            {
                moved[i] = emptied.Contains(i) ? -1 : next++;
            }

            blocks = [.. blocks.Where((_, index) => !emptied.Contains(index))];
            regionsOut = [.. page.Regions.Select(r => r with { BlockIndices = [.. r.BlockIndices.Where(i => (uint)i < (uint)moved.Length && moved[i] >= 0).Select(i => moved[i])] })];
        }

        return new OcrPage(
            page.Index, page.Width, page.Height, page.UnitsPerInch, blocks, regionsOut, page.Tables, page.KeyValues, page.Diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    private static int CharCount(OcrLine line)
    {
        int n = 0;
        foreach (OcrWord w in line.Words)
        {
            n += w.Text.Length;
        }

        return n;
    }

    private static int RegionOf(List<OcrBox> regions, OcrBox box)
    {
        double cx = (box.Left + box.Right) / 2, cy = (box.Top + box.Bottom) / 2;
        for (int i = 0; i < regions.Count; i++)
        {
            OcrBox r = regions[i];
            if (cx >= r.Left && cx <= r.Right && cy >= r.Top && cy <= r.Bottom)
            {
                return i;
            }
        }

        return -1;
    }

    private static bool InAny(List<OcrBox> regions, OcrBox box)
    {
        double cx = (box.Left + box.Right) / 2, cy = (box.Top + box.Bottom) / 2;
        foreach (OcrBox r in regions)
        {
            if (cx >= r.Left && cx <= r.Right && cy >= r.Top && cy <= r.Bottom)
            {
                return true;
            }
        }

        return false;
    }
}
