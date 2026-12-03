using OneImage;
using OneOcr.Detection;
using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>
/// Line geometry for scripts beyond Latin: columns of vertical text, lines the map cut at character gaps, and the marks that float above and
/// below a line. The pages are drawn here from pseudo-characters (a few strokes in a square cell, denser than letters, as ideographs are),
/// so the expected boxes are exact.
/// </summary>
public class ScriptGeometryTests
{
    private const int Cell = 28, Pitch = 32, ColumnPitch = 56;

    // A character: a full-height stem and three bars at seeded positions, so every row of the cell holds ink, as in a dense ideograph.
    private static void Character(byte[] px, int pageWidth, int x, int y, int seed)
    {
        for (int yy = 0; yy < Cell; yy++)
        {
            for (int xx = 0; xx < 3; xx++)
            {
                px[((y + yy) * pageWidth) + x + 3 + ((seed * 5) % 12) + xx] = 0;
            }
        }

        foreach (int row in new[] { 3, 13 + (seed % 5), Cell - 5 })
        {
            for (int yy = row; yy < row + 3; yy++)
            {
                for (int xx = 2; xx < Cell - 2 - ((seed * 3) % 3); xx++)
                {
                    px[((y + yy) * pageWidth) + x + xx] = 0;
                }
            }
        }
    }

    // A column of count characters whose cells' top-left corner of the first is (x, y).
    private static (int X0, int Y0, int X1, int Y1) VerticalColumn(byte[] px, int pageWidth, int x, int y, int count, int seed)
    {
        for (int k = 0; k < count; k++)
        {
            Character(px, pageWidth, x, y + (k * Pitch), seed + k);
        }

        return Measure(px, pageWidth, x, y, x + Cell, y + ((count - 1) * Pitch) + Cell);
    }

    // The tight box of the ink drawn in [x0, x1) x [y0, y1).
    private static (int X0, int Y0, int X1, int Y1) Measure(byte[] px, int pageWidth, int x0, int y0, int x1, int y1)
    {
        int minX = int.MaxValue, minY = int.MaxValue, maxX = -1, maxY = -1;
        for (int y = y0; y < y1; y++)
        {
            for (int x = x0; x < x1; x++)
            {
                if (px[(y * pageWidth) + x] == 0)
                {
                    minX = Math.Min(minX, x);
                    maxX = Math.Max(maxX, x);
                    minY = Math.Min(minY, y);
                    maxY = Math.Max(maxY, y);
                }
            }
        }

        return (minX, minY, maxX, maxY);
    }

    private static (int X0, int Y0, int X1, int Y1) HorizontalLine(byte[] px, int pageWidth, int x, int y, int count, int seed)
    {
        for (int k = 0; k < count; k++)
        {
            Character(px, pageWidth, x + (k * Pitch), y, seed + k);
        }

        return Measure(px, pageWidth, x, y, x + ((count - 1) * Pitch) + Cell, y + Cell);
    }

    // The detector's box for an ink box: grown by a few pixels on every side, as the map's boxes are.
    private static DetectedLine Detected((int X0, int Y0, int X1, int Y1) ink, int grow = 5, bool vertical = false) =>
        new(ink.X0 - grow, ink.Y0 - grow, ink.X1 + 1 + grow, ink.Y1 + 1 + grow, 0.9f, Vertical: vertical);

    private static LocatedPage Locate(byte[] px, int width, int height, int degree, bool scripts, params DetectedLine[] lines)
    {
        Gray8[] gray = px.Select(static b => new Gray8(b)).ToArray();
        var pool = new BufferPool<Gray8>(1 << 24, 1);
        return DetectorLines.Locate(new Stripes.StubDetector(Stripes.Detection(lines)), gray, width, height, pool, new ResizerPool(), degree, CancellationToken.None, scripts: scripts);
    }

    private static bool Covers(LineBox box, (int X0, int Y0, int X1, int Y1) ink, int slack = 1) =>
        Math.Abs(box.X - ink.X0) <= slack && Math.Abs(box.Y - ink.Y0) <= slack && Math.Abs(box.Right - 1 - ink.X1) <= slack && Math.Abs(box.Bottom - 1 - ink.Y1) <= slack;

    [Fact]
    public void ColumnsOfAVerticalPageAreFoundAsSingleVerticalLines()
    {
        byte[] px = Stripes.White(500, 400);
        var cols = new List<(int X0, int Y0, int X1, int Y1)>();
        for (int c = 0; c < 5; c++)
        {
            cols.Add(VerticalColumn(px, 500, 400 - (c * ColumnPitch), 40, 8 - (c % 2), 7 * c));
        }

        LocatedPage page = Locate(px, 500, 400, 1, true, cols.Select(c => Detected(c)).ToArray());

        Assert.Equal(5, page.Strips.Count);
        Assert.All(page.Strips, s => Assert.True(s.Vertical));
        foreach (var ink in cols)
        {
            Assert.Contains(page.Strips, s => Covers(s.Box, ink));
        }
    }

    [Fact]
    public void AColumnTheMapCutAtCharacterGapsIsOneColumn()
    {
        byte[] px = Stripes.White(300, 400);
        var a = VerticalColumn(px, 300, 200, 40, 9, 1);
        var b = VerticalColumn(px, 300, 144, 40, 9, 11);
        // Every second character is its own piece in the first column, runs of three in the second.
        var pieces = new List<DetectedLine>();
        for (int k = 0; k < 9; k += 2)
        {
            int n = Math.Min(2, 9 - k);
            pieces.Add(Detected((a.X0, a.Y0 + (k * Pitch), a.X1, a.Y0 + ((k + n - 1) * Pitch) + Cell - 1), 3));
        }

        for (int k = 0; k < 9; k += 3)
        {
            pieces.Add(Detected((b.X0, b.Y0 + (k * Pitch), b.X1, b.Y0 + ((k + 2) * Pitch) + Cell - 1), 3));
        }

        LocatedPage page = Locate(px, 300, 400, 1, true, [.. pieces]);

        Assert.Equal(2, page.Strips.Count);
        Assert.All(page.Strips, s => Assert.True(s.Vertical));
        Assert.Contains(page.Strips, s => Covers(s.Box, a));
        Assert.Contains(page.Strips, s => Covers(s.Box, b));
    }

    [Fact]
    public void TwoColumnsTheMapJoinedAreCutApart()
    {
        byte[] px = Stripes.White(400, 400);
        var a = VerticalColumn(px, 400, 300, 40, 8, 3);
        var b = VerticalColumn(px, 400, 244, 40, 8, 13);
        var c = VerticalColumn(px, 400, 188, 40, 8, 23);
        // The map has one region over the right two columns and one over the third.
        var joined = new DetectedLine(b.X0 - 5, a.Y0 - 5, a.X1 + 6, a.Y1 + 6, 0.9f);
        LocatedPage page = Locate(px, 400, 400, 1, true, joined, Detected(c));

        Assert.Equal(3, page.Strips.Count);
        Assert.All(page.Strips, s => Assert.True(s.Vertical));
        Assert.Contains(page.Strips, s => Covers(s.Box, a));
        Assert.Contains(page.Strips, s => Covers(s.Box, b));
        Assert.Contains(page.Strips, s => Covers(s.Box, c));
    }

    [Fact]
    public void AMixedPageKeepsItsHorizontalHeadingAndCaptionHorizontal()
    {
        byte[] px = Stripes.White(600, 460);
        var title = HorizontalLine(px, 600, 120, 20, 12, 5);
        var caption = HorizontalLine(px, 600, 150, 410, 8, 9);
        var cols = new List<(int X0, int Y0, int X1, int Y1)>();
        for (int c = 0; c < 4; c++)
        {
            cols.Add(VerticalColumn(px, 600, 480 - (c * ColumnPitch), 80, 9, 4 * c));
        }

        var lines = new List<DetectedLine> { Detected(title), Detected(caption) };
        lines.AddRange(cols.Select(c => Detected(c)));
        LocatedPage page = Locate(px, 600, 460, 1, true, [.. lines]);

        Assert.Equal(6, page.Strips.Count);
        Assert.Equal(4, page.Strips.Count(s => s.Vertical));
        Assert.Contains(page.Strips, s => !s.Vertical && Covers(s.Box, title));
        Assert.Contains(page.Strips, s => !s.Vertical && Covers(s.Box, caption));
        foreach (var ink in cols)
        {
            Assert.Contains(page.Strips, s => s.Vertical && Covers(s.Box, ink));
        }
    }

    [Fact]
    public void AHorizontalLineCutAtCharacterGapsIsJoinedAndNeighbouringLinesAreNot()
    {
        byte[] px = Stripes.White(500, 200);
        var first = HorizontalLine(px, 500, 40, 30, 12, 2);
        var second = HorizontalLine(px, 500, 40, 30 + 44, 12, 12);
        var pieces = new List<DetectedLine>();
        for (int k = 0; k < 12; k += 3)
        {
            pieces.Add(Detected((first.X0 + (k * Pitch), first.Y0, first.X0 + ((k + 2) * Pitch) + Cell - 1, first.Y1), 4));
        }

        pieces.Add(Detected(second, 4));
        LocatedPage joined = Locate(px, 500, 200, 1, true, [.. pieces]);

        Assert.Equal(2, joined.Strips.Count);
        Assert.All(joined.Strips, s => Assert.False(s.Vertical));
        Assert.Contains(joined.Strips, s => Covers(s.Box, first));
        Assert.Contains(joined.Strips, s => Covers(s.Box, second));

        // Without a recognizer for these scripts the pieces are left as the map made them.
        LocatedPage plain = Locate(px, 500, 200, 1, false, [.. pieces]);
        Assert.Equal(5, plain.Strips.Count);
    }

    [Fact]
    public void LinesOfSeparatedWordsAreNotJoined()
    {
        byte[] px = Stripes.White(500, 120);
        var left = HorizontalLine(px, 500, 30, 40, 4, 2);
        var right = HorizontalLine(px, 500, 30 + (4 * Pitch) + 40, 40, 4, 12);
        LocatedPage page = Locate(px, 500, 120, 1, true, Detected(left, 4), Detected(right, 4));

        Assert.Equal(2, page.Strips.Count);
    }

    // A body of dense strokes with a row of small marks floating above it (Arabic dots, Hebrew points, the marks over Indic letters) and a mark
    // below. The blank rows between the marks and the body are more than an eighth of the detected box.
    private static byte[] MarkedLine(out (int X0, int Y0, int X1, int Y1) body, out (int X0, int Y0, int X1, int Y1) all)
    {
        byte[] px = Stripes.White(400, 200);
        for (int y = 90; y < 106; y++)
        {
            for (int x = 40; x < 340; x++)
            {
                px[(y * 400) + x] = 0;
            }
        }

        for (int x = 60; x < 330; x += 29)
        {
            for (int y = 78; y < 81; y++)
            {
                for (int xx = x; xx < x + 3; xx++)
                {
                    px[(y * 400) + xx] = 0;
                }
            }
        }

        for (int y = 115; y < 119; y++)
        {
            for (int x = 100; x < 103; x++)
            {
                px[(y * 400) + x] = 0;
            }
        }

        body = (40, 90, 339, 105);
        all = (40, 78, 339, 118);
        return px;
    }

    [Fact]
    public void MarksAboveAndBelowALineStayInItsBoxWhenScriptsAreRead()
    {
        byte[] px = MarkedLine(out var body, out var all);
        var detected = new DetectedLine(30, 70, 350, 128, 0.9f);

        LocatedPage withScripts = Locate(px, 400, 200, 1, true, detected);
        LocatedPage latin = Locate(px, 400, 200, 1, false, detected);

        StripLine marked = Assert.Single(withScripts.Strips);
        Assert.True(Covers(marked.Box, all), $"{marked.Box}");
        // The Latin rule keeps only the body: marks that far away are the edge of another line there.
        StripLine plain = Assert.Single(latin.Strips);
        Assert.True(Covers(plain.Box, body), $"{plain.Box}");
    }

    [Fact]
    public void AnotherLinesEdgeReachingIntoTheBoxIsNotAMark()
    {
        byte[] px = MarkedLine(out var body, out _);
        // Ink that starts at the box's top row, as a descender of the line above would.
        for (int y = 70; y < 74; y++)
        {
            for (int x = 100; x < 104; x++)
            {
                px[(y * 400) + x] = 0;
            }
        }

        LocatedPage page = Locate(px, 400, 200, 1, true, new DetectedLine(30, 70, 350, 128, 0.9f));

        StripLine strip = Assert.Single(page.Strips);
        Assert.True(strip.Box.Y >= 76, $"{strip.Box}");
        Assert.True(strip.Box.Bottom > body.Y1);
    }

    [Fact]
    public void LatinPagesAreNotChangedByTheColumnFinder()
    {
        // Text-like rows of word-sized blocks in a narrow table column and a wide column: nothing here is vertical text.
        byte[] px = Stripes.White(500, 300);
        var lines = new List<DetectedLine>();
        for (int row = 0; row < 6; row++)
        {
            int y = 30 + (row * 40);
            for (int yy = y; yy < y + 12; yy++)
            {
                for (int x = 40; x < 80; x++)
                {
                    if (((x / 5) + row) % 3 != 0)
                    {
                        px[(yy * 500) + x] = 0;
                    }
                }

                for (int x = 140; x < 420; x++)
                {
                    if (((x / 7) + row) % 4 != 0)
                    {
                        px[(yy * 500) + x] = 0;
                    }
                }
            }

            lines.Add(new DetectedLine(36, y - 4, 84, y + 16, 0.9f));
            lines.Add(new DetectedLine(136, y - 4, 424, y + 16, 0.9f));
        }

        LocatedPage page = Locate(px, 500, 300, 1, true, [.. lines]);

        Assert.Equal(12, page.Strips.Count);
        Assert.DoesNotContain(page.Strips, s => s.Vertical);
    }

    [Fact]
    public void ResultsDoNotDependOnTheDegree()
    {
        byte[] px = Stripes.White(500, 400);
        var lines = new List<DetectedLine>();
        for (int c = 0; c < 5; c++)
        {
            lines.Add(Detected(VerticalColumn(px, 500, 400 - (c * ColumnPitch), 40, 8, 7 * c)));
        }

        LocatedPage one = Locate(px, 500, 400, 1, true, [.. lines]);
        LocatedPage four = Locate(px, 500, 400, 4, true, [.. lines]);

        Assert.Equal(one.Strips, four.Strips);
    }

    [Fact]
    public void AVerticalPageIsRecognizedAndHorizontalPagesAreNot()
    {
        byte[] vertical = Stripes.White(500, 400);
        for (int c = 0; c < 6; c++)
        {
            VerticalColumn(vertical, 500, 430 - (c * ColumnPitch), 40, 9, 3 * c);
        }

        byte[] horizontal = Stripes.White(500, 400);
        for (int r = 0; r < 6; r++)
        {
            HorizontalLine(horizontal, 500, 30, 30 + (r * 56), 13, 3 * r);
        }

        Assert.True(ColumnFinder.PageIsVertical(vertical, 500, 400, 127, false));
        Assert.False(ColumnFinder.PageIsVertical(horizontal, 500, 400, 127, false));
    }
}
