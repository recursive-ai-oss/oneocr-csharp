using OneOcr.Detection;
using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>
/// A readout of pale lit segments on a light panel, in a picture whose dark bezel puts the page-wide threshold inside the segments: only the darkest rows of the digits
/// count as ink there, and the line was cut to a strip across their tops. The line's own threshold gives the whole digit height back.
/// </summary>
public class DisplayOwnInkTests
{
    private const int Width = 300, Height = 200, PageThreshold = 128;

    // A dark bezel round a light panel (240), three digit-sized blocks of lit segments: the top 20 rows of each are a little darker (100) than the rest (150).
    private static byte[] Panel()
    {
        var page = new byte[Width * Height];
        Array.Fill(page, (byte)20);
        for (int y = 10; y < Height - 10; y++)
        {
            for (int x = 10; x < Width - 10; x++)
            {
                page[(y * Width) + x] = 240;
            }
        }

        for (int d = 0; d < 3; d++)
        {
            for (int y = 50; y < 150; y++)
            {
                for (int x = 60 + (d * 60); x < 100 + (d * 60); x++)
                {
                    page[(y * Width) + x] = y < 70 ? (byte)100 : (byte)150;
                }
            }
        }

        return page;
    }

    private static readonly DetectedLine Line = new(40, 40, 260, 160, 0.9f, InDisplay: true);

    [Fact]
    public void ABandCutToTheTopOfThePaleDigitsGetsTheirWholeHeight()
    {
        byte[] page = Panel();
        var boxes = new List<LineBox>();
        DetectorLines.InkBoxes(Line, page, Width, Height, PageThreshold, false, boxes);
        Assert.Equal(20, boxes[0].Height);

        LocalInk? own = DetectorLines.DisplayOwnInk(Line, page, Width, Height, PageThreshold, false, boxes, null, 0, Width);
        Assert.NotNull(own);
        Assert.Equal(50, boxes[0].Y);
        Assert.Equal(100, boxes[0].Height);
    }

    [Fact]
    public void ABandThatAlreadyFillsMostOfTheBoxIsLeftAlone()
    {
        byte[] page = Panel();
        for (int y = 70; y < 150; y++)
        {
            for (int x = 60; x < 220; x++)
            {
                if (page[(y * Width) + x] == 150)
                {
                    page[(y * Width) + x] = 100;
                }
            }
        }

        var boxes = new List<LineBox>();
        DetectorLines.InkBoxes(Line, page, Width, Height, PageThreshold, false, boxes);
        LineBox before = boxes[0];
        Assert.Equal(100, before.Height);
        Assert.Null(DetectorLines.DisplayOwnInk(Line, page, Width, Height, PageThreshold, false, boxes, null, 0, Width));
        Assert.Equal(before, boxes[0]);
    }

    [Fact]
    public void ALineWithNoContrastOfItsOwnKeepsItsBand()
    {
        // The same strip of ink over a flat box: no second class to find.
        var page = new byte[Width * Height];
        Array.Fill(page, (byte)200);
        for (int y = 50; y < 70; y++)
        {
            for (int x = 60; x < 220; x++)
            {
                page[(y * Width) + x] = 100;
            }
        }

        var boxes = new List<LineBox>();
        DetectorLines.InkBoxes(Line, page, Width, Height, PageThreshold, false, boxes);
        LineBox before = boxes[0];
        DetectorLines.DisplayOwnInk(Line, page, Width, Height, PageThreshold, false, boxes, null, 0, Width);
        Assert.Equal(before.Height, boxes[0].Height);
    }
}
