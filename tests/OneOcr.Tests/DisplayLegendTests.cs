using OneOcr.Layout;

namespace OneOcr.Tests;

public class DisplayLegendTests
{
    private static OcrLine Line(string text, OcrBox box, float raw = 0.95f) =>
        new(text, [new OcrWord(text, box, raw, raw, OcrSource.Ocr, [])], [0], box, raw, OcrSource.Ocr);

    private static OcrPage Page(OcrBox? region, params OcrLine[] lines)
    {
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 300, 200), lines, 0.9f);
        OcrRegion[] regions = region is { } r ? [new OcrRegion(OcrRegionRole.Display, r, 0.9f, OcrSource.Ocr, [0])] : [];
        return new OcrPage(0, 400, 300, 72, lines.Length == 0 ? [] : [block], regions);
    }

    private static string[] Texts(OcrPage p) => [.. p.Blocks.SelectMany(b => b.Lines).Select(l => l.Text)];

    [Fact]
    public void LegendsOfTheOrdinaryReadingAreAddedBesideTheReadouts()
    {
        var display = Page(new OcrBox(0, 0, 300, 200), Line("36.0", new OcrBox(20, 40, 200, 120), 0.99f));
        var ordinary = Page(null, Line("mmol/L", new OcrBox(30, 150, 120, 175)), Line("FORA 6 Connect", new OcrBox(30, 5, 200, 25)), Line("Genus", new OcrBox(220, 100, 290, 190)), Line("36.0", new OcrBox(25, 45, 195, 118)), Line("Gen", new OcrBox(320, 10, 360, 30)));
        OcrPage merged = DisplayFallback.AddLegends(ordinary, display);
        // The readout is the display reading's; a line with a digit, a line over a readout and a line outside the display region are not legends.
        Assert.Equal(["36.0", "mmol/L"], Texts(merged));
        Assert.Same(display.Blocks[0], merged.Blocks[0]);
    }

    [Fact]
    public void AWeakOrMostlyNonLetterLineIsNotALegend()
    {
        var display = Page(new OcrBox(0, 0, 300, 200), Line("36.0", new OcrBox(20, 40, 200, 120)));
        var ordinary = Page(null, Line("Time", new OcrBox(30, 150, 120, 175), 0.5f), Line("::-", new OcrBox(30, 180, 80, 195)), Line("AM", new OcrBox(200, 150, 240, 175)));
        Assert.Same(display, DisplayFallback.AddLegends(ordinary, display));
    }

    [Fact]
    public void NoDisplayRegionOrAnotherPictureSizeAddsNothing()
    {
        var ordinary = Page(null, Line("mmol/L", new OcrBox(30, 150, 120, 175)));
        var noRegion = Page(null, Line("36.0", new OcrBox(20, 40, 200, 120)));
        Assert.Same(noRegion, DisplayFallback.AddLegends(ordinary, noRegion));
        var other = new OcrPage(0, 500, 300, 72, noRegion.Blocks, [new OcrRegion(OcrRegionRole.Display, new OcrBox(0, 0, 300, 200), 0.9f, OcrSource.Ocr, [0])]);
        Assert.Same(other, DisplayFallback.AddLegends(ordinary, other));
    }

    [Fact]
    public void ALegendBesideTheWindowOrInsideAWideReadoutBoxIsKept()
    {
        // The window is 200 wide; a legend 40 pixels left of it is within a quarter of its width. The readout's box is loose and holds a legend printed between its digits.
        var display = Page(new OcrBox(100, 0, 300, 200), Line("36.0", new OcrBox(110, 10, 290, 190), 0.99f));
        var ordinary = Page(null, Line("Temp:", new OcrBox(30, 80, 80, 100)), Line("Gen", new OcrBox(150, 90, 190, 105)), Line("Far", new OcrBox(0, 80, 30, 100)));
        Assert.Equal(["36.0", "Temp:", "Gen"], Texts(DisplayFallback.AddLegends(ordinary, display)));
    }

    [Fact]
    public void ALegendReplacesADigitFreeLineOfTheDisplayReadingOverTheSameInk()
    {
        var display = Page(new OcrBox(0, 0, 300, 200), Line("36.0", new OcrBox(120, 10, 290, 100), 0.99f), Line("I ime", new OcrBox(20, 150, 100, 175), 0.9f));
        var ordinary = Page(null, Line("Time:", new OcrBox(18, 148, 104, 178), 0.99f));
        Assert.Equal(["36.0", "Time:"], Texts(DisplayFallback.AddLegends(ordinary, display)));
    }
}
