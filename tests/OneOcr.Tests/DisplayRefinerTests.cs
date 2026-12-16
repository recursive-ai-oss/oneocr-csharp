using OneImage;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Models;
using OneOcr.Recognition;

namespace OneOcr.Tests;

public class DisplayRefinerTests
{
    // The page scan is off for the tests of windows, so that they count the refiner's calls on windows alone.
    private static readonly DisplayRefineOptions NoScan = new(Levels: [], TileMin: 0);
    private static readonly DisplayRefineOptions OneTile = new(Levels: [1.0], TileMin: 0);

    // A detector that answers with a fixed detection and remembers the size of the input it was asked about.
    private sealed class Stub(PageDetection answer) : IPageDetector
    {
        public List<(int Width, int Height, byte First)> Calls { get; } = [];

        public PageDetection Detect(ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
        {
            Calls.Add((width, height, page[0].V));
            return answer;
        }
    }

    private static PageDetection Detection(List<DetectedLine> lines, List<DetectedRegion>? regions = null) =>
        new() { Lines = lines, Regions = regions ?? [], Quarter = 0, OrientationConfidence = 1 };

    private static PageDetection Run(IPageDetector detector, int width, int height)
    {
        var page = new Gray8[width * height];
        for (int i = 0; i < page.Length; i++)
        {
            page[i] = new Gray8((byte)(i % width % 251));
        }

        return detector.Detect(page, width, height, new BufferPool<Gray8>(1 << 26, 1), new ResizerPool(), 1, CancellationToken.None);
    }

    [Fact]
    public void ADisplayRegionIsCroppedWithAMarginAndTheRefinersLinesReplaceTheOnesInsideIt()
    {
        var region = new DetectedRegion(8, "display", 200, 100, 400, 200, 0.9f);
        var inside = new DetectedLine(210, 110, 360, 130, 0.5f);
        var outside = new DetectedLine(10, 10, 300, 40, 0.9f);
        var inner = new Stub(Detection([inside, outside], [region]));
        // The refiner answers in crop pixels: one line at (20, 30)-(120, 80) of the crop.
        var refiner = new Stub(Detection([new DetectedLine(20, 30, 120, 80, 0.8f)], [new DetectedRegion(8, "display", 0, 0, 230, 130, 1f)]));
        PageDetection result = Run(new DisplayRefiningDetector(inner, refiner, NoScan), 800, 600);

        // The window grown by 15% of its size on each side: x 170..430, y 85..215.
        Assert.Equal([(260, 130, (byte)170)], refiner.Calls);
        Assert.Contains(result.Lines, l => l.Left == 190 && l.Top == 115 && l.Right == 290 && l.Bottom == 165 && l.InDisplay);
        Assert.DoesNotContain(result.Lines, l => l.Left == 210);
        Assert.Contains(result.Lines, l => l.Left == 10);
        Assert.Single(result.Regions, r => r.Name == "display");
    }

    [Fact]
    public void AClusterOfShortLinesOnAPageWithFewLinesIsAWindowEvenWithoutADisplayClass()
    {
        var inner = new Stub(Detection([new DetectedLine(300, 200, 330, 240, 0.5f), new DetectedLine(340, 205, 372, 243, 0.5f)]));
        var refiner = new Stub(Detection([]));
        PageDetection result = Run(new DisplayRefiningDetector(inner, refiner, new DisplayRefineOptions(Derive: true, Levels: [])), 1000, 800);
        Assert.Single(refiner.Calls);
        // The refiner found nothing, so the page detector's lines stay.
        Assert.Equal(2, result.Lines.Count);
        Assert.Single(result.Regions, r => r.Name == "display");
    }

    [Fact]
    public void ADocumentPageIsNotRefined()
    {
        var lines = Enumerable.Range(0, 60).Select(i => new DetectedLine(50, 20 + (i * 12), 90, 30 + (i * 12), 0.9f)).ToList();
        var refiner = new Stub(Detection([]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection(lines)), refiner, NoScan), 800, 800);
        Assert.Empty(refiner.Calls);
        Assert.Equal(60, result.Lines.Count);
        Assert.Empty(result.Regions);
    }

    [Fact]
    public void AWideLineSeedsNoWindow()
    {
        var refiner = new Stub(Detection([]));
        Run(new DisplayRefiningDetector(new Stub(Detection([new DetectedLine(50, 100, 700, 130, 0.9f)])), refiner, NoScan), 1000, 800);
        Assert.Empty(refiner.Calls);
    }

    [Fact]
    public void ThePageScanReadsAPageWithFewWideLinesAndTheRefinersLinesReplaceOverlappingPageLines()
    {
        // A junk line the page detector made of a readout, and a separate line elsewhere.
        var junk = new DetectedLine(100, 100, 220, 160, 0.4f);
        var elsewhere = new DetectedLine(500, 400, 560, 430, 0.9f);
        var refiner = new Stub(Detection([new DetectedLine(110, 105, 210, 150, 0.8f)], [new DetectedRegion(8, "display", 90, 90, 230, 170, 1f)]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection([junk, elsewhere])), refiner, OneTile), 800, 600);

        Assert.Single(refiner.Calls);
        Assert.DoesNotContain(result.Lines, l => l.Left == 100);
        Assert.Contains(result.Lines, l => l.Left == 110 && l.InDisplay);
        Assert.Contains(result.Lines, l => l.Left == 500);
        Assert.Single(result.Regions, r => r.Name == "display");
    }

    [Fact]
    public void ThePageScanSkipsAPageWithManyWideLinesAndKeepsNothingFromAPageOfText()
    {
        var wide = Enumerable.Range(0, 14).Select(i => new DetectedLine(50, 20 + (i * 40), 700, 40 + (i * 40), 0.9f)).ToList();
        var refiner = new Stub(Detection([]));
        Run(new DisplayRefiningDetector(new Stub(Detection(wide)), refiner, OneTile), 800, 600);
        Assert.Empty(refiner.Calls);

        // A refiner that reports more than 16 lines is reading text (a receipt's columns): the page is left as it was.
        var many = Enumerable.Range(0, 20).Select(i => new DetectedLine(50, 10 + (i * 25), 120, 28 + (i * 25), 0.9f)).ToList();
        var textRefiner = new Stub(Detection(many, [new DetectedRegion(8, "display", 0, 0, 800, 600, 1f)]));
        var own = new DetectedLine(300, 300, 400, 330, 0.9f);
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection([own])), textRefiner, OneTile), 800, 600);
        Assert.Single(result.Lines);
        Assert.Empty(result.Regions);
    }

    private static List<DetectedLine> LabelLines(int count) =>
        [.. Enumerable.Range(0, count).Select(i => new DetectedLine(20, 20 + (i * 40), 220, 40 + (i * 40), 0.9f))];

    [Fact]
    public void APhotoWithPrintedLabelsAroundADisplayIsScannedAndTheReadoutIsKept()
    {
        // Five wide text lines: past the strict gate (at most two), inside the wider one. The refiner reports a display region that is 12% of the page.
        var refiner = new Stub(Detection([new DetectedLine(300, 200, 400, 240, 0.9f)], [new DetectedRegion(8, "display", 250, 150, 550, 350, 0.9f)]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection(LabelLines(5))), refiner, OneTile), 800, 600);
        Assert.Single(refiner.Calls);
        Assert.Contains(result.Lines, l => l.Left == 300 && l.Top == 200 && l.InDisplay);
        Assert.Equal(6, result.Lines.Count);
    }

    [Fact]
    public void OnAPageWithPrintedTextASmallDisplayRegionKeepsNothing()
    {
        // The same page, but the region the refiner reports covers 0.4% of it: that is text, not a device display.
        var refiner = new Stub(Detection([new DetectedLine(300, 200, 340, 225, 0.9f)], [new DetectedRegion(8, "display", 295, 195, 355, 230, 0.9f)]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection(LabelLines(5))), refiner, OneTile), 800, 600);
        Assert.Single(refiner.Calls);
        Assert.Equal(5, result.Lines.Count);
        Assert.DoesNotContain(result.Lines, l => l.InDisplay);
        Assert.Empty(result.Regions);
    }

    [Fact]
    public void AStrictGatePageKeepsASmallDisplayRegion()
    {
        // Two wide lines pass the original gate, which has no area condition.
        var refiner = new Stub(Detection([new DetectedLine(300, 200, 340, 225, 0.9f)], [new DetectedRegion(8, "display", 295, 195, 355, 230, 0.9f)]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection(LabelLines(2))), refiner, OneTile), 800, 600);
        Assert.Contains(result.Lines, l => l.InDisplay);
    }

    [Fact]
    public void AManyLinePageIsNotScannedEvenWithTheWiderGate()
    {
        var refiner = new Stub(Detection([]));
        Run(new DisplayRefiningDetector(new Stub(Detection(LabelLines(14))), refiner, OneTile), 800, 600);
        Assert.Empty(refiner.Calls);
    }

    private static PageDetection RunOn(IPageDetector detector, int width, int height, Func<int, byte> pixel)
    {
        var page = new Gray8[width * height];
        for (int i = 0; i < page.Length; i++)
        {
            page[i] = new Gray8(pixel(i));
        }

        return detector.Detect(page, width, height, new BufferPool<Gray8>(1 << 26, 1), new ResizerPool(), 1, CancellationToken.None);
    }

    private static readonly DetectedRegion LookRegion = new(8, "display", 250, 150, 550, 350, 0.9f);
    private static readonly DetectedLine Readout = new(300, 200, 400, 240, 0.9f);

    [Fact]
    public void ThePageScanOfAWiderGatePageNeedsTheQuickLookToSeeADisplayRegion()
    {
        var refiner = new Stub(Detection([Readout], [LookRegion]));
        var look = new Stub(Detection([], [LookRegion]));
        PageDetection result = RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(10))), refiner, OneTile, look), 800, 600, i => (byte)(i % 251));
        Assert.Single(look.Calls);
        Assert.Single(refiner.Calls);
        Assert.Contains(result.Lines, l => l.Left == 300 && l.InDisplay);

        // A look that sees text lines but no display region: a document, not scanned.
        var textLook = new Stub(Detection(LabelLines(3)));
        var refiner2 = new Stub(Detection([Readout], [LookRegion]));
        result = RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(10))), refiner2, OneTile, textLook), 800, 600, i => (byte)(i % 251));
        Assert.Single(textLook.Calls);
        Assert.Empty(refiner2.Calls);
        Assert.Equal(10, result.Lines.Count);

        // A look that sees nothing at all: a picture of an object, scanned.
        var emptyLook = new Stub(Detection([]));
        var refiner3 = new Stub(Detection([Readout], [LookRegion]));
        result = RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(10))), refiner3, OneTile, emptyLook), 800, 600, i => (byte)(i % 251));
        Assert.Single(emptyLook.Calls);
        Assert.Single(refiner3.Calls);
        Assert.Contains(result.Lines, l => l.Left == 300 && l.InDisplay);
    }

    [Fact]
    public void APageThatPassedTheFirstGateOrHasFewLinesIsScannedWithoutTheQuickLook()
    {
        var look = new Stub(Detection([]));
        var refiner = new Stub(Detection([]));
        RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(2))), refiner, OneTile, look), 800, 600, i => (byte)(i % 251));
        Assert.Empty(look.Calls);
        Assert.Single(refiner.Calls);

        var refiner2 = new Stub(Detection([]));
        RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(8))), refiner2, OneTile, look), 800, 600, i => (byte)(i % 251));
        Assert.Empty(look.Calls);
        Assert.Single(refiner2.Calls);
    }

    [Fact]
    public void ABlockOfTextLinesOfOneHeightIsNotScannedButLinesOfManySizesAre()
    {
        // 24 narrow lines all 20 px tall (no wide lines, so the first gate would scan): running text.
        List<DetectedLine> same = [.. Enumerable.Range(0, 24).Select(i => new DetectedLine(20, 20 + (i * 24), 60, 40 + (i * 24), 0.9f))];
        var refiner = new Stub(Detection([Readout], [LookRegion]));
        PageDetection result = RunOn(new DisplayRefiningDetector(new Stub(Detection(same)), refiner, OneTile), 800, 600, i => (byte)(i % 251));
        Assert.Empty(refiner.Calls);
        Assert.Equal(24, result.Lines.Count);
        Assert.True(DisplayRefiningDetector.IsTextBlock(same));

        // The same count with heights from 10 to 33 px: not a block, scanned.
        List<DetectedLine> varied = [.. Enumerable.Range(0, 24).Select(i => new DetectedLine(20, 20 + (i * 24), 60, 30 + i + (i * 24), 0.9f))];
        Assert.False(DisplayRefiningDetector.IsTextBlock(varied));
        var refiner2 = new Stub(Detection([Readout], [LookRegion]));
        RunOn(new DisplayRefiningDetector(new Stub(Detection(varied)), refiner2, OneTile), 800, 600, i => (byte)(i % 251));
        Assert.NotEmpty(refiner2.Calls);
    }

    [Fact]
    public void ARenderedPageWithOneGrayOverMostOfItIsNotScanned()
    {
        var look = new Stub(Detection([], [LookRegion]));
        var refiner = new Stub(Detection([Readout], [LookRegion]));
        PageDetection result = RunOn(new DisplayRefiningDetector(new Stub(Detection(LabelLines(10))), refiner, OneTile, look), 800, 600, i => i % 7 == 0 ? (byte)40 : (byte)255);
        Assert.Empty(look.Calls);
        Assert.Empty(refiner.Calls);
        Assert.Equal(10, result.Lines.Count);
        Assert.True(DisplayRefiningDetector.FlatShare(new Gray8[100 * 100], 100, 100) >= 1.0);
    }

    [Fact]
    public void TheWindowFinderReadsAPhotoOnceAndTheRefinerReadsOnlyItsWindows()
    {
        var junk = new DetectedLine(100, 100, 220, 160, 0.4f);
        var refiner = new Stub(Detection([new DetectedLine(30, 30, 130, 80, 0.8f)], [new DetectedRegion(8, "display", 0, 0, 260, 130, 1f)]));
        var finder = new Stub(Detection([], [new DetectedRegion(8, "display", 200, 100, 400, 200, 0.9f), new DetectedRegion(8, "display", 210, 110, 380, 190, 0.8f)]));
        PageDetection result = Run(new DisplayRefiningDetector(new Stub(Detection([junk])), refiner, OneTile, finder: finder), 800, 600);

        // One look at the whole picture; the two overlapping proposals are one window, read once (no tile scan beside it).
        Assert.Equal([(800, 600, (byte)0)], finder.Calls);
        Assert.Equal([(260, 130, (byte)170)], refiner.Calls);
        Assert.Contains(result.Lines, l => l.Left == 200 && l.InDisplay);
    }

    [Fact]
    public void ADisplayThatFillsTheCloseUpIsStillAWindowWhenTheFinderProposesIt()
    {
        var refiner = new Stub(Detection([]));
        var finder = new Stub(Detection([], [new DetectedRegion(8, "display", 10, 10, 790, 590, 0.9f)]));
        Run(new DisplayRefiningDetector(new Stub(Detection([])), refiner, OneTile, finder: finder), 800, 600);
        Assert.Single(refiner.Calls);
    }

    [Fact]
    public void WithNoProposalTheRefinerIsNotCalledAndADocumentPageNeverReachesTheFinder()
    {
        var refiner = new Stub(Detection([]));
        var none = new Stub(Detection([]));
        Run(new DisplayRefiningDetector(new Stub(Detection(LabelLines(5))), refiner, OneTile, finder: none), 800, 600);
        Assert.Single(none.Calls);
        Assert.Empty(refiner.Calls);

        var lines = Enumerable.Range(0, 60).Select(i => new DetectedLine(50, 20 + (i * 12), 90, 30 + (i * 12), 0.9f)).ToList();
        var untouched = new Stub(Detection([]));
        Run(new DisplayRefiningDetector(new Stub(Detection(lines)), refiner, OneTile, finder: untouched), 800, 800);
        Assert.Empty(untouched.Calls);
    }

    [Fact]
    public void ThePinNamesTheDisplayWindowFinder()
    {
        BundledModel pin = BundledModels.DisplayWindowFinder;
        Assert.Equal("dbnet-lite-v1", pin.Name);
        Assert.Equal("display-window-finder", pin.Role);
        Assert.Equal("c6a4dac41baca6855437996a4e5ea4c22c3bc3735727c6ddd5e07ae61fbd5938", pin.Sha256);
        Assert.Equal(1373448, pin.Bytes);
        Assert.Equal("dbnet-lite-v1-display-window-finder-0.2.0.onm", pin.Asset);
    }

    [Fact]
    public void ThePinNamesTheDisplayRefiner()
    {
        BundledModel pin = BundledModels.DisplayRefiner;
        Assert.Equal("dbnet-lite-v1", pin.Name);
        Assert.Equal("display-refiner", pin.Role);
        Assert.Equal("0.4.0", pin.Version);
        Assert.Equal("2033d91bece88384edd4734a5475f674c278bb73be53c95efd57ed407c9ef4f5", pin.Sha256);
        Assert.Equal(1372936, pin.Bytes);
        Assert.Equal("dbnet-lite-v1-display-refiner-0.4.0.onm", pin.Asset);
    }
}
