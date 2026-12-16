using OneImage;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Model;
using OneOcr.Recognition;

namespace OneOcr.Tests;

public class DisplayTileTests
{
    private static readonly DisplayRefineOptions NoScan = new(Levels: [], TileMin: 400);

    // A refiner that answers call by call: the single read of the window first, then the four tiles (0,0), (0,0.4), (0.4,0), (0.4,0.4).
    private sealed class Scripted(Func<int, int, int, PageDetection> answer) : IPageDetector
    {
        public List<(int Width, int Height)> Calls { get; } = [];

        public PageDetection Detect(ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
        {
            Calls.Add((width, height));
            return answer(Calls.Count - 1, width, height);
        }
    }

    private sealed class Fixed(PageDetection answer) : IPageDetector
    {
        public PageDetection Detect(ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken) => answer;
    }

    private static PageDetection Read(int width, int height, params DetectedLine[] lines) =>
        new() { Lines = [.. lines], Regions = [new DetectedRegion(8, "display", 0, 0, width, height, 1f)], Quarter = 0, OrientationConfidence = 1 };

    // A window of 600 x 400 pixels at (200, 100); with the 15% margin its crop is x 110..890, y 40..560 (780 x 520).
    private static PageDetection Inner() =>
        new() { Lines = [], Regions = [new DetectedRegion(8, "display", 200, 100, 800, 500, 0.9f)], Quarter = 0, OrientationConfidence = 1 };

    private static PageDetection Run(IPageDetector refiner, int width = 1000, int height = 700)
    {
        var page = new Gray8[width * height];
        return new DisplayRefiningDetector(new Fixed(Inner()), refiner, NoScan).Detect(page, width, height, new BufferPool<Gray8>(1 << 26, 1), new ResizerPool(), 1, CancellationToken.None);
    }

    [Fact]
    public void ABigWindowIsAlsoReadInFourTilesOfSixTenthsOfItsSide()
    {
        var refiner = new Scripted((_, w, h) => Read(w, h));
        Run(refiner);
        Assert.Equal([(780, 520), (468, 312), (468, 312), (468, 312), (468, 312)], refiner.Calls);
    }

    [Fact]
    public void AWindowUnderTheThresholdIsReadOnce()
    {
        var refiner = new Scripted((_, w, h) => Read(w, h));
        var page = new Gray8[1000 * 700];
        var small = new PageDetection { Lines = [], Regions = [new DetectedRegion(8, "display", 200, 100, 400, 200, 0.9f)], Quarter = 0, OrientationConfidence = 1 };
        new DisplayRefiningDetector(new Fixed(small), refiner, NoScan).Detect(page, 1000, 700, new BufferPool<Gray8>(1 << 26, 1), new ResizerPool(), 1, CancellationToken.None);
        Assert.Single(refiner.Calls);
    }

    [Fact]
    public void ALineOnlyTheTilesFindIsACandidateInPageCoordinatesAndOneInTwoTilesIsKeptOnce()
    {
        // One readout at page (450, 260)-(550, 300), inside the overlap of tile (0, 0) (origin 110, 40) and tile (0.4, 0.4) (origin 422, 248), seen by both with 2 pixels of difference.
        var refiner = new Scripted((call, w, h) => call switch
        {
            1 => Read(w, h, new DetectedLine(340, 220, 440, 260, 0.9f)),
            4 => Read(w, h, new DetectedLine(28, 12, 126, 52, 0.8f)),
            _ => Read(w, h),
        });
        PageDetection result = Run(refiner);
        DetectedLine found = Assert.Single(result.Lines);
        Assert.True(found.TileCandidate);
        Assert.True(found.InDisplay);
        Assert.Equal((450, 260, 550, 300), (found.Left, found.Top, found.Right, found.Bottom));
    }

    [Fact]
    public void ATileLineThatEndsOnACutOrRepeatsALineOfTheSingleReadIsNotACandidate()
    {
        var refiner = new Scripted((call, w, h) => call switch
        {
            // single read: a line at crop (100, 100)-(200, 140), page (210, 140)-(310, 180)
            0 => Read(w, h, new DetectedLine(100, 100, 200, 140, 0.9f)),
            // tile (0,0), tile origin page (110, 40): the same readout at (100, 100)-(200, 140) of the tile; a line touching the tile's right cut; one touching its bottom cut; a fragment inside the readout
            1 => Read(w, h, new DetectedLine(100, 100, 200, 140, 0.9f), new DetectedLine(400, 20, 467, 60, 0.9f), new DetectedLine(20, 280, 90, 311, 0.9f),
                new DetectedLine(130, 110, 170, 130, 0.9f)),
            // tile (0.4, 0.4), origin page (422, 248): a line touching its left cut
            4 => Read(w, h, new DetectedLine(1, 100, 80, 140, 0.9f)),
            _ => Read(w, h),
        });
        PageDetection result = Run(refiner);
        Assert.DoesNotContain(result.Lines, l => l.TileCandidate);
        Assert.Single(result.Lines);
    }

    [Fact]
    public void ATileCandidateIsKeptOnlyWhenTheDisplayRecognizerReadsItWithConfidenceAndADigit()
    {
        static LineWords Reading(string text, float raw) => new(text, raw, [new RecognizedWord(text, 0, 10, 0.5f, raw, OcrScript.Latin, text.Length, [])]);
        Assert.True(DisplayFallback.KeepsTileLine(Reading("36.0", 0.97f)));
        Assert.True(DisplayFallback.KeepsTileLine(Reading("36.0", 0.95f)));
        Assert.False(DisplayFallback.KeepsTileLine(Reading("36.0", 0.94f)));
        Assert.False(DisplayFallback.KeepsTileLine(Reading("AM", 0.99f)));
    }

    [Fact]
    public void ATileCandidateIsSecondaryLikeALineRecoveredFromFaintText()
    {
        Assert.True(new DetectedLine(0, 0, 10, 10, 0.9f, TileCandidate: true).Secondary);
        Assert.True(new DetectedLine(0, 0, 10, 10, 0.9f, MinConfidence: 0.9f).Secondary);
        Assert.False(new DetectedLine(0, 0, 10, 10, 0.9f, InDisplay: true).Secondary);
    }
}
