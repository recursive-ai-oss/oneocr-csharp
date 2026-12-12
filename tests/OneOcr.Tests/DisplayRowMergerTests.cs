using OneImage;
using OneOcr.Detection;
using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>The joining of boxes that the display detector cut one reading into (see <see cref="DisplayRowMerger"/>).</summary>
public class DisplayRowMergerTests
{
    private static PageDetection Seen(params DetectedLine[] lines) => Stripes.Detection(lines);

    private static DisplayRowMerger Merger(params DetectedLine[] lines) => new(new Stripes.StubDetector(Seen(lines)));

    private static PageDetection Run(DisplayRowMerger merger)
    {
        var pool = new BufferPool<Gray8>(1 << 20, 1);
        return merger.Detect(new Gray8[100 * 100], 100, 100, pool, new Layout.ResizerPool(), 1, CancellationToken.None);
    }

    [Fact]
    public void BoxesOfOneRowGetTheirUnionAsAFurtherCandidateAndKeepTheirParts()
    {
        // The date of a clock: two pairs of digits, the second boxed only by its upper part, and a gap of a quarter of the height between them.
        DisplayRowMerger merger = Merger(new DetectedLine(100, 100, 400, 500, 0.7f), new DetectedLine(500, 200, 800, 400, 0.6f));
        PageDetection found = Run(merger);

        Assert.Equal(3, found.Lines.Count);
        DetectedLine union = found.Lines[2];
        Assert.Equal((100, 100, 800, 500), (union.Left, union.Top, union.Right, union.Bottom));
        Assert.Single(merger.Unions);
    }

    [Fact]
    public void BoxesOnDifferentRowsAreNotJoined()
    {
        DisplayRowMerger merger = Merger(new DetectedLine(100, 100, 400, 300, 0.7f), new DetectedLine(100, 400, 400, 600, 0.7f));

        Assert.Equal(2, Run(merger).Lines.Count);
        Assert.Empty(merger.Unions);
    }

    [Fact]
    public void BoxesFarApartAreNotJoined()
    {
        // A gap of a whole height is two readings.
        DisplayRowMerger merger = Merger(new DetectedLine(100, 100, 300, 300, 0.7f), new DetectedLine(500, 100, 700, 300, 0.7f));

        Assert.Equal(2, Run(merger).Lines.Count);
    }

    [Fact]
    public void SmallBoxesAreText()
    {
        DisplayRowMerger merger = Merger(new DetectedLine(100, 100, 130, 112, 0.7f), new DetectedLine(140, 100, 170, 112, 0.7f));

        Assert.Equal(2, Run(merger).Lines.Count);
    }

    [Fact]
    public void AUnionThatIsOnlyItsLargestBoxAddsNothing()
    {
        // A mark inside the box of a line: the union is the line itself.
        DisplayRowMerger merger = Merger(new DetectedLine(100, 100, 700, 400, 0.7f), new DetectedLine(300, 150, 400, 350, 0.6f));

        Assert.Equal(2, Run(merger).Lines.Count);
        Assert.Empty(merger.Unions);
    }

    [Fact]
    public void BoxesThatChainAcrossRowsAreNotOneRow()
    {
        // Each overlaps the next by more than half, but the chain climbs: the union would be far taller than any box.
        DisplayRowMerger merger = Merger(
            new DetectedLine(100, 100, 300, 300, 0.7f), new DetectedLine(320, 200, 520, 400, 0.7f), new DetectedLine(540, 300, 740, 500, 0.7f));

        Assert.Equal(3, Run(merger).Lines.Count);
        Assert.Empty(merger.Unions);
    }
}
