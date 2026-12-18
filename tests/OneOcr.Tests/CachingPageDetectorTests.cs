using OneImage;
using OneOcr.Detection;
using OneOcr.Layout;

namespace OneOcr.Tests;

public class CachingPageDetectorTests
{
    private sealed class Counting : IPageDetector
    {
        public int Calls;

        public PageDetection Detect(ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
        {
            Calls++;
            return new PageDetection
            {
                Lines = [new DetectedLine(page[0].V, 0, 10, 5, 1f)],
                Regions = [],
                Quarter = 0,
                OrientationConfidence = 1,
            };
        }
    }

    [Fact]
    public void SamePixelsAreDetectedOnceAndEveryCallerGetsItsOwnLists()
    {
        var inner = new Counting();
        var cache = new CachingPageDetector(inner);
        var pixels = new BufferPool<Gray8>(1 << 26, 1);
        var resizers = new ResizerPool();
        Gray8[] a = [new Gray8(7), new Gray8(8), new Gray8(9), new Gray8(10)];
        PageDetection first = cache.Detect(a, 2, 2, pixels, resizers, 1, default);
        first.Lines.Clear();
        PageDetection second = cache.Detect(a.AsSpan(), 2, 2, pixels, resizers, 4, default);
        Assert.Single(second.Lines);
        Assert.Equal(1, inner.Calls);

        // Other pixels, or the same pixels in another shape, are other pages.
        cache.Detect([new Gray8(7), new Gray8(8), new Gray8(9), new Gray8(11)], 2, 2, pixels, resizers, 1, default);
        cache.Detect(a, 4, 1, pixels, resizers, 1, default);
        Assert.Equal(3, inner.Calls);
    }
}
