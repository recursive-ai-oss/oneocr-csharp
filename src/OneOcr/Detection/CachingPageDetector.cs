using System.Buffers.Binary;
using OneImage;
using OneOcr.Kernels;
using OneOcr.Layout;

namespace OneOcr.Detection;

/// <summary>
/// Remembers what a page detector found on the pages it has seen during one call, so the same pixels are never detected twice. A photo of a device is read once as an ordinary page
/// and once with the display stages; both readings look at the same straightened pages (the head's first look and every angle tried), and the detector is deterministic, so the
/// second reading takes the first one's detections from here. The key is the page size plus two independent 64-bit hashes of its pixels, and a hit hands out copies of the
/// lists so no reader can change what the next one gets.
/// </summary>
internal sealed class CachingPageDetector : IPageDetector
{
    private readonly IPageDetector _inner;
    private readonly object _gate = new();
    private readonly Dictionary<(int Width, int Height, ulong A, ulong B), PageDetection> _seen = [];

    public CachingPageDetector(IPageDetector inner) => _inner = inner;

    /// <summary>The detector behind the cache.</summary>
    public IPageDetector Inner => _inner;

    public bool HasDisplayClass => _inner.HasDisplayClass;

    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        (ulong a, ulong b) = Hash(PixelSpans.AsBytes(page));
        var key = (width, height, a, b);
        lock (_gate)
        {
            if (_seen.TryGetValue(key, out PageDetection? known))
            {
                return Copy(known);
            }
        }

        PageDetection found = _inner.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
        lock (_gate)
        {
            _seen[key] = Copy(found);
        }

        return found;
    }

    internal static PageDetection Copy(PageDetection d) => new()
    {
        Lines = [.. d.Lines], Regions = [.. d.Regions], Quarter = d.Quarter, OrientationConfidence = d.OrientationConfidence, Sigma = d.Sigma, Junk = d.Junk, RuleApplied = d.RuleApplied,
    };

    // Two multiplicative hashes of the bytes, eight at a time, with different odd multipliers and rotations.
    internal static (ulong A, ulong B) Hash(ReadOnlySpan<byte> bytes)
    {
        ulong a = 0x9E3779B97F4A7C15UL ^ (ulong)bytes.Length, b = 0xC2B2AE3D27D4EB4FUL + (ulong)bytes.Length;
        int i = 0;
        for (; i + 8 <= bytes.Length; i += 8)
        {
            ulong v = BinaryPrimitives.ReadUInt64LittleEndian(bytes.Slice(i, 8));
            a = (System.Numerics.BitOperations.RotateLeft(a, 29) ^ v) * 0xFF51AFD7ED558CCDUL;
            b = (System.Numerics.BitOperations.RotateLeft(b, 31) + v) * 0xC4CEB9FE1A85EC53UL;
        }

        for (; i < bytes.Length; i++)
        {
            a = (System.Numerics.BitOperations.RotateLeft(a, 29) ^ bytes[i]) * 0xFF51AFD7ED558CCDUL;
            b = (System.Numerics.BitOperations.RotateLeft(b, 31) + bytes[i]) * 0xC4CEB9FE1A85EC53UL;
        }

        return (a ^ (a >> 32), b ^ (b >> 29));
    }
}
