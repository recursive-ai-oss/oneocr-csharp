using System.Security.Cryptography;
using System.Threading.Tasks;
using OneImage;
using OneOcr.Rectify;

namespace OneOcr.Tests;

public class OutlinePlanesTests
{
    // A light tilted sheet with print on a darker textured table, drawn with a fixed generator so the planes have a fixed hash.
    private static Image Picture(int width, int height)
    {
        var px = new Rgb24[width * height];
        uint s = 777;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                s = (s * 1664525) + 1013904223;
                int noise = (int)((s >> 24) % 7) - 3;
                // Inside a parallelogram: 0.1w + 0.08 y <= x <= 0.8w + 0.08 y and 0.15h <= y <= 0.85h.
                double left = (0.1 * width) + (0.08 * y), right = (0.8 * width) + (0.08 * y);
                bool inside = x >= left && x <= right && y >= 0.15 * height && y <= 0.85 * height;
                int v = (inside ? 226 : 205) + noise;
                if (inside && (y / 9) % 3 == 0 && (x / 5) % 4 != 0)
                {
                    v -= 110;
                }

                px[(y * width) + x] = new Rgb24((byte)v, (byte)(v - 4), (byte)(v - 9));
            }
        }

        return Image.FromPixels<Rgb24>(px, width, height);
    }

    private static byte[] Planes(bool pale, bool hough, out OutlineEngine.Placement p) =>
        OutlineEngine.Planes(Picture(640, 480), new ImageRect(0, 0, 640, 480), 320, 16, pale, hough, out p, CancellationToken.None);

    [Fact]
    public void PlanesHaveTheDocumentedLayout()
    {
        byte[] planes = Planes(true, true, out OutlineEngine.Placement p);
        const int area = 320 * 320;
        Assert.Equal(10 * area, planes.Length);
        Assert.Equal(288, p.ScaledWidth);
        Assert.Equal(216, p.ScaledHeight);
        // Outside the placed picture every colour and pale plane holds the background level; the line plane is drawn across it.
        for (int plane = 0; plane < 9; plane++)
        {
            Assert.Equal(128, planes[(plane * area) + 0]);
        }

        // The colour planes carry the scaled picture.
        Assert.NotEqual(128, planes[((p.Y0 + 100) * 320) + p.X0 + 100]);
        int lit = planes.Skip(9 * area).Count(b => b > 0);
        Assert.InRange(lit, 800, area / 2);
        Assert.InRange(planes.Skip(9 * area).Max(), 120, 255);
        // Without the optional planes the leading planes are unchanged.
        byte[] plain = Planes(false, false, out _);
        Assert.Equal(3 * area, plain.Length);
        Assert.True(plain.AsSpan().SequenceEqual(planes.AsSpan(0, 3 * area)));
        byte[] paleOnly = Planes(true, false, out _);
        Assert.True(paleOnly.AsSpan().SequenceEqual(planes.AsSpan(0, 9 * area)));
    }

    [Fact]
    public void PlanesAreTheSameOnEveryThreadAndEveryRun()
    {
        string want = Convert.ToHexStringLower(SHA256.HashData(Planes(true, true, out _)));
        var got = new string[6];
        Parallel.For(0, got.Length, new ParallelOptions { MaxDegreeOfParallelism = 6 }, i => got[i] = Convert.ToHexStringLower(SHA256.HashData(Planes(true, true, out _))));
        Assert.All(got, g => Assert.Equal(want, g));
        // The hash is the same on every kernel path and operating system (the suite is also run with the vector paths switched off).
        Assert.Equal(GoldenHash[..32], want[..32]);
        Assert.Equal(GoldenHash[32..], want[32..]);
    }

    private const string GoldenHash = "ca92e6a7f4e38acbfaa1f7fc833eb0bd44a821fe27dff9bc9199225e57b462fa";
}
