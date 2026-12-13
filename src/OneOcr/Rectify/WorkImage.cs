using OneImage;

namespace OneOcr.Rectify;

/// <summary>The image shrunk by a whole factor to the size the outline search works at: area-averaged colour channels.</summary>
internal sealed class WorkImage
{
    public WorkImage(int width, int height, int factor, float[] r, float[] g, float[] b)
    {
        Width = width;
        Height = height;
        Factor = factor;
        R = r;
        G = g;
        B = b;
    }

    public int Width { get; }

    public int Height { get; }

    /// <summary>Source pixels per working pixel along each axis.</summary>
    public int Factor { get; }

    public float[] R { get; }

    public float[] G { get; }

    public float[] B { get; }

    /// <summary>The longest side the search works at; larger images are averaged down by a whole factor to between half of it and it.</summary>
    public const int MaxSide = 480;

    /// <summary>Smaller images than this (after shrinking) are not searched.</summary>
    public const int MinSide = 48;

    public static WorkImage? Create(Image image, int width, int height, CancellationToken cancellationToken)
    {
        int factor = (Math.Max(width, height) + MaxSide - 1) / MaxSide;
        int ww = width / factor, hh = height / factor;
        if (Math.Min(ww, hh) < MinSide)
        {
            return null;
        }

        var r = new float[ww * hh];
        var g = new float[ww * hh];
        var b = new float[ww * hh];
        const int stripRows = 4;
        int sourceWidth = ww * factor;
        var strip = new Rgb24[checked(sourceWidth * factor * stripRows)];
        float norm = 1f / (factor * factor);
        for (int y0 = 0; y0 < hh; y0 += stripRows)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int rows = Math.Min(stripRows, hh - y0);
            int sourceRows = rows * factor;
            ImageGuard.Run(() => image.CopyPixelsTo<Rgb24>(strip.AsSpan(0, sourceWidth * sourceRows), new ImageRect(0, y0 * factor, sourceWidth, sourceRows), useRegionCache: false, 0, cancellationToken));
            for (int wy = 0; wy < rows; wy++)
            {
                for (int wx = 0; wx < ww; wx++)
                {
                    int sr = 0, sg = 0, sb = 0;
                    for (int fy = 0; fy < factor; fy++)
                    {
                        int row = (((wy * factor) + fy) * sourceWidth) + (wx * factor);
                        for (int fx = 0; fx < factor; fx++)
                        {
                            Rgb24 p = strip[row + fx];
                            sr += p.R;
                            sg += p.G;
                            sb += p.B;
                        }
                    }

                    int o = ((y0 + wy) * ww) + wx;
                    r[o] = sr * norm;
                    g[o] = sg * norm;
                    b[o] = sb * norm;
                }
            }
        }

        return new WorkImage(ww, hh, factor, r, g, b);
    }
}
