using OneImage;

namespace OneOcr.Rectify;

internal static partial class DocumentOutlineFinder
{
    /// <summary>Strongest Hough lines drawn into the line plane.</summary>
    public const int PlaneLineCount = 16;

    /// <summary>Half-width in canvas pixels of the tent profile a line is drawn with (full width 3).</summary>
    public const double PlaneLineHalfWidth = 1.5;

    /// <summary>The value a plane holds outside the placed picture, and the neutral level of the re-expressed channels.</summary>
    public const byte PlaneBackground = 128;

    /// <summary>Number of 8-bit planes: 3 colour, 6 pale-pass channels when <paramref name="pale"/>, 1 line plane when <paramref name="hough"/>.</summary>
    public static int PlaneCount(bool pale, bool hough) => 3 + (pale ? 6 : 0) + (hough ? 1 : 0);

    /// <summary>
    /// The input planes of an outline model at its canvas, as 8-bit values in plane-major order, <c>[plane][canvas][canvas]</c>
    /// (the contract is in <c>document-outline-v1.md</c>, "Input planes"). Plane 0..2 are R, G, B of the placed picture; with
    /// <paramref name="pale"/> planes 3..5 are the smoothed and equalised luma and opponent channels and 6..8 the smoothed and locally
    /// normalised ones (the two passes of <see cref="PaleCandidates"/>), computed on the placed picture alone; with <paramref name="hough"/> the last
    /// plane draws the strongest Hough lines of the placed picture, each across the whole canvas.
    /// All arithmetic is plain float or double without fused multiply-add in a fixed order, and the only other step is a rounding to whole levels, so
    /// the planes are identical on every path and degree.
    /// </summary>
    /// <param name="scaled">The picture after scaling to its placed size, row-major.</param>
    /// <param name="sw">Its width.</param>
    /// <param name="sh">Its height.</param>
    /// <param name="canvas">The canvas side.</param>
    /// <param name="x0">Left edge of the placed picture on the canvas.</param>
    /// <param name="y0">Top edge of the placed picture on the canvas.</param>
    /// <param name="pale">Add the pale-pass planes.</param>
    /// <param name="hough">Add the line plane.</param>
    public static byte[] BuildPlanes(Rgb24[] scaled, int sw, int sh, int canvas, int x0, int y0, bool pale, bool hough)
    {
        int planes = PlaneCount(pale, hough);
        int area = checked(canvas * canvas);
        var result = new byte[checked(planes * area)];
        Array.Fill(result, PlaneBackground, 0, (planes - (hough ? 1 : 0)) * area);

        int n = sw * sh;
        var r = new float[n];
        var g = new float[n];
        var b = new float[n];
        for (int i = 0; i < n; i++)
        {
            r[i] = scaled[i].R;
            g[i] = scaled[i].G;
            b[i] = scaled[i].B;
            int o = ((y0 + (i / sw)) * canvas) + x0 + (i % sw);
            result[o] = scaled[i].R;
            result[area + o] = scaled[i].G;
            result[(2 * area) + o] = scaled[i].B;
        }

        var work = new WorkImage(sw, sh, 1, r, g, b);
        int plane = 3;
        if (pale)
        {
            foreach (Tonal tonal in new[] { Tonal.SmoothOpponentEqualise, Tonal.WideLocalNormalOpponent })
            {
                WorkImage m = Remap(work, tonal);
                foreach (float[] channel in new[] { m.R, m.G, m.B })
                {
                    for (int i = 0; i < n; i++)
                    {
                        int o = ((y0 + (i / sw)) * canvas) + x0 + (i % sw);
                        result[(plane * area) + o] = (byte)Math.Clamp(Math.Round(channel[i], MidpointRounding.ToEven), 0, 255);
                    }

                    plane++;
                }
            }
        }

        if (hough)
        {
            DrawLines(work, canvas, x0, y0, result.AsSpan(plane * area, area));
        }

        return result;
    }

    // Tent profile: value = weight * max(0, 1 - distance / halfWidth) with weight = votes / votes of the strongest line, the maximum over lines, 255 times it rounded.
    private static void DrawLines(WorkImage work, int canvas, int x0, int y0, Span<byte> plane)
    {
        int w = work.Width, h = work.Height;
        if (w < 3 || h < 3)
        {
            return;
        }

        Edges edges = Edges.Compute(work);
        if (edges.Count < 50)
        {
            return;
        }

        List<Line> lines = HoughLines(edges, w, h, out int topCount);
        int count = Math.Min(PlaneLineCount, topCount);
        if (count == 0)
        {
            return;
        }

        double cx = w / 2.0, cy = h / 2.0, top = lines[0].Votes;
        for (int k = 0; k < count; k++)
        {
            Line l = lines[k];
            double weight = l.Votes / top;
            // The line is x cos t + y sin t = rho with x, y measured from the picture centre in picture pixel-centre units; a canvas pixel centre
            // (u + 0.5, v + 0.5) is the picture point (u + 0.5 - x0 - cx, v + 0.5 - y0 - cy).
            double offset = ((0.5 - x0 - cx) * l.Cos) + ((0.5 - y0 - cy) * l.Sin) - l.Rho;
            for (int v = 0; v < canvas; v++)
            {
                for (int u = 0; u < canvas; u++)
                {
                    double d = Math.Abs((u * l.Cos) + (v * l.Sin) + offset);
                    if (d >= PlaneLineHalfWidth)
                    {
                        continue;
                    }

                    byte q = (byte)Math.Round(255.0 * weight * (1.0 - (d / PlaneLineHalfWidth)), MidpointRounding.ToEven);
                    if (q > plane[(v * canvas) + u])
                    {
                        plane[(v * canvas) + u] = q;
                    }
                }
            }
        }
    }
}
