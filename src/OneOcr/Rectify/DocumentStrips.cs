namespace OneOcr.Rectify;

/// <summary>
/// Four edge strips of one candidate outline for the candidate ranker: for each side, the picture sampled in a band that follows the side, so a
/// network can see how well the side sits on a step of the picture. Strip k belongs to the side from corner k to corner k + 1 (corners clockwise).
/// </summary>
internal static class DocumentStrips
{
    /// <summary>Samples along each side.</summary>
    public const int Length = 96;

    /// <summary>Samples across each side: row 0 is the farthest outside, row 23 the farthest inside, the side itself lies between rows 11 and 12.</summary>
    public const int Rows = 24;

    /// <summary>Half the band's width as a share of the picture's diagonal (0.5% of the diagonal per row).</summary>
    public const double Reach = 0.06;

    /// <summary>The four strips, side by side: 4 x Rows x Length bytes, strip-major, row-major.</summary>
    public static byte[] Make(WorkImage work, FoundOutline outline, int width, int height)
    {
        var result = new byte[4 * Rows * Length];
        double[] x = [outline.Corners.P0.X, outline.Corners.P1.X, outline.Corners.P2.X, outline.Corners.P3.X];
        double[] y = [outline.Corners.P0.Y, outline.Corners.P1.Y, outline.Corners.P2.Y, outline.Corners.P3.Y];
        double area = 0;
        for (int i = 0; i < 4; i++)
        {
            int j = (i + 1) & 3;
            area += (x[i] * y[j]) - (x[j] * y[i]);
        }

        double sign = area >= 0 ? 1.0 : -1.0;
        double diagonal = Math.Sqrt(((double)width * width) + ((double)height * height));
        double reach = Reach * diagonal;
        for (int k = 0; k < 4; k++)
        {
            int n = (k + 1) & 3;
            double dx = x[n] - x[k], dy = y[n] - y[k];
            double len = Math.Sqrt((dx * dx) + (dy * dy));
            double nx = len > 1e-9 ? sign * -dy / len : 0, ny = len > 1e-9 ? sign * dx / len : 0;
            for (int r = 0; r < Rows; r++)
            {
                double across = (-reach) + ((r + 0.5) * (2 * reach / Rows));
                for (int c = 0; c < Length; c++)
                {
                    double t = (c + 0.5) / Length;
                    double px = x[k] + (t * dx) + (across * nx), py = y[k] + (t * dy) + (across * ny);
                    double v = Sample(work, (px / work.Factor) - 0.5, (py / work.Factor) - 0.5);
                    result[(((k * Rows) + r) * Length) + c] = (byte)Math.Clamp((int)Math.Floor(v + 0.5), 0, 255);
                }
            }
        }

        return result;
    }

    // Bilinear sample of the gray work picture ((77 R + 150 G + 29 B) / 256) at work-pixel coordinates, edge pixels repeated outside.
    private static double Sample(WorkImage w, double fx, double fy)
    {
        fx = Math.Clamp(fx, 0, w.Width - 1);
        fy = Math.Clamp(fy, 0, w.Height - 1);
        int x0 = (int)fx, y0 = (int)fy;
        int x1 = Math.Min(x0 + 1, w.Width - 1), y1 = Math.Min(y0 + 1, w.Height - 1);
        double ax = fx - x0, ay = fy - y0;
        double top = (Gray(w, x0, y0) * (1 - ax)) + (Gray(w, x1, y0) * ax);
        double bottom = (Gray(w, x0, y1) * (1 - ax)) + (Gray(w, x1, y1) * ax);
        return (top * (1 - ay)) + (bottom * ay);
    }

    private static double Gray(WorkImage w, int x, int y)
    {
        int i = (y * w.Width) + x;
        return ((77.0 * w.R[i]) + (150.0 * w.G[i]) + (29.0 * w.B[i])) / 256.0;
    }
}
