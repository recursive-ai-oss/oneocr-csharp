namespace OneOcr.Rectify;

/// <summary>Measurement knobs of the guided search; constants in normal use.</summary>
internal static class OutlineTuning
{
    /// <summary>Whether the prior's sides are moved to the nearest strong edges.</summary>
    public static bool RefinePrior = true;

    /// <summary>Largest move of a side's end, as a share of the picture's diagonal.</summary>
    public static double SnapReach = 0.05;

    /// <summary>Weight of the distance from the prior when a side is moved (per share of the reach).</summary>
    public static double SnapPenalty = 0.15;

    /// <summary>The least confidence of the model's own outline for it to be used at all.</summary>
    public static double Gate = 0.5;

    /// <summary>The model's presence probability above which a picture counts as holding a document even without a usable outline of its own.</summary>
    public static double PresentGate = 2;

    /// <summary>Sets a knob by name (measurements only).</summary>
    public static void Set(string name, double value)
    {
        switch (name)
        {
            case "refine": RefinePrior = value != 0; break;
            case "reach": SnapReach = value; break;
            case "penalty": SnapPenalty = value; break;
            case "gate": Gate = value; break;
            case "pgate": PresentGate = value; break;
            default: throw new ArgumentException("Unknown knob " + name);
        }
    }
}

internal static partial class DocumentOutlineFinder
{
    private static Quad? FromCorners(OcrPoint[] p, int w, int h, double areaTotal)
    {
        double minSide = Math.Max(16, 0.06 * Math.Min(w, h));
        double area = Convex(p[0], p[1], p[2], p[3], minSide);
        if (area <= 0 || area < MinAreaFraction * areaTotal || area > MaxAreaFraction * areaTotal)
        {
            return null;
        }

        return new Quad { P0 = p[0], P1 = p[1], P2 = p[2], P3 = p[3], Area = area };
    }

    // Each side of the prior is moved, both ends independently along the side's normal, to where the edge pixels square to it are most numerous
    // and strongest along the whole side; the new corners are where neighbouring sides meet.
    private static OcrPoint[] SnapSides(Edges e, OcrPoint[] prior, int w, int h, double diagonal)
    {
        double reach = OutlineTuning.SnapReach * diagonal;
        var lines = new (OcrPoint A, OcrPoint B)[4];
        for (int s = 0; s < 4; s++)
        {
            OcrPoint a = prior[s], b = prior[(s + 1) & 3];
            double dx = b.X - a.X, dy = b.Y - a.Y, len = Math.Sqrt((dx * dx) + (dy * dy));
            if (len < 8)
            {
                return prior;
            }

            double ux = dx / len, uy = dy / len, nx = -uy, ny = ux;
            double normalDeg = DocMath.Atan2Degrees(ny, nx);
            if (normalDeg < 0)
            {
                normalDeg += 180;
            }

            int samples = Math.Max(8, (int)(len / 1.5));
            int steps = (int)Math.Ceiling(reach);
            double cap = 3 * e.Threshold;
            double bestScore = double.MinValue;
            int bestA = 0, bestB = 0;
            // The strength of the edge support at each sample for each normal offset, computed once.
            var support = new float[samples, (2 * steps) + 1];
            for (int i = 0; i < samples; i++)
            {
                double t = 0.04 + (0.92 * i / (samples - 1));
                double px = a.X + (dx * t), py = a.Y + (dy * t);
                for (int d = -steps; d <= steps; d++)
                {
                    int ix = (int)Math.Round(px + (nx * d)), iy = (int)Math.Round(py + (ny * d));
                    if (ix < 1 || iy < 1 || ix >= w - 1 || iy >= h - 1)
                    {
                        continue;
                    }

                    int o = (iy * w) + ix;
                    float m = e.Magnitude[o];
                    if (m < e.Threshold || Fold(e.Angle[o] - normalDeg) > 14)
                    {
                        continue;
                    }

                    support[i, d + steps] = (float)(Math.Min(m, cap) / cap);
                }
            }

            for (int da = -steps; da <= steps; da++)
            {
                for (int db = -steps; db <= steps; db++)
                {
                    double sum = 0;
                    for (int i = 0; i < samples; i++)
                    {
                        double t = (double)i / (samples - 1);
                        double d = (da * (1 - t)) + (db * t);
                        int d0 = (int)Math.Floor(d), d1 = d0 + 1;
                        // Nearest of the two integer offsets with a small tolerance of one step on either side.
                        float v0 = At(support, i, d0 + steps, steps), v1 = At(support, i, d1 + steps, steps);
                        sum += Math.Max(v0, v1);
                    }

                    double score = (sum / samples) - (OutlineTuning.SnapPenalty * (Math.Abs(da) + Math.Abs(db)) / (2.0 * steps));
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestA = da;
                        bestB = db;
                    }
                }
            }

            lines[s] = (new OcrPoint(a.X + (nx * bestA), a.Y + (ny * bestA)), new OcrPoint(b.X + (nx * bestB), b.Y + (ny * bestB)));
        }

        var corners = new OcrPoint[4];
        for (int c = 0; c < 4; c++)
        {
            // Corner c is where side c-1 meets side c.
            (OcrPoint a1, OcrPoint b1) = lines[(c + 3) & 3];
            (OcrPoint a2, OcrPoint b2) = lines[c];
            if (!Meet(a1, b1, a2, b2, out OcrPoint m))
            {
                return prior;
            }

            corners[c] = m;
        }

        return corners;
    }

    private static float At(float[,] support, int i, int d, int steps) => d < 0 || d > 2 * steps ? 0f : support[i, d];

    private static bool Meet(OcrPoint a1, OcrPoint b1, OcrPoint a2, OcrPoint b2, out OcrPoint p)
    {
        double x1 = b1.X - a1.X, y1 = b1.Y - a1.Y, x2 = b2.X - a2.X, y2 = b2.Y - a2.Y;
        double det = (x1 * y2) - (y1 * x2);
        if (Math.Abs(det) < 1e-6 * Math.Sqrt(((x1 * x1) + (y1 * y1)) * ((x2 * x2) + (y2 * y2))) + 1e-12)
        {
            p = default;
            return false;
        }

        double t = (((a2.X - a1.X) * y2) - ((a2.Y - a1.Y) * x2)) / det;
        p = new OcrPoint(a1.X + (t * x1), a1.Y + (t * y1));
        return true;
    }
}
