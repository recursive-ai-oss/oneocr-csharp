using OneOcr.Decoding;

namespace OneOcr.Rectify;

/// <summary>One candidate outline of a picture as the ranker sees it.</summary>
/// <param name="Source">The candidate's source slot name (<c>hough</c>, <c>model-f</c>, <c>guided-f</c> ...), one of the model's <c>config.sources</c>.</param>
/// <param name="Outline">The outline, corners clockwise in picture pixels.</param>
/// <param name="Score">The classical search's rank value (<c>hough</c>) or the outline's own confidence, 0 when absent.</param>
/// <param name="Quality">The classical search's edge support, 0 to 1 (<c>hough</c> only, else 0).</param>
/// <param name="HoughRank">The candidate's index among all the classical search's candidates in rank order (unusable ones included); -1 for other sources.</param>
/// <param name="Aspect">The width / height of the straightened quad as the rectifier estimates it.</param>
internal readonly record struct RankCandidate(string Source, FoundOutline Outline, double Score, double Quality, int HoughRank, double Aspect);

/// <summary>
/// The candidate feature vector of <c>docrank-v1</c> (docs/spec/document-ranker-v1.md): source, the finder's own score, geometry, and how far the picture's other candidates agree
/// with this one. Computed in double precision from the corners and cast to float32. The trigonometry is the library's own deterministic code, so the vector does not depend on
/// the platform's math library.
/// </summary>
internal static class RankerFeatures
{
    /// <summary>The features every model reads: the nine source slots and the 26 candidate features; a model with the pale source reads one more, at index <see cref="Count"/>.</summary>
    public const int Count = 35;

    /// <summary>The most candidates a model file may ask to have listed.</summary>
    public const int MaxListed = 32;

    /// <summary>The model's one-hot source slots.</summary>
    public const int SourceSlots = 9;

    /// <summary>The most source names a model file may list.</summary>
    public const int MaxSources = 32;

    /// <summary>The most candidates of one picture that are scored (the first that have a usable crop).</summary>
    public const int MaxCandidates = 12;

    private const double HalfPi = Math.PI / 2;

    /// <summary>The features of every candidate; row i belongs to <paramref name="candidates"/>[i]. <paramref name="sources"/> are the model's slot names.</summary>
    public static float[][] Compute(IReadOnlyList<RankCandidate> candidates, int width, int height, IReadOnlyList<string> sources, IReadOnlyList<int>? sourceFeature = null)
    {
        int n = candidates.Count;
        int featureCount = Count;
        if (sourceFeature is not null)
        {
            foreach (int index in sourceFeature)
            {
                featureCount = Math.Max(featureCount, index + 1);
            }
        }

        double diagonal = Math.Sqrt(((double)width * width) + ((double)height * height));
        var q = new double[n][];
        var area = new double[n];
        for (int i = 0; i < n; i++)
        {
            OcrQuad c = candidates[i].Outline.Corners;
            q[i] = [c.P0.X, c.P0.Y, c.P1.X, c.P1.Y, c.P2.X, c.P2.Y, c.P3.X, c.P3.Y];
            area[i] = Area(q[i]);
        }

        var d = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                d[i, j] = d[j, i] = PairDistance(q[i], q[j], diagonal);
            }
        }

        var family = new int[n];
        for (int i = 0; i < n; i++)
        {
            family[i] = Family(candidates[i].Source);
        }

        // The first usable classical candidate of rank 0 and the first candidate of the model in slot "model-f", as the model's features 22 and 23 refer to them.
        int hough0 = -1, modelF = -1;
        for (int i = 0; i < n; i++)
        {
            if (hough0 < 0 && candidates[i].Source == "hough" && candidates[i].HoughRank == 0)
            {
                hough0 = i;
            }

            if (modelF < 0 && candidates[i].Source == "model-f")
            {
                modelF = i;
            }
        }

        var result = new float[n][];
        for (int i = 0; i < n; i++)
        {
            var f = new double[featureCount];
            RankCandidate c = candidates[i];
            int slot = -1;
            for (int s = 0; s < sources.Count; s++)
            {
                if (sources[s] == c.Source)
                {
                    slot = s;
                    break;
                }
            }

            if (slot >= 0)
            {
                f[sourceFeature is null ? slot : sourceFeature[slot]] = 1.0;
            }

            if (c.Source == "hough")
            {
                f[9] = Math.Min(c.HoughRank, 3) / 3.0;
                f[10] = c.Quality;
            }

            f[11] = c.Score;
            f[12] = Math.Min(1.0, area[i] / ((double)width * height));
            f[13] = Math.Clamp(DetMath.Log(Math.Max(c.Aspect, 1e-3)), -2.0, 2.0) / 2.0;
            double[] p = q[i];
            f[14] = (((p[0] + p[2] + p[4] + p[6]) / 4) / width) - 0.5;
            f[15] = (((p[1] + p[3] + p[5] + p[7]) / 4) / height) - 0.5;
            double edge = double.MaxValue;
            for (int k = 0; k < 4; k++)
            {
                double x = p[2 * k], y = p[(2 * k) + 1];
                edge = Math.Min(edge, Math.Min(Math.Min(x, width - x), Math.Min(y, height - y)));
            }

            f[16] = Math.Clamp(edge / diagonal, -0.25, 0.25) * 4.0;
            f[17] = n / (double)MaxCandidates;
            int near02 = 0, near05 = 0, near10 = 0;
            int families = 0;
            for (int j = 0; j < n; j++)
            {
                if (j == i)
                {
                    continue;
                }

                near02 += d[i, j] <= 0.02 ? 1 : 0;
                near05 += d[i, j] <= 0.05 ? 1 : 0;
                near10 += d[i, j] <= 0.10 ? 1 : 0;
                if (d[i, j] <= 0.03)
                {
                    families |= 1 << family[j];
                }
            }

            f[18] = Math.Min(1.0, near02 / 8.0);
            f[19] = Math.Min(1.0, near05 / 8.0);
            f[20] = Math.Min(1.0, near10 / 8.0);
            f[21] = Math.Min(1.0, int.PopCount(families) / 3.0);
            f[22] = hough0 < 0 ? 1.0 : i == hough0 ? 0.0 : Math.Min(0.2, d[i, hough0]) * 5.0;
            f[23] = modelF < 0 ? 1.0 : candidates[i].Source == "model-f" ? 0.0 : Math.Min(0.2, d[i, modelF]) * 5.0;
            Shape(p, f);

            // The other candidates within 10% of the diagonal: how their areas compare, and how close they are.
            int m = 0, larger = 0;
            double maxArea = 0, sumArea = 0, sumDistance = 0;
            for (int j = 0; j < n; j++)
            {
                if (j == i || d[i, j] > 0.10)
                {
                    continue;
                }

                m++;
                maxArea = Math.Max(maxArea, area[j]);
                sumArea += area[j];
                sumDistance += d[i, j];
                larger += area[j] > area[i] ? 1 : 0;
            }

            if (m > 0)
            {
                double a = area[i] / ((double)width * height);
                double max = maxArea / ((double)width * height), mean = sumArea / m / ((double)width * height);
                f[31] = Math.Min(1.0, a / Math.Max(Math.Max(max, a), 1e-9));
                f[32] = Math.Min(1.5, Math.Max(0.5, a / Math.Max(mean, 1e-9))) - 1.0;
                f[33] = larger / (double)m;
                f[34] = sumDistance / m / 0.10;
            }

            var row = new float[featureCount];
            for (int k = 0; k < featureCount; k++)
            {
                row[k] = (float)f[k];
            }

            result[i] = row;
        }

        return result;
    }

    // Shoelace area (absolute value) in picture pixels.
    private static double Area(double[] p)
    {
        double s = 0;
        for (int k = 0; k < 4; k++)
        {
            int n = (k + 1) & 3;
            s += (p[2 * k] * p[(2 * n) + 1]) - (p[2 * n] * p[(2 * k) + 1]);
        }

        return 0.5 * Math.Abs(s);
    }

    // The worst corner distance as a share of the diagonal, the best of the four cyclic corner orders.
    private static double PairDistance(double[] a, double[] b, double diagonal)
    {
        double best = double.MaxValue;
        for (int shift = 0; shift < 4; shift++)
        {
            double worst = 0;
            for (int i = 0; i < 4; i++)
            {
                int j = (i + shift) & 3;
                double dx = a[2 * i] - b[2 * j], dy = a[(2 * i) + 1] - b[(2 * j) + 1];
                worst = Math.Max(worst, Math.Sqrt((dx * dx) + (dy * dy)));
            }

            best = Math.Min(best, worst);
        }

        return best / diagonal;
    }

    // 0 hough, 1 model, 2 guided (any other source name is its own family beyond these, folded into 2 bits).
    private static int Family(string source)
    {
        int dash = source.IndexOf('-', StringComparison.Ordinal);
        string head = dash < 0 ? source : source[..dash];
        return head switch { "hough" => 0, "model" => 1, "pale" => 3, _ => 2 };
    }

    // Features 24 to 30: how rectangle-like the quad is (side ratio, opposite-side mismatch, interior angle spread, parallelism of opposite sides).
    private static void Shape(double[] p, double[] f)
    {
        var sx = new double[4];
        var sy = new double[4];
        var len = new double[4];
        for (int k = 0; k < 4; k++)
        {
            int n = (k + 1) & 3;
            sx[k] = p[2 * n] - p[2 * k];
            sy[k] = p[(2 * n) + 1] - p[(2 * k) + 1];
            len[k] = Math.Sqrt((sx[k] * sx[k]) + (sy[k] * sy[k])) + 1e-9;
        }

        var angle = new double[4];
        double maxDev = 0, sumDev = 0, minAngle = double.MaxValue, maxAngle = 0;
        for (int k = 0; k < 4; k++)
        {
            // The interior angle at corner k between the sides to its neighbours (the angle between two vectors: atan2 of their cross and dot products).
            int prev = (k + 3) & 3, next = (k + 1) & 3;
            double ax = p[2 * prev] - p[2 * k], ay = p[(2 * prev) + 1] - p[(2 * k) + 1];
            double bx = p[2 * next] - p[2 * k], by = p[(2 * next) + 1] - p[(2 * k) + 1];
            angle[k] = Radians(Math.Abs((ax * by) - (ay * bx)), (ax * bx) + (ay * by));
            double dev = Math.Abs(angle[k] - HalfPi) / HalfPi;
            maxDev = Math.Max(maxDev, dev);
            sumDev += dev;
            minAngle = Math.Min(minAngle, angle[k]);
            maxAngle = Math.Max(maxAngle, angle[k]);
        }

        f[24] = Math.Min(Math.Min(len[0], len[1]), Math.Min(len[2], len[3])) / Math.Max(Math.Max(len[0], len[1]), Math.Max(len[2], len[3]));
        f[25] = Math.Min(1.5, Math.Max(Math.Abs(DetMath.Log(len[0] / len[2])), Math.Abs(DetMath.Log(len[1] / len[3])))) / 1.5;
        f[26] = Math.Min(1.0, maxDev);
        f[27] = Math.Min(1.0, sumDev / 4);
        f[28] = minAngle / Math.PI;
        f[29] = maxAngle / Math.PI;
        f[30] = Math.Min(1.0, Math.Max(Parallel(sx, sy, 0, 2), Parallel(sx, sy, 1, 3)));
    }

    // The angle between two side directions, ignoring sense, as a share of a right angle.
    private static double Parallel(double[] sx, double[] sy, int u, int v)
    {
        double cross = Math.Abs((sx[u] * sy[v]) - (sy[u] * sx[v]));
        double dot = Math.Abs((sx[u] * sx[v]) + (sy[u] * sy[v]));
        return Radians(cross, dot) / HalfPi;
    }

    // The angle in radians between two vectors from the magnitude of their cross product and their dot product (0 to pi).
    private static double Radians(double cross, double dot) => DocMath.Atan2Degrees(cross, dot) * (Math.PI / 180.0);
}
