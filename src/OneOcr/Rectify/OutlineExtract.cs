using OneOcr.Kernels;

namespace OneOcr.Rectify;

/// <summary>The quadrilateral the outline network's maps describe, in canvas pixels, and how well the maps support it.</summary>
internal readonly record struct OutlineQuad(OcrPoint[] Corners, double Confidence, int Supported, double PresentProbability);

/// <summary>
/// Corner extraction of docs/spec/document-outline-v1.md: the winning region of the segmentation map is cut to four vertices and each
/// vertex is moved to the strongest corner peak near it. Arithmetic is float32 with the library's own exponential, or integers and
/// double precision in a fixed loop order, so the result is identical on every kernel path and degree of parallelism. No recursion
/// follows the data: the region is labelled with an explicit stack.
/// </summary>
internal static class OutlineExtract
{
    private const int CellSize = 4;

    /// <summary>Reads the maps. Returns null when there is no document (presence, region size, shape or convexity fail).</summary>
    public static OutlineQuad? Run(OutlineMaps maps, int canvas, OutlineThresholds t)
    {
        int g = maps.Cells;
        float present = FastMath.Sigmoid(maps.Present);
        if (present < t.Present)
        {
            return null;
        }

        // Region: cells whose probability of being inside exceeds the threshold, 4-connected, in row-major order of first cell.
        int cells = g * g;
        var prob = new float[cells];
        var label = new int[cells];
        for (int i = 0; i < cells; i++)
        {
            prob[i] = FastMath.Sigmoid(maps.Seg[i]);
        }

        var stack = new int[cells];
        int labels = 0, best = 0;
        double bestMass = -1;
        for (int start = 0; start < cells; start++)
        {
            if (!(prob[start] > t.Seg) || label[start] != 0)
            {
                continue;
            }

            labels++;
            double mass = 0;
            int sp = 0;
            stack[sp++] = start;
            label[start] = labels;
            while (sp > 0)
            {
                int c = stack[--sp];
                mass += prob[c];
                int y = c / g, x = c - (y * g);
                if (x > 0) { Push(c - 1); }
                if (x + 1 < g) { Push(c + 1); }
                if (y > 0) { Push(c - g); }
                if (y + 1 < g) { Push(c + g); }
            }

            if (mass > bestMass)
            {
                bestMass = mass;
                best = labels;
            }

            void Push(int n)
            {
                if (prob[n] > t.Seg && label[n] == 0)
                {
                    label[n] = labels;
                    stack[sp++] = n;
                }
            }
        }

        if (labels == 0 || bestMass < t.MinArea * g * g)
        {
            return null;
        }

        // The mass is summed in stack order, which depends on nothing but the maps; recompute it in row-major order for the confidence.
        double sumSeg = 0;
        int count = 0;
        var points = new List<long>();
        for (int c = 0; c < cells; c++)
        {
            if (label[c] != best)
            {
                continue;
            }

            sumSeg += prob[c];
            count++;
            int y = c / g, x = c - (y * g);
            int px = CellSize * x, py = CellSize * y;
            points.Add(Pack(px, py));
            points.Add(Pack(px + CellSize, py));
            points.Add(Pack(px, py + CellSize));
            points.Add(Pack(px + CellSize, py + CellSize));
        }

        List<(int X, int Y)> hull = Hull(points);
        while (hull.Count > 4)
        {
            // Visvalingam and Whyatt (1993): drop the vertex that adds the least area.
            long least = long.MaxValue;
            int at = 0;
            for (int i = 0; i < hull.Count; i++)
            {
                long a = Math.Abs(Cross(hull[(i + hull.Count - 1) % hull.Count], hull[i], hull[(i + 1) % hull.Count]));
                if (a < least)
                {
                    least = a;
                    at = i;
                }
            }

            hull.RemoveAt(at);
        }

        if (hull.Count < 4)
        {
            return null;
        }

        List<Peak> peaks = Peaks(maps, t);
        double radius = 0.06 * canvas;
        var snapped = new OcrPoint?[4];
        var weight = new double[4];
        var used = new bool[peaks.Count];
        while (true)
        {
            double bestW = 0, bestD = 0;
            int bestV = -1, bestP = -1;
            for (int v = 0; v < 4; v++)
            {
                if (snapped[v] is not null)
                {
                    continue;
                }

                for (int p = 0; p < peaks.Count; p++)
                {
                    if (used[p])
                    {
                        continue;
                    }

                    double dx = peaks[p].X - hull[v].X, dy = peaks[p].Y - hull[v].Y;
                    double d = Math.Sqrt((dx * dx) + (dy * dy));
                    if (d > radius)
                    {
                        continue;
                    }

                    // Heaviest first, then nearest, then the first in row-major order (the list is in that order, so a strict improvement is needed).
                    if (bestV < 0 || peaks[p].Weight > bestW || (peaks[p].Weight == bestW && d < bestD))
                    {
                        bestW = peaks[p].Weight;
                        bestD = d;
                        bestV = v;
                        bestP = p;
                    }
                }
            }

            if (bestV < 0)
            {
                break;
            }

            snapped[bestV] = new OcrPoint(peaks[bestP].X, peaks[bestP].Y);
            weight[bestV] = peaks[bestP].Weight;
            used[bestP] = true;
        }

        var quad = new OcrPoint[4];
        int supported = 0;
        for (int v = 0; v < 4; v++)
        {
            if (snapped[v] is { } s)
            {
                quad[v] = s;
                supported++;
            }
            else
            {
                quad[v] = new OcrPoint(hull[v].X, hull[v].Y);
            }
        }

        if (Area(quad) < t.MinArea * canvas * canvas || !Convex(quad))
        {
            return null;
        }

        double meanSeg = sumSeg / count;
        double meanSupport = (weight[0] + weight[1] + weight[2] + weight[3]) / 4;
        return new OutlineQuad(quad, present * meanSeg * (0.5 + (0.5 * meanSupport)), supported, present);
    }

    private readonly record struct Peak(double X, double Y, double Weight);

    // Cells above the corner threshold that are at least their eight neighbours (strictly greater than the ones before them in row-major order).
    private static List<Peak> Peaks(OutlineMaps maps, OutlineThresholds t)
    {
        int g = maps.Cells;
        var list = new List<Peak>();
        int cells = g * g;
        for (int c = 0; c < cells; c++)
        {
            float v = maps.Corner[c];
            if (!(FastMath.Sigmoid(v) > t.Corner))
            {
                continue;
            }

            int y = c / g, x = c - (y * g);
            bool ok = true;
            for (int dy = -1; dy <= 1 && ok; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int yy = y + dy, xx = x + dx;
                    if ((dy == 0 && dx == 0) || yy < 0 || yy >= g || xx < 0 || xx >= g)
                    {
                        continue;
                    }

                    float u = maps.Corner[(yy * g) + xx];
                    int n = (yy * g) + xx;
                    if (u > v || (n < c && u == v))
                    {
                        ok = false;
                        break;
                    }
                }
            }

            if (!ok)
            {
                continue;
            }

            float ox = Math.Clamp(maps.Offset[c], -1f, 1f), oy = Math.Clamp(maps.Offset[cells + c], -1f, 1f);
            list.Add(new Peak((x + 0.5 + ox) * CellSize, (y + 0.5 + oy) * CellSize, FastMath.Sigmoid(v)));
        }

        return list;
    }

    private static long Pack(int x, int y) => ((long)x << 20) | (uint)y;

    private static long Cross((int X, int Y) o, (int X, int Y) a, (int X, int Y) b) =>
        ((long)(a.X - o.X) * (b.Y - o.Y)) - ((long)(a.Y - o.Y) * (b.X - o.X));

    // Andrew's monotone chain on integer points; collinear points are dropped. Counter-clockwise in a y-up frame (clockwise on screen).
    private static List<(int X, int Y)> Hull(List<long> packed)
    {
        long[] keys = [.. packed];
        Array.Sort(keys);
        var pts = new List<(int X, int Y)>(keys.Length);
        long prev = -1;
        foreach (long k in keys)
        {
            if (k != prev)
            {
                pts.Add(((int)(k >> 20), (int)(k & 0xFFFFF)));
                prev = k;
            }
        }

        if (pts.Count < 3)
        {
            return pts;
        }

        var hull = new List<(int X, int Y)>(pts.Count * 2);
        foreach ((int X, int Y) p in pts)
        {
            while (hull.Count >= 2 && Cross(hull[^2], hull[^1], p) <= 0)
            {
                hull.RemoveAt(hull.Count - 1);
            }

            hull.Add(p);
        }

        int lower = hull.Count + 1;
        for (int i = pts.Count - 2; i >= 0; i--)
        {
            while (hull.Count >= lower && Cross(hull[^2], hull[^1], pts[i]) <= 0)
            {
                hull.RemoveAt(hull.Count - 1);
            }

            hull.Add(pts[i]);
        }

        hull.RemoveAt(hull.Count - 1);
        return hull;
    }

    private static double Area(OcrPoint[] q)
    {
        double a = 0;
        for (int i = 0; i < 4; i++)
        {
            OcrPoint p = q[i], n = q[(i + 1) & 3];
            a += (p.X * n.Y) - (n.X * p.Y);
        }

        return Math.Abs(a) / 2;
    }

    private static bool Convex(OcrPoint[] q)
    {
        int pos = 0, neg = 0;
        for (int i = 0; i < 4; i++)
        {
            OcrPoint a = q[i], b = q[(i + 1) & 3], c = q[(i + 2) & 3];
            double cr = ((b.X - a.X) * (c.Y - b.Y)) - ((b.Y - a.Y) * (c.X - b.X));
            if (cr > 0)
            {
                pos++;
            }
            else if (cr < 0)
            {
                neg++;
            }
            else
            {
                return false;
            }
        }

        return pos == 4 || neg == 4;
    }
}
