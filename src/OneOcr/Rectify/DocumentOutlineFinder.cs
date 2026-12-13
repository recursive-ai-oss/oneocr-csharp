using OneImage;

namespace OneOcr.Rectify;

/// <summary>An outline found in a picture: its corners clockwise from the top-left in source pixels, and how well the picture supports it (0 to 1).</summary>
internal readonly record struct FoundOutline(OcrQuad Corners, double Confidence);

/// <summary>
/// Finds the outline of a card or sheet lying in a larger picture: the convex quadrilateral whose four sides are best supported by colour
/// steps. The picture is shrunk by a whole factor, edges are taken from per-channel Sobel gradients, straight lines come from a Hough
/// transform (Duda and Hart, "Use of the Hough transformation to detect lines and curves in pictures", 1972) over 1-degree and 1-pixel cells,
/// every convex quadrilateral that four of the strongest lines make is scored by the colour step across its sides, and the sides of the best
/// are refitted to the edge pixels along them by total least squares. All arithmetic is plain double or float (no fused multiply-add, no platform
/// trigonometry), so the result is the same on every platform and at every degree of parallelism.
/// </summary>
internal static class DocumentOutlineFinder
{
    private const int Lines = 24, MaxPerDirection = 6;
    private const double MinAreaFraction = 0.02, MaxAreaFraction = 0.95;
    private const double MaxOppositeAngle = 40, MinAdjacentAngle = 30;

    private readonly record struct Line(int Theta, double Rho, double Cos, double Sin, int Votes);

    public static FoundOutline? Find(Image image, int width, int height, CancellationToken cancellationToken)
    {
        WorkImage? work = WorkImage.Create(image, width, height, cancellationToken);
        return work is null ? null : Find(work, cancellationToken);
    }

    public static FoundOutline? Find(WorkImage work, CancellationToken cancellationToken)
    {
        int w = work.Width, h = work.Height;
        Edges edges = Edges.Compute(work);
        if (edges.Count < 50)
        {
            return null;
        }

        cancellationToken.ThrowIfCancellationRequested();
        List<Line> lines = HoughLines(edges, w, h, out int topCount);
        if (topCount < 4)
        {
            return null;
        }

        Quad? best = null;
        double bestRank = 0;
        var candidates = new List<Quad>();
        double areaTotal = (double)w * h;
        double minSide = Math.Max(16, 0.06 * Math.Min(w, h));
        for (int a = 0; a < topCount; a++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int b = a + 1; b < topCount; b++)
            {
                for (int c = b + 1; c < topCount; c++)
                {
                    for (int d = c + 1; d < topCount; d++)
                    {
                        // The three ways to split four lines into two pairs of opposite sides.
                        for (int pairing = 0; pairing < 3; pairing++)
                        {
                            (int i0, int i1, int i2, int i3) = pairing switch { 0 => (a, b, c, d), 1 => (a, c, b, d), _ => (a, d, b, c) };

                            Quad? q = Build(lines, i0, i1, i2, i3, w, h, areaTotal, minSide);
                            if (q is null)
                            {
                                continue;
                            }

                            double quality = Score(work, q, 0.3);
                            if (quality <= 0)
                            {
                                continue;
                            }

                            q.Quality = quality;
                            if (quality >= 0.5)
                            {
                                candidates.Add(q);
                            }

                            double rank = quality * (0.9 + (0.1 * Math.Sqrt(q.Area / areaTotal)));
                            if (rank > bestRank)
                            {
                                bestRank = rank;
                                best = q;
                                q.Quality = quality;
                            }
                        }
                    }
                }
            }
        }

        if (best is null)
        {
            return null;
        }

        // The best-supported quadrilateral may be the body of a card without its border or header band (the step there is the strongest); the outline of a sheet
        // is its outermost supported edge.
        best = Outermost(candidates, best);
        Quad refined = Refine(edges, lines, best, w, h);
        double refinedQuality = Score(work, refined, 0);
        Quad chosen = refinedQuality >= best.Quality - 0.02 ? refined : best;
        double confidence = Math.Max(refinedQuality, best.Quality);
        return Order(chosen, work.Factor, confidence);
    }

    private const double OuterKeep = 0.9;

    // A card's header or border band often has a weaker colour step than the body's own edge, so the best-supported quadrilateral can be the body alone. Among the
    // quadrilaterals that enclose it (every corner of the best one inside, with a little slack) and are supported nearly as well, the largest is the sheet's outline.
    private static Quad Outermost(List<Quad> candidates, Quad best)
    {
        Quad chosen = best;
        double slack = 2;
        foreach (Quad c in candidates)
        {
            if (c.Area <= chosen.Area || c.Quality < OuterKeep * best.Quality)
            {
                continue;
            }

            if (Inside(c, best.P0, slack) && Inside(c, best.P1, slack) && Inside(c, best.P2, slack) && Inside(c, best.P3, slack))
            {
                chosen = c;
            }
        }

        return chosen;
    }

    private static bool Inside(Quad c, OcrPoint p, double slack)
    {
        OcrPoint[] v = [c.P0, c.P1, c.P2, c.P3];
        double sign = 0;
        for (int i = 0; i < 4; i++)
        {
            OcrPoint a = v[i], b = v[(i + 1) & 3];
            double ex = b.X - a.X, ey = b.Y - a.Y, len = Math.Sqrt((ex * ex) + (ey * ey));
            double side = (((p.X - a.X) * ey) - ((p.Y - a.Y) * ex)) / len;
            if (sign == 0)
            {
                sign = (((((v[0].X + v[2].X) / 2) - a.X) * ey) - ((((v[0].Y + v[2].Y) / 2) - a.Y) * ex)) >= 0 ? 1 : -1;
            }

            if (side * sign < -slack)
            {
                return false;
            }
        }

        return true;
    }

    // The corners clockwise from the one that starts the edge closest to horizontal, in source pixels.
    private static FoundOutline Order(Quad q, int factor, double confidence)
    {
        OcrPoint[] p = [q.P0, q.P1, q.P2, q.P3];
        double cross = ((p[1].X - p[0].X) * (p[2].Y - p[1].Y)) - ((p[1].Y - p[0].Y) * (p[2].X - p[1].X));
        if (cross < 0)
        {
            (p[1], p[3]) = (p[3], p[1]);
        }

        int start = 0;
        double bestAngle = double.MaxValue;
        for (int k = 0; k < 4; k++)
        {
            OcrPoint a = p[k], b = p[(k + 1) & 3];
            double angle = Math.Abs(DocMath.Atan2Degrees(b.Y - a.Y, b.X - a.X));
            if (angle < bestAngle - 1e-9)
            {
                bestAngle = angle;
                start = k;
            }
        }

        OcrPoint S(int k) => new(p[(start + k) & 3].X * factor, p[(start + k) & 3].Y * factor);
        return new FoundOutline(new OcrQuad(S(0), S(1), S(2), S(3)), Math.Clamp(confidence, 0, 1));
    }

    private sealed class Quad
    {
        // Corners P0 = A x C, P1 = A x D, P2 = B x D, P3 = B x C in working pixels; sides P0P1 on A, P1P2 on D, P2P3 on B, P3P0 on C.
        public OcrPoint P0, P1, P2, P3;
        public int A, B, C, D;
        public double Area, Quality;
    }

    private static double Fold(double degrees)
    {
        double d = Math.Abs(degrees);
        return d > 90 ? 180 - d : d;
    }

    private static Quad? Build(List<Line> lines, int a, int b, int c, int d, int w, int h, double areaTotal, double minSide, double maxAreaFraction = MaxAreaFraction)
    {
        Line la = lines[a], lb = lines[b], lc = lines[c], ld = lines[d];
        if (Fold(la.Theta - lb.Theta) > MaxOppositeAngle || Fold(lc.Theta - ld.Theta) > MaxOppositeAngle)
        {
            return null;
        }

        if (Fold(la.Theta - lc.Theta) < MinAdjacentAngle || Fold(la.Theta - ld.Theta) < MinAdjacentAngle
            || Fold(lb.Theta - lc.Theta) < MinAdjacentAngle || Fold(lb.Theta - ld.Theta) < MinAdjacentAngle)
        {
            return null;
        }

        if (!Cross(la, lc, w, h, out OcrPoint p0) || !Cross(la, ld, w, h, out OcrPoint p1) || !Cross(lb, ld, w, h, out OcrPoint p2) || !Cross(lb, lc, w, h, out OcrPoint p3))
        {
            return null;
        }

        double margin = 0.05;
        foreach (OcrPoint p in new[] { p0, p1, p2, p3 })
        {
            if (p.X < -margin * w || p.X > (1 + margin) * w || p.Y < -margin * h || p.Y > (1 + margin) * h)
            {
                return null;
            }
        }

        double area = Convex(p0, p1, p2, p3, minSide);
        if (area <= 0 || area < MinAreaFraction * areaTotal || area > maxAreaFraction * areaTotal)
        {
            return null;
        }

        return new Quad { P0 = p0, P1 = p1, P2 = p2, P3 = p3, A = a, B = b, C = c, D = d, Area = area };
    }

    // The area of the quadrilateral when it is convex with every interior angle between 30 and 150 degrees and every side at least minSide long; else 0.
    private static double Convex(OcrPoint p0, OcrPoint p1, OcrPoint p2, OcrPoint p3, double minSide)
    {
        OcrPoint[] p = [p0, p1, p2, p3];
        int sign = 0;
        double area = 0;
        for (int i = 0; i < 4; i++)
        {
            OcrPoint a = p[i], b = p[(i + 1) & 3], c = p[(i + 2) & 3];
            double ux = b.X - a.X, uy = b.Y - a.Y, vx = c.X - b.X, vy = c.Y - b.Y;
            double lu = Math.Sqrt((ux * ux) + (uy * uy)), lv = Math.Sqrt((vx * vx) + (vy * vy));
            if (lu < minSide || lv < minSide)
            {
                return 0;
            }

            double cross = (ux * vy) - (uy * vx);
            if (Math.Abs(cross) < 0.5 * lu * lv)
            {
                return 0;
            }

            int s = cross > 0 ? 1 : -1;
            if (sign == 0)
            {
                sign = s;
            }
            else if (sign != s)
            {
                return 0;
            }

            area += (a.X * b.Y) - (b.X * a.Y);
        }

        return Math.Abs(area) / 2;
    }

    private static bool Cross(Line l1, Line l2, int w, int h, out OcrPoint p)
    {
        double det = (l1.Cos * l2.Sin) - (l1.Sin * l2.Cos);
        if (Math.Abs(det) < 0.2)
        {
            p = default;
            return false;
        }

        double x = ((l1.Rho * l2.Sin) - (l1.Sin * l2.Rho)) / det, y = ((l1.Cos * l2.Rho) - (l1.Rho * l2.Cos)) / det;
        p = new OcrPoint(x + (w / 2.0), y + (h / 2.0));
        return true;
    }

    // ---- scoring ----

    private const double StepLow = 6, StepSpan = 14;

    // How well the picture supports the four sides, 0 to 1: the mean and the weakest side's fraction of samples where the colour across the side steps
    // by more than a few levels (with a ramp), times a factor for how coherently the step has the same sign (the sheet lighter, or darker, than its surroundings
    // all the way round). Returns 0 as soon as one side falls below floor.
    private static double Score(WorkImage work, Quad q, double floor)
    {
        double cx = (q.P0.X + q.P1.X + q.P2.X + q.P3.X) / 4, cy = (q.P0.Y + q.P1.Y + q.P2.Y + q.P3.Y) / 4;
        OcrPoint[] p = [q.P0, q.P1, q.P2, q.P3];
        double sum = 0, min = 1, plus = 0, minus = 0;
        for (int i = 0; i < 4; i++)
        {
            double f = Side(work, p[i], p[(i + 1) & 3], cx, cy, out double sidePlus, out double sideMinus);
            if (f < floor)
            {
                return 0;
            }

            sum += f;
            min = Math.Min(min, f);
            plus += sidePlus;
            minus += sideMinus;
        }

        double total = plus + minus;
        double coherence = total <= 0 ? 0 : Math.Abs(plus - minus) / total;
        return ((0.5 * (sum / 4)) + (0.5 * min)) * (0.85 + (0.15 * coherence));
    }

    private static double Side(WorkImage work, OcrPoint a, OcrPoint b, double cx, double cy, out double plus, out double minus)
    {
        plus = 0;
        minus = 0;
        double dx = b.X - a.X, dy = b.Y - a.Y;
        double len = Math.Sqrt((dx * dx) + (dy * dy));
        int n = (int)len;
        if (n < 8)
        {
            return 0;
        }

        double nx = -dy / len, ny = dx / len;
        if (((cx - a.X) * nx) + ((cy - a.Y) * ny) < 0)
        {
            nx = -nx;
            ny = -ny;
        }

        int first = (int)(0.06 * n), last = (int)(0.94 * n);
        double support = 0;
        int count = 0;
        for (int i = first; i <= last; i++)
        {
            double t = i / (double)n;
            double px = a.X + (dx * t), py = a.Y + (dy * t);
            count++;
            if (!Around(work, px, py, nx, ny, out double dr, out double dg, out double db))
            {
                continue;
            }

            double step = Math.Max(Math.Abs(dr), Math.Max(Math.Abs(dg), Math.Abs(db)));
            double s = Math.Clamp((step - StepLow) / StepSpan, 0, 1);
            if (s > 0)
            {
                support += s;
                double lum = (0.299 * dr) + (0.587 * dg) + (0.114 * db);
                if (lum > 0)
                {
                    plus += s;
                }
                else
                {
                    minus += s;
                }
            }
        }

        return count == 0 ? 0 : support / count;
    }

    // The mean colour 2 to 4 pixels inside minus the mean colour 2 to 4 pixels outside, across a side at (px, py) with inward normal (nx, ny).
    private static bool Around(WorkImage work, double px, double py, double nx, double ny, out double dr, out double dg, out double db)
    {
        double ir = 0, ig = 0, ib = 0, or = 0, og = 0, ob = 0;
        for (int k = 2; k <= 4; k++)
        {
            if (!At(work, px + (nx * k), py + (ny * k), out float r1, out float g1, out float b1) || !At(work, px - (nx * k), py - (ny * k), out float r2, out float g2, out float b2))
            {
                dr = dg = db = 0;
                return false;
            }

            ir += r1;
            ig += g1;
            ib += b1;
            or += r2;
            og += g2;
            ob += b2;
        }

        dr = (ir - or) / 3;
        dg = (ig - og) / 3;
        db = (ib - ob) / 3;
        return true;
    }

    private static bool At(WorkImage work, double x, double y, out float r, out float g, out float b)
    {
        int ix = (int)Math.Floor(x), iy = (int)Math.Floor(y);
        if (ix < 0 || iy < 0 || ix >= work.Width || iy >= work.Height)
        {
            r = g = b = 0;
            return false;
        }

        int o = (iy * work.Width) + ix;
        r = work.R[o];
        g = work.G[o];
        b = work.B[o];
        return true;
    }

    // ---- edges and lines ----

    private sealed class Edges
    {
        public int Width, Height, Count;
        public float[] Magnitude = [];

        // The direction of the gradient in whole degrees, folded to [0, 180).
        public short[] Angle = [];
        public float Threshold;

        public static Edges Compute(WorkImage work)
        {
            int w = work.Width, h = work.Height;
            var mag = new float[w * h];
            var ang = new short[w * h];
            float[][] channels = [work.R, work.G, work.B];
            for (int y = 1; y < h - 1; y++)
            {
                for (int x = 1; x < w - 1; x++)
                {
                    float bestM = 0, bestX = 0, bestY = 0;
                    foreach (float[] ch in channels)
                    {
                        int o = (y * w) + x;
                        float gx = (ch[o - w + 1] + (2 * ch[o + 1]) + ch[o + w + 1]) - (ch[o - w - 1] + (2 * ch[o - 1]) + ch[o + w - 1]);
                        float gy = (ch[o + w - 1] + (2 * ch[o + w]) + ch[o + w + 1]) - (ch[o - w - 1] + (2 * ch[o - w]) + ch[o - w + 1]);
                        float m = (gx * gx) + (gy * gy);
                        if (m > bestM)
                        {
                            bestM = m;
                            bestX = gx;
                            bestY = gy;
                        }
                    }

                    // Sobel gain is 8 levels per level per pixel.
                    mag[(y * w) + x] = (float)Math.Sqrt(bestM) / 8f;
                    double deg = DocMath.Atan2Degrees(bestY, bestX);
                    if (deg < 0)
                    {
                        deg += 180;
                    }

                    ang[(y * w) + x] = (short)(((int)Math.Round(deg)) % 180);
                }
            }

            // The edge threshold: a fraction of the 99th percentile of the gradient, never under a few levels per pixel.
            var hist = new int[1024];
            int nonzero = 0;
            foreach (float m in mag)
            {
                int bin = Math.Min(1023, (int)(m * 4));
                hist[bin]++;
                nonzero++;
            }

            int target = (int)(nonzero * 0.99), acc = 0, p99 = 0;
            for (int i = 0; i < hist.Length; i++)
            {
                acc += hist[i];
                if (acc >= target)
                {
                    p99 = i;
                    break;
                }
            }

            float threshold = Math.Max(4f, 0.15f * (p99 / 4f));
            int count = 0;
            foreach (float m in mag)
            {
                if (m >= threshold)
                {
                    count++;
                }
            }

            return new Edges { Width = w, Height = h, Magnitude = mag, Angle = ang, Threshold = threshold, Count = count };
        }
    }

    private const int ExtraLines = 60, ExtraPerDirection = 14;

    // The strongest lines, at most MaxPerDirection per direction first (the enumeration takes these, topCount of them), then more lines with a wider cap for the outward search.
    private static List<Line> HoughLines(Edges e, int w, int h, out int topCount)
    {
        int rmax = (int)Math.Ceiling(Math.Sqrt(((double)w * w) + ((double)h * h)) / 2) + 2;
        int rw = (2 * rmax) + 1;
        var cos = new double[180];
        var sin = new double[180];
        for (int t = 0; t < 180; t++)
        {
            (sin[t], cos[t]) = DocMath.SinCosDegrees(t);
        }

        var acc = new int[180 * rw];
        int[] weights = [1, 2, 3, 2, 1];
        double cxm = w / 2.0, cym = h / 2.0;
        for (int y = 1; y < h - 1; y++)
        {
            for (int x = 1; x < w - 1; x++)
            {
                int o = (y * w) + x;
                if (e.Magnitude[o] < e.Threshold)
                {
                    continue;
                }

                double px = x + 0.5 - cxm, py = y + 0.5 - cym;
                int t0 = e.Angle[o];
                for (int dt = -2; dt <= 2; dt++)
                {
                    int t = (t0 + dt + 180) % 180;
                    int r = (int)Math.Round((px * cos[t]) + (py * sin[t])) + rmax;
                    if (r >= 0 && r < rw)
                    {
                        acc[(t * rw) + r] += weights[dt + 2];
                    }
                }
            }
        }

        // A line's pixels spread over neighbouring offsets (the gradient direction is only good to a degree or so), so each cell holds its own votes and its two neighbours' along the offset axis.
        var smooth = new int[acc.Length];
        for (int t = 0; t < 180; t++)
        {
            for (int r = 0; r < rw; r++)
            {
                int o = (t * rw) + r;
                smooth[o] = acc[o] + (r > 0 ? acc[o - 1] : 0) + (r < rw - 1 ? acc[o + 1] : 0);
            }
        }

        acc = smooth;
        int minVotes = (int)(0.5 * Math.Min(w, h));
        var peaks = new List<Line>();
        for (int t = 0; t < 180; t++)
        {
            for (int r = 0; r < rw; r++)
            {
                int v = acc[(t * rw) + r];
                if (v < minVotes)
                {
                    continue;
                }

                if (IsPeak(acc, rw, rmax, t, r, v))
                {
                    peaks.Add(new Line(t, r - rmax, cos[t], sin[t], v));
                }
            }
        }

        peaks.Sort((p, q) => q.Votes != p.Votes ? q.Votes.CompareTo(p.Votes) : p.Theta != q.Theta ? p.Theta.CompareTo(q.Theta) : p.Rho.CompareTo(q.Rho));
        var kept = new List<Line>(ExtraLines);
        foreach (Line p in peaks)
        {
            if (!Duplicate(kept, p, MaxPerDirection) && kept.Count < Lines)
            {
                kept.Add(p);
            }
        }

        topCount = kept.Count;
        foreach (Line p in peaks)
        {
            if (kept.Count >= ExtraLines)
            {
                break;
            }

            if (!kept.Contains(p) && !Duplicate(kept, p, ExtraPerDirection))
            {
                kept.Add(p);
            }
        }

        return kept;
    }

    // Whether p is the same line as one in the list, or the list already holds the most it may in p's direction. A floor of tiles or a ruled table gives dozens of long
    // parallel lines; keeping a few per direction leaves room for the shorter sides of a card in another direction.
    private static bool Duplicate(List<Line> kept, Line p, int perDirection)
    {
        int sameDirection = 0;
        foreach (Line k in kept)
        {
            if (Fold(p.Theta - k.Theta) <= 6 && Math.Abs(SignedRho(p, k) - k.Rho) <= 10)
            {
                return true;
            }

            if (Fold(p.Theta - k.Theta) <= 8)
            {
                sameDirection++;
            }
        }

        return sameDirection >= perDirection;
    }

    // Line p's offset expressed in the normal direction of line k (folding the half turn flips the sign of the offset).
    private static double SignedRho(Line p, Line k)
    {
        // Compare the offsets along the same normal: a point on p near the origin projected on k's normal is approximately p.Rho times the cosine of the angle between normals.
        double dot = (p.Cos * k.Cos) + (p.Sin * k.Sin);
        return dot >= 0 ? p.Rho : -p.Rho;
    }

    private static bool IsPeak(int[] acc, int rw, int rmax, int t, int r, int v)
    {
        for (int dt = -3; dt <= 3; dt++)
        {
            int tt = t + dt, rr0 = r;
            bool flip = false;
            if (tt < 0)
            {
                tt += 180;
                flip = true;
            }
            else if (tt >= 180)
            {
                tt -= 180;
                flip = true;
            }

            for (int dr = -5; dr <= 5; dr++)
            {
                if (dt == 0 && dr == 0)
                {
                    continue;
                }

                int rr = flip ? (2 * rmax) - (rr0 + dr) : rr0 + dr;
                if (rr < 0 || rr >= rw)
                {
                    continue;
                }

                int o = acc[(tt * rw) + rr];
                // Ties are broken by position so that exactly one cell of a plateau is a peak.
                if (o > v || (o == v && (dt < 0 || (dt == 0 && dr < 0))))
                {
                    return false;
                }
            }
        }

        return true;
    }

    // ---- refinement ----

    // Each side's line is fitted again, by total least squares, to the edge pixels within 3 pixels of it whose gradient is square to it.
    private static Quad Refine(Edges e, List<Line> lines, Quad q, int w, int h)
    {
        OcrPoint[] p = [q.P0, q.P1, q.P2, q.P3];
        int[] ids = [q.A, q.D, q.B, q.C];
        var fitted = new Line[4];
        for (int s = 0; s < 4; s++)
        {
            Line current = lines[ids[s]];
            OcrPoint a = p[s], b = p[(s + 1) & 3];
            for (int pass = 0; pass < 2; pass++)
            {
                current = FitSide(e, current, a, b, w, h, pass == 0 ? 3.0 : 1.8) ?? current;
            }

            fitted[s] = current;
        }

        if (!Cross(fitted[0], fitted[3], w, h, out OcrPoint c0) || !Cross(fitted[0], fitted[1], w, h, out OcrPoint c1)
            || !Cross(fitted[2], fitted[1], w, h, out OcrPoint c2) || !Cross(fitted[2], fitted[3], w, h, out OcrPoint c3))
        {
            return q;
        }

        double area = Convex(c0, c1, c2, c3, 8);
        if (area <= 0)
        {
            return q;
        }

        return new Quad { P0 = c0, P1 = c1, P2 = c2, P3 = c3, A = q.A, B = q.B, C = q.C, D = q.D, Area = area, Quality = q.Quality };
    }

    private static Line? FitSide(Edges e, Line line, OcrPoint a, OcrPoint b, int w, int h, double band)
    {
        double dx = b.X - a.X, dy = b.Y - a.Y, len = Math.Sqrt((dx * dx) + (dy * dy));
        if (len < 8)
        {
            return null;
        }

        double ux = dx / len, uy = dy / len;
        double cxm = w / 2.0, cym = h / 2.0;
        int x0 = Math.Max(1, (int)Math.Floor(Math.Min(a.X, b.X) - band - 1)), x1 = Math.Min(w - 2, (int)Math.Ceiling(Math.Max(a.X, b.X) + band + 1));
        int y0 = Math.Max(1, (int)Math.Floor(Math.Min(a.Y, b.Y) - band - 1)), y1 = Math.Min(h - 2, (int)Math.Ceiling(Math.Max(a.Y, b.Y) + band + 1));
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        int n = 0;
        for (int y = y0; y <= y1; y++)
        {
            for (int x = x0; x <= x1; x++)
            {
                int o = (y * w) + x;
                float m = e.Magnitude[o];
                if (m < e.Threshold)
                {
                    continue;
                }

                double px = x + 0.5, py = y + 0.5;
                double along = ((px - a.X) * ux) + ((py - a.Y) * uy), across = (-(px - a.X) * uy) + ((py - a.Y) * ux);
                if (along < 0.03 * len || along > 0.97 * len || Math.Abs(across) > band)
                {
                    continue;
                }

                // The gradient must be square to the side: its direction within 12 degrees of the side's normal.
                double sideNormal = DocMath.Atan2Degrees(ux, -uy);
                if (sideNormal < 0)
                {
                    sideNormal += 180;
                }

                if (Fold(e.Angle[o] - sideNormal) > 12)
                {
                    continue;
                }

                double wt = m;
                sw += wt;
                sx += wt * px;
                sy += wt * py;
                sxx += wt * px * px;
                sxy += wt * px * py;
                syy += wt * py * py;
                n++;
            }
        }

        if (n < 0.25 * len || sw <= 0)
        {
            return null;
        }

        double mx = sx / sw, my = sy / sw;
        double cxx = (sxx / sw) - (mx * mx), cxy = (sxy / sw) - (mx * my), cyy = (syy / sw) - (my * my);
        double dirDeg = 0.5 * DocMath.Atan2Degrees(2 * cxy, cxx - cyy);
        double normalDeg = dirDeg + 90;
        while (normalDeg < 0)
        {
            normalDeg += 180;
        }

        while (normalDeg >= 180)
        {
            normalDeg -= 180;
        }

        (double sn, double cs) = DocMath.SinCosDegrees(normalDeg);
        double rho = ((mx - cxm) * cs) + ((my - cym) * sn);
        return new Line((int)Math.Round(normalDeg) % 180, rho, cs, sn, line.Votes);
    }
}
