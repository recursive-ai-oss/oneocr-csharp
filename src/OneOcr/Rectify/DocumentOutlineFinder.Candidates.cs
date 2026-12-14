using OneImage;

namespace OneOcr.Rectify;

/// <summary>One quadrilateral the classical search considered: the outline, how well the picture supports it, and the rank the search sorts by.</summary>
internal readonly record struct OutlineCandidate(FoundOutline Outline, double Quality, double Rank);

internal static partial class DocumentOutlineFinder
{
    /// <summary>
    /// The best <paramref name="count"/> distinct quadrilaterals of the classical search, best first, each refitted to the edge pixels as
    /// <c>Find</c> does for its winner. Two candidates are distinct when some corner pair is
    /// more than 3% of the picture's diagonal apart. The first candidate is the one <c>Find</c> would return.
    /// </summary>
    public static List<OutlineCandidate> Candidates(WorkImage work, int count, CancellationToken cancellationToken)
    {
        var result = new List<OutlineCandidate>();
        int w = work.Width, h = work.Height;
        Edges edges = Edges.Compute(work);
        if (edges.Count < 50)
        {
            return result;
        }

        List<Line> lines = HoughLines(edges, w, h, out int topCount);
        if (topCount < 4)
        {
            return result;
        }

        double areaTotal = (double)w * h;
        double minSide = Math.Max(16, 0.06 * Math.Min(w, h));
        double diagonal = Math.Sqrt(((double)w * w) + ((double)h * h));
        var all = new List<(double Rank, Quad Quad)>();
        for (int a = 0; a < topCount; a++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int b = a + 1; b < topCount; b++)
            {
                for (int c = b + 1; c < topCount; c++)
                {
                    for (int d = c + 1; d < topCount; d++)
                    {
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
                            all.Add((quality * (0.5 + (0.5 * Math.Sqrt(q.Area / areaTotal))), q));
                        }
                    }
                }
            }
        }

        // Best first; ties keep the search order, so the list is the same on every run.
        var order = Enumerable.Range(0, all.Count).OrderByDescending(i => all[i].Rank).ThenBy(i => i).ToArray();
        // Suppression runs on the quadrilaterals as the lines make them (cheap); only the ones that survive are refitted, and a refitted outline
        // that lands on an earlier one is dropped.
        var kept = new List<(FoundOutline Outline, double Quality, double Rank)>();
        var seen = new List<FoundOutline>();
        double distance = 0.03 * diagonal * work.Factor;
        foreach (int i in order)
        {
            if (kept.Count >= count)
            {
                break;
            }

            (double rank, Quad q) = all[i];
            FoundOutline raw = Order(q, work.Factor, q.Quality);
            if (seen.Any(k => Near(k, raw, distance)))
            {
                continue;
            }

            seen.Add(raw);
            Quad refined = Refine(edges, lines, q, w, h);
            double refinedQuality = Score(work, refined, 0);
            Quad chosen = refinedQuality >= q.Quality - 0.02 ? refined : q;
            FoundOutline outline = Order(chosen, work.Factor, Math.Max(refinedQuality, q.Quality));
            if (kept.Any(k => Near(k.Outline, outline, distance)))
            {
                continue;
            }

            kept.Add((outline, q.Quality, rank));
        }

        foreach ((FoundOutline outline, double quality, double rank) in kept)
        {
            result.Add(new OutlineCandidate(outline, quality, rank));
        }

        return result;
    }

    private static bool Near(FoundOutline a, FoundOutline b, double distance)
    {
        OcrPoint[] p = [a.Corners.P0, a.Corners.P1, a.Corners.P2, a.Corners.P3];
        OcrPoint[] q = [b.Corners.P0, b.Corners.P1, b.Corners.P2, b.Corners.P3];
        // The corners may start at a different side in two outlines of the same quadrilateral: try the four cyclic shifts.
        for (int shift = 0; shift < 4; shift++)
        {
            double worst = 0;
            for (int i = 0; i < 4; i++)
            {
                double dx = p[i].X - q[(i + shift) % 4].X, dy = p[i].Y - q[(i + shift) % 4].Y;
                worst = Math.Max(worst, Math.Sqrt((dx * dx) + (dy * dy)));
            }

            if (worst <= distance)
            {
                return true;
            }
        }

        return false;
    }
}
