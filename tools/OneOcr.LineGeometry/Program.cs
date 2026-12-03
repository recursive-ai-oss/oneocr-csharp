using OneImage;
using OneOcr.Detection;
using OneOcr.Layout;
using OneOcr.Model;
using System.Threading;

namespace OneOcr.LineGeometry;

// Scores the lines the page stage hands to the recognizers against the truth lines of a set of pages: recall and precision at quad IoU 0.5,
// lines that were split or merged, and whether the vertical flag is right. The map the page stage starts from is either the network's
// (`net`) or an ideal one drawn from the truth lines the way training draws its targets (`ideal`, optionally broken at character gaps
// with `--fragment` and with neighbouring columns bridged with `--merge`), so the post-processing can be judged without a trained detector.
internal static class Program
{
    private static int Main(string[] args)
    {
        var o = new Dictionary<string, string>();
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i].StartsWith("--", StringComparison.Ordinal))
            {
                o[args[i][2..]] = i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal) ? args[++i] : "true";
            }
        }

        if (!o.TryGetValue("dir", out string? dir))
        {
            Console.Error.WriteLine("usage: --dir <category dir> [--mode ideal|net] [--scripts true|false] [--fragment] [--merge] [--detector file] [--limit n] [--seed n] [--label name] [--pages out.csv]");
            return 2;
        }

        if (o.TryGetValue("joingap", out string? jg))
        {
            ColumnFinder.JoinGap = double.Parse(jg, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("markreach", out string? mr))
        {
            DetectorLines.MarkReach = double.Parse(mr, System.Globalization.CultureInfo.InvariantCulture);
        }

        bool scripts = !o.TryGetValue("scripts", out string? sc) || sc != "false";
        bool net = o.GetValueOrDefault("mode", "ideal") == "net";
        bool fragment = o.ContainsKey("fragment"), merge = o.ContainsKey("merge");
        int limit = o.TryGetValue("limit", out string? l) ? int.Parse(l, System.Globalization.CultureInfo.InvariantCulture) : int.MaxValue;
        int seed = o.TryGetValue("seed", out string? sd) ? int.Parse(sd, System.Globalization.CultureInfo.InvariantCulture) : 1;
        IPageDetector? real = null;
        if (net)
        {
            var limits = new OcrLimits();
            real = new PageDetector(DbNetModel.FromContainer(ModelContainer.Load(o["detector"], limits), limits), limits, Kernels.Dispatch.Best);
        }

        string[] images = [.. Directory.EnumerateFiles(Directory.Exists(Path.Combine(dir, "images")) ? Path.Combine(dir, "images") : Directory.Exists(Path.Combine(dir, "pages")) ? Path.Combine(dir, "pages") : dir)
            .Where(static f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".tif", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal)];
        var total = new Tally();
        var perPage = new List<string> { "page,truth,pred,recall_hits,precision_hits,splits,merges,vertical_truth,vertical_found,flag_correct,flag_total" };
        var pool = new BufferPool<Gray8>(1L << 28, 1);
        var resizers = new ResizerPool();
        int done = 0;
        foreach (string file in images)
        {
            if (done >= limit)
            {
                break;
            }

            string id = Path.GetFileNameWithoutExtension(file);
            string? truthFile = new[] { Path.Combine(dir, "truth", id + ".json"), Path.Combine(dir, id + ".json"), Path.ChangeExtension(file, ".json") }.FirstOrDefault(File.Exists);
            if (truthFile is null)
            {
                continue;
            }

            Image image = Image.Load(file);
            int w = image.Width, h = image.Height;
            var gray = new Gray8[w * h];
            image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, w, h), 1);
            List<Poly> truthLines = TruthLines(truthFile);
            IPageDetector detector = real ?? new Ideal(truthLines, w, h, fragment, merge, seed + done);
            LocatedPage located = DetectorLines.Locate(detector, gray, w, h, pool, resizers, 1, CancellationToken.None, turn: false, scripts: scripts);
            List<Poly> predicted = [.. located.Strips.Select(StripPoly)];
            Tally t = Score(truthLines, predicted);
            total.Add(t);
            perPage.Add($"{id},{t.Truth},{t.Pred},{t.RecallHits},{t.PrecisionHits},{t.Splits},{t.Merges},{t.VerticalTruth},{t.VerticalFound},{t.FlagCorrect},{t.FlagTotal}");
            located.Release(pool);
            done++;
        }

        if (o.TryGetValue("pages", out string? pagesFile))
        {
            File.WriteAllLines(pagesFile, perPage);
        }

        string label = o.GetValueOrDefault("label", Path.GetFileName(dir.TrimEnd('/')));
        Console.WriteLine($"| {label} | {done} | {total.Truth} | {Pct(total.RecallHits, total.Truth)} | {Pct(total.PrecisionHits, total.Pred)} | {Pct(total.Splits, total.Truth)} | {total.Merges} | {Pct(total.FlagCorrect, total.FlagTotal)} | {(total.VerticalTruth == 0 ? "-" : Pct(total.VerticalFound, total.VerticalTruth))} |");
        return 0;
    }

    private static string Pct(long a, long b) => b == 0 ? "-" : (100.0 * a / b).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture);

    internal readonly record struct Poly((double X, double Y)[] P, bool Vertical, (double X, double Y)[]? Ink = null);

    // The truth of a page: lines with a box [left, top, right, bottom], optionally a quad of eight numbers (top-left, top-right, bottom-right,
    // bottom-left), and a vertical flag.
    private static List<Poly> TruthLines(string path)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(path));
        var result = new List<Poly>();
        System.Text.Json.JsonElement words = doc.RootElement.GetProperty("words");
        foreach (System.Text.Json.JsonElement l in doc.RootElement.GetProperty("lines").EnumerateArray())
        {
            double[] b = [.. l.GetProperty("box").EnumerateArray().Select(static v => v.GetDouble())];
            (double, double)[] p = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])];
            if (l.TryGetProperty("quad", out System.Text.Json.JsonElement qe) && qe.ValueKind == System.Text.Json.JsonValueKind.Array)
            {
                double[] q = [.. qe.EnumerateArray().Select(static v => v.GetDouble())];
                p = [(q[0], q[1]), (q[2], q[3]), (q[4], q[5]), (q[6], q[7])];
            }

            bool vertical = l.TryGetProperty("vertical", out System.Text.Json.JsonElement v) && v.ValueKind == System.Text.Json.JsonValueKind.True;
            // The ink of the line's words, united: what an ink-tight prediction is compared with (the line box is a font's line box, much taller than the ink).
            double x0 = double.MaxValue, y0 = double.MaxValue, x1 = double.MinValue, y1 = double.MinValue;
            foreach (System.Text.Json.JsonElement wi in l.GetProperty("words").EnumerateArray())
            {
                System.Text.Json.JsonElement word = words[wi.GetInt32()];
                if (word.TryGetProperty("ink", out System.Text.Json.JsonElement ink) && ink.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    double[] k = [.. ink.EnumerateArray().Select(static e => e.GetDouble())];
                    x0 = Math.Min(x0, k[0]);
                    y0 = Math.Min(y0, k[1]);
                    x1 = Math.Max(x1, k[2]);
                    y1 = Math.Max(y1, k[3]);
                }
            }

            (double, double)[]? inkPoly = x1 > x0 && y1 > y0 ? [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] : null;
            result.Add(new Poly(p, vertical, inkPoly));
        }

        return result;
    }

    private static Poly StripPoly(StripLine s)
    {
        if (s.Tilt is { } t)
        {
            LineBox k = t.Ink;
            (double, double)[] p = [t.ToPage(k.X, k.Y), t.ToPage(k.Right, k.Y), t.ToPage(k.Right, k.Bottom), t.ToPage(k.X, k.Bottom)];
            return new Poly(p, s.Vertical);
        }

        LineBox b = s.Box;
        return new Poly([(b.X, b.Y), (b.Right, b.Y), (b.Right, b.Bottom), (b.X, b.Bottom)], s.Vertical);
    }

    internal sealed class Tally
    {
        public long Truth, Pred, RecallHits, PrecisionHits, Splits, Merges, VerticalTruth, VerticalFound, FlagCorrect, FlagTotal;

        public void Add(Tally t)
        {
            Truth += t.Truth;
            Pred += t.Pred;
            RecallHits += t.RecallHits;
            PrecisionHits += t.PrecisionHits;
            Splits += t.Splits;
            Merges += t.Merges;
            VerticalTruth += t.VerticalTruth;
            VerticalFound += t.VerticalFound;
            FlagCorrect += t.FlagCorrect;
            FlagTotal += t.FlagTotal;
        }
    }

    private static Tally Score(List<Poly> truth, List<Poly> pred)
    {
        var t = new Tally { Truth = truth.Count, Pred = pred.Count };
        var iou = new double[truth.Count, pred.Count];
        var inside = new double[truth.Count, pred.Count];   // share of the predicted line's area inside the truth line
        var covered = new double[truth.Count, pred.Count];  // share of the truth line's area inside the predicted line
        for (int i = 0; i < truth.Count; i++)
        {
            (double X, double Y)[] tp = truth[i].Ink ?? truth[i].P;
            double ta = Area(tp);
            for (int j = 0; j < pred.Count; j++)
            {
                double pa = Area(pred[j].P);
                double inter = Area(Clip(tp, pred[j].P));
                iou[i, j] = inter / Math.Max(1e-9, ta + pa - inter);
                inside[i, j] = inter / Math.Max(1e-9, pa);
                covered[i, j] = inter / Math.Max(1e-9, ta);
            }
        }

        for (int i = 0; i < truth.Count; i++)
        {
            int best = -1;
            int pieces = 0;
            for (int j = 0; j < pred.Count; j++)
            {
                if (iou[i, j] >= 0.5 && (best < 0 || iou[i, j] > iou[i, best]))
                {
                    best = j;
                }

                if (inside[i, j] >= 0.5)
                {
                    pieces++;
                }
            }

            bool split = pieces >= 2;
            if (split)
            {
                t.Splits++;
            }

            if (best >= 0)
            {
                t.RecallHits++;
                t.FlagTotal++;
                if (pred[best].Vertical == truth[i].Vertical)
                {
                    t.FlagCorrect++;
                }
            }

            if (truth[i].Vertical)
            {
                t.VerticalTruth++;
                if (best >= 0 && pred[best].Vertical && !split)
                {
                    t.VerticalFound++;
                }
            }
        }

        for (int j = 0; j < pred.Count; j++)
        {
            bool hit = false;
            int held = 0;
            for (int i = 0; i < truth.Count; i++)
            {
                hit |= iou[i, j] >= 0.5;
                if (covered[i, j] >= 0.5)
                {
                    held++;
                }
            }

            if (hit)
            {
                t.PrecisionHits++;
            }

            if (held >= 2)
            {
                t.Merges++;
            }
        }

        return t;
    }

    // ---- convex polygon area and clipping (Sutherland-Hodgman) ----

    private static double Area((double X, double Y)[] p)
    {
        double a = 0;
        for (int i = 0; i < p.Length; i++)
        {
            (double x0, double y0) = p[i];
            (double x1, double y1) = p[(i + 1) % p.Length];
            a += (x0 * y1) - (x1 * y0);
        }

        return Math.Abs(a) / 2;
    }

    private static (double X, double Y)[] Ccw((double X, double Y)[] p)
    {
        double a = 0;
        for (int i = 0; i < p.Length; i++)
        {
            a += (p[i].X * p[(i + 1) % p.Length].Y) - (p[(i + 1) % p.Length].X * p[i].Y);
        }

        return a < 0 ? [.. p.Reverse()] : p;
    }

    private static (double X, double Y)[] Clip((double X, double Y)[] subject, (double X, double Y)[] clipper)
    {
        (double X, double Y)[] output = Ccw(subject);
        (double X, double Y)[] c = Ccw(clipper);
        for (int i = 0; i < c.Length && output.Length > 0; i++)
        {
            (double ax, double ay) = c[i];
            (double bx, double by) = c[(i + 1) % c.Length];
            double Side((double X, double Y) q) => ((bx - ax) * (q.Y - ay)) - ((by - ay) * (q.X - ax));
            var input = output;
            var next = new List<(double X, double Y)>();
            for (int k = 0; k < input.Length; k++)
            {
                var cur = input[k];
                var prev = input[(k + input.Length - 1) % input.Length];
                double sc = Side(cur), sp = Side(prev);
                if (sc >= 0)
                {
                    if (sp < 0)
                    {
                        next.Add(Cross(prev, cur, sp, sc));
                    }

                    next.Add(cur);
                }
                else if (sp >= 0)
                {
                    next.Add(Cross(prev, cur, sp, sc));
                }
            }

            output = [.. next];
        }

        return output;
    }

    private static (double X, double Y) Cross((double X, double Y) a, (double X, double Y) b, double sa, double sb)
    {
        double t = sa / (sa - sb);
        return (a.X + (t * (b.X - a.X)), a.Y + (t * (b.Y - a.Y)));
    }

    // ---- the ideal text map ----

    private sealed class Ideal(List<Poly> lines, int width, int height, bool fragment, bool merge, int seed) : IPageDetector
    {
        public PageDetection Detect(ReadOnlySpan<Gray8> page, int w, int h, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
        {
            double scale = PageDetector.Scale(width, height);
            int nw = Math.Max(1, (int)Math.Round(width * scale, MidpointRounding.ToEven)), nh = Math.Max(1, (int)Math.Round(height * scale, MidpointRounding.ToEven));
            int pw = (nw + 31) / 32 * 32 / DetectorPostprocess.TextStride, ph = (nh + 31) / 32 * 32 / DetectorPostprocess.TextStride;
            var prob = new float[pw * ph];
            Array.Fill(prob, -5f);
            var rng = new Random(seed);
            var cores = new List<(double Cx, double Cy, double Hu, double Hv, double Ux, double Uy, bool Vertical, double Short)>();
            foreach (Poly line in lines)
            {
                var p = line.P;
                double cx = p.Average(static q => q.X) * scale / DetectorPostprocess.TextStride, cy = p.Average(static q => q.Y) * scale / DetectorPostprocess.TextStride;
                double ux = p[1].X - p[0].X, uy = p[1].Y - p[0].Y, vx = p[3].X - p[0].X, vy = p[3].Y - p[0].Y;
                double lu = Math.Sqrt((ux * ux) + (uy * uy)), lv = Math.Sqrt((vx * vx) + (vy * vy));
                if (lu < 1e-6 || lv < 1e-6)
                {
                    continue;
                }

                double f = scale / DetectorPostprocess.TextStride;
                double hu = lu * f / 2, hv = lv * f / 2, shortSide = Math.Min(2 * hu, 2 * hv);
                double shrink = DetectorPostprocess.TextShrink * shortSide;
                cores.Add((cx, cy, Math.Max(0.6, hu - shrink), Math.Max(0.6, hv - shrink), ux / lu, uy / lu, line.Vertical, shortSide));
            }

            foreach (var c in cores)
            {
                // The core is a rectangle along the line's own axes; its long side is the one a break would cut across.
                double vxn = -c.Uy, vyn = c.Ux;
                double reach = Math.Ceiling(Math.Max(c.Hu, c.Hv)) + 1;
                bool along = c.Hu >= c.Hv;
                double longHalf = along ? c.Hu : c.Hv;
                double charCells = Math.Max(1, c.Short / 2);
                var cuts = new List<double>();
                if (fragment)
                {
                    for (double s = charCells; s < 2 * longHalf - charCells / 2; s += charCells)
                    {
                        if (rng.Next(100) < 45)
                        {
                            cuts.Add(s - longHalf);
                        }
                    }
                }

                for (int y = Math.Max(0, (int)(c.Cy - reach)); y <= Math.Min(ph - 1, (int)(c.Cy + reach)); y++)
                {
                    for (int x = Math.Max(0, (int)(c.Cx - reach)); x <= Math.Min(pw - 1, (int)(c.Cx + reach)); x++)
                    {
                        double dx = x + 0.5 - c.Cx, dy = y + 0.5 - c.Cy;
                        double u = (dx * c.Ux) + (dy * c.Uy), v = (dx * vxn) + (dy * vyn);
                        if (Math.Abs(u) > c.Hu || Math.Abs(v) > c.Hv)
                        {
                            continue;
                        }

                        double pos = along ? u : v;
                        if (cuts.Any(k => Math.Abs(pos - k) < 0.5))
                        {
                            continue;
                        }

                        prob[(y * pw) + x] = 5f;
                    }
                }
            }

            if (merge)
            {
                var columns = cores.Where(static c => c.Vertical).OrderBy(static c => c.Cx).ToList();
                for (int i = 0; i + 1 < columns.Count; i++)
                {
                    var a = columns[i];
                    var b = columns[i + 1];
                    if (b.Cx - a.Cx > 3 * Math.Max(a.Hu, a.Hv) || rng.Next(100) >= 35)
                    {
                        continue;
                    }

                    double top = Math.Max(a.Cy - Math.Max(a.Hu, a.Hv), b.Cy - Math.Max(b.Hu, b.Hv)), bottom = Math.Min(a.Cy + Math.Max(a.Hu, a.Hv), b.Cy + Math.Max(b.Hu, b.Hv));
                    double left = a.Cx + Math.Min(a.Hu, a.Hv) - 1, right = b.Cx - Math.Min(b.Hu, b.Hv) + 1;
                    for (int y = Math.Max(0, (int)top); y <= Math.Min(ph - 1, (int)bottom); y++)
                    {
                        for (int x = Math.Max(0, (int)left); x <= Math.Min(pw - 1, (int)right); x++)
                        {
                            prob[(y * pw) + x] = 5f;
                        }
                    }
                }
            }

            return DetectorPostprocess.Decode(
                prob, pw, ph, [], 0, 0, 1, [], [], new float[4], scale, width, height, new OcrLimits(), DetectorPostprocess.Options.Default);
        }
    }
}
