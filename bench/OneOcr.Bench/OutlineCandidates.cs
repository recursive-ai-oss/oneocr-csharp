using System.Globalization;
using System.Threading;
using System.Linq;
using System.IO;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Text;
using System.Text.Json;
using OneImage;
using OneOcr;
using OneOcr.Rectify;


/// <summary>
/// <c>rectify cands --set DIR --out DIR [--model FILE] [--k 8] [--stride S] [--limit N] [--png N]</c>
/// For every picture of a set: the candidate outlines (the classical search's top k distinct quadrilaterals, plus the outline model's, gate ignored),
/// each straightened to a fixed 96 x 96 gray crop with a context margin, and a label computed from the set's own corners.
/// A set is a folder holding images.npy (N, 288, 288, 3, uint8, each scene at the top-left of the square), corners.npy (N, 4, 2, float32, fractions
/// of the scene's width and height, clockwise) and meta.jsonl (size [w, h] and presence per scene); or, with --folder, an index.json in the
/// outline-real-eval layout (id, corners in pixels or null) next to &lt;id&gt;.jpg files.
/// Writes pics.jsonl, cands.jsonl and crops.u8 (candidate n at byte offset n x 9216, row-major, 96 rows of 96) to --out.
/// </summary>
internal static class OutlineCandidates
{
    public const int CropSize = 96;

    /// <summary>Share of the quad's width and height added on each side before straightening, so a ranker sees what lies just outside the quad.</summary>
    public const double Margin = 0.15;

    /// <summary>A candidate is correct when its worst corner is within this share of the picture's diagonal of the truth.</summary>
    public const double CorrectWithin = 0.02;

    /// <summary>Margin of the second, wider crop (same size, more surroundings) written to crops-wide.u8.</summary>
    public const double WideMargin = 0.6;

    // --pale N adds the pale-sheet search (source "pale"): at most N candidates from each of its two passes.
    private static int PaleCount;

    internal sealed record Pic(string Id, Image Image, int Width, int Height, double[]? Truth, string Source, string Kind);

    public static int Run(Dictionary<string, string> o)
    {
        string outDir = o["out"];
        Directory.CreateDirectory(outDir);
        int k = int.Parse(o.GetValueOrDefault("k", "8"), CultureInfo.InvariantCulture);
        int stride = int.Parse(o.GetValueOrDefault("stride", "1"), CultureInfo.InvariantCulture);
        int limit = int.Parse(o.GetValueOrDefault("limit", int.MaxValue.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        int pngs = int.Parse(o.GetValueOrDefault("png", "0"), CultureInfo.InvariantCulture);
        // --model FILE adds the model as source "model"; --models a=FILE,b=FILE adds one source "model-a" (and "guided-a") each.
        var models = new List<(string Name, OcrDocumentOutlineModel Model)>();
        if (o.TryGetValue("model", out string? modelFile))
        {
            models.Add(("", OcrDocumentOutlineModel.Load(modelFile)));
        }

        if (o.TryGetValue("models", out string? many))
        {
            foreach (string part in many.Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                int eq = part.IndexOf('=', StringComparison.Ordinal);
                models.Add((part[..eq], OcrDocumentOutlineModel.Load(part[(eq + 1)..])));
            }
        }

        // --ranker FILE: also run the library's own search with the ranker (the models above, in order, as its model slots) and write its answer per picture.
        OcrDocumentRanker? ranker = o.TryGetValue("ranker", out string? rankerFile) ? OcrDocumentRanker.Load(rankerFile) : null;
        // --rsources hough,model-f,guided-f,...: only these candidate sources are scored by the ranker (measurement only: what a smaller model set costs).
        if (o.TryGetValue("rsources", out string? rs))
        {
            var keep = new HashSet<string>(rs.Split(',', StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);
            OneOcr.Rectify.OutlineSelection.RankSourceFilter = keep.Contains;
        }

        int threads = int.Parse(o.GetValueOrDefault("threads", "8"), CultureInfo.InvariantCulture);
        bool guided = o.ContainsKey("guided");
        PaleCount = int.Parse(o.GetValueOrDefault("pale", "0"), CultureInfo.InvariantCulture);

        IEnumerable<Pic> pics = o.ContainsKey("folder") ? FolderPics(o["set"]) : NpyPics(o["set"], stride, limit);
        using var crops = new FileStream(Path.Combine(outDir, "crops.u8"), FileMode.Create, FileAccess.Write);
        using var wides = new FileStream(Path.Combine(outDir, "crops-wide.u8"), FileMode.Create, FileAccess.Write);
        using var strips = new FileStream(Path.Combine(outDir, "strips.u8"), FileMode.Create, FileAccess.Write);
        using var cw = new StreamWriter(Path.Combine(outDir, "cands.jsonl"), false, new UTF8Encoding(false));
        using var pw = new StreamWriter(Path.Combine(outDir, "pics.jsonl"), false, new UTF8Encoding(false));
        int picNo = 0, cropIndex = 0, pngDone = 0, candTotal = 0;
        var batch = new List<Pic>();
        var times = new System.Collections.Concurrent.ConcurrentDictionary<string, (double Ms, int N)>();
        foreach (Pic p in pics)
        {
            batch.Add(p);
            if (batch.Count == 64)
            {
                Flush();
            }
        }

        Flush();
        foreach (var kv in times.OrderBy(x => x.Key, StringComparer.Ordinal))
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"source {kv.Key}: {kv.Value.Ms / Math.Max(1, kv.Value.N):0.00} ms per call (single thread, {kv.Value.N} calls)"));
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{picNo} pictures, {candTotal} candidates, {cropIndex} crops ({(long)cropIndex * CropSize * CropSize / 1024 / 1024} MiB)"));
        return 0;

        void Flush()
        {
            if (batch.Count == 0)
            {
                return;
            }

            var done = new (Pic, List<Cand>, double, string)[batch.Count];
            Parallel.For(0, batch.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                List<Cand> c = Candidates(batch[i], models, guided, k, times);
                done[i] = (batch[i], c, sw.Elapsed.TotalMilliseconds, ranker is null ? "" : RankedAnswer(batch[i], models, ranker));
            });
            foreach ((Pic pic, List<Cand> cands, double ms, string rankedJson) in done)
            {
                int n = picNo++;
                string truth = pic.Truth is null ? "null" : "[" + string.Join(",", pic.Truth.Select(v => v.ToString("0.###", CultureInfo.InvariantCulture))) + "]";
                pw.Write(string.Create(CultureInfo.InvariantCulture, $"{{\"pic\":{n},\"id\":{JsonSerializer.Serialize(pic.Id)},\"width\":{pic.Width},\"height\":{pic.Height},\"source\":{JsonSerializer.Serialize(pic.Source)},\"kind\":{JsonSerializer.Serialize(pic.Kind)},\"truth\":{truth},\"candidates\":{cands.Count},\"ms\":{ms:0.0}{rankedJson}}}\n"));
                for (int ci = 0; ci < cands.Count; ci++)
                {
                    Cand c = cands[ci];
                    int slot = -1;
                    if (c.Crop is { } crop)
                    {
                        slot = cropIndex++;
                        crops.Write(crop);
                        wides.Write(c.Wide ?? new byte[crop.Length]);
                        strips.Write(c.Strips ?? new byte[4 * DocumentStrips.Rows * DocumentStrips.Length]);
                        if (pngDone < pngs)
                        {
                            pngDone++;
                            var px = new Gray8[crop.Length];
                            for (int i = 0; i < px.Length; i++)
                            {
                                px[i] = new Gray8(crop[i]);
                            }

                            Image.FromPixels<Gray8>(px, CropSize, CropSize).Save(Path.Combine(outDir, string.Create(CultureInfo.InvariantCulture, $"sample-{n}-{ci}-{(c.Label == true ? "pos" : "neg")}.png")));
                        }
                    }

                    string corners = "[" + string.Join(",", c.Corners.Select(v => v.ToString("0.###", CultureInfo.InvariantCulture))) + "]";
                    string worst = c.Error is { } err ? err.ToString("0.#####", CultureInfo.InvariantCulture) : "null";
                    string score = c.Score is { } sc ? sc.ToString("0.####", CultureInfo.InvariantCulture) : "null";
                    string quality = c.Quality is { } qu ? qu.ToString("0.####", CultureInfo.InvariantCulture) : "null";
                    cw.Write(string.Create(CultureInfo.InvariantCulture, $"{{\"pic\":{n},\"cand\":{ci},\"source\":\"{c.Source}\",\"corners\":{corners},\"hough_score\":{(c.Source == "hough" ? score : "null")},\"hough_quality\":{quality},\"model_conf\":{(c.Source.StartsWith("model", StringComparison.Ordinal) ? score : "null")},\"score\":{score},\"parent\":{c.Parent},\"worst_corner\":{worst},\"label\":{(c.Label is { } l ? (l ? "1" : "0") : "null")},\"aspect\":{c.Aspect:0.####},\"crop\":{slot},\"p\":{(c.P is { } pv ? pv.ToString("0.########", CultureInfo.InvariantCulture) : "null")}}}\n"));
                    candTotal++;
                }
            }

            batch.Clear();
        }
    }

    // The library's own search with the ranker at a threshold so low that every picture with a scored candidate answers; the caller picks thresholds from the probabilities.
    private static string RankedAnswer(Pic pic, List<(string Name, OcrDocumentOutlineModel Model)> models, OcrDocumentRanker ranker)
    {
        var options = new OcrDocumentFindOptions
        {
            MinConfidence = 0, Model = models.Count > 0 ? models[0].Model : null, ExtraModels = [.. models.Skip(1).Select(m => m.Model)], Ranker = ranker, RankerThreshold = 1e-9,
        };
        OcrDocumentQuad? q = OcrDocuments.Find(pic.Image, options);
        if (q is null)
        {
            return ",\"rank_p\":null";
        }

        double[] corners = [q.Corners.P0.X, q.Corners.P0.Y, q.Corners.P1.X, q.Corners.P1.Y, q.Corners.P2.X, q.Corners.P2.Y, q.Corners.P3.X, q.Corners.P3.Y];
        double diagonal = Math.Sqrt(((double)pic.Width * pic.Width) + ((double)pic.Height * pic.Height));
        string worst = pic.Truth is null ? "null" : (WorstCorner(pic.Truth, corners) / diagonal).ToString("0.#####", CultureInfo.InvariantCulture);
        return string.Create(CultureInfo.InvariantCulture, $",\"rank_p\":{q.Confidence:0.########},\"rank_worst\":{worst},\"rank_corners\":[{string.Join(",", corners.Select(v => v.ToString("0.###", CultureInfo.InvariantCulture)))}]");
    }

    private sealed record Cand(string Source, double[] Corners, double? Score, double? Quality, double? Error, bool? Label, double Aspect, byte[]? Crop, float? P, int Parent, byte[]? Wide = null, byte[]? Strips = null);

    private static List<Cand> Candidates(Pic pic, List<(string Name, OcrDocumentOutlineModel Model)> models, bool guided, int k, System.Collections.Concurrent.ConcurrentDictionary<string, (double Ms, int N)> times)
    {
        var list = new List<(string Source, FoundOutline Outline, double? Quality, double? Rank, int Parent)>();
        void Time(string name, System.Diagnostics.Stopwatch sw) => times.AddOrUpdate(name, (sw.Elapsed.TotalMilliseconds, 1), (_, v) => (v.Ms + sw.Elapsed.TotalMilliseconds, v.N + 1));
        var timer = System.Diagnostics.Stopwatch.StartNew();
        WorkImage? work = WorkImage.Create(pic.Image, pic.Width, pic.Height, CancellationToken.None);
        if (work is not null)
        {
            foreach (OutlineCandidate c in DocumentOutlineFinder.Candidates(work, k, CancellationToken.None))
            {
                list.Add(("hough", c.Outline, c.Quality, c.Rank, -1));
            }
        }

        Time("hough", timer);
        if (work is not null && PaleCount > 0)
        {
            timer.Restart();
            foreach (OutlineCandidate c in DocumentOutlineFinder.PaleCandidates(work, PaleCount, CancellationToken.None))
            {
                list.Add(("pale", c.Outline, c.Quality, c.Rank, -1));
            }

            Time("pale", timer);
        }

        foreach ((string name, OcrDocumentOutlineModel model) in models)
        {
            timer.Restart();
            FoundOutline? learned = model.Engine.Find(pic.Image, pic.Width, pic.Height, 1, out _, CancellationToken.None);
            string suffix = name.Length == 0 ? "" : "-" + name;
            if (learned is { } f)
            {
                list.Add(("model" + suffix, f, null, f.Confidence, -1));
            }

            Time("model" + suffix, timer);
            if (guided && learned is { } g && work is not null)
            {
                timer.Restart();
                OcrPoint[] prior = [g.Corners.P0, g.Corners.P1, g.Corners.P2, g.Corners.P3];
                if (DocumentOutlineFinder.Find(work, prior, CancellationToken.None) is { } snapped)
                {
                    list.Add(("guided" + suffix, snapped, null, snapped.Confidence, -1));
                }

                Time("guided" + suffix, timer);
            }
        }

        double diagonal = Math.Sqrt(((double)pic.Width * pic.Width) + ((double)pic.Height * pic.Height));
        var result = new List<Cand>();
        foreach ((string source, FoundOutline outline, double? quality, double? rank, int parent) in list)
        {
            double[] corners = [outline.Corners.P0.X, outline.Corners.P0.Y, outline.Corners.P1.X, outline.Corners.P1.Y, outline.Corners.P2.X, outline.Corners.P2.Y, outline.Corners.P3.X, outline.Corners.P3.Y];
            double? error = null;
            bool? label = false;
            if (pic.Truth is not null)
            {
                error = WorstCorner(pic.Truth, corners) / diagonal;
                label = error <= CorrectWithin;
            }

            byte[]? crop = null, wideCrop = null, stripBytes = null;
            double aspect = 0;
            float? p = null;
            try
            {
                crop = DocumentCrop.Make(pic.Image, pic.Width, pic.Height, outline, CancellationToken.None, out aspect);
                stripBytes = crop is null || work is null ? null : DocumentStrips.Make(work, outline, pic.Width, pic.Height);
                wideCrop = crop is null ? null : DocumentCrop.Make(pic.Image, pic.Width, pic.Height, outline, null, WideMargin, CancellationToken.None, out _);
            }
            catch (ArgumentException)
            {
                crop = null;
            }

            result.Add(new Cand(source, corners, rank, quality, error, label, aspect, crop, p, parent, wideCrop, stripBytes));
        }

        return result;
    }

    // Largest corner distance under the best of the four cyclic orders; both quads read clockwise (a counter-clockwise truth is reversed).
    private static double WorstCorner(double[] truth, double[] q)
    {
        double[] t = Clockwise(truth);
        double best = double.MaxValue;
        for (int s = 0; s < 4; s++)
        {
            double worst = 0;
            for (int i = 0; i < 4; i++)
            {
                int j = (i + s) & 3;
                worst = Math.Max(worst, Math.Sqrt(Math.Pow(t[2 * i] - q[2 * j], 2) + Math.Pow(t[(2 * i) + 1] - q[(2 * j) + 1], 2)));
            }

            best = Math.Min(best, worst);
        }

        return best;
    }

    private static double[] Clockwise(double[] p)
    {
        double area = 0;
        for (int i = 0; i < 4; i++)
        {
            int j = (i + 1) & 3;
            area += (p[2 * i] * p[(2 * j) + 1]) - (p[2 * j] * p[(2 * i) + 1]);
        }

        // y down: a positive shoelace sum is clockwise on screen.
        return area >= 0 ? p : [p[6], p[7], p[4], p[5], p[2], p[3], p[0], p[1]];
    }

    internal static IEnumerable<Pic> FolderPics(string dir)
    {
        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "index.json")));
        foreach (JsonElement e in index.RootElement.EnumerateArray())
        {
            string id = e.GetProperty("id").GetString()!;
            Image image = Image.Load(Path.Combine(dir, id + ".jpg"));
            double[]? truth = null;
            if (e.TryGetProperty("corners", out JsonElement c) && c.ValueKind == JsonValueKind.Array)
            {
                truth = [.. c.EnumerateArray().SelectMany(pt => pt.EnumerateArray().Select(v => v.GetDouble()))];
            }

            yield return new Pic(id, image, image.Width, image.Height, truth, e.TryGetProperty("source", out JsonElement s) ? s.GetString() ?? "" : "", e.TryGetProperty("kind", out JsonElement kd) ? kd.GetString() ?? "" : "");
        }
    }

    internal static IEnumerable<Pic> NpyPics(string dir, int stride, int limit)
    {
        string[] meta = File.ReadAllLines(Path.Combine(dir, "meta.jsonl"));
        (long imagesOffset, int[] imagesShape) = NpyHeader(Path.Combine(dir, "images.npy"));
        (long cornersOffset, _) = NpyHeader(Path.Combine(dir, "corners.npy"));
        int n = imagesShape[0], side = imagesShape[1];
        long sceneBytes = (long)side * side * 3;
        byte[] cornerBytes = File.ReadAllBytes(Path.Combine(dir, "corners.npy"));
        using var fs = new FileStream(Path.Combine(dir, "images.npy"), FileMode.Open, FileAccess.Read, FileShare.Read);
        var scene = new byte[sceneBytes];
        int taken = 0;
        for (int i = 0; i < n && taken < limit; i += stride)
        {
            using JsonDocument m = JsonDocument.Parse(meta[i]);
            JsonElement size = m.RootElement.GetProperty("size");
            int w = size[0].GetInt32(), h = size[1].GetInt32();
            double presence = m.RootElement.TryGetProperty("presence", out JsonElement pr) ? pr.GetDouble() : 1;
            string source = m.RootElement.TryGetProperty("source", out JsonElement so) ? so.GetString() ?? "" : (m.RootElement.TryGetProperty("bg", out JsonElement bg) ? "synthetic-" + bg.ToString() : "synthetic");
            string kind = m.RootElement.TryGetProperty("kind", out JsonElement kd) ? kd.ToString() : (m.RootElement.TryGetProperty("doc_kind", out JsonElement dk) ? dk.ToString() : "");
            fs.Seek(imagesOffset + (i * sceneBytes), SeekOrigin.Begin);
            fs.ReadExactly(scene);
            var px = new Rgb24[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    int s = ((y * side) + x) * 3;
                    px[(y * w) + x] = new Rgb24(scene[s], scene[s + 1], scene[s + 2]);
                }
            }

            double[]? truth = null;
            if (presence > 0.5)
            {
                truth = new double[8];
                for (int j = 0; j < 4; j++)
                {
                    truth[2 * j] = BitConverter.ToSingle(cornerBytes, (int)cornersOffset + (((i * 4) + j) * 8)) * w;
                    truth[(2 * j) + 1] = BitConverter.ToSingle(cornerBytes, (int)cornersOffset + (((i * 4) + j) * 8) + 4) * h;
                }
            }

            taken++;
            yield return new Pic(i.ToString(CultureInfo.InvariantCulture), Image.FromPixels<Rgb24>(px, w, h), w, h, truth, source, kind);
        }
    }

    private static (long Offset, int[] Shape) NpyHeader(string file)
    {
        using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read);
        var head = new byte[10];
        fs.ReadExactly(head);
        int len = head[6] == 1 ? head[8] | (head[9] << 8) : throw new InvalidDataException("npy version");
        var text = new byte[len];
        fs.ReadExactly(text);
        string s = Encoding.ASCII.GetString(text);
        int a = s.IndexOf("'shape': (", StringComparison.Ordinal) + 10;
        string[] dims = s[a..s.IndexOf(')', a)].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return (10 + len, [.. dims.Select(d => int.Parse(d, CultureInfo.InvariantCulture))]);
    }
}
