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

    /// <summary>Share of the quad's width and height added on each side before straightening, so a verifier sees what lies just outside the quad.</summary>
    public const double Margin = 0.15;

    /// <summary>A candidate is correct when its worst corner is within this share of the picture's diagonal of the truth.</summary>
    public const double CorrectWithin = 0.02;

    private sealed record Pic(string Id, Image Image, int Width, int Height, double[]? Truth, string Source, string Kind);

    public static int Run(Dictionary<string, string> o)
    {
        string outDir = o["out"];
        Directory.CreateDirectory(outDir);
        int k = int.Parse(o.GetValueOrDefault("k", "8"), CultureInfo.InvariantCulture);
        int stride = int.Parse(o.GetValueOrDefault("stride", "1"), CultureInfo.InvariantCulture);
        int limit = int.Parse(o.GetValueOrDefault("limit", int.MaxValue.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        int pngs = int.Parse(o.GetValueOrDefault("png", "0"), CultureInfo.InvariantCulture);
        OcrDocumentOutlineModel? model = o.TryGetValue("model", out string? modelFile) ? OcrDocumentOutlineModel.Load(modelFile) : null;

        IEnumerable<Pic> pics = o.ContainsKey("folder") ? FolderPics(o["set"]) : NpyPics(o["set"], stride, limit);
        using var crops = new FileStream(Path.Combine(outDir, "crops.u8"), FileMode.Create, FileAccess.Write);
        using var cw = new StreamWriter(Path.Combine(outDir, "cands.jsonl"), false, new UTF8Encoding(false));
        using var pw = new StreamWriter(Path.Combine(outDir, "pics.jsonl"), false, new UTF8Encoding(false));
        int picNo = 0, cropIndex = 0, pngDone = 0, candTotal = 0;
        var batch = new List<Pic>();
        foreach (Pic p in pics)
        {
            batch.Add(p);
            if (batch.Count == 64)
            {
                Flush();
            }
        }

        Flush();
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{picNo} pictures, {candTotal} candidates, {cropIndex} crops ({(long)cropIndex * CropSize * CropSize / 1024 / 1024} MiB)"));
        return 0;

        void Flush()
        {
            if (batch.Count == 0)
            {
                return;
            }

            var done = new (Pic, List<Cand>, double)[batch.Count];
            Parallel.For(0, batch.Count, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(8, Environment.ProcessorCount) }, i =>
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                List<Cand> c = Candidates(batch[i], model, k);
                done[i] = (batch[i], c, sw.Elapsed.TotalMilliseconds);
            });
            foreach ((Pic pic, List<Cand> cands, double ms) in done)
            {
                int n = picNo++;
                string truth = pic.Truth is null ? "null" : "[" + string.Join(",", pic.Truth.Select(v => v.ToString("0.###", CultureInfo.InvariantCulture))) + "]";
                pw.Write(string.Create(CultureInfo.InvariantCulture, $"{{\"pic\":{n},\"id\":{JsonSerializer.Serialize(pic.Id)},\"width\":{pic.Width},\"height\":{pic.Height},\"source\":{JsonSerializer.Serialize(pic.Source)},\"kind\":{JsonSerializer.Serialize(pic.Kind)},\"truth\":{truth},\"candidates\":{cands.Count},\"ms\":{ms:0.0}}}\n"));
                for (int ci = 0; ci < cands.Count; ci++)
                {
                    Cand c = cands[ci];
                    int slot = -1;
                    if (c.Crop is { } crop)
                    {
                        slot = cropIndex++;
                        crops.Write(crop);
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
                    cw.Write(string.Create(CultureInfo.InvariantCulture, $"{{\"pic\":{n},\"cand\":{ci},\"source\":\"{c.Source}\",\"corners\":{corners},\"hough_score\":{(c.Source == "hough" ? score : "null")},\"hough_quality\":{quality},\"model_conf\":{(c.Source == "model" ? score : "null")},\"worst_corner\":{worst},\"label\":{(c.Label is { } l ? (l ? "1" : "0") : "null")},\"aspect\":{c.Aspect:0.####},\"crop\":{slot}}}\n"));
                    candTotal++;
                }
            }

            batch.Clear();
        }
    }

    private sealed record Cand(string Source, double[] Corners, double? Score, double? Quality, double? Error, bool? Label, double Aspect, byte[]? Crop);

    private static List<Cand> Candidates(Pic pic, OcrDocumentOutlineModel? model, int k)
    {
        var list = new List<(string Source, FoundOutline Outline, double? Quality, double? Rank)>();
        WorkImage? work = WorkImage.Create(pic.Image, pic.Width, pic.Height, CancellationToken.None);
        if (work is not null)
        {
            foreach (OutlineCandidate c in DocumentOutlineFinder.Candidates(work, k, CancellationToken.None))
            {
                list.Add(("hough", c.Outline, c.Quality, c.Rank));
            }
        }

        if (model is not null)
        {
            FoundOutline? learned = model.Engine.Find(pic.Image, pic.Width, pic.Height, 1, out _, CancellationToken.None);
            if (learned is { } f)
            {
                list.Add(("model", f, null, f.Confidence));
            }
        }

        double diagonal = Math.Sqrt(((double)pic.Width * pic.Width) + ((double)pic.Height * pic.Height));
        var result = new List<Cand>();
        foreach ((string source, FoundOutline outline, double? quality, double? rank) in list)
        {
            double[] corners = [outline.Corners.P0.X, outline.Corners.P0.Y, outline.Corners.P1.X, outline.Corners.P1.Y, outline.Corners.P2.X, outline.Corners.P2.Y, outline.Corners.P3.X, outline.Corners.P3.Y];
            double? error = null;
            bool? label = false;
            if (pic.Truth is not null)
            {
                error = WorstCorner(pic.Truth, corners) / diagonal;
                label = error <= CorrectWithin;
            }

            byte[]? crop = null;
            double aspect = 0;
            try
            {
                crop = Crop(pic.Image, pic.Width, pic.Height, outline, out aspect);
            }
            catch (ArgumentException)
            {
                crop = null;
            }

            result.Add(new Cand(source, corners, rank, quality, error, label, aspect, crop));
        }

        return result;
    }

    /// <summary>The 96 x 96 gray crop of one outline: the quad plus a 15% margin on each side, straightened as the library does it, then resized with the automatic filter.</summary>
    internal static byte[]? Crop(Image image, int width, int height, FoundOutline outline, out double aspect)
    {
        aspect = 0;
        OcrDocumentQuad? quad = DocumentGeometry.Create(outline.Corners, outline.Confidence, width, height, null, OcrLimits.Default, scaleToLimit: true, out _);
        if (quad is null)
        {
            return null;
        }

        aspect = quad.AspectRatio;
        double w = quad.Width, h = quad.Height;
        OcrPoint a = quad.ToImage(new OcrPoint(-Margin * w, -Margin * h)), b = quad.ToImage(new OcrPoint(w + (Margin * w), -Margin * h));
        OcrPoint c = quad.ToImage(new OcrPoint(w + (Margin * w), h + (Margin * h))), d = quad.ToImage(new OcrPoint(-Margin * w, h + (Margin * h)));
        OcrDocumentQuad? wide = DocumentGeometry.Create(new OcrQuad(a, b, c, d), 1, width, height, quad.AspectRatio, OcrLimits.Default, scaleToLimit: true, out _);
        if (wide is null)
        {
            return null;
        }

        OcrRectifiedDocument rect = OcrDocuments.Rectify(image, wide);
        int rw = rect.Image.Width, rh = rect.Image.Height;
        var rgb = new Rgb24[checked(rw * rh)];
        rect.Image.CopyPixelsTo<Rgb24>(rgb, new ImageRect(0, 0, rw, rh), useRegionCache: false, 0, CancellationToken.None);
        var gray = new Gray8[rgb.Length];
        for (int i = 0; i < gray.Length; i++)
        {
            gray[i] = new Gray8((byte)(((77 * rgb[i].R) + (150 * rgb[i].G) + (29 * rgb[i].B) + 128) >> 8));
        }

        var small = new Gray8[CropSize * CropSize];
        new PixelResizer(maxDegree: 1).Resize<Gray8>(gray, rw, rh, small, CropSize, CropSize, ResamplingFilter.Auto, linear: false, cancellationToken: CancellationToken.None);
        var bytes = new byte[small.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            bytes[i] = small[i].V;
        }

        return bytes;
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

    private static IEnumerable<Pic> FolderPics(string dir)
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

    private static IEnumerable<Pic> NpyPics(string dir, int stride, int limit)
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
