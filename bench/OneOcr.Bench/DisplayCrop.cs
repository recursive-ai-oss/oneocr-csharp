using System.Globalization;
using System.Text;
using System.Text.Json;
using OneImage;
using OneOcr;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Recognition;

/// <summary>
/// Reads the line recognizer on display crops alone, with no page stage, and tallies how decimal points fare.
///
///   OneOcr.Bench dispcrop --model FILE --crops DIR --labels FILE.jsonl      each image is one cut readout, labels hold {"id","text"} (id = file name without extension)
///   OneOcr.Bench dispcrop --model FILE --pages DIR --truth DIR [--grow-x F] [--grow-y F]
///        crops cut from the truth quads of photos with the page reader's crop rule; the box is first grown by F heights per side
///
/// Per line: exact, "dropped" (the reading is the truth without its points), other. Lines whose truth has a point are counted apart.
/// </summary>
internal static class DisplayCrop
{
    public static int Run(Dictionary<string, string> o)
    {
        LineRecognizer recognizer = LineRecognizer.Load(o["model"]);
        var pool = new BufferPool<Gray8>(1L << 28, 1);
        var resizers = new ResizerPool();
        var rows = new List<(string Id, string Truth, string Read)>();
        if (o.TryGetValue("crops", out string? crops))
        {
            foreach (string line in File.ReadLines(o["labels"]))
            {
                using JsonDocument d = JsonDocument.Parse(line);
                string id = d.RootElement.GetProperty("id").GetString()!;
                string? path = new[] { ".png", ".jpg" }.Select(e => Path.Combine(crops, id + e)).FirstOrDefault(File.Exists);
                if (path is null)
                {
                    continue;
                }

                (byte[] bytes, int w, int h) = Load(path);
                rows.Add((id, d.RootElement.GetProperty("text").GetString()!, Read(recognizer, bytes, w, new LineBox(0, 0, w, h), pool, resizers)));
            }
        }
        else
        {
            double gx = o.TryGetValue("grow-x", out string? sx) ? double.Parse(sx, CultureInfo.InvariantCulture) : 0;
            double gy = o.TryGetValue("grow-y", out string? sy) ? double.Parse(sy, CultureInfo.InvariantCulture) : 0;
            foreach (string tp in Directory.GetFiles(o["truth"], "*.json").Order(StringComparer.Ordinal))
            {
                string id = Path.GetFileNameWithoutExtension(tp);
                string? path = new[] { ".png", ".jpg", ".jpeg" }.Select(e => Path.Combine(o["pages"], id + e)).FirstOrDefault(File.Exists);
                if (path is null)
                {
                    continue;
                }

                using JsonDocument d = JsonDocument.Parse(File.ReadAllText(tp));
                (byte[] bytes, int w, int h) = Load(path);
                int n = 0;
                foreach (JsonElement l in d.RootElement.GetProperty("lines").EnumerateArray())
                {
                    if (!l.TryGetProperty("text", out JsonElement t) || t.ValueKind != JsonValueKind.String || t.GetString() is not { Length: > 0 } text)
                    {
                        continue;
                    }

                    double x0 = double.MaxValue, y0 = double.MaxValue, x1 = double.MinValue, y1 = double.MinValue;
                    foreach (JsonElement p in l.GetProperty("quad").EnumerateArray())
                    {
                        x0 = Math.Min(x0, p[0].GetDouble());
                        x1 = Math.Max(x1, p[0].GetDouble());
                        y0 = Math.Min(y0, p[1].GetDouble());
                        y1 = Math.Max(y1, p[1].GetDouble());
                    }

                    double th = y1 - y0;
                    x0 = Math.Max(0, x0 - (gx * th));
                    x1 = Math.Min(w, x1 + (gx * th));
                    y0 = Math.Max(0, y0 - (gy * th));
                    y1 = Math.Min(h, y1 + (gy * th));
                    var line = new LineBox((int)x0, (int)y0, Math.Max(1, (int)(x1 - x0)), Math.Max(1, (int)(y1 - y0)));
                    LineBox crop = LinePreprocessor.CropBox(line, line.Height, w, h);
                    rows.Add(($"{id}#{n++}", text, Read(recognizer, bytes, w, crop, pool, resizers)));
                }
            }
        }

        int lines = 0, exact = 0, dropped = 0, other = 0, dotLines = 0, dotExact = 0, dotDropped = 0, dotOther = 0, inserted = 0;
        long err = 0, chars = 0;
        var sb = new StringBuilder();
        foreach ((string id, string truth, string read) in rows)
        {
            string t = Squash(truth), r = Squash(read);
            bool dot = t.Contains('.');
            lines++;
            err += Lev(t, r);
            chars += t.Length;
            if (t == r)
            {
                exact++;
                dotExact += dot ? 1 : 0;
            }
            else if (dot && r == t.Replace(".", "", StringComparison.Ordinal))
            {
                dropped++;
                dotDropped++;
            }
            else
            {
                other++;
                dotOther += dot ? 1 : 0;
            }

            dotLines += dot ? 1 : 0;
            inserted += !dot && r.Contains('.') ? 1 : 0;
            if (t != r)
            {
                sb.Append(id).Append('\t').Append(t).Append('\t').Append(r).Append('\n');
            }
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"lines {lines} exact {exact} cer {100.0 * err / Math.Max(1, chars):F2} | with a point {dotLines}: exact {dotExact}, dropped {dotDropped}, other {dotOther} | points inserted {inserted}"));
        if (o.TryGetValue("out", out string? outPath))
        {
            File.WriteAllText(outPath, sb.ToString());
        }

        return 0;
    }

    private static string Squash(string s) => string.Concat(s.Where(static c => !char.IsWhiteSpace(c)));

    private static (byte[] Bytes, int W, int H) Load(string path)
    {
        Image image = Image.Load(path);
        var gray = new Gray8[image.Width * image.Height];
        image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
        return (PixelSpans.AsBytes(gray).ToArray(), image.Width, image.Height);
    }

    private static string Read(LineRecognizer recognizer, byte[] bytes, int pageWidth, LineBox box, BufferPool<Gray8> pool, ResizerPool resizers)
    {
        Gray8[] px = LinePreprocessor.Prepare(bytes, pageWidth, box, recognizer.InputHeight, pool, resizers, out int cw);
        try
        {
            LineWords lw = recognizer.RecognizeWords(PixelSpans.AsBytes(px.AsSpan(0, cw * recognizer.InputHeight)), cw, 1, default, false);
            return string.Join(' ', lw.Words.Select(static w => w.Text));
        }
        finally
        {
            pool.Return(px);
        }
    }

    private static int Lev(string a, string b)
    {
        int[] prev = new int[b.Length + 1], cur = new int[b.Length + 1];
        for (int j = 0; j <= b.Length; j++)
        {
            prev[j] = j;
        }

        for (int i = 1; i <= a.Length; i++)
        {
            cur[0] = i;
            for (int j = 1; j <= b.Length; j++)
            {
                cur[j] = Math.Min(Math.Min(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
            }

            (prev, cur) = (cur, prev);
        }

        return prev[b.Length];
    }
}
