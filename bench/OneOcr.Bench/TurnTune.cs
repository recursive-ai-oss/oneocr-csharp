using System.Diagnostics;
using System.Globalization;
using OneImage;
using OneOcr;
using OneOcr.Layout;
using OneOcr.Tests;


/// <summary>
/// Reads small pictures with the quarter-turn search and prints what it decided, for picking its constants.
///   turntune --fonts A.ttf,B.ttf --seeds 100:140 [--sizes 675x425,500x320] [--out DIR] [--degree N] [--trace 1]   drawn labels, each upright and turned by 0..3 quarters
///   turntune --dir DIR                                                                          every picture in DIR as it is
/// Constants: --maxwords N --margin X --floor X --share X; --noorient 1 reads with DetectOrientation off; --notext 1 reads with the quarter-turn search disabled.
/// </summary>
internal static class TurnTune
{
    public static int Run(Dictionary<string, string> o)
    {
        var ci = CultureInfo.InvariantCulture;
        if (o.TryGetValue("maxwords", out string? v)) { PageAngleSearch.TurnMaxWords = int.Parse(v, ci); }
        if (o.TryGetValue("margin", out v)) { PageAngleSearch.TurnMargin = double.Parse(v, ci); }
        if (o.TryGetValue("floor", out v)) { PageAngleSearch.TurnFloor = double.Parse(v, ci); }
        if (o.TryGetValue("share", out v)) { PageAngleSearch.TurnShare = double.Parse(v, ci); }
        if (o.ContainsKey("notext")) { PageAngleSearch.TurnMaxWords = -1; }
        if (o.ContainsKey("trace")) { PageAngleSearch.Trace = Console.Error.WriteLine; }
        OcrEngine engine = OcrEngine.LoadBundled();
        var options = new OcrOptions { MaxDegreeOfParallelism = o.TryGetValue("degree", out v) ? int.Parse(v, ci) : 1, DetectOrientation = !o.ContainsKey("noorient") };

        void Read(string name, Image image, string? truth, int turned)
        {
            var clock = Stopwatch.StartNew();
            OcrPage page = engine.Ocr(image, options);
            clock.Stop();
            string recall = truth is null ? "-" : SmallLabels.Recall(truth, page.Text).ToString("0.00", ci);
            Console.WriteLine($"{name}\tturned {turned}\torient {page.Orientation}\tskew {page.SkewDegrees:0.0}\twords {page.Words.Count}\trecall {recall}\t{clock.ElapsedMilliseconds} ms\t{page.Text.Replace('\n', '|')}");
        }

        if (o.TryGetValue("dir", out string? dir))
        {
            foreach (string file in Directory.EnumerateFiles(dir, "*.png", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
            {
                Read(Path.GetRelativePath(dir, file), Image.Load(file), null, -1);
            }

            return 0;
        }

        if (o.ContainsKey("neg"))
        {
            return Negatives(o, Read);
        }

        string[] fonts = (o.TryGetValue("fonts", out v) ? v : "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").Split(',');
        string[] range = (o.TryGetValue("seeds", out v) ? v : "100:120").Split(':');
        string[] sizes = (o.TryGetValue("sizes", out v) ? v : "675x425").Split(',');
        for (int seed = int.Parse(range[0], ci); seed < int.Parse(range[1], ci); seed++)
        {
            string font = fonts[seed % fonts.Length];
            string[] size = sizes[seed % sizes.Length].Split('x');
            int kind = seed % SmallLabels.Kinds;
            Image upright = SmallLabels.Make(font, kind, seed, out string truth, int.Parse(size[0], ci), int.Parse(size[1], ci));
            for (int q = 0; q < 4; q++)
            {
                Image image = SmallLabels.Turn(upright, q);
                string name = $"k{kind}-s{seed}-q{q * 90}";
                if (o.TryGetValue("out", out string? outDir))
                {
                    Directory.CreateDirectory(outDir);
                    image.Save(Path.Combine(outDir, name + ".png"));
                }

                Read(name, image, truth, q * 90);
            }
        }

        return 0;
    }

    // Upright small pictures that read badly or hold no text (blurred, faint, noisy, plain noise, shapes): none may be turned.
    private static int Negatives(Dictionary<string, string> o, Action<string, Image, string?, int> read)
    {
        var ci = CultureInfo.InvariantCulture;
        string font = (o.TryGetValue("fonts", out string? v) ? v : "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").Split(',')[0];
        string[] range = (o.TryGetValue("seeds", out v) ? v : "100:120").Split(':');
        for (int seed = int.Parse(range[0], ci); seed < int.Parse(range[1], ci); seed++)
        {
            var rng = new Random(seed);
            Image label = SmallLabels.Make(font, seed % SmallLabels.Kinds, seed, out _);
            int w = label.Width, h = label.Height;
            var g = new Gray8[w * h];
            label.CopyPixelsTo<Gray8>(g, new ImageRect(0, 0, w, h));
            // kind 0 blurred hard, 1 faint (contrast 12%), 2 noise over the text, 3 plain noise, 4 shapes only, 5 big blur + noise
            for (int kind = 0; kind < 6; kind++)
            {
                var px = new Gray8[w * h];
                for (int i = 0; i < px.Length; i++) { px[i] = g[i]; }
                if (kind is 0 or 5)
                {
                    int r = kind == 0 ? 6 : 9;
                    var tmp = new Gray8[w * h];
                    for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) { int sum = 0, n = 0; for (int dy = -r; dy <= r; dy += 2) { for (int dx = -r; dx <= r; dx += 2) { int yy = y + dy, xx = x + dx; if (yy >= 0 && yy < h && xx >= 0 && xx < w) { sum += px[(yy * w) + xx].V; n++; } } } tmp[(y * w) + x] = new Gray8((byte)(sum / n)); } }
                    px = tmp;
                }

                for (int i = 0; i < px.Length; i++)
                {
                    int val = px[i].V;
                    if (kind == 1) { val = 215 + ((val - 215) * 12 / 100); }
                    if (kind is 2 or 5) { val += rng.Next(-60, 61); }
                    if (kind == 3) { val = rng.Next(256); }
                    if (kind == 4) { int x = i % w, y = i / w; val = ((x / 90) + (y / 70)) % 2 == 0 ? 60 : 230; }
                    px[i] = new Gray8((byte)Math.Clamp(val, 0, 255));
                }

                read($"neg-k{kind}-s{seed}", Image.FromPixels<Gray8>(px, w, h), null, 0);
            }
        }

        return 0;
    }
}
