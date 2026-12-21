using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using OneImage;
using OneOcr;
using OneOcr.Layout;

// Runs the OCR engine over a directory of page images for the scorer in bench/oneocr_bench, and checks line finding.
//
//   OneOcr.Bench run   [--model FILE] [--detector FILE] --pages DIR --out DIR [--degree N] [--repeat K] [--beam W [--lm FILE]] [--words 1] [--pagejson 1]
//       writes <page-id>.txt for every <page-id>.png and timing.json: the one-time model load, per page the image
//       decode time and the median-of-K recognition time, and the process's peak working set. --degree 0 is the library default.
//       --words 1 also writes <page-id>.json, the scorer's word sidecar {"words":[{"box":[x0,y0,x1,y1],"text":..,"conf":..,"conf_raw":..}]}
//       from OcrEngine.Ocr (greedy; word boxes are ink extents; calibrated and raw word confidence). It runs after the timed loop, so timings are unaffected.
//       --sepoff 1 keeps the separators as the network read them (OcrOptions.FixSeparators off).
//       --noorient 1 reads with orientation detection and deskew off (the text of a page that needs neither is the same either way).
//       --metaonly 1 skips the timed text run and its .txt (with --meta 1: orientation and skew only).
//       --meta 1 also writes <page-id>.meta.json {"orientation":..,"skew":..} as the engine reports them.
//       --trace 1 prints resident and heap size after every page, the engine pools, the largest mappings and the live heap at the end;
//       --alloc 1 totals allocations by type and size class (ALLOC_SIZES=1 splits large ones by size); --gc N collects generation N-1 after every page.
//   OneOcr.Bench truthcrop --model FILE --pages DIR --truth DIR --out DIR
//       reads the network on crops cut from truth word boxes (crop geometry vs recognition); see TruthCrop.cs.
//   OneOcr.Bench cropgeom --pages DIR --detector FILE --out DIR [--endext GAP[:REACH[:MIN[:FILL]]]]
//       writes <page-id>.json with the strips the page reader reads, the crop of each and the detector's boxes; bench/scripts/crop_geometry.py
//       compares them with truth line boxes. --endext (also on run) sets how a line's ink is followed past the detected box (0 turns it off).
//   OneOcr.Bench lines --pages DIR --truth DIR [--repeat K]
//       compares found text lines with lines derived from the truth word boxes (precision and recall at IoU >= 0.5) and times
//       grayscale conversion, line finding and line preprocessing per page.
//   OneOcr.Bench kernels --model FILE [--width 1000] [--degree 1] [--repeat 20]
//       median wall time of each stage (conv blocks, LSTM layers, classifier) for one line of the given width, on a
//       synthetic image, at the given degree of parallelism.
//   OneOcr.Bench trainstep --model FILE [--batch 16] [--width 400] [--chars 40] [--degree 1] [--repeat 5]
//       median time of one training step (see TrainBench.cs).
//   OneOcr.Bench detect [--model FILE] [--page 2480x3508] [--degree 1] [--repeat 15] [--path avx2]
//       median time of the page detector (scaling, network, decoding) and of the network alone; see DetectBench.cs.
//   OneOcr.Bench docextract --model FILE [--words 150,300] [--degree 1] [--repeat 15] [--path avx2]
//       median time of the document-extraction forward pass and assembly for pages of the given word counts; see DocExtractBench.cs.
//   OneOcr.Bench docextract-eval --model FILE --pages DIR --out FILE.jsonl [--degree 1] [--path avx2]
//       reads every <id>.page.json in DIR with the extraction model and writes the assembled fields, one JSON line per page; see DocExtractEval.cs.
//   OneOcr.Bench randommodel --out FILE
//       writes a random-weight model of the intended size, to exercise the pipeline before trained weights exist (the text is garbage).
//
// Run each degree as its own process so that peak memory is per configuration.
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("usage: OneOcr.Bench run|lines ...");
            return 2;
        }

        var options = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int i = args[0] == "rectify" ? 2 : 1; i + 1 < args.Length; i += 2)
        {
            options[args[i].TrimStart('-')] = args[i + 1];
        }

        return args[0] switch
        {
            "run" => Run(options),
            "lines" => Lines(options),
            "randommodel" => RandomModel(options),
            "kernels" => Kernels(options),
            "decode" => DecodeBench.Run(options),
            "group" => GroupBench.Run(options),
            "gemm" => GemmBench.Run(options),
            "ocrhash" => OcrHash.Run(options),
            "turntune" => TurnTune.Run(options),
            "mathhash" => MathHash.Run(options),
            "trainstep" => TrainBench.Run(options),
            "detect" => DetectBench.Run(options),
            "docextract" => DocExtractBench.Run(options),
            "docextract-eval" => DocExtractEval.Run(options),
            "strips" => Strips(options),
            "detlines" => DetLines(options),
            "cropgeom" => CropGeom(options),
            "noise" => Noise(options),
            "grids" => Grids(options),
            "skew" => Skew(options),
            "reach" => WordReach.Run(options),
            "truthcrop" => TruthCrop.Run(options),
            "dispcrop" => DisplayCrop.Run(options),
            "profile" => Profile(options),
            "ms" => MsRun.Run(options),
            "rectify" => RectifyEval.Run(options, args),
            "scriptid-parity" => ScriptIdParity(options),
            "randomfamily" => RandomFamily(options),
            _ => 2,
        };
    }

    private static string Need(Dictionary<string, string> o, string key) =>
        o.TryGetValue(key, out string? v) ? v : throw new ArgumentException($"missing --{key}");

    private static int Int(Dictionary<string, string> o, string key, int fallback) =>
        o.TryGetValue(key, out string? v) ? int.Parse(v, CultureInfo.InvariantCulture) : fallback;

    private static double Median(List<double> values)
    {
        values.Sort();
        return values[values.Count / 2];
    }

    private static int Kernels(Dictionary<string, string> o)
    {
        int width = Int(o, "width", 1000), degree = Int(o, "degree", 1), repeat = Math.Max(1, Int(o, "repeat", 20));
        var recognizer = OneOcr.Recognition.LineRecognizer.Load(Need(o, "model"));
        byte[] image = OneOcr.Tests.TestModels.RandomImage(recognizer.InputHeight, width, 1);
        var samples = new Dictionary<string, List<double>>(StringComparer.Ordinal);
        var total = new List<double>();
        for (int r = -2; r < repeat; r++)
        {
            var trace = new OneOcr.Recognition.ForwardTrace();
            var clock = Stopwatch.StartNew();
            recognizer.Forward(image, width, degree, trace, System.Threading.CancellationToken.None, out _);
            double all = clock.Elapsed.TotalMilliseconds;
            if (r < 0)
            {
                continue;
            }

            total.Add(all);
            foreach (var (name, ms) in trace.Milliseconds)
            {
                if (!samples.TryGetValue(name, out List<double>? list))
                {
                    samples[name] = list = [];
                }

                list.Add(ms);
            }
        }

        Console.WriteLine($"line 32x{width}, degree {degree}, median of {repeat}:");
        foreach (var (name, list) in samples)
        {
            Console.WriteLine($"  {name,-8} {Median(list),8:F2} ms");
        }

        Console.WriteLine($"  {"total",-8} {Median(total),8:F2} ms");
        return 0;
    }

    // Prints the strips (leaf region, box) the page finder cuts from one page: OneOcr.Bench strips --image FILE
    private static int Strips(Dictionary<string, string> o)
    {
        Image image = Image.Load(Need(o, "image"));
        var gray = new Gray8[image.Width * image.Height];
        image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
        var masks = new OneOcr.BufferPool<byte>(1L << 28, 1);
        List<StripLine> strips = StripFinder.Find(gray, image.Width, image.Height, 100000, masks, 1, out bool used, out _, out _);
        Console.WriteLine($"{strips.Count} strips, regions used: {used}");
        foreach (StripLine s in strips)
        {
            Console.WriteLine($"leaf {s.Leaf,3}  x {s.Box.X,5} y {s.Box.Y,5} w {s.Box.Width,5} h {s.Box.Height,3}");
        }

        return 0;
    }

    // Prints what the page detector finds on one page and the ink strips made from it: OneOcr.Bench detlines --image FILE --detector FILE
    private static int DetLines(Dictionary<string, string> o)
    {
        Image image = Image.Load(Need(o, "image"));
        var gray = new Gray8[image.Width * image.Height];
        image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
        var detector = new OneOcr.Detection.PageDetector(
            OneOcr.Detection.DbNetModel.FromContainer(OneOcr.Model.ModelContainer.Load(Need(o, "detector"), null), OneOcr.OcrLimits.Default),
            OneOcr.OcrLimits.Default, OneOcr.Kernels.Dispatch.Best);
        var pixels = new OneOcr.BufferPool<Gray8>(1L << 28, 1);
        var resizers = new ResizerPool();
        OneOcr.Detection.PageDetection d = detector.Detect(gray, image.Width, image.Height, pixels, resizers, 1, System.Threading.CancellationToken.None);
        Console.WriteLine($"{d.Lines.Count} lines, {d.Regions.Count} regions, quarter {d.Quarter} ({d.OrientationConfidence:F2})");
        foreach (var l in d.Lines)
        {
            Console.WriteLine($"line x {l.Left,7:F1} y {l.Top,7:F1} w {l.Right - l.Left,6:F1} h {l.Bottom - l.Top,5:F1} score {l.Score:F2}");
        }

        foreach (var r in d.Regions)
        {
            Console.WriteLine($"region {r.Name,-13} x {r.Left,7:F1} y {r.Top,7:F1} w {r.Right - r.Left,6:F1} h {r.Bottom - r.Top,6:F1} score {r.Score:F2}");
        }

        LocatedPage located = DetectorLines.Locate(detector, gray, image.Width, image.Height, pixels, resizers, 1, System.Threading.CancellationToken.None, d, false);
        foreach (StripLine s in located.Strips)
        {
            Console.WriteLine($"strip leaf {s.Leaf,7}  x {s.Box.X,5} y {s.Box.Y,5} w {s.Box.Width,5} h {s.Box.Height,3}");
        }

        return 0;
    }

    // --endext GAP[:REACH[:MIN[:FILL]]]: follow a line's ink past the detected box's ends (see DetectorLines.EndGap); 0 is off.
    private static void ApplyEndExt(Dictionary<string, string> o)
    {
        // --tall BAND[:VALLEY]: where a detected box's ink band is cut as joined lines (see DetectorLines.TallBand); 0 is off.
        if (o.TryGetValue("tall", out string? tall))
        {
            string[] t = tall.Split(':');
            DetectorLines.TallBand = double.Parse(t[0], CultureInfo.InvariantCulture);
            if (t.Length > 1)
            {
                DetectorLines.ValleyShare = double.Parse(t[1], CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("legends", out string? legends))
        {
            // --legends K[,RAW]: K 0 reads a display photo without the printed legends beside the readouts (as 1.6.3), 1 adds them; RAW is the raw confidence a legend needs.
            string[] g = legends.Split(',');
            OneOcr.Layout.DisplayFallback.KeepLegends = int.Parse(g[0], System.Globalization.CultureInfo.InvariantCulture) != 0;
            if (g.Length > 1)
            {
                OneOcr.Layout.DisplayFallback.LegendRaw = double.Parse(g[1], System.Globalization.CultureInfo.InvariantCulture);
            }

            if (g.Length > 2)
            {
                OneOcr.Layout.DisplayFallback.LegendOverlap = double.Parse(g[2], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displaygap", out string? displayGap))
        {
            // --displaygap G: the blank stretch, in band heights, the end-following of a display line may cross.
            DetectorLines.DisplayEndGap = double.Parse(displayGap, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displayreach", out string? displayReach))
        {
            // --displayreach R: how far, in band heights, the ink of a display line is followed past its box (see DetectorLines.DisplayEndReach).
            DetectorLines.DisplayEndReach = double.Parse(displayReach, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("smallnum", out string? smallNum))
        {
            // --smallnum DIGITS[:PAGEMIN]: the noise filter's rule that keeps small numbers (0 digits turns it off; see JunkParameters.SmallNumberDigits).
            string[] f = smallNum.Split(':');
            JunkFilter.SmallNumberDigitsOverride = int.Parse(f[0], CultureInfo.InvariantCulture);
            if (f.Length > 1)
            {
                JunkFilter.SmallNumberPageMinOverride = int.Parse(f[1], CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("endext", out string? endExt))
        {
            string[] f = endExt.Split(':');
            DetectorLines.EndGap = double.Parse(f[0], CultureInfo.InvariantCulture);
            if (f.Length > 1)
            {
                DetectorLines.EndReach = double.Parse(f[1], CultureInfo.InvariantCulture);
            }

            if (f.Length > 2)
            {
                DetectorLines.EndMin = double.Parse(f[2], CultureInfo.InvariantCulture);
            }

            if (f.Length > 3)
            {
                DetectorLines.EndFill = double.Parse(f[3], CultureInfo.InvariantCulture);
            }
        }
    }

    // Per page of a folder, the strips the page reader would read and the crop rectangle each gets, as JSON (the crop geometry that
    // bench/scripts/crop_geometry.py compares with truth line boxes): OneOcr.Bench cropgeom --pages DIR --detector FILE --out DIR
    private static int CropGeom(Dictionary<string, string> o)
    {
        ApplyEndExt(o);
        var detector = new OneOcr.Detection.PageDetector(
            OneOcr.Detection.DbNetModel.FromContainer(OneOcr.Model.ModelContainer.Load(Need(o, "detector"), null), OneOcr.OcrLimits.Default),
            OneOcr.OcrLimits.Default, OneOcr.Kernels.Dispatch.Best);
        var pixels = new OneOcr.BufferPool<Gray8>(1L << 28, 1);
        var resizers = new ResizerPool();
        string outDir = Need(o, "out");
        Directory.CreateDirectory(outDir);
        foreach (string file in Directory.GetFiles(Need(o, "pages")).Order(StringComparer.Ordinal))
        {
            if (!(file.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }

            Image image = Image.Load(file);
            var gray = new Gray8[image.Width * image.Height];
            image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
            OneOcr.Detection.PageDetection d = detector.Detect(gray, image.Width, image.Height, pixels, resizers, 1, System.Threading.CancellationToken.None);
            LocatedPage located = DetectorLines.Locate(detector, gray, image.Width, image.Height, pixels, resizers, 1, System.Threading.CancellationToken.None, d, false);
            var boxes = located.Strips.Where(s => s.MinConfidence <= 0).Select(s => s.Box).ToList();
            int typical = LinePreprocessor.TypicalHeight(boxes.Count > 0 ? boxes : located.Strips.Select(s => s.Box).ToList());
            using var stream = File.Create(Path.Combine(outDir, Path.GetFileNameWithoutExtension(file) + ".json"));
            using var w = new Utf8JsonWriter(stream);
            w.WriteStartObject();
            w.WriteNumber("typical", typical);
            w.WriteNumber("width", located.Width);
            w.WriteNumber("height", located.Height);
            w.WriteStartArray("strips");
            foreach (StripLine s in located.Strips)
            {
                LineBox c = s.Tilt is { } t ? LinePreprocessor.CropBoxInFrame(t.Ink, typical) : LinePreprocessor.CropBox(s.Box, typical, located.Width, located.Height);
                w.WriteStartObject();
                w.WriteBoolean("tilted", s.Tilt is not null);
                w.WriteStartArray("ink");
                w.WriteNumberValue(s.Box.X); w.WriteNumberValue(s.Box.Y); w.WriteNumberValue(s.Box.Width); w.WriteNumberValue(s.Box.Height);
                w.WriteEndArray();
                w.WriteStartArray("crop");
                w.WriteNumberValue(c.X); w.WriteNumberValue(c.Y); w.WriteNumberValue(c.Width); w.WriteNumberValue(c.Height);
                w.WriteEndArray();
                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteStartArray("detected");
            foreach (var l in d.Lines)
            {
                w.WriteStartArray();
                w.WriteNumberValue(Math.Round(l.Left, 2)); w.WriteNumberValue(Math.Round(l.Top, 2)); w.WriteNumberValue(Math.Round(l.Right, 2)); w.WriteNumberValue(Math.Round(l.Bottom, 2));
                w.WriteEndArray();
            }

            w.WriteEndArray();
            w.WriteEndObject();
            located.Release(pixels);
        }

        return 0;
    }

    // Per page of a folder, the page-noise measures and whether the rule applies: OneOcr.Bench noise --pages DIR --detector FILE (a model with the rule), or --time 1
    private static int Noise(Dictionary<string, string> o)
    {
        if (o.ContainsKey("time"))
        {
            // Cost of the noise estimate on a detector-sized page (1024 x 724).
            var rng = new Random(1);
            var page = new Gray8[1024 * 724];
            for (int i = 0; i < page.Length; i++)
            {
                page[i] = new Gray8((byte)rng.Next(256));
            }

            double sink = 0;
            for (int i = 0; i < 20; i++)
            {
                sink += OneOcr.Detection.PageNoise.Sigma(page, 1024, 724);
            }

            var clock = Stopwatch.StartNew();
            for (int i = 0; i < 200; i++)
            {
                sink += OneOcr.Detection.PageNoise.Sigma(page, 1024, 724);
            }

            Console.WriteLine($"Sigma 1024x724: {clock.Elapsed.TotalMilliseconds / 200:F3} ms ({sink:F0})");
            return 0;
        }

        var detector = new OneOcr.Detection.PageDetector(
            OneOcr.Detection.DbNetModel.FromContainer(OneOcr.Model.ModelContainer.Load(Need(o, "detector"), null), OneOcr.OcrLimits.Default),
            OneOcr.OcrLimits.Default, OneOcr.Kernels.Dispatch.Best);
        var pixels = new OneOcr.BufferPool<Gray8>(1L << 28, 1);
        var resizers = new ResizerPool();
        foreach (string file in Directory.GetFiles(Need(o, "pages")).Order(StringComparer.Ordinal))
        {
            if (!(file.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }

            Image image = Image.Load(file);
            var gray = new Gray8[image.Width * image.Height];
            image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
            OneOcr.Detection.PageDetection d = detector.Detect(gray, image.Width, image.Height, pixels, resizers, 1, System.Threading.CancellationToken.None);
            Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"{Path.GetFileNameWithoutExtension(file)}\t{d.Sigma * 4.047:F0}\t{d.Sigma:R}\t{d.Junk:R}\t{(d.RuleApplied ? 1 : 0)}\t{d.Lines.Count}"));
        }

        return 0;
    }

    // Prints the ruled grids of one page: OneOcr.Bench grids --image FILE
    private static int Grids(Dictionary<string, string> o)
    {
        Image image = Image.Load(Need(o, "image"));
        var gray = new Gray8[image.Width * image.Height];
        image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
        ReadOnlySpan<byte> bytes = OneOcr.Kernels.PixelSpans.AsBytes(gray);
        (int threshold, bool inkIsBright) = LineFinder.Binarize(bytes);
        var clock = Stopwatch.StartNew();
        List<RuleGrid> grids = TableRules.Find(bytes, image.Width, image.Height, threshold, inkIsBright);
        Console.WriteLine($"{grids.Count} grids in {clock.Elapsed.TotalMilliseconds:F1} ms (threshold {threshold}, ink bright {inkIsBright})");
        if (o.ContainsKey("lines") && TableRules.CollectRuns(bytes, image.Width, image.Height, threshold, inkIsBright, out List<TableRules.Run> hr, out List<TableRules.Run> vr))
        {
            foreach (RuleLine l in TableRules.Merge(hr))
            {
                Console.WriteLine($"h y {l.Pos} x {l.Lo}-{l.Hi} t {l.Thickness}");
            }

            foreach (RuleLine l in TableRules.Merge(vr))
            {
                Console.WriteLine($"v x {l.Pos} y {l.Lo}-{l.Hi} t {l.Thickness}");
            }
        }

        foreach (RuleGrid g in grids)
        {
            Console.WriteLine($"rows {g.Rows} columns {g.Columns} cells {g.Cells.Count} box {g.Left},{g.Top}-{g.Right},{g.Bottom} spans {g.Cells.Count(c => c.RowSpan > 1 || c.ColumnSpan > 1)} xs {string.Join(",", g.Xs)} ys {string.Join(",", g.Ys.Take(5))}");
        }

        if (grids.Count > 0)
        {
            var masks = new OneOcr.BufferPool<byte>(1L << 28, 1);
            List<StripLine> strips = StripFinder.Find(gray, image.Width, image.Height, 100000, masks, 1, out _, out _, out _, eraseRules: false);
            List<StripLine> cut = TableStructure.SplitStrips(strips, grids, bytes, image.Width, image.Height, threshold, inkIsBright);
            Console.WriteLine($"{strips.Count} strips, {cut.Count} after cutting at the rules");
        }

        return 0;
    }

    // Prints the skew search of one page, and with --model the orientation evidence: OneOcr.Bench skew --image FILE [--model FILE]
    private static int Skew(Dictionary<string, string> o)
    {
        Image image = Image.Load(Need(o, "image"));
        var gray = new Gray8[image.Width * image.Height];
        image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, image.Width, image.Height), 1);
        ReadOnlySpan<byte> bytes = OneOcr.Kernels.PixelSpans.AsBytes(gray);
        (int threshold, bool inkIsBright) = LineFinder.Binarize(bytes);
        InkGrid grid = InkGrid.Build(bytes, image.Width, image.Height, threshold, inkIsBright);
        SkewEstimate flat = SkewEstimator.Estimate(grid), sideways = SkewEstimator.Estimate(grid.TurnClockwise());
        Console.WriteLine($"threshold {threshold} inkIsBright {inkIsBright} grid {grid.Width}x{grid.Height} factor {grid.Factor}");
        Console.WriteLine($"flat     slope {flat.Slope,4} gain {flat.Gain:F3} contrast {flat.Contrast:F2}");
        Console.WriteLine($"sideways slope {sideways.Slope,4} gain {sideways.Gain:F3} contrast {sideways.Contrast:F2}");
        if (o.TryGetValue("model", out string? model))
        {
            var recognizer = OneOcr.Recognition.LineRecognizer.Load(model);
            var detector = new ClassicalOrientation(recognizer, new OneOcr.BufferPool<Gray8>(1L << 28, 1), new OneOcr.BufferPool<byte>(1L << 28, 1), new ResizerPool(), OneOcr.OcrLimits.Default);
            var trace = new List<string>();
            int degrees = detector.Detect(new OrientationInput(gray, image.Width, image.Height, 4), trace, System.Threading.CancellationToken.None);
            foreach (string line in trace)
            {
                Console.WriteLine(line);
            }

            Console.WriteLine($"turn {degrees}");
        }

        return 0;
    }

    // Mean per-stage time of the page reader over a folder of pages: OneOcr.Bench profile --model F [--detector F] --pages DIR [--degree N] [--limit N]
    private static int Profile(Dictionary<string, string> o)
    {
        int degree = Int(o, "degree", 1), limit = Int(o, "limit", int.MaxValue);
        OcrEngine engine = OcrEngine.Load(Need(o, "model"));
        if (o.TryGetValue("detector", out string? detectorFile))
        {
            engine = engine.WithDetector(detectorFile);
        }

        if (o.TryGetValue("wordlm", out string? wordLm))
        {
            engine = engine.WithWordModel(OneOcr.Decoding.CharLanguageModel.Load(wordLm));
        }

        if (o.TryGetValue("wordfreq", out string? wordFreq))
        {
            engine = engine.WithWordFrequencies(OneOcr.Decoding.WordFrequencyModel.Load(wordFreq));
        }

        string[] files = [.. Directory.GetFiles(Need(o, "pages")).Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal).Take(limit)];
        engine.Ocr(Image.Load(files[0]), new OcrOptions { MaxDegreeOfParallelism = degree });
        OneOcr.StageClock.Enabled = true;
        OneOcr.StageClock.Take();
        var totals = new SortedDictionary<string, double>(StringComparer.Ordinal);
        double wall = 0;
        var clock = new Stopwatch();
        TimeSpan gcPause0 = GC.GetTotalPauseDuration();
        int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        long allocated = GC.GetTotalAllocatedBytes(false);
        foreach (string f in files)
        {
            Image image = Image.Load(f);
            clock.Restart();
            engine.Ocr(image, new OcrOptions { MaxDegreeOfParallelism = degree });
            wall += clock.Elapsed.TotalMilliseconds;
            foreach (var (k, v) in OneOcr.StageClock.Take())
            {
                totals[k] = totals.GetValueOrDefault(k) + v;
            }
        }

        TimeSpan gcPause = GC.GetTotalPauseDuration() - gcPause0;
        Console.WriteLine($"{files.Length} pages, degree {degree}, mean ms per page:");
        foreach (var (k, v) in totals)
        {
            Console.WriteLine($"  {k,-28} {v / files.Length,8:F1}");
        }

        Console.WriteLine($"  {"total",-28} {wall / files.Length,8:F1}");
        Console.WriteLine($"  gc pause ms per page {gcPause.TotalMilliseconds / files.Length:F2}, gen0 {GC.CollectionCount(0) - gen0}, gen1 {GC.CollectionCount(1) - gen1}, gen2 {GC.CollectionCount(2) - gen2}, allocated MB per page {(GC.GetTotalAllocatedBytes(false) - allocated) / 1048576.0 / files.Length:F1}");
        return 0;
    }

    private static int RandomModel(Dictionary<string, string> o)
    {
        File.WriteAllBytes(Need(o, "out"), OneOcr.Tests.TestModels.RandomContainer(OneOcr.Tests.TestModels.Full, 1));
        return 0;
    }

    // OneOcr.Bench scriptid-parity --dir PARITY_DIR: reads the identifier's fixtures (fixtures.json plus raw float32 files written by the exporter) and
    // compares the C# logits and probabilities with the reference ones for every line.
    private static int ScriptIdParity(Dictionary<string, string> o)
    {
        string dir = Need(o, "dir");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "fixtures.json")));
        var id = LineScriptIdentifier.Load(Path.Combine(dir, doc.RootElement.GetProperty("model").GetString()!));
        double temperature = doc.RootElement.GetProperty("temperature").GetDouble();
        double worstLogit = 0, worstProb = 0;
        int lines = 0, answers = 0;
        foreach (JsonElement line in doc.RootElement.GetProperty("lines").EnumerateArray())
        {
            float[] Read(string name)
            {
                string file = line.GetProperty("layers").EnumerateArray().First(l => l.GetProperty("name").GetString() == name).GetProperty("file").GetString()!;
                byte[] raw = File.ReadAllBytes(Path.Combine(dir, file));
                var v = new float[raw.Length / 4];
                Buffer.BlockCopy(raw, 0, v, 0, raw.Length);
                return v;
            }

            float[] input = Read("input"), expected = Read("fc");
            int width = input.Length / 32;
            var gray = new byte[input.Length];
            for (int i = 0; i < gray.Length; i++)
            {
                gray[i] = (byte)Math.Round(((input[i] * 0.5) + 0.5) * 255);
            }

            float[] got = id.Logits(gray, width, 32);
            for (int k = 0; k < expected.Length; k++)
            {
                worstLogit = Math.Max(worstLogit, Math.Abs(got[k] - expected[k]));
            }

            double max = expected.Max();
            double[] e = expected.Select(l => Math.Exp((l - max) / temperature)).ToArray();
            float[] p = id.Probabilities(gray, width, 32);
            for (int k = 0; k < p.Length; k++)
            {
                worstProb = Math.Max(worstProb, Math.Abs(p[k] - (e[k] / e.Sum())));
            }

            answers += Array.IndexOf(p, p.Max()) == Array.IndexOf(expected, expected.Max()) ? 1 : 0;
            lines++;
        }

        Console.WriteLine($"{lines} lines, same answer on {answers}, max |logit error| {worstLogit:E2}, max |probability error| {worstProb:E2}");
        return 0;
    }

    // OneOcr.Bench randomfamily --out FILE --scripts Hebr[,Arab] --text FILE [--seed N]
    // A random-weight recognizer for a script family, with a charset made of the characters in --text: it exercises loading, routing and the
    // page path before trained weights exist (the text it reads is garbage).
    private static int RandomFamily(Dictionary<string, string> o)
    {
        var chars = File.ReadAllText(Need(o, "text")).EnumerateRunes().Where(static r => !Rune.IsWhiteSpace(r)).Select(static r => r.ToString()).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToList();
        var shape = OneOcr.Tests.TestModels.Full with { Classes = chars.Count + 2 };
        string[] charset = ["<blank>", .. chars, " "];
        string scripts = "[" + string.Join(",", Need(o, "scripts").Split(',').Select(static c => "\"" + c + "\"")) + "]";
        File.WriteAllBytes(Need(o, "out"), OneOcr.Tests.TestContainerWriter.Write("crnn-v0", shape.Height, charset, OneOcr.Tests.TestModels.ConfigJson(shape), OneOcr.Tests.TestModels.RandomTensors(shape, Int(o, "seed", 3)), scriptsJson: scripts));
        return 0;
    }

    private static OneOcr.Layout.JunkParameters ParseJunk(string spec)
    {
        string[] p = spec.Split(':');
        return new OneOcr.Layout.JunkParameters(
            float.Parse(p[0], CultureInfo.InvariantCulture), double.Parse(p[1], CultureInfo.InvariantCulture), int.Parse(p[2], CultureInfo.InvariantCulture), 0.9f, 3,
            p.Length > 3 ? int.Parse(p[3], CultureInfo.InvariantCulture) : 8, p.Length > 4 ? float.Parse(p[4], CultureInfo.InvariantCulture) : 0.99f, p.Length > 5 ? float.Parse(p[5], CultureInfo.InvariantCulture) : 0.9f, p.Length > 6 ? int.Parse(p[6], CultureInfo.InvariantCulture) : 3);
    }

    private static void WriteStages(string path, List<OneOcr.Layout.TraceEntry> entries, OcrPage page)
    {
        using var stream = File.Create(path);
        using var w = new Utf8JsonWriter(stream);
        w.WriteStartObject();
        w.WriteBoolean("angle_searched", page.Diagnostics.Any(d => d.Code == OcrDiagnosticCodes.AngleSearched));
        w.WriteStartArray("entries");
        foreach (var e in entries)
        {
            w.WriteStartObject();
            w.WriteString("stage", e.Stage);
            w.WriteNumber("reading", e.Reading);
            w.WriteString("text", e.Text);
            w.WriteNumber("conf", Math.Round(e.Confidence, 4));
            w.WriteStartArray("box");
            w.WriteNumberValue(Math.Round(e.Mapped.Left, 1));
            w.WriteNumberValue(Math.Round(e.Mapped.Top, 1));
            w.WriteNumberValue(Math.Round(e.Mapped.Right, 1));
            w.WriteNumberValue(Math.Round(e.Mapped.Bottom, 1));
            w.WriteEndArray();
            w.WriteEndObject();
        }

        w.WriteEndArray();
        w.WriteEndObject();
    }

    private static int Run(Dictionary<string, string> o)
    {
        string pages = Need(o, "pages"), outDir = Need(o, "out");
        int degree = Int(o, "degree", 0), repeat = Math.Max(1, Int(o, "repeat", 1));
        Directory.CreateDirectory(outDir);
        if (o.TryGetValue("lone", out string? lone))
        {
            // --lone off | THRESHOLD[:HMIN:HMAX:ASPECT:ROW:CONFIDENCE:MAXDIGITS:CELLS]: the weak isolated mark recovery (see DetectorPostprocess.FindLone).
            if (lone == "off")
            {
                OneOcr.Detection.DetectorPostprocess.LoneThreshold = 0;
            }
            else
            {
                string[] f = lone.Split(':');
                double F(int i, double d) => i < f.Length && f[i].Length > 0 ? double.Parse(f[i], CultureInfo.InvariantCulture) : d;
                OneOcr.Detection.DetectorPostprocess.LoneThreshold = F(0, OneOcr.Detection.DetectorPostprocess.LoneThreshold);
                OneOcr.Detection.DetectorPostprocess.LoneHeightMin = F(1, OneOcr.Detection.DetectorPostprocess.LoneHeightMin);
                OneOcr.Detection.DetectorPostprocess.LoneHeightMax = F(2, OneOcr.Detection.DetectorPostprocess.LoneHeightMax);
                OneOcr.Detection.DetectorPostprocess.LoneMaxAspect = F(3, OneOcr.Detection.DetectorPostprocess.LoneMaxAspect);
                OneOcr.Detection.DetectorPostprocess.LoneRowShare = F(4, OneOcr.Detection.DetectorPostprocess.LoneRowShare);
                OneOcr.Detection.DetectorPostprocess.LoneMinConfidence = F(5, OneOcr.Detection.DetectorPostprocess.LoneMinConfidence);
                OneOcr.Layout.PageReader.LoneMaxDigits = (int)F(6, OneOcr.Layout.PageReader.LoneMaxDigits);
                OneOcr.Detection.DetectorPostprocess.LoneMinCells = (int)F(7, OneOcr.Detection.DetectorPostprocess.LoneMinCells);
            }
        }

        if (o.TryGetValue("tilt", out string? tilt))
        {
            // --tilt off | --tilt DEG:MAXDEG:CELLS:ELONGATION[:NOISE]: the thresholds for reading a line along its own axis (see TiltedLines).
            if (tilt == "off")
            {
                TiltedLines.ToleranceSin = 2;
            }
            else
            {
                string[] f = tilt.Split(':');
                TiltedLines.ToleranceSin = Math.Sin(double.Parse(f[0], CultureInfo.InvariantCulture) * Math.PI / 180);
                TiltedLines.MaxSin = Math.Sin(double.Parse(f[1], CultureInfo.InvariantCulture) * Math.PI / 180);
                TiltedLines.MinCells = int.Parse(f[2], CultureInfo.InvariantCulture);
                TiltedLines.MinElongation = double.Parse(f[3], CultureInfo.InvariantCulture);
                TiltedLines.NoiseFactor = f.Length > 4 ? double.Parse(f[4], CultureInfo.InvariantCulture) : 0;
            }
        }

        ApplyEndExt(o);

        bool angleOff = false;
        if (Int(o, "displaytrace", 0) != 0)
        {
            OneOcr.Detection.DisplayRefiningDetector.Trace = line => Console.WriteLine("  display " + line);
        }

        if (Int(o, "angletrace", 0) != 0)
        {
            PageAngleSearch.Trace = line => Console.WriteLine("  angle " + line);
        }

        if (o.TryGetValue("angle", out string? angle))
        {
            // --angle off | force | SHARE:MARGIN[:MAXSTEP[:COARSE]]: the page angle search off, on every page, or with other thresholds (see PageAngleSearch).
            if (angle == "off")
            {
                angleOff = true;
            }
            else if (angle == "force")
            {
                PageAngleSearch.Always = true;
            }
            else
            {
                string[] f = angle.Split(':');
                PageAngleSearch.WeakShare = double.Parse(f[0], CultureInfo.InvariantCulture);
                PageAngleSearch.Margin = double.Parse(f[1], CultureInfo.InvariantCulture);
                PageAngleSearch.MaxStep = f.Length > 2 ? int.Parse(f[2], CultureInfo.InvariantCulture) : PageAngleSearch.MaxStep;
                PageAngleSearch.CoarseStep = f.Length > 3 ? int.Parse(f[3], CultureInfo.InvariantCulture) : PageAngleSearch.CoarseStep;
                PageAngleSearch.DoubtShare = f.Length > 4 ? double.Parse(f[4], CultureInfo.InvariantCulture) : PageAngleSearch.DoubtShare;
            }
        }

        using AllocTrace? allocTrace = Int(o, "alloc", 0) != 0 ? new AllocTrace() : null;
        var clock = Stopwatch.StartNew();
        OcrEngine engine = o.ContainsKey("model") ? OcrEngine.Load(o["model"]) : OcrEngine.LoadBundled();
        if (o.TryGetValue("beam", out string? beamWidth))
        {
            // --beam W [--lm FILE]: beam search of width W, with the character model when one is named.
            engine = engine.WithDecoding(new OneOcr.Decoding.DecodeOptions
            {
                Mode = OneOcr.Decoding.CtcDecoding.Beam,
                BeamWidth = int.Parse(beamWidth, CultureInfo.InvariantCulture),
                LanguageModel = o.TryGetValue("lm", out string? lmPath) ? OneOcr.Decoding.CharLanguageModel.Load(lmPath) : null,
            });
        }
        if (o.TryGetValue("wordlm", out string? wordLm))
        {
            // --wordlm FILE: the character model that helps decide word breaks (see OcrEngine.WithWordModel).
            engine = engine.WithWordModel(OneOcr.Decoding.CharLanguageModel.Load(wordLm));
        }

        if (o.TryGetValue("wordfreq", out string? wordFreq))
        {
            // --wordfreq FILE: the word frequency table that takes back spaces inside words (see OcrEngine.WithWordFrequencies).
            engine = engine.WithWordFrequencies(OneOcr.Decoding.WordFrequencyModel.Load(wordFreq));
        }

        if (o.TryGetValue("detector", out string? detectorFile))
        {
            engine = engine.WithDetector(detectorFile);
        }

        if (o.TryGetValue("models", out string? modelsDir))
        {
            // --models DIR: the recognizers for other scripts installed in DIR (see OcrEngine.WithInstalledRecognizers).
            engine = engine.WithInstalledRecognizers(modelsDir);
        }

        foreach (string family in (o.TryGetValue("families", out string? familyFiles) ? familyFiles : string.Empty).Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            // --families FILE,FILE: recognizers for other scripts.
            engine = engine.WithRecognizer(family);
        }

        if (o.TryGetValue("identifier", out string? identifierFile))
        {
            // --identifier FILE: a script-id-v0 model that decides which recognizer reads each line.
            engine = engine.WithScriptIdentifier(LineScriptIdentifier.Load(identifierFile));
        }

        if (o.TryGetValue("display-recognizer", out string? displayFile) && displayFile != "none")
        {
            // --display-recognizer FILE: reads the lines inside device-display regions with this recognizer instead of the bundled one.
            engine = engine.WithDisplayRecognizer(displayFile);
        }

        if (Int(o, "noidentifier", 0) != 0)
        {
            engine = engine.WithScriptIdentifier(null);
        }

        if (Int(o, "idlog", 0) != 0)
        {
            // --idlog 1: one line per identified line on stdout of the probing pass: script, confidence, width (the pages' own output is not affected).
            OneOcr.Layout.ScriptRouting.ProbeLog = (script, confidence, width) => Console.WriteLine(FormattableString.Invariant($"id {script} {confidence:F3} {width}"));
            OneOcr.Layout.ScriptRouting.VoteLog = (other, total, decisive, lines) => Console.WriteLine(FormattableString.Invariant($"vote {other:F0} {total:F0} {decisive} {lines}"));
        }

        CropDump.Install(o);

        double loadMs = clock.Elapsed.TotalMilliseconds;
        if (Int(o, "trace", 0) != 0)
        {
            Console.WriteLine($"  live after load: {GC.GetTotalMemory(true) / 1048576.0:F1} MB, rss {Process.GetCurrentProcess().WorkingSet64 / 1048576.0:F0} MB");
        }


        // --junk off | MAXCONF:REL:MAXH: the noise filter off, or with other thresholds than the defaults (for tuning them).
        // --respace off: no pixel check of word spaces (the page path before it existed).
        bool respace = !(o.TryGetValue("respace", out string? respaceSpec) && respaceSpec == "off");
        // --controls off: keep radio buttons and checkboxes read as letters (the filter's control rule off).
        bool controlsOff = o.TryGetValue("controls", out string? controlsSpec) && controlsSpec == "off";
        // --digits off: keep an O read inside a number as the letter (OcrOptions.FixDigitLookalikes off).
        bool digitsOff = o.TryGetValue("digits", out string? digitsSpec) && digitsSpec == "off";
        // --accent off | CONF:MARGIN:SHARE: the stray-accent rule off, or with other thresholds than the defaults (for tuning them).
        OneOcr.Layout.JunkParameters? accentTune = null;
        if (o.TryGetValue("accent", out string? accentSpec))
        {
            string[] a = accentSpec == "off" ? ["0", "12", "0.12"] : accentSpec.Split(':');
            accentTune = new OneOcr.Layout.JunkParameters(AccentConfidence: float.Parse(a[0], CultureInfo.InvariantCulture), AccentMargin: int.Parse(a[1], CultureInfo.InvariantCulture), AccentPageShare: double.Parse(a[2], CultureInfo.InvariantCulture));
        }

        // The resolution the file declares is applied as OcrEngine.OcrPages(path) does it, unless --density off (the page path before it existed).
        (double, double)? density = null;
        bool densityOff = o.TryGetValue("density", out string? densitySpec) && densitySpec == "off";
        OcrOptions Declared(OcrOptions options) => options.WithDeclaredDpi(density);
        OcrOptions Page() => Declared(PageUndeclared());
        OcrOptions PageUndeclared() => !o.TryGetValue("junk", out string? junkSpec)
            ? new OcrOptions { MaxDegreeOfParallelism = degree, SearchAngle = !angleOff, FixWordSpacing = respace, FixDigitLookalikes = !digitsOff, FixSeparators = !o.ContainsKey("sepoff"), JunkTuning = controlsOff ? (accentTune ?? new OneOcr.Layout.JunkParameters()) with { ControlConfidence = 0 } : accentTune }
            : junkSpec == "off"
                ? new OcrOptions { MaxDegreeOfParallelism = degree, SearchAngle = !angleOff, DropNoise = false, FixWordSpacing = respace, FixDigitLookalikes = !digitsOff, FixSeparators = !o.ContainsKey("sepoff") }
                : new OcrOptions { MaxDegreeOfParallelism = degree, SearchAngle = !angleOff, JunkTuning = ParseJunk(junkSpec), FixWordSpacing = respace, FixDigitLookalikes = !digitsOff, FixSeparators = !o.ContainsKey("sepoff") };
        bool noOrient = Int(o, "noorient", 0) != 0, metaOnly = Int(o, "metaonly", 0) != 0, writeWords = Int(o, "words", 0) != 0, writePageJson = Int(o, "pagejson", 0) != 0;
        var results = new List<(string Id, double DecodeMs, double OcrMs, int Chars)>();
        var errors = new List<(string Id, string Message)>();
        foreach (string path in Directory.GetFiles(pages).Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".tif", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".tiff", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal))
        {
            string id = Path.GetFileNameWithoutExtension(path);
            clock.Restart();
            try
            {
                if (!densityOff)
                {
                    using FileStream head = File.OpenRead(path);
                    byte[] prefix = new byte[(int)Math.Min(head.Length, OneOcr.ImageDensity.WindowBytes)];
                    density = OneOcr.ImageDensity.TryReadPair(prefix.AsSpan(0, head.Read(prefix, 0, prefix.Length)));
                }

                Image image = Image.Load(path);
                CropDump.Page = id;
                // Decoding is lazy; touching the first pixel row is not enough to pay for all of it, so the page is decoded by the
                // engine's own pixel read and this number is only the header work.
                double decodeMs = clock.Elapsed.TotalMilliseconds;
                var times = new List<double>();
                string text = string.Empty;
                for (int r = 0; r < (metaOnly ? 0 : repeat); r++)
                {
                    clock.Restart();
                    text = noOrient
                        ? engine.Ocr(image, Declared(new OcrOptions { MaxDegreeOfParallelism = degree, DetectOrientation = false, Deskew = false, SearchAngle = false, IncludeChars = false })).ToText()
                        : o.ContainsKey("junk") || o.ContainsKey("accent") || angleOff || !respace || controlsOff || digitsOff || o.ContainsKey("sepoff") ? engine.Ocr(image, Page()).ToText() : engine.ToText(image, Declared(new OcrOptions { MaxDegreeOfParallelism = degree }));
                    times.Add(clock.Elapsed.TotalMilliseconds);
                }

                if (metaOnly)
                {
                    times.Add(0);
                }
                else
                {
                    File.WriteAllText(Path.Combine(outDir, id + ".txt"), text, new UTF8Encoding(false));
                }

                if (writeWords || writePageJson)
                {
                    // --stages 1: also writes <page-id>.stages.json, what each stage of the page reader saw and dropped (see StageTrace).
                    var stageSink = Int(o, "stages", 0) != 0 ? new List<OneOcr.Layout.TraceEntry>() : null;
                    OneOcr.Layout.StageTrace.Sink = stageSink;
                    OcrPage page = engine.Ocr(image, Page());
                    OneOcr.Layout.StageTrace.Sink = null;
                    if (stageSink is not null)
                    {
                        WriteStages(Path.Combine(outDir, id + ".stages.json"), stageSink, page);
                    }

                    WriteWordSidecar(Path.Combine(outDir, id + ".json"), page);
                    if (writePageJson)
                    {
                        File.WriteAllText(Path.Combine(outDir, id + ".page.json"), OcrPageJson.ToJson([page]), new UTF8Encoding(false));
                    }
                }

                if (Int(o, "feat", 0) != 0)
                {
                    OcrPage f = engine.Ocr(image, Page());
                    PageAngleSearch.IsWeak(f, out double share);
                    bool searched = f.Diagnostics.Any(d => d.Code == OcrDiagnosticCodes.AngleSearched);
                    File.WriteAllText(Path.Combine(outDir, id + ".feat"), string.Create(CultureInfo.InvariantCulture, $"{share:0.####}\t{f.SkewDegrees:0.###}\t{f.Words.Count}\t{PageAngleSearch.Score(f):0.##}\t{(searched ? 1 : 0)}\n"));
                }

                if (Int(o, "meta", 0) != 0)
                {
                    // The orientation and skew the page reports, for checking against a known rotation.
                    OcrPage found = engine.Ocr(image, new OcrOptions { MaxDegreeOfParallelism = degree });
                    File.WriteAllText(
                        Path.Combine(outDir, id + ".meta.json"),
                        string.Create(CultureInfo.InvariantCulture, $"{{\"orientation\":{found.Orientation},\"skew\":{found.SkewDegrees:0.####}}}"));
                }

                results.Add((id, decodeMs, Median(times), text.Length));
                Console.WriteLine($"{id}: {Median(times):F0} ms, {text.Length} chars");
                if (Int(o, "gc", 0) != 0)
                {
                    GC.Collect(Int(o, "gc", 0) - 1, GCCollectionMode.Forced, true, Int(o, "gc", 0) == 3);
                }

                if (Int(o, "trace", 0) != 0)
                {
                    var proc = Process.GetCurrentProcess();
                    Console.WriteLine($"  rss {proc.WorkingSet64 / 1048576.0:F0} peak {proc.PeakWorkingSet64 / 1048576.0:F0} MB, heap {GC.GetGCMemoryInfo().HeapSizeBytes / 1048576.0:F0} MB, committed {GC.GetGCMemoryInfo().TotalCommittedBytes / 1048576.0:F0} MB");
                    foreach (string line in File.ReadLines("/proc/self/smaps_rollup"))
                    {
                        if (line.StartsWith("Rss", StringComparison.Ordinal) || line.StartsWith("Anonymous", StringComparison.Ordinal))
                        {
                            Console.Write("  " + line.Replace(" ", "").Replace("kB", ""));
                        }
                    }

                    Console.WriteLine();
                }
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                // One unreadable or failing page is recorded and the run goes on; the exit code says there were errors.
                errors.Add((id, e.GetType().Name + ": " + e.Message));
                Console.Error.WriteLine($"{id}: ERROR {e.GetType().Name}: {e.Message}");
                File.WriteAllText(Path.Combine(outDir, id + ".error.txt"), e + "\n", new UTF8Encoding(false));
            }
        }

        allocTrace?.Print();
        if (Int(o, "trace", 0) != 0)
        {
            foreach (var field in typeof(OcrEngine).GetFields(System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance))
            {
                if (field.FieldType.IsGenericType && field.FieldType.GetGenericTypeDefinition().Name.StartsWith("BufferPool", StringComparison.Ordinal))
                {
                    object pool = field.GetValue(engine)!;
                    long retained = (long)pool.GetType().GetField("_retainedBytes", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(pool)!;
                    long created = (long)pool.GetType().GetProperty("CreatedBytes")!.GetValue(pool)!;
                    long peak = (long)pool.GetType().GetProperty("PeakOutstandingBytes")!.GetValue(pool)!;
                    Console.WriteLine($"  pool {field.Name} {field.FieldType.GenericTypeArguments[0].Name}: retained {retained / 1048576.0:F1} MB, created {created / 1048576.0:F1} MB, peak outstanding {peak / 1048576.0:F1} MB");
                }
            }

            {
                object rec = typeof(OcrEngine).GetField("_recognizer", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(engine)!;
                object pool = rec.GetType().GetProperty("ScratchPool", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(rec)!;
                long retained = (long)pool.GetType().GetField("_retainedBytes", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(pool)!;
                long created = (long)pool.GetType().GetProperty("CreatedBytes")!.GetValue(pool)!;
                long peak = (long)pool.GetType().GetProperty("PeakOutstandingBytes")!.GetValue(pool)!;
                Console.WriteLine($"  pool scratch float: retained {retained / 1048576.0:F1} MB, created {created / 1048576.0:F1} MB, peak outstanding {peak / 1048576.0:F1} MB");
            }

            Console.WriteLine($"  live after full collection: {GC.GetTotalMemory(true) / 1048576.0:F1} MB");
        }

        if (Int(o, "trace", 0) != 0)
        {
            // Largest resident mappings, to tell managed heap from native allocations and mapped files.
            string? header = null;
            var regions = new List<(long Kb, string Name)>();
            foreach (string line in File.ReadLines("/proc/self/smaps"))
            {
                if (line.Length > 0 && Uri.IsHexDigit(line[0]) && line.Contains('-', StringComparison.Ordinal) && line.Contains(' ', StringComparison.Ordinal) && !line.StartsWith("Rss", StringComparison.Ordinal))
                {
                    header = line;
                }
                else if (line.StartsWith("Rss:", StringComparison.Ordinal) && header is not null)
                {
                    regions.Add((long.Parse(line.AsSpan(4, line.Length - 6).Trim(), CultureInfo.InvariantCulture), header));
                }
            }

            foreach (var (kb, name) in regions.OrderByDescending(r => r.Kb).Take(14))
            {
                Console.WriteLine($"  map {kb / 1024.0:F1} MB {name}");
            }
        }

        using var stream = File.Create(Path.Combine(outDir, "timing.json"));
        using (var w = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true }))
        {
            w.WriteStartObject();
            w.WriteNumber("degree", degree);
            w.WriteNumber("repeat", repeat);
            w.WriteNumber("model_load_ms", Math.Round(loadMs, 1));
            w.WriteNumber("peak_rss_mb", Math.Round(Process.GetCurrentProcess().PeakWorkingSet64 / 1048576.0, 1));
            GCMemoryInfo gc = GC.GetGCMemoryInfo();
            w.WriteNumber("gc_committed_mb", Math.Round(gc.TotalCommittedBytes / 1048576.0, 1));
            w.WriteNumber("gc_heap_mb", Math.Round(gc.HeapSizeBytes / 1048576.0, 1));
            w.WriteNumber("gc_fragmented_mb", Math.Round(gc.FragmentedBytes / 1048576.0, 1));
            w.WriteNumber("gc_count", GC.CollectionCount(2));
            w.WriteNumber("allocated_mb", Math.Round(GC.GetTotalAllocatedBytes() / 1048576.0, 0));
            w.WriteString("runtime", System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription);
            w.WriteNumber("mean_page_ms", results.Count == 0 ? 0 : Math.Round(results.Average(r => r.OcrMs), 1));
            w.WriteNumber("allocated_mb_per_page", results.Count == 0 ? 0 : Math.Round(GC.GetTotalAllocatedBytes() / 1048576.0 / results.Count, 1));
            w.WriteNumber("gen2_collections", GC.CollectionCount(2));
            w.WriteStartArray("pages");
            foreach (var r in results)
            {
                w.WriteStartObject();
                w.WriteString("id", r.Id);
                w.WriteNumber("open_ms", Math.Round(r.DecodeMs, 2));
                w.WriteNumber("ocr_ms", Math.Round(r.OcrMs, 1));
                w.WriteNumber("chars", r.Chars);
                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteStartArray("errors");
            foreach (var (errId, message) in errors)
            {
                w.WriteStartObject();
                w.WriteString("id", errId);
                w.WriteString("message", message);
                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteEndObject();
        }

        Console.WriteLine($"model load {loadMs:F0} ms, mean page {(results.Count == 0 ? 0 : results.Average(r => r.OcrMs)):F0} ms, peak RSS {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576.0:F0} MB");
        if (errors.Count > 0)
        {
            Console.Error.WriteLine($"{errors.Count} page(s) failed; see *.error.txt and timing.json");
        }

        return errors.Count > 0 ? 3 : 0;
    }

    private static void WriteWordSidecar(string path, OcrPage page)
    {
        using var stream = File.Create(path);
        using var w = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = false });
        w.WriteStartObject();
        w.WriteStartArray("words");
        foreach (OcrWord word in page.Words)
        {
            w.WriteStartObject();
            w.WriteStartArray("box");
            foreach (double v in new[] { word.Box.Left, word.Box.Top, word.Box.Right, word.Box.Bottom })
            {
                w.WriteNumberValue(Math.Round(v, 2));
            }

            w.WriteEndArray();
            w.WriteString("text", word.Text);
            // Round-trip precision: the scorer's calibration table is built from these.
            w.WriteNumber("conf", word.Confidence);
            w.WriteNumber("conf_raw", word.RawConfidence);
            w.WriteEndObject();
        }

        w.WriteEndArray();
        w.WriteEndObject();
    }

    private readonly record struct Box(double X0, double Y0, double X1, double Y1)
    {
        public double Area => Math.Max(0, X1 - X0) * Math.Max(0, Y1 - Y0);

        public static double Iou(Box a, Box b)
        {
            double iw = Math.Min(a.X1, b.X1) - Math.Max(a.X0, b.X0), ih = Math.Min(a.Y1, b.Y1) - Math.Max(a.Y0, b.Y0);
            if (iw <= 0 || ih <= 0)
            {
                return 0;
            }

            double inter = iw * ih;
            return inter / (a.Area + b.Area - inter);
        }
    }

    // Truth lines from word boxes: words in document order join the current line while their vertical centre lies inside the line's
    // box and they start to its right. A word that wraps at a hyphen has one box spanning two lines (much taller than the other
    // words of its block); it is left out, since it belongs to neither line alone.
    private static List<Box> TruthLines(string truthJson)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(truthJson));
        var words = new List<(Box Box, int Block)>();
        foreach (JsonElement w in doc.RootElement.GetProperty("words").EnumerateArray())
        {
            JsonElement b = w.GetProperty("box");
            words.Add((new Box(b[0].GetDouble(), b[1].GetDouble(), b[2].GetDouble(), b[3].GetDouble()), w.GetProperty("block").GetInt32()));
        }

        var blockHeight = words.GroupBy(w => w.Block)
            .ToDictionary(g => g.Key, g => g.Select(w => w.Box.Y1 - w.Box.Y0).Order().ElementAt((g.Count() - 1) / 2));
        var lines = new List<Box>();
        Box? current = null;
        foreach (var (w, block) in words)
        {
            if (w.Y1 - w.Y0 > 1.7 * blockHeight[block])
            {
                continue;
            }

            double cy = (w.Y0 + w.Y1) / 2;
            if (current is Box c && cy >= c.Y0 && cy <= c.Y1 && w.X0 >= c.X0)
            {
                current = new Box(c.X0, Math.Min(c.Y0, w.Y0), Math.Max(c.X1, w.X1), Math.Max(c.Y1, w.Y1));
            }
            else
            {
                if (current is Box done)
                {
                    lines.Add(done);
                }

                current = w;
            }
        }

        if (current is Box last)
        {
            lines.Add(last);
        }

        return lines;
    }

    private static int Lines(Dictionary<string, string> o)
    {
        string pages = Need(o, "pages"), truthDir = Need(o, "truth");
        int repeat = Math.Max(1, Int(o, "repeat", 3));
        double iouThreshold = 0.5;
        long truthTotal = 0, foundTotal = 0, matched = 0;
        var ious = new List<double>();
        var findMs = new List<double>();
        var prepMs = new List<double>();
        var grayMs = new List<double>();
        var bad = new List<string>();
        var clock = new Stopwatch();

        foreach (string path in Directory.GetFiles(pages).Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal))
        {
            string id = Path.GetFileNameWithoutExtension(path);
            Image image = Image.Load(path);
            int w = image.Width, h = image.Height;
            byte[] gray = new byte[0];
            Gray8[] px = [];
            var g = new List<double>();
            var f = new List<double>();
            var p = new List<double>();
            List<LineBox> found = [];
            for (int r = 0; r < repeat; r++)
            {
                clock.Restart();
                px = image.ConvertTo(PixelFormat.Gray8).ToArray<Gray8>();
                gray = new byte[px.Length];
                for (int i = 0; i < gray.Length; i++)
                {
                    gray[i] = px[i].V;
                }

                g.Add(clock.Elapsed.TotalMilliseconds);
                clock.Restart();
                found = LineFinder.Find(gray, w, h, 100000);
                f.Add(clock.Elapsed.TotalMilliseconds);
                clock.Restart();
                var padPool = new OneOcr.BufferPool<Gray8>(1L << 28, 1);
                var resizers = new OneOcr.Layout.ResizerPool();
                int typical = LinePreprocessor.TypicalHeight(found);
                foreach (LineBox line in found)
                {
                    padPool.Return(LinePreprocessor.Prepare(gray, w, LinePreprocessor.CropBox(line, typical, w, h), 32, padPool, resizers, out _));
                }

                p.Add(clock.Elapsed.TotalMilliseconds);
            }

            grayMs.Add(Median(g));
            findMs.Add(Median(f));
            prepMs.Add(Median(p));

            List<Box> truth = TruthLines(Path.Combine(truthDir, id + ".json"));
            var used = new bool[found.Count];
            int pageMatched = 0;
            foreach (Box t in truth)
            {
                int best = -1;
                double bestIou = 0;
                for (int i = 0; i < found.Count; i++)
                {
                    if (used[i])
                    {
                        continue;
                    }

                    LineBox l = found[i];
                    double iou = Box.Iou(t, new Box(l.X, l.Y, l.Right, l.Bottom));
                    if (iou > bestIou)
                    {
                        bestIou = iou;
                        best = i;
                    }
                }

                if (best >= 0 && bestIou >= iouThreshold)
                {
                    used[best] = true;
                    pageMatched++;
                    ious.Add(bestIou);
                }
            }

            truthTotal += truth.Count;
            foundTotal += found.Count;
            matched += pageMatched;
            if (pageMatched != truth.Count || pageMatched != found.Count)
            {
                for (int i = 0; i < found.Count; i++)
                {
                    if (!used[i])
                    {
                        bad.Add($"  {id}: unmatched found line x {found[i].X} y {found[i].Y} w {found[i].Width} h {found[i].Height}");
                    }
                }

                foreach (Box t in truth)
                {
                    if (!found.Any(l => Box.Iou(t, new Box(l.X, l.Y, l.Right, l.Bottom)) >= iouThreshold))
                    {
                        bad.Add($"  {id}: unmatched truth line x {t.X0:F0} y {t.Y0:F0} w {t.X1 - t.X0:F0} h {t.Y1 - t.Y0:F0}");
                    }
                }

                bad.Add($"{id}: truth {truth.Count}, found {found.Count}, matched {pageMatched}");
            }
        }

        Console.WriteLine($"line recall    {(double)matched / truthTotal:P2}  ({matched}/{truthTotal})");
        Console.WriteLine($"line precision {(double)matched / foundTotal:P2}  ({matched}/{foundTotal})");
        Console.WriteLine($"mean IoU of matched lines {ious.Average():F3} (truth boxes are the font's content area, taller than the ink)");
        Console.WriteLine($"per page ms (median of {repeat}, mean over pages): gray {grayMs.Average():F1}, line finding {findMs.Average():F1}, crops+scaling {prepMs.Average():F1}");
        foreach (string line in bad)
        {
            Console.WriteLine("  mismatch " + line);
        }

        return 0;
    }
}
