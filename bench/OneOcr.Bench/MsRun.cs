using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using OneImage;
using OneOcr;

// OneOcr.Bench ms --root DIR --out DIR [--sets a,b] [--families FILE,FILE] [--models DIR] [--languages ar,he | --hint 1]
//                 [--identifier FILE | --noidentifier 1] [--degree N] [--resume 1]
//
// Reads the pages of the multi-script evaluation sets under --root (<set>/pages/*.png) and writes what bench/oneocr_bench/ms_score.py reads:
// <out>/<set>/<page>.txt (page text, logical order) and <page>.json ({"words":[{text,conf}], "lines":[{text,conf}]}; the scorer uses the
// words of spaced scripts and the lines of the others), plus <out>/<set>/timing.json (per page milliseconds).
// Recognizers: the bundled models (and any installed beside the application) plus every --families file and every model in --models. --languages sets the hint for every page; --hint 1 gives each set
// its own language from the set's manifest. Without either the engine decides per line. --sets keeps sets whose name contains one of the
// comma-separated parts. --nodisplay 1 reads without the display recognizer (what an engine without one gives). --resume 1 skips pages already written, so a long run can go in several chunks.
internal static class MsRun
{
    public static int Run(Dictionary<string, string> o)
    {
        string root = o.TryGetValue("root", out string? r) ? r : o.ContainsKey("lines") ? string.Empty : throw new ArgumentException("missing --root");
        string outRoot = o.TryGetValue("out", out string? ou) ? ou : throw new ArgumentException("missing --out");
        int degree = o.TryGetValue("degree", out string? d) ? int.Parse(d, CultureInfo.InvariantCulture) : 0;
        bool resume = o.ContainsKey("resume");
        string[]? only = o.TryGetValue("sets", out string? s) ? s.Split(',', StringSplitOptions.RemoveEmptyEntries) : null;
        string[]? languages = o.TryGetValue("languages", out string? l) ? l.Split(',', StringSplitOptions.RemoveEmptyEntries) : null;
        bool hint = o.ContainsKey("hint");
        int limit = o.TryGetValue("limit", out string? lim) ? int.Parse(lim, CultureInfo.InvariantCulture) : int.MaxValue;
        bool stages = o.ContainsKey("stages");
        var stageTotals = new SortedDictionary<string, double>(StringComparer.Ordinal);
        StageClock.Enabled = stages;

        var clock = Stopwatch.StartNew();
        OcrEngine engine = OcrEngine.LoadBundled();
        if (o.TryGetValue("detector", out string? detectorFile))
        {
            // --detector FILE: a detector container in place of the bundled one (candidates that are not pinned yet).
            engine = engine.WithDetector(detectorFile);
        }

        if (o.TryGetValue("models", out string? dir))
        {
            engine = engine.WithInstalledRecognizers(dir);
        }

        if (o.TryGetValue("families", out string? families))
        {
            foreach (string f in families.Split(',', StringSplitOptions.RemoveEmptyEntries))
            {
                engine = engine.WithRecognizer(f);
            }
        }

        if (o.TryGetValue("displaycanvas", out string? canvas))
        {
            // --displaycanvas 2,3: canvas sizes (multiples of the page) the display look detects in besides the page itself; 0 for none.
            OneOcr.Layout.DisplayLines.CanvasFactors = [.. canvas.Split(',').Select(static t => int.Parse(t, CultureInfo.InvariantCulture)).Where(static f => f > 1)];
        }

        if (o.TryGetValue("displayprob", out string? displayProb))
        {
            OneOcr.Layout.DisplayLines.CandidateProbability = float.Parse(displayProb, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaymargin", out string? displayMargin))
        {
            OneOcr.Layout.DetectorLines.WholeBoxMargin = double.Parse(displayMargin, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("joinrows", out string? joinRows))
        {
            // --joinrows off | GAP:OVERLAP:HEIGHTSHARE:MINHEIGHT: the join of boxes of one display reading (on unless off).
            if (joinRows == "off")
            {
                OneOcr.Layout.DisplayLines.JoinRows = false;
            }
            else
            {
                double[] p = [.. joinRows.Split(':').Select(static t => double.Parse(t, CultureInfo.InvariantCulture))];
                OneOcr.Layout.DisplayRowMerger.MaxGap = p[0];
                OneOcr.Layout.DisplayRowMerger.MinOverlap = p[1];
                OneOcr.Layout.DisplayRowMerger.MinHeightShare = p[2];
                OneOcr.Layout.DisplayRowMerger.MinHeight = p[3];
            }
        }

        if (o.TryGetValue("turnmargin", out string? turnMargin))
        {
            OneOcr.Layout.DisplayLines.TurnMargin = double.Parse(turnMargin, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaysparse", out string? sparse))
        {
            OneOcr.Layout.DisplayLines.SparseWords = int.Parse(sparse, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displayminlen", out string? minLen))
        {
            OneOcr.Layout.DisplayLines.MinLineLength = int.Parse(minLen, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("legend", out string? legend))
        {
            // --legend off | GAP:MINRATIO:MAXRATIO:MINWIDTH: the cut of a printed legend off the end of a display line (off unless given).
            OneOcr.Layout.LegendCutter.Enabled = legend != "off";
            if (legend != "off")
            {
                double[] v = [.. legend.Split(':').Select(static t => double.Parse(t, CultureInfo.InvariantCulture))];
                OneOcr.Layout.LegendCutter.MinGap = v[0];
                OneOcr.Layout.LegendCutter.MinRatio = v[1];
                OneOcr.Layout.LegendCutter.MaxRatio = v[2];
                OneOcr.Layout.LegendCutter.MinWidth = v[3];
            }
        }

        if (o.ContainsKey("displaytrace"))
        {
            OneOcr.Layout.DisplayLines.Trace = Console.WriteLine;
            OneOcr.Layout.ScriptRouting.ProbeLog = (script, confidence, width) => Console.WriteLine(FormattableString.Invariant($"  id {script} {confidence:F3} w {width}"));
        }

        if (o.TryGetValue("displaydetector", out string? displayDetector))
        {
            // --displaydetector FILE: the detector that finds display lines, in place of the bundled one (candidates that are not pinned yet).
            engine = engine.WithDisplayDetector(new OneOcr.Detection.PageDetector(
                OneOcr.Detection.DbNetModel.FromContainer(OneOcr.Model.ModelContainer.Load(displayDetector, null), OneOcr.OcrLimits.Default), OneOcr.OcrLimits.Default, OneOcr.Kernels.Dispatch.Best));
        }

        if (o.TryGetValue("identifier", out string? identifier))
        {
            engine = engine.WithScriptIdentifier(LineScriptIdentifier.Load(identifier));
        }

        if (o.ContainsKey("noidentifier"))
        {
            // --noidentifier 1: no script identifier even though one ships with the models; lines compete between the recognizers.
            engine = engine.WithScriptIdentifier(null);
        }

        if (o.TryGetValue("mixedlines", out string? mixedLines))
        {
            // --mixedlines N: confirmed other-script lines that turn a page the vote calls Latin (int.MaxValue switches the rule off).
            OneOcr.Layout.ScriptRouting.MixedLines = int.Parse(mixedLines, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("competeshare", out string? competeShare))
        {
            // --competeshare X: the vote share a script needs for its recognizer to compete for unsure lines (0 lets every installed recognizer compete).
            OneOcr.Layout.ScriptRouting.CompeteShare = double.Parse(competeShare, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("straymin", out string? strayMin))
        {
            // --straymin N / --strayshare X: the line rule for stray symbols between ideographs (see StrayMarks); --straymin 1000000 switches it off.
            OneOcr.Recognition.StrayMarks.MinStrays = int.Parse(strayMin, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("strayshare", out string? strayShare))
        {
            OneOcr.Recognition.StrayMarks.MinShare = double.Parse(strayShare, CultureInfo.InvariantCulture);
        }

        if (o.ContainsKey("angletrace"))
        {
            // --angletrace 1: every reading the page angle search makes, on the console.
            OneOcr.Layout.PageAngleSearch.Trace = line => Console.WriteLine("  angle " + line);
        }

        CropDump.Install(o);
        // --latinlog 1: <out>/<set>/latin.tsv gets, per page, the confident share and character count of the Latin-first reading.
        (double Share, long Chars)? latinSeen = null;
        if (o.ContainsKey("latinlog"))
        {
            OneOcr.Layout.ScriptRouting.LatinPageLog = (share, chars) => latinSeen = (share, chars);
        }

        // --votelog 1: <out>/<set>/votes.tsv gets, per page, the first page vote the identifier took: weight of other-script lines, total weight, their share, decisive lines, lines.
        (double Other, double Total, int Decisive, int Lines)? voteSeen = null;
        if (o.ContainsKey("votelog"))
        {
            OneOcr.Layout.ScriptRouting.VoteLog = (other, total, decisive, lines) => voteSeen ??= (other, total, decisive, lines);
        }

        // --probelog 1: <out>/<set>/probe.tsv gets, per page, one row per line the identifier looked at: script, confidence, line width.
        var probeSeen = new List<string>();
        if (o.ContainsKey("probelog"))
        {
            OneOcr.Layout.ScriptRouting.ProbeLog = (script, confidence, width) => probeSeen.Add(string.Create(CultureInfo.InvariantCulture, $"{script}\t{confidence:F3}\t{width}"));
        }

        if (o.ContainsKey("lines"))
        {
            return RunLines(o, engine, degree);
        }

        double loadMs = clock.Elapsed.TotalMilliseconds;
        if (stages)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"engine load {loadMs:F0} ms"));
        }

        Dictionary<string, string> langOf = ReadLanguages(root);
        Directory.CreateDirectory(outRoot);
        foreach (string setDir in Directory.GetDirectories(root).Order(StringComparer.Ordinal))
        {
            string set = Path.GetFileName(setDir);
            string pagesDir = Path.Combine(setDir, "pages");
            if (!Directory.Exists(pagesDir) || (only is not null && !only.Any(set.Contains)))
            {
                continue;
            }

            string[]? setLanguages = languages ?? (hint && langOf.TryGetValue(set, out string? lang) ? [lang] : null);
            string outDir = Path.Combine(outRoot, set);
            Directory.CreateDirectory(outDir);
            var times = new List<(string Id, double Ms)>();
            foreach (string path in Directory.GetFiles(pagesDir).Where(static f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal).Take(limit))
            {
                string id = Path.GetFileNameWithoutExtension(path);
                if (resume && File.Exists(Path.Combine(outDir, id + ".json")))
                {
                    continue;
                }

                clock.Restart();
                CropDump.Page = id;
                // --latinshare 1 (with no families installed): the Latin-first gate's look at every page, angle search off, written to latin.tsv.
                var options = new OcrOptions { MaxDegreeOfParallelism = degree, Languages = setLanguages, SearchAngle = !o.ContainsKey("latinshare"), ReadDisplays = !o.ContainsKey("nodisplay") };
                // --drops 1: <id>.drops.tsv lists what the noise rules took away (rule, box, confidence, text).
                List<OneOcr.Layout.TraceEntry>? dropSink = o.ContainsKey("drops") ? [] : null;
                OneOcr.Layout.StageTrace.Sink = dropSink;
                OcrPage page = engine.OcrPages(path, options)[0];
                OneOcr.Layout.StageTrace.Sink = null;
                if (dropSink is not null)
                {
                    File.WriteAllLines(
                        Path.Combine(outDir, id + ".drops.tsv"),
                        dropSink.Where(static e => e.Stage.StartsWith("junk-drop:", StringComparison.Ordinal))
                            .Select(static e => string.Create(CultureInfo.InvariantCulture, $"{e.Stage}\t{e.Box.Left:F0}\t{e.Box.Top:F0}\t{e.Box.Right:F0}\t{e.Box.Bottom:F0}\t{e.Confidence:F2}\t{e.Text}")),
                        new UTF8Encoding(false));
                }

                if (o.ContainsKey("latinshare"))
                {
                    OneOcr.Layout.ScriptRouting.IsLatinPage(page);
                }
                times.Add((id, clock.Elapsed.TotalMilliseconds));
                if (stages)
                {
                    Dictionary<string, double> taken = StageClock.Take();
                    if (times.Count > 1)
                    {
                        foreach ((string stage, double ms) in taken)
                        {
                            stageTotals[stage] = stageTotals.GetValueOrDefault(stage) + ms;
                        }
                    }
                }

                if (latinSeen is { } seen)
                {
                    File.AppendAllText(Path.Combine(outDir, "latin.tsv"), string.Create(CultureInfo.InvariantCulture, $"{id}\t{seen.Share:F3}\t{seen.Chars}\n"));
                    latinSeen = null;
                }

                if (voteSeen is { } vote)
                {
                    File.AppendAllText(Path.Combine(outDir, "votes.tsv"), string.Create(CultureInfo.InvariantCulture, $"{id}\t{vote.Other:F1}\t{vote.Total:F1}\t{(vote.Total > 0 ? vote.Other / vote.Total : 0):F3}\t{vote.Decisive}\t{vote.Lines}\n"));
                    voteSeen = null;
                }

                if (o.ContainsKey("probelog"))
                {
                    File.WriteAllLines(Path.Combine(outDir, id + ".probe.tsv"), probeSeen, new UTF8Encoding(false));
                    probeSeen.Clear();
                }

                File.WriteAllText(Path.Combine(outDir, id + ".txt"), page.ToText(), new UTF8Encoding(false));
                WriteSidecar(Path.Combine(outDir, id + ".json"), page);
                if (o.ContainsKey("markdown"))
                {
                    // --markdown 1: <id>.md is the page's local Markdown; <id>.diag lists the diagnostics (code and message), one per line.
                    File.WriteAllText(Path.Combine(outDir, id + ".md"), page.ToMarkdown(), new UTF8Encoding(false));
                    File.WriteAllText(Path.Combine(outDir, id + ".page.json"), OcrPageJson.ToJson([page]), new UTF8Encoding(false));
                    File.WriteAllLines(Path.Combine(outDir, id + ".diag"), page.Diagnostics.Select(static d => d.Code + "\t" + d.Message));
                }

                if (o.ContainsKey("layoutdump"))
                {
                    // --layoutdump 1: <id>.layout.tsv lists every line with its block, table flag, box and confidence, in reading order.
                    var sb = new StringBuilder();
                    int bi = 0;
                    foreach (OcrBlock block in page.Blocks)
                    {
                        foreach (OcrLine line in block.Lines)
                        {
                            sb.Append(string.Create(CultureInfo.InvariantCulture, $"{bi}\t{(block.IsTable ? 'T' : 'B')}\t{line.Box.Left:F0}\t{line.Box.Top:F0}\t{line.Box.Right:F0}\t{line.Box.Bottom:F0}\t{line.Confidence:F2}\t{line.Text}\n"));
                        }

                        bi++;
                    }

                    foreach (OcrDiagnostic diagnostic in page.Diagnostics)
                    {
                        sb.Append(string.Create(CultureInfo.InvariantCulture, $"#diag\t{diagnostic.Code}\t{diagnostic.Message}\n"));
                    }

                    sb.Append(string.Create(CultureInfo.InvariantCulture, $"#page\torientation {page.Orientation}\tskew {page.SkewDegrees:F2}\n"));
                    foreach (OcrTable t in page.Tables)
                    {
                        sb.Append(string.Create(CultureInfo.InvariantCulture, $"#table\t{t.Rows}x{t.Columns}\t{t.Confidence:F2}\t{t.Cells.Count}\n"));
                    }

                    File.WriteAllText(Path.Combine(outDir, id + ".layout.tsv"), sb.ToString(), new UTF8Encoding(false));
                }
            }

            if (times.Count > 0)
            {
                WriteTiming(Path.Combine(outDir, "timing.json"), degree, loadMs, times);
            }

            Console.WriteLine($"{set}: {times.Count} pages, {(times.Count == 0 ? 0 : times.Average(t => t.Ms)):F0} ms/page");
            if (stages && times.Count > 1)
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  first page {times[0].Ms:F0} ms; the other {times.Count - 1} pages {times.Skip(1).Average(t => t.Ms):F1} ms/page, stages (mean ms per page):"));
                foreach ((string stage, double ms) in stageTotals)
                {
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {stage,-34} {ms / (times.Count - 1),8:F1}"));
                }

                stageTotals.Clear();
            }
        }

        return 0;
    }

    // --lines PACKDIR --set NAME --lang TAG [--count N]: reads line crops of a training-style pack (labels.jsonl + clean.u8: 8-bit rows, w*h bytes at
    // `off`) through the page stage, ten to a page with a white margin, and writes the same files as a page run plus
    // <out>/<set>/truth/<id>.txt and <out>/manifest.json, so ms_units.py can pair units with outcomes. N lines are taken at an even stride.
    private static int RunLines(Dictionary<string, string> o, OcrEngine engine, int degree)
    {
        string pack = o["lines"], set = o.TryGetValue("set", out string? sn) ? sn : throw new ArgumentException("missing --set");
        string lang = o.TryGetValue("lang", out string? ln) ? ln : throw new ArgumentException("missing --lang");
        int count = o.TryGetValue("count", out string? c) ? int.Parse(c, CultureInfo.InvariantCulture) : 400;
        string outRoot = o["out"];
        string outDir = Path.Combine(outRoot, set), truthDir = Path.Combine(outDir, "truth");
        Directory.CreateDirectory(truthDir);
        string[] labels = File.ReadAllLines(Path.Combine(pack, "labels.jsonl"));
        using FileStream data = File.OpenRead(Path.Combine(pack, "clean.u8"));
        // --vertical 1 takes the pack's vertical lines instead: stored turned counter-clockwise (text left to right), they are turned back and set as
        // columns, first line rightmost, as vertical text is read.
        bool vertical = o.ContainsKey("vertical");
        const int Margin = 60, PerPage = 10;
        int step = Math.Max(1, labels.Length / count);
        int done = 0, pageNo = 0;
        var batch = new List<(byte[] Crop, int W, int H, string Text)>();
        for (int i = 0; i <= labels.Length; i += step)
        {
            if (i < labels.Length && done < count)
            {
                using JsonDocument doc = JsonDocument.Parse(labels[i]);
                JsonElement e = doc.RootElement;
                int w = e.GetProperty("w").GetInt32(), h = e.GetProperty("h").GetInt32();
                if ((e.TryGetProperty("vertical", out JsonElement v) && v.GetBoolean()) == vertical)
                {
                    var crop = new byte[w * h];
                    data.Seek(e.GetProperty("off").GetInt64(), SeekOrigin.Begin);
                    data.ReadExactly(crop);
                    batch.Add((crop, w, h, e.GetProperty("text").GetString()!));
                    done++;
                }
            }

            if (batch.Count == 0 || (batch.Count < PerPage && i < labels.Length && done < count))
            {
                continue;
            }

            // A page of up to ten lines, as the page stage sees them in a document: white ground, a margin, a gap of half a line between lines.
            int pw, ph;
            if (vertical)
            {
                pw = (2 * Margin) + batch.Sum(static b => b.H + (b.H / 2));
                ph = (2 * Margin) + batch.Max(static b => b.W);
            }
            else
            {
                pw = batch.Max(static b => b.W) + (2 * Margin);
                ph = (2 * Margin) + batch.Sum(static b => b.H + (b.H / 2));
            }

            var px = new Gray8[pw * ph];
            Array.Fill(px, new Gray8(255));
            int top = Margin, right = pw - Margin;
            foreach ((byte[] crop, int w, int h, _) in batch)
            {
                bool dark = crop.Average(static b => (double)b) < 128;
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        byte b = crop[(y * w) + x];
                        var g = new Gray8(dark ? (byte)(255 - b) : b);
                        if (vertical)
                        {
                            // A clockwise quarter turn: the line's start ends up at the top of its column.
                            px[((Margin + x) * pw) + (right - h) + (h - 1 - y)] = g;
                        }
                        else
                        {
                            px[((top + y) * pw) + Margin + x] = g;
                        }
                    }
                }

                top += h + (h / 2);
                right -= h + (h / 2);
            }

            string id = $"{set}-{pageNo++:D4}";
            // Collecting crops needs the probing pass, which a language hint would skip.
            CropDump.Page = id;
            OcrPage page = engine.Ocr(Image.FromPixels<Gray8>(px, pw, ph), new OcrOptions { MaxDegreeOfParallelism = degree, Languages = CropDump.On ? null : [lang] });
            File.WriteAllText(Path.Combine(outDir, id + ".txt"), page.ToText(), new UTF8Encoding(false));
            File.WriteAllText(Path.Combine(truthDir, id + ".txt"), string.Join('\n', batch.Select(static b => b.Text)), new UTF8Encoding(false));
            WriteSidecar(Path.Combine(outDir, id + ".json"), page);
            if (page.Words.Count == 0)
            {
                Console.WriteLine($"{id}: nothing read ({pw}x{ph}); " + string.Join("; ", page.Diagnostics.Select(static d => d.Code + " " + d.Message)));
            }

            batch.Clear();
        }

        string manifest = Path.Combine(outRoot, "manifest.json");
        var sets = File.Exists(manifest) ? JsonDocument.Parse(File.ReadAllText(manifest)).RootElement.GetProperty("sets").EnumerateObject().ToDictionary(static p => p.Name, static p => p.Value.GetProperty("lang").GetString()!) : [];
        sets[set] = lang;
        File.WriteAllText(manifest, "{\"sets\":{" + string.Join(",", sets.Select(static p => "\"" + p.Key + "\":{\"lang\":\"" + p.Value + "\"}")) + "}}");
        Console.WriteLine($"{set}: {done} lines on {pageNo} pages");
        return 0;
    }

    // The language of each set, from the evaluation root's manifest.json when it has one, else from the set's name (ms-<language>-<category>).
    private static Dictionary<string, string> ReadLanguages(string root)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        string manifest = Path.Combine(root, "manifest.json");
        if (File.Exists(manifest))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifest));
            if (doc.RootElement.TryGetProperty("sets", out JsonElement sets))
            {
                foreach (JsonProperty p in sets.EnumerateObject())
                {
                    if (p.Value.TryGetProperty("lang", out JsonElement lang) && lang.GetString() is { } tag)
                    {
                        map[p.Name] = tag;
                    }
                }
            }
        }

        foreach (string dir in Directory.GetDirectories(root))
        {
            string name = Path.GetFileName(dir);
            string[] parts = name.Split('-');
            if (!map.ContainsKey(name) && parts.Length >= 3)
            {
                map[name] = parts[1] switch { "zhhans" => "zh-Hans", "zhhant" => "zh-Hant", var k => k };
            }
        }

        return map;
    }

    private static void WriteSidecar(string path, OcrPage page)
    {
        using var stream = File.Create(path);
        using var w = new Utf8JsonWriter(stream);
        w.WriteStartObject();
        w.WriteStartArray("words");
        foreach (OcrWord word in page.Words)
        {
            w.WriteStartObject();
            w.WriteString("text", word.Text);
            w.WriteNumber("conf", word.Confidence);
            w.WriteNumber("raw", word.RawConfidence);
            w.WriteNumber("chars", word.Text.EnumerateRunes().Count());
            w.WriteEndObject();
        }

        w.WriteEndArray();
        w.WriteStartArray("lines");
        foreach (OcrBlock block in page.Blocks)
        {
            foreach (OcrLine line in block.Lines)
            {
                w.WriteStartObject();
                w.WriteString("text", line.Text);
                w.WriteNumber("conf", line.Confidence);
                w.WriteNumber("raw", line.Words.Count == 0 ? 0 : line.Words.Sum(static x => (double)x.RawConfidence * x.Text.Length) / Math.Max(1, line.Words.Sum(static x => x.Text.Length)));
                w.WriteNumber("chars", line.Words.Sum(static x => x.Text.EnumerateRunes().Count()));
                w.WriteStartArray("box");
                w.WriteNumberValue(Math.Round(line.Box.Left, 1));
                w.WriteNumberValue(Math.Round(line.Box.Top, 1));
                w.WriteNumberValue(Math.Round(line.Box.Right, 1));
                w.WriteNumberValue(Math.Round(line.Box.Bottom, 1));
                w.WriteEndArray();
                w.WriteEndObject();
            }
        }

        w.WriteEndArray();
        w.WriteEndObject();
    }

    private static void WriteTiming(string path, int degree, double loadMs, List<(string Id, double Ms)> times)
    {
        using var stream = File.Create(path);
        using var w = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        w.WriteNumber("degree", degree);
        w.WriteNumber("model_load_ms", Math.Round(loadMs, 1));
        w.WriteNumber("mean_page_ms", times.Count == 0 ? 0 : Math.Round(times.Average(t => t.Ms), 1));
        w.WriteStartArray("pages");
        foreach ((string id, double ms) in times)
        {
            w.WriteStartObject();
            w.WriteString("id", id);
            w.WriteNumber("ocr_ms", Math.Round(ms, 1));
            w.WriteEndObject();
        }

        w.WriteEndArray();
        w.WriteEndObject();
    }
}
