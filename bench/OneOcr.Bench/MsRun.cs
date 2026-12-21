using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using OneImage;
using OneOcr;

// OneOcr.Bench ms --root DIR --out DIR [--recognizer FILE] [--detector FILE] [--sets a,b] [--families FILE,FILE] [--models DIR] [--languages ar,he | --hint 1]
//                 [--identifier FILE | --noidentifier 1] [--degree N] [--resume 1]
//
// Reads the pages of the multi-script evaluation sets under --root (<set>/pages/*.png) and writes what bench/oneocr_bench/ms_score.py reads:
// <out>/<set>/<page>.txt (page text, logical order) and <page>.json ({"words":[{text,conf}], "lines":[{text,conf}]}; the scorer uses the
// words of spaced scripts and the lines of the others), plus <out>/<set>/timing.json (per page milliseconds).
// Recognizers: the bundled models (and any installed beside the application) plus every --families file and every model in --models. --languages sets the hint for every page; --hint 1 gives each set
// its own language from the set's manifest. Without either the engine decides per line. --sets keeps sets whose name contains one of the
// comma-separated parts. --resume 1 skips pages already written, so a long run can go in several chunks.
internal static class MsRun
{
    public static int Run(Dictionary<string, string> o)
    {
        string root = o.TryGetValue("root", out string? r) ? r : o.ContainsKey("lines") ? string.Empty : throw new ArgumentException("missing --root");
        string outRoot = o.TryGetValue("out", out string? ou) ? ou : throw new ArgumentException("missing --out");
        int degree = o.TryGetValue("degree", out string? d) ? int.Parse(d, CultureInfo.InvariantCulture) : 0;
        if (o.ContainsKey("noturn"))
        {
            // --noturn 1: no quarter-turn search for small, badly read pictures (reads as before it existed).
            OneOcr.Layout.PageAngleSearch.TurnMaxWords = -1;
        }

        bool resume = o.ContainsKey("resume");
        string[]? only = o.TryGetValue("sets", out string? s) ? s.Split(',', StringSplitOptions.RemoveEmptyEntries) : null;
        string[]? languages = o.TryGetValue("languages", out string? l) ? l.Split(',', StringSplitOptions.RemoveEmptyEntries) : null;
        bool hint = o.ContainsKey("hint");
        int limit = o.TryGetValue("limit", out string? lim) ? int.Parse(lim, CultureInfo.InvariantCulture) : int.MaxValue;
        bool stages = o.ContainsKey("stages");
        var stageTotals = new SortedDictionary<string, double>(StringComparer.Ordinal);
        StageClock.Enabled = stages;

        var clock = Stopwatch.StartNew();
        // --recognizer FILE replaces the bundled recognizer (the bundled page models stay); --detector FILE replaces the bundled page detector.
        OcrEngine engine = o.TryGetValue("recognizer", out string? recognizerFile) ? OcrEngine.Load(recognizerFile) : OcrEngine.LoadBundled();
        if (o.TryGetValue("detector", out string? detectorFile))
        {
            engine = engine.WithDetector(detectorFile);
        }

        if (o.TryGetValue("refinergrow", out string? refinerGrow))
        {
            // --refinergrow X: growth factor of the display refiner's line boxes instead of its manifest's (read before --refiner).
            OneOcr.Detection.DisplayRefiningDetector.RefinerTextExpand = double.Parse(refinerGrow, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("refiner", out string? refinerFile))
        {
            // --refiner FILE: the display refiner (a file replaces the bundled one, "none" removes it).
            engine = refinerFile == "none" ? engine.WithoutDisplayRefiner() : engine.WithDisplayRefiner(refinerFile);
        }

        if (o.ContainsKey("finderunion"))
        {
            OneOcr.Detection.DisplayRefiningDetector.FinderUnion = o["finderunion"] != "0";
        }

        if (o.TryGetValue("finderthr", out string? finderThr))
        {
            OneOcr.Detection.DisplayRefiningDetector.FinderLayoutThreshold = double.Parse(finderThr, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("finder", out string? finderFile))
        {
            // --finder FILE: the display window finder (a file adds it, "none" runs the tile scan as before). --finderscan 1: the tile scan still runs when the finder proposes no window.
            if (finderFile == "none")
            {
                OneOcr.Detection.DisplayRefiningDetector.UseFinder = false;
            }
            else
            {
                engine = engine.WithDisplayWindowFinder(finderFile);
            }
        }

        if (o.ContainsKey("finderscan"))
        {
            OneOcr.Detection.DisplayRefiningDetector.FinderFallbackScan = o["finderscan"] != "0";
        }

        if (o.TryGetValue("displayfallback", out string? displayFallback))
        {
            // --displayfallback F: a display line the display recognizer reads as nothing (or below confidence F) keeps the ordinary recognizer's reading (default 12, 0 off).
            OneOcr.Layout.DisplayFallback.Floor = double.Parse(displayFallback, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("speckpage", out string? speckPage))
        {
            // --speckpage N: a page with at least N stray one-character lines drops them and its digit-free printed labels (default 12, 0 off).
            OneOcr.Layout.DisplayFallback.SpeckPageMin = int.Parse(speckPage, System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaytile", out string? displayTile))
        {
            // --displaytile S[,C[,K]]: windows whose longer side (with margin) is at least S pixels are also read in four tiles (0 off, default 400); a tile-only line is kept when the display
            // recognizer's raw confidence is at least C (default 0.95) and it reads a digit; K (default 0.5, 2 off) drops a tile line of which that share lies inside another line.
            string[] t = displayTile.Split(',');
            OneOcr.Detection.DisplayRefiningDetector.TileMinSide = double.Parse(t[0], System.Globalization.CultureInfo.InvariantCulture);
            if (t.Length > 1)
            {
                OneOcr.Layout.DisplayFallback.TileMinConfidence = double.Parse(t[1], System.Globalization.CultureInfo.InvariantCulture);
            }

            if (t.Length > 2)
            {
                OneOcr.Detection.DisplayRefiningDetector.TileContained = double.Parse(t[2], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displayaccept", out string? displayAccept))
        {
            // --displayaccept X: a page read with the display stages keeps that reading only when a display line holds a digit word of raw confidence >= X (0 off, default 0.3).
            OneOcr.Layout.DisplayFallback.ReadoutMinConfidence = double.Parse(displayAccept, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("early", out string? early))
        {
            // --early MODE[,WORDS[,SCORE]]: the early display look (0 off); the most words of the first ordinary reading; the least readout score that settles the look.
            string[] e = early.Split(',');
            OcrEngine.EarlyDisplayMode = int.Parse(e[0], CultureInfo.InvariantCulture);
            if (e.Length > 1)
            {
                OcrEngine.EarlyMaxWords = int.Parse(e[1], CultureInfo.InvariantCulture);
            }

            if (e.Length > 2)
            {
                OcrEngine.EarlyMinScore = double.Parse(e[2], CultureInfo.InvariantCulture);
            }

            if (e.Length > 3)
            {
                OcrEngine.EarlyMinConfidence = float.Parse(e[3], CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("tileskip", out string? tileSkip))
        {
            // --tileskip N: the four tiles of a window are read only when the whole-window read found fewer than N lines (0: always).
            OneOcr.Detection.DisplayRefiningDetector.TileSkipLines = int.Parse(tileSkip, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("cropreads", out string? cropReads))
        {
            OneOcr.Detection.DisplayRefiningDetector.CropReadsAtOnce = int.Parse(cropReads, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("sidebyside", out string? sideBySide))
        {
            OcrEngine.SideBySideReadings = int.Parse(sideBySide, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaysubject", out string? displaySubject))
        {
            // --displaysubject X: a page read with the display stages keeps that reading only when the largest display window holding a readout covers at least X of the page (0 off, default 0.10).
            OneOcr.Layout.DisplayFallback.SubjectMinShare = double.Parse(displaySubject, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("deliberate", out string? deliberate))
        {
            // --deliberate SHARE,SIDE,BUSY: a window under the subject share still counts when it covers SHARE of the frame, is SIDE pixels on its shorter side and its surround is plain (BUSY); SHARE 0 off.
            string[] d3 = deliberate.Split(',');
            OneOcr.Layout.DisplayFallback.DeliberateMinShare = double.Parse(d3[0], CultureInfo.InvariantCulture);
            if (d3.Length > 1) { OneOcr.Layout.DisplayFallback.DeliberateMinSide = double.Parse(d3[1], CultureInfo.InvariantCulture); }
            if (d3.Length > 2) { OneOcr.Layout.DisplayFallback.PlainMaxBusy = double.Parse(d3[2], CultureInfo.InvariantCulture); }
        }

        if (o.TryGetValue("tileconf", out string? tileConf))
        {
            OneOcr.Layout.DisplayFallback.TileMinConfidence = double.Parse(tileConf, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("legendsearch", out string? legendSearch))
        {
            OcrEngine.EarlyLegendSearch = legendSearch != "0";
        }

        if (o.TryGetValue("tilesalways", out string? tilesAlways))
        {
            OneOcr.Detection.DisplayRefiningDetector.FinderTilesAlways = int.Parse(tilesAlways, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("findertiles", out string? finderTiles))
        {
            // --findertiles N: pictures whose long side is at least N times the finder view (512 px) get the tiled finder read when the whole-picture read finds no window (0 off).
            OneOcr.Detection.DisplayRefiningDetector.FinderTileMinScale = double.Parse(finderTiles, CultureInfo.InvariantCulture);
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
                OneOcr.Layout.DisplayFallback.LegendMargin = double.Parse(g[2], System.Globalization.CultureInfo.InvariantCulture);
            }

            if (g.Length > 3)
            {
                OneOcr.Layout.DisplayFallback.LegendReadoutArea = double.Parse(g[3], System.Globalization.CultureInfo.InvariantCulture);
            }

            if (g.Length > 2)
            {
                OneOcr.Layout.DisplayFallback.LegendOverlap = double.Parse(g[2], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displaygap", out string? displayGap))
        {
            // --displaygap G: the blank stretch, in band heights, the end-following of a display line may cross.
            OneOcr.Layout.DetectorLines.DisplayEndGap = double.Parse(displayGap, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displayreach", out string? displayReach))
        {
            // --displayreach R: how far, in band heights, the ink of a display line is followed past its box (default 1.0, as for other lines).
            OneOcr.Layout.DetectorLines.DisplayEndReach = double.Parse(displayReach, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displayband", out string? displayBand))
        {
            // --displayband S[,G]: a display line whose ink band is shorter than S of its box (0 off, default 0.5) tries its own threshold, kept when the band grows G times (default 1.5).
            string[] b = displayBand.Split(',');
            OneOcr.Layout.DetectorLines.DisplayShortBand = double.Parse(b[0], System.Globalization.CultureInfo.InvariantCulture);
            if (b.Length > 1)
            {
                OneOcr.Layout.DetectorLines.DisplayBandGain = double.Parse(b[1], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("docwords", out string? docWords))
        {
            // --docwords N[,M[,G,D]]: a page whose ordinary reading has at least N confident words, or M words in all, or G confident words with a share D of numbers, skips the display stages
            // (N 0 off; default 20,40,15,0.2).
            string[] dw = docWords.Split(',');
            OneOcr.Layout.DisplayFallback.DocumentWords = int.Parse(dw[0], System.Globalization.CultureInfo.InvariantCulture);
            if (dw.Length > 1)
            {
                OneOcr.Layout.DisplayFallback.DocumentAllWords = int.Parse(dw[1], System.Globalization.CultureInfo.InvariantCulture);
            }

            if (dw.Length > 3)
            {
                OneOcr.Layout.DisplayFallback.DocumentNumberWords = int.Parse(dw[2], System.Globalization.CultureInfo.InvariantCulture);
                OneOcr.Layout.DisplayFallback.DocumentNumberShare = double.Parse(dw[3], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displayguard", out string? displayGuard))
        {
            // --displayguard 0|1[,R]: on a page whose display already reads, quarter turns and angles replace the reading only when they read more readout words (default 1); R counts a readout word by its raw confidence (default 0: the calibrated one, 0.5).
            string[] g = displayGuard.Split(',');
            OneOcr.Layout.PageAngleSearch.DisplayGuard = g[0] != "0";
            if (g.Length > 1)
            {
                OneOcr.Layout.PageAngleSearch.DisplayRaw = float.Parse(g[1], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displaybox", out string? displayBox))
        {
            // --displaybox N: display line boxes from 0 the read ink, 1 the detector line box, 2 the union, 3 (default) the blend of both (weight of the detector box as a second number; defaults 3 and 0.75).
            string[] bx = displayBox.Split(',');
            OneOcr.Layout.DisplayFallback.BoxRule = int.Parse(bx[0], System.Globalization.CultureInfo.InvariantCulture);
            if (bx.Length > 1)
            {
                OneOcr.Layout.DisplayFallback.BoxBlend = double.Parse(bx[1], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        if (o.TryGetValue("displayjunk", out string? displayJunk))
        {
            // --displayjunk R,N: a display line of at most one character below raw confidence R, or with no digit and at least N characters, is dropped (default 12, 0 off).
            string[] j = displayJunk.Split(',');
            OneOcr.Layout.DisplayFallback.JunkSingleBelow = double.Parse(j[0], System.Globalization.CultureInfo.InvariantCulture);
            OneOcr.Layout.DisplayFallback.JunkLabelChars = int.Parse(j[1], System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaymargin", out string? displayMargin))
        {
            // --displaymargin H,V: horizontal and vertical crop margins (fractions of the line height) of device-display lines (default 0.5,0.25).
            string[] m = displayMargin.Split(',');
            OneOcr.Layout.LinePreprocessor.DisplayHorizontalMargin = double.Parse(m[0], System.Globalization.CultureInfo.InvariantCulture);
            OneOcr.Layout.LinePreprocessor.DisplayVerticalMargin = double.Parse(m[1], System.Globalization.CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("display-recognizer", out string? displayFile) && displayFile != "none")
        {
            // --display-recognizer FILE: reads the lines inside device-display regions with this recognizer (see OcrEngine.WithDisplayRecognizer).
            engine = engine.WithDisplayRecognizer(displayFile);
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

        if (o.TryGetValue("displaythr", out string? displayThr))
        {
            // --displaythr X / --displaycells N: the text probability and smallest component of the look inside display regions (0 switches it off).
            OneOcr.Detection.DetectorPostprocess.DisplayTextThreshold = double.Parse(displayThr, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("quarters", out string? quarters))
        {
            // --quarters 0: no quarter-turn reading in the angle search of pages with a display.
            OcrEngine.QuarterSearchForDisplays = int.Parse(quarters, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("quarterword", out string? quarterWord))
        {
            OneOcr.Layout.PageAngleSearch.QuarterWord = float.Parse(quarterWord, CultureInfo.InvariantCulture);
        }

        SplitFragments = o.ContainsKey("splitfrags");

        if (o.TryGetValue("displayelong", out string? displayElong))
        {
            // --displayelong X: the elongation a line in a display region needs to be read along its own axis (see TiltedLines; 100 = the text-line bar).
            OneOcr.Layout.TiltedLines.DisplayMinElongation = double.Parse(displayElong, CultureInfo.InvariantCulture);
        }

        if (o.TryGetValue("displaycells", out string? displayCells))
        {
            OneOcr.Detection.DetectorPostprocess.DisplayMinCells = int.Parse(displayCells, CultureInfo.InvariantCulture);
        }

        var angleLines = new List<string>();
        if (o.ContainsKey("angletrace"))
        {
            // --angletrace 1: every reading the page angle search makes, on the console.
            OneOcr.Layout.PageAngleSearch.Trace = line => Console.WriteLine("  angle " + line);
        }
        else if (o.ContainsKey("stagelog"))
        {
            OneOcr.Layout.PageAngleSearch.Trace = line => { lock (angleLines) { angleLines.Add(line); } };
        }

        CropDump.Install(o);
        // --scantrace 1: <out>/<set>/scan.tsv gets, per page, what the display refiner saw (page line counts, the lines it kept with their scores).
        string? scanFile = null;
        if (o.ContainsKey("scantrace"))
        {
            OneOcr.Detection.DisplayRefiningDetector.Trace = line =>
            {
                if (scanFile is not null)
                {
                    lock (o)
                    {
                        File.AppendAllText(scanFile, CropDump.Page + "\t" + line + "\n");
                    }
                }
            };
        }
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
        // --ids FILE: only the pages listed in FILE (lines "set/id") are read.
        HashSet<string>? idFilter = o.TryGetValue("ids", out string? idsFile) ? [.. File.ReadAllLines(idsFile)] : null;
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
            foreach (string path in Directory.GetFiles(pagesDir).Where(static f => IsPage(f)).Order(StringComparer.Ordinal).Take(limit))
            {
                string id = Path.GetFileNameWithoutExtension(path);
                if (idFilter is not null && !idFilter.Contains(set + "/" + id))
                {
                    continue;
                }

                if (resume && File.Exists(Path.Combine(outDir, id + ".json")))
                {
                    continue;
                }

                clock.Restart();
                int searchedBefore = OneOcr.Layout.PageAngleSearch.TurnSearches, takenBefore = OneOcr.Layout.PageAngleSearch.TurnTaken;
                angleLines.Clear();
                CropDump.Page = id;
                scanFile = Path.Combine(outDir, "scan.tsv");
                // --latinshare 1 (with no families installed): the Latin-first gate's look at every page, angle search off, written to latin.tsv.
                var options = new OcrOptions { MaxDegreeOfParallelism = degree, Languages = setLanguages, SearchAngle = !o.ContainsKey("latinshare"), RefineDisplays = !o.ContainsKey("norefine") };
                // --drops 1: <id>.drops.tsv lists what the noise rules took away (rule, box, confidence, text).
                List<OneOcr.Layout.TraceEntry>? dropSink = o.ContainsKey("drops") ? [] : null;
                OneOcr.Layout.StageTrace.Sink = dropSink;
                OcrPage page;
                if (o.TryGetValue("rectify", out string? rectifyConf))
                {
                    // --rectify X: read through OcrDocument, the outline found with confidence >= X straightened first (the image as it is when none is found).
                    Image whole = Image.Load(path);
                    page = engine.OcrDocument(whole, options, new OcrDocumentFindOptions { MinConfidence = double.Parse(rectifyConf, CultureInfo.InvariantCulture) }).Page;
                }
                else if (o.TryGetValue("regionrectify", out string? regionConf))
                {
                    Image whole = Image.Load(path);
                    page = RegionRectify.Read(engine, whole, options, double.Parse(regionConf, CultureInfo.InvariantCulture));
                }
                else
                {
                    page = engine.OcrPages(path, options)[0];
                }

                OneOcr.Layout.StageTrace.Sink = null;
                if (OneOcr.Layout.PageAngleSearch.TurnSearches != searchedBefore)
                {
                    // The quarter-turn search of small, badly read pictures ran on this page (and turned it when the second column is 1).
                    File.AppendAllText(Path.Combine(outDir, "turns.txt"), id + "\t" + (OneOcr.Layout.PageAngleSearch.TurnTaken != takenBefore ? 1 : 0) + "\n");
                }

                if (page.Regions.Any(r => r.BlockIndices.Any(i => i < 0 || i >= page.Blocks.Count)))
                {
                    File.AppendAllText(Path.Combine(outDir, "badregions.txt"), id + "\n");
                }

                if (dropSink is not null && o.ContainsKey("stagelog"))
                {
                    // --stagelog 1 (with --drops 1): <id>.stages.tsv lists every entry the page reader traced: stage, reading, box in input pixels, confidence, text.
                    File.WriteAllLines(
                        Path.Combine(outDir, id + ".stages.tsv"),
                        dropSink.Select(static e => string.Create(CultureInfo.InvariantCulture, $"{e.Stage}\t{e.Reading}\t{e.Mapped.Left:F0}\t{e.Mapped.Top:F0}\t{e.Mapped.Right:F0}\t{e.Mapped.Bottom:F0}\t{e.Confidence:F2}\t{e.Text}")),
                        new UTF8Encoding(false));
                    File.WriteAllLines(Path.Combine(outDir, id + ".angles.txt"), angleLines, new UTF8Encoding(false));
                }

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

    // Every page format the evaluation sets use (the financial fax sets are TIFF); a page skipped here would score as empty output.
    private static bool IsPage(string file) =>
        file.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)
        || file.EndsWith(".tif", StringComparison.OrdinalIgnoreCase) || file.EndsWith(".tiff", StringComparison.OrdinalIgnoreCase);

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
            w.WriteStartArray("box");
            w.WriteNumberValue(Math.Round(word.Box.Left, 1));
            w.WriteNumberValue(Math.Round(word.Box.Top, 1));
            w.WriteNumberValue(Math.Round(word.Box.Right, 1));
            w.WriteNumberValue(Math.Round(word.Box.Bottom, 1));
            w.WriteEndArray();
            w.WriteEndObject();
        }

        w.WriteEndArray();
        w.WriteStartArray("lines");
        foreach (OcrBlock block in page.Blocks)
        {
            foreach (OcrLine line0 in block.Lines)
            {
                foreach (OcrLine line in SplitFragments ? Fragments(line0) : [line0])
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
        }

        w.WriteEndArray();
        w.WriteStartArray("display_regions");
        foreach (OcrRegion region in page.Regions)
        {
            if (region.Role == OcrRegionRole.Display)
            {
                w.WriteStartArray();
                w.WriteNumberValue(Math.Round(region.Box.Left, 1));
                w.WriteNumberValue(Math.Round(region.Box.Top, 1));
                w.WriteNumberValue(Math.Round(region.Box.Right, 1));
                w.WriteNumberValue(Math.Round(region.Box.Bottom, 1));
                w.WriteEndArray();
            }
        }

        w.WriteEndArray();
        w.WriteEndObject();
    }

    internal static bool SplitFragments;

    // A reading line made of several fragments (text joined by tabs) as one line per fragment, each with the union of its words' boxes.
    private static IEnumerable<OcrLine> Fragments(OcrLine line)
    {
        string[] parts = line.Text.Split('	');
        if (parts.Length < 2)
        {
            return [line];
        }

        var result = new List<OcrLine>();
        int at = 0;
        foreach (string part in parts)
        {
            int n = part.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length;
            List<OcrWord> words = [.. line.Words.Skip(at).Take(n)];
            at += n;
            if (words.Count == 0)
            {
                continue;
            }

            OcrBox box = words[0].Box;
            foreach (OcrWord x in words)
            {
                box = OcrBox.Union(box, x.Box);
            }

            result.Add(line with { Text = part, Words = words, Box = box });
        }

        return result;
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
