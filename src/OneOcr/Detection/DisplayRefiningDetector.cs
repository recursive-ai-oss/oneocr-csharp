using OneImage;
using OneOcr.Kernels;
using OneOcr.Layout;

namespace OneOcr.Detection;

/// <summary>
/// A page detector with a second, display-only model behind it (docs/spec/detector-v1.md, "Display refiner"). The page is detected as
/// usual; then, for each candidate display window (a <c>display</c> region of the page model, or a cluster of short lines the page model
/// found), a crop of the window is read by the refiner, a model of the same architecture trained on display windows alone, and its lines
/// replace the page model's lines inside the window. Only pages with a window pay for the second model.
/// </summary>
internal sealed class DisplayRefiningDetector : IPageDetector
{
    private readonly IPageDetector _inner;
    private readonly IPageDetector _refiner;

    private readonly DisplayRefineOptions _options;

    // The whole-photo window finder (see FinderLongSide); null when the engine has none.
    private readonly IPageDetector? _finder;

    public DisplayRefiningDetector(IPageDetector inner, IPageDetector refiner, DisplayRefineOptions? options = null, IPageDetector? probe = null, IPageDetector? finder = null)
    {
        _inner = inner;
        _refiner = refiner;
        _finder = finder;
        _options = options ?? new DisplayRefineOptions();
        _probe = probe ?? (refiner is PageDetector p ? p.WithLongSide(ProbeLongSide) : null);
    }

    private readonly IPageDetector? _probe;


    /// <summary>The detector the pages go through first.</summary>
    public IPageDetector Inner => _inner;

    /// <summary>The refiner this detector runs inside windows.</summary>
    public IPageDetector Refiner => _refiner;

    /// <summary>The whole-photo window finder, or null.</summary>
    public IPageDetector? Finder => _finder;

    /// <summary>The same refiner and finder behind another page detector.</summary>
    public DisplayRefiningDetector WithInner(IPageDetector inner) => new(inner, _refiner, _options, _probe, _finder) { _memo = new() };

    // What this detector found on the pages it has seen (set by WithInner: one call's readings). The display reading of a photo looks at the same pages twice when its first look is
    // read before the angle search and again inside it; the detector is deterministic, so the second look takes the first one's detections.
    private Dictionary<(int Width, int Height, ulong A, ulong B), PageDetection>? _memo;

    /// <summary>The same detectors with another window finder (null removes it).</summary>
    public DisplayRefiningDetector WithFinder(IPageDetector? finder) => new(_inner, _refiner, _options, _probe, finder);

    /// <summary>Pixels of the long side the whole photograph is scaled to for the window finder (the size it was trained at).</summary>
    public const int FinderLongSide = 512;

    /// <summary>
    /// Whether pages that may be photos of a device go through the window finder (when the engine has one) instead of the quick look and the tile scan. The finder reads the
    /// whole picture once and proposes the windows the refiner then reads; a page that passed none of the gates below never reaches it.
    /// </summary>
    internal static bool UseFinder = true;

    /// <summary>When the finder proposes no window on a page that passed the gates, the tile scan still runs (the scan that was in use before the finder existed).</summary>
    internal static bool FinderFallbackScan;

    /// <summary>
    /// For measurements, off: the quick look and the tile scan also run on pages that go through the finder, and the lines the scan finds are added where no line the finder's windows gave
    /// overlaps them. On the pool of real display photos the union read fewer readouts than the finder alone (recall 58.2 against 60.4) and added extra lines.
    /// </summary>
    internal static bool FinderUnion;

    /// <summary>
    /// Layout threshold of the window finder, used instead of the manifest's 0.5 (null keeps the manifest's). A lower threshold proposes a few more windows; on the pool of real
    /// display photos 0.3 and 0.2 gave the same recall within a point and 0.5 was the lowest. Read when an engine is given a finder.
    /// </summary>
    internal static double? FinderLayoutThreshold = 0.3;

    internal static Func<DetectorPostprocess.Options, DetectorPostprocess.Options>? FinderAdjust =>
        FinderLayoutThreshold is { } t ? o => o with { LayoutThreshold = t } : null;

    /// <summary>
    /// Growth factor of the refiner's line boxes, used instead of the refiner manifest's <c>text_expand</c> (null keeps the manifest's). A smaller factor hands the display
    /// recognizer tighter lines. Read when an engine is given a refiner.
    /// </summary>
    internal static double? RefinerTextExpand;

    internal static Func<DetectorPostprocess.Options, DetectorPostprocess.Options>? RefinerAdjust =>
        RefinerTextExpand is { } e ? o => o with { TextExpand = e } : null;

    /// <summary>Merge overlap for finder windows: two windows that overlap by this fraction of the smaller one become one.</summary>
    internal static readonly double FinderMergeOverlap = 0.5;

    public bool HasDisplayClass => _inner.HasDisplayClass;

    // ---- constants (see detector-v1.md) ----

    /// <summary>Pixels of the long side a window crop is scaled to before the refiner reads it.</summary>
    public const int CropLongSide = 512;

    /// <summary>
    /// A window (with its margin) whose longer side is at least this many pixels is also read by the refiner in four overlapping tiles, each at the refiner's input size, so that small
    /// readouts in a big window are magnified; 0 switches the tile re-read off. Lines that only the tiles find are marked <see cref="DetectedLine.TileCandidate"/> and the page reader
    /// keeps them only when the display recognizer reads them confidently and with a digit (<see cref="DisplayFallback.TileMinConfidence"/>).
    /// </summary>
    internal static double TileMinSide = 400;

    /// <summary>Side of a tile as a fraction of the window's side; tiles start at 0 and at <see cref="TileOffset"/> of the side on each axis.</summary>
    internal static readonly double TileSize = 0.6;

    /// <summary>See <see cref="TileSize"/>.</summary>
    internal static readonly double TileOffset = 0.4;

    /// <summary>A tile line whose edge lies within this many pixels of a cut the tile made (not of the window's own edge) is partial and is dropped.</summary>
    internal static readonly double TileCutReach = 3;

    /// <summary>A tile line that overlaps a line of the single read, or a larger tile line, by at least this intersection over union is the same readout.</summary>
    internal static readonly double TileSameIou = 0.5;

    /// <summary>
    /// A tile line of which at least this share of its own area lies inside a line of the single read (or inside a larger tile line) is a fragment of that readout, or a repeat of it: dropped.
    /// Such a fragment beside the readout also shortens the readout's own ink limits when the page reader cuts the line, so keeping it costs the whole line. 2 or more switches the rule off.
    /// </summary>
    internal static double TileContained = 0.5;

    /// <summary>Margin added to each side of a window before it is cropped, as a fraction of the window's width and height.</summary>
    internal static readonly double CropMargin = 0.15;

    /// <summary>Most windows refined on one page.</summary>
    internal static readonly int MaxWindows = 6;

    /// <summary>Whether windows are also derived from clusters of short lines. Off: on document pages the clusters (page numbers, short headings) changed output on most pages of every dev set.</summary>
    

    /// <summary>A line can seed a window when its width is at most this many times its height (a readout is a few characters wide).</summary>
    internal static readonly double MaxAspect = 6;

    /// <summary>A line can seed a window when its height is at least this fraction of the page's long side.</summary>
    internal static readonly double MinHeightFraction = 0.006;

    /// <summary>Lines join one cluster when the gap between their boxes is at most this many heights of the taller line.</summary>
    internal static readonly double ClusterGap = 2.0;

    /// <summary>A derived window is its cluster grown by this many line heights (median of the cluster) on every side.</summary>
    internal static readonly double Pad = 2.0;

    /// <summary>A derived window must hold at least this many seed lines.</summary>
    internal static readonly int MinSeeds = 1;

    /// <summary>A page whose detector found more lines than this gets no derived windows: it is a document, not a photo of a device.</summary>
    internal static readonly int MaxPageLines = 40;

    /// <summary>A window larger than this fraction of the page area is dropped (the whole picture is not a display).</summary>
    internal static readonly double MaxAreaFraction = 0.6;

    /// <summary>Windows that overlap by this fraction of the smaller one are merged.</summary>
    internal static readonly double MergeOverlap = 0.3;

    /// <summary>0: page lines whose centre lies in the window are dropped when the refiner found any line; 1: only page lines that overlap a refiner line are dropped.</summary>
    internal static readonly int KeepMode;

    /// <summary>Tiles of a scan level start this fraction of a tile apart.</summary>
    internal static readonly double GridStride = 0.5;

    /// <summary>The scan runs only on pages whose detector found at most this many lines.</summary>
    internal static readonly int GridMaxLines = 60;

    /// <summary>The scan also needs the page detector to have found at most this many text lines (width at least <see cref="WideAspect"/> times height) and at most this many columns (height at least that many times width): a page of running text is a document, not a photo of a device.</summary>
    internal static readonly int GridMaxWide = 2;

    /// <summary>
    /// A second, wider gate for photographs that hold a display among printed text (labels, panels, a meter face): the scan also runs on pages with up to
    /// <see cref="RelaxedMaxLines"/> lines and up to <see cref="RelaxedMaxWide"/> text lines, but then keeps only lines inside a display region that covers at least
    /// <see cref="RelaxedMinRegionArea"/> of the page. A readout on a device fills a visible part of the picture; the small regions a refiner reports
    /// on the text of a screenshot or a receipt do not.
    /// </summary>
    internal static readonly int RelaxedMaxLines = 110;

    /// <summary>See <see cref="RelaxedMaxLines"/>.</summary>
    internal static readonly int RelaxedMaxWide = 12;

    /// <summary>See <see cref="RelaxedMaxLines"/>: the least share of the page a display region needs for its lines to count on a page that passed only the wider gate.</summary>
    internal static readonly double RelaxedMinRegionArea = 0.01;

    /// <summary>A page that passed only the wider gate is not scanned when at least this share of its pixels (sampled every fourth row and column) has the page's most common gray value.</summary>
    internal static readonly double FlatPage = 0.5;

    /// <summary>The share of the sampled pixels (every fourth row and column) that have the most common gray value.</summary>
    internal static double FlatShare(ReadOnlySpan<Gray8> page, int width, int height)
    {
        Span<int> counts = stackalloc int[256];
        long total = 0;
        for (int y = 0; y < height; y += 4)
        {
            ReadOnlySpan<Gray8> row = page.Slice(y * width, width);
            for (int x = 0; x < row.Length; x += 4)
            {
                counts[row[x].V]++;
                total++;
            }
        }

        int most = 0;
        foreach (int c in counts)
        {
            most = Math.Max(most, c);
        }

        return total == 0 ? 0 : (double)most / total;
    }

    /// <summary>Pixels of the long side the whole page is scaled to for the quick look that decides whether a page that passed only the wider gate is scanned.</summary>
    internal static readonly int ProbeLongSide = 256;

    /// <summary>A page that passed only the wider gate and has at most this many lines is scanned without the quick look: it has hardly any text to be mistaken for a document, and the look can miss a display on such a page.</summary>
    internal static readonly int ProbeMinLines = 8;

    /// <summary>The quick look also sends a page to the scan when it finds at most this many text lines: a page where the look sees no text at all is a picture of an object, and a document always shows lines at that size.</summary>
    internal const int ProbeMaxEmptyLines = 0;

    /// <summary>A page with at least this many lines of which at least <see cref="UniformShare"/> have the same height (within <see cref="UniformTolerance"/> of the median) is a block of running text, not a photo of a device: it is not scanned.</summary>
    internal static readonly int UniformMinLines = 20;

    /// <summary>See <see cref="UniformMinLines"/>.</summary>
    internal static readonly double UniformShare = 0.8;

    /// <summary>See <see cref="UniformMinLines"/>: the largest relative difference from the median line height that still counts as the same height.</summary>
    internal static readonly double UniformTolerance = 0.3;

    /// <summary>Whether the page detector found a block of text lines of one size (see <see cref="UniformMinLines"/>).</summary>
    internal static bool IsTextBlock(IReadOnlyList<DetectedLine> lines)
    {
        if (lines.Count < UniformMinLines)
        {
            return false;
        }

        var heights = new double[lines.Count];
        for (int i = 0; i < heights.Length; i++)
        {
            heights[i] = lines[i].Bottom - lines[i].Top;
        }

        Array.Sort(heights);
        double median = heights[heights.Length / 2];
        int same = 0;
        foreach (double h in heights)
        {
            if (Math.Abs(h - median) <= UniformTolerance * median)
            {
                same++;
            }
        }

        return same >= UniformShare * heights.Length;
    }

    /// <summary>A scan that keeps more lines than this found text, not a device display (a photo shows a few readouts), and changes nothing.</summary>
    internal static readonly int GridMaxKept = 16;

    /// <summary>A line this many times wider than tall is a text line for <see cref="GridMaxWide"/>.</summary>
    internal static readonly double WideAspect = 8;

    /// <summary>On a page whose detector found more lines than this, the scan only adds lines (as with <see cref="GridAddOnly"/>): a page with many lines may be a document, whose own lines must stay.</summary>
    internal static readonly int ReplaceMaxLines = int.MaxValue;

    /// <summary>1: a line the scan finds is added only when no page line overlaps it by 0.3 of the smaller box, and no page line is dropped; 0: the scan's lines replace overlapping page lines.</summary>
    internal static readonly int GridAddOnly;

    /// <summary>A refiner line counts only when its centre lies in a <c>display</c> region the refiner itself reports for the crop (0 keeps every line of a window crop).</summary>
    internal static readonly int NeedRegion = 1;

    /// <summary>A refiner line counts only with at least this mean text probability.</summary>
    internal static readonly float MinScore = 0.5f;

    /// <summary>Called with each window found (page index not known here), for tracing.</summary>
    internal static Action<string>? Trace;

    public PageDetection Detect(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        if (_memo is not { } memo)
        {
            return DetectUncached(page, width, height, pixels, resizers, degree, cancellationToken);
        }

        (ulong a, ulong b) = CachingPageDetector.Hash(PixelSpans.AsBytes(page));
        var key = (width, height, a, b);
        lock (memo)
        {
            if (memo.TryGetValue(key, out PageDetection? known))
            {
                return CachingPageDetector.Copy(known);
            }
        }

        PageDetection found = DetectUncached(page, width, height, pixels, resizers, degree, cancellationToken);
        lock (memo)
        {
            memo[key] = CachingPageDetector.Copy(found);
        }

        return found;
    }

    /// <summary>
    /// Default 3; 0: off. A picture whose long side is at least this many times the finder's 512 pixel view, and in which the finder's read of the whole picture proposes no window, is read again
    /// in overlapping tiles: the finder sees the picture shrunk by that factor, so a display that covers a few percent of a camera frame is a handful of pixels there and goes unseen.
    /// A smaller picture gains nothing from tiles (they would only be enlarged).
    /// </summary>
    internal static double FinderTileMinScale = 3;

    internal static int FinderTilesAlways;

    /// <summary>Side of a finder tile as a share of the picture's side, and the step between tiles; a display up to the overlap (side minus step) wide lies whole in some tile.</summary>
    internal static double FinderTileSide = 0.45, FinderTileStep = 0.275;

    private List<DetectedRegion> FindWindowsInTiles(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        var found = new List<DetectedRegion>();
        int tw = (int)Math.Round(FinderTileSide * width), th = (int)Math.Round(FinderTileSide * height);
        foreach (double fy in new[] { 0.0, 1.0, 2.0 })
        {
            foreach (double fx in new[] { 0.0, 1.0, 2.0 })
            {
                cancellationToken.ThrowIfCancellationRequested();
                int x0 = (int)Math.Round(fx * FinderTileStep * width), y0 = (int)Math.Round(fy * FinderTileStep * height);
                CropPixels? crop = CopyCrop(page, width, height, x0, y0, x0 + tw, y0 + th, pixels);
                if (crop is null)
                {
                    continue;
                }

                try
                {
                    PageDetection d = _finder!.Detect(crop.Pixels.AsSpan(0, crop.Width * crop.Height), crop.Width, crop.Height, pixels, resizers, degree, cancellationToken);
                    foreach (DetectedRegion r in d.Regions)
                    {
                        if (r.Name == "display")
                        {
                            found.Add(r with { Left = r.Left + crop.X0, Right = r.Right + crop.X0, Top = r.Top + crop.Y0, Bottom = r.Bottom + crop.Y0 });
                        }
                    }
                }
                finally
                {
                    pixels.Return(crop.Pixels);
                }
            }
        }

        return found;
    }

    private PageDetection DetectUncached(
        ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        long clock = StageClock.Start();
        PageDetection main = _inner.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
        StageClock.Stop("det main", clock);
        int wide = main.Lines.Count(l => l.Right - l.Left >= WideAspect * (l.Bottom - l.Top));
        int tall = main.Lines.Count(l => l.Bottom - l.Top >= WideAspect * (l.Right - l.Left));
        bool strict = main.Lines.Count <= GridMaxLines && wide <= GridMaxWide && tall <= GridMaxWide;
        bool grid = _options.ScanLevels.Length > 0 && (strict || (main.Lines.Count <= RelaxedMaxLines && wide <= RelaxedMaxWide && tall <= GridMaxWide));
        if (grid && IsTextBlock(main.Lines))
        {
            grid = false;
            Trace?.Invoke("text");
        }

        if (grid && !strict && FlatShare(page, width, height) >= FlatPage)
        {
            // A rendered page (a screenshot, a scan thresholded to black and white) has one gray value over a large share of its pixels; a camera picture never does.
            grid = false;
            Trace?.Invoke("flat");
        }

        bool finder = grid && UseFinder && _finder is not null;
        List<DetectedRegion>? found0 = null;
        if (finder && FinderUnion)
        {
            // Both proposers: the finder reads the whole picture now, and the scan decision below is the one used without a finder.
            PageDetection whole = _finder!.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
            found0 = [.. whole.Regions.Where(static r => r.Name == "display")];
            if (!strict && main.Lines.Count > ProbeMinLines && _probe is not null)
            {
                PageDetection look = _probe.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
                grid = look.Regions.Any(static r => r.Name == "display") || look.Lines.Count <= ProbeMaxEmptyLines;
            }
        }
        else if (finder)
        {
            // One read of the whole picture proposes the display windows; the refiner then reads each of them, so the ten tile readings of the scan are not needed.
            long finderClock = StageClock.Start();
            PageDetection whole = _finder!.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
            StageClock.Stop("det finder", finderClock);
            found0 = [.. whole.Regions.Where(static r => r.Name == "display")];
            if (FinderTileMinScale > 0 && Math.Max(width, height) >= FinderTileMinScale * 512)
            {
                if (found0.Count == 0)
                {
                    found0 = FindWindowsInTiles(page, width, height, pixels, resizers, degree, cancellationToken);
                }
                else if (FinderTilesAlways != 0)
                {
                    found0.AddRange(FindWindowsInTiles(page, width, height, pixels, resizers, degree, cancellationToken));
                }
            }

            grid = FinderFallbackScan && found0.Count == 0;
        }
        else if (grid && !strict && main.Lines.Count > ProbeMinLines && _probe is not null)
        {
            // A quick look at the whole page at low resolution: only a page where the refiner sees a display region, or sees no text at all, is worth the full scan.
            PageDetection look = _probe.Detect(page, width, height, pixels, resizers, degree, cancellationToken);
            grid = look.Regions.Any(static r => r.Name == "display") || look.Lines.Count <= ProbeMaxEmptyLines;
        }

        List<WindowBox> windows = FindWindows(main, width, height, _options.Derive, found0);
        Trace?.Invoke(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"page\t{width}\t{height}\t{main.Lines.Count}\t{wide}\t{tall}\t{main.Regions.Count(r => r.Name == "display")}\t{(grid ? 1 : 0)}"));
        if (windows.Count == 0 && !grid)
        {
            return main;
        }

        List<DetectedLine> lines = [.. main.Lines];
        List<DetectedRegion> regions = [.. main.Regions];
        var windowLines = new List<DetectedLine>();
        // Every crop the windows need (the window itself, and four tiles of it when it is large) is read first, side by side on the threads there are: the reads do not depend on each
        // other, and the results are used below in the order the windows come in, so the output is the one a one-by-one read gives.
        var crops = new List<(int X0, int Y0, int X1, int Y1)>();
        var plan = new List<(int Main, List<TileRect>? Tiles, int FirstTile, (int X0, int Y0, int X1, int Y1) Box)>();
        foreach (WindowBox w in windows)
        {
            double mx = (w.Right - w.Left) * CropMargin, my = (w.Bottom - w.Top) * CropMargin;
            int cx0 = Math.Max(0, (int)Math.Floor(w.Left - mx)), cy0 = Math.Max(0, (int)Math.Floor(w.Top - my));
            int cx1 = Math.Min(width, (int)Math.Ceiling(w.Right + mx)), cy1 = Math.Min(height, (int)Math.Ceiling(w.Bottom + my));
            int mainIndex = crops.Count;
            crops.Add((cx0, cy0, cx1, cy1));
            List<TileRect>? tiles = null;
            int firstTile = 0;
            if (_options.TileMinSide > 0 && Math.Max(cx1 - cx0, cy1 - cy0) >= _options.TileMinSide)
            {
                tiles = TileRects(cx0, cy0, cx1, cy1);
                if (TileSkipLines <= 0)
                {
                    firstTile = crops.Count;
                    foreach (TileRect t in tiles)
                    {
                        crops.Add(((int)t.Left, (int)t.Top, (int)t.Right, (int)t.Bottom));
                    }
                }
            }

            plan.Add((mainIndex, tiles, firstTile, (cx0, cy0, cx1, cy1)));
        }

        var reads = ReadBatch(page, width, height, crops, pixels, resizers, degree, cancellationToken);
        // With TileSkipLines set, the tiles of a window are read only when the read of the whole window found fewer lines than that: a window read that already holds the readout needs no second look.
        List<DetectedLine>[]?[] lateTiles = new List<DetectedLine>[windows.Count][];
        if (TileSkipLines > 0)
        {
            var late = new List<(int X0, int Y0, int X1, int Y1)>();
            var owners = new List<(int Window, int Count)>();
            for (int wi = 0; wi < windows.Count; wi++)
            {
                if (plan[wi].Tiles is { } tr && reads[plan[wi].Main].Count < TileSkipLines)
                {
                    owners.Add((wi, tr.Count));
                    foreach (TileRect t in tr)
                    {
                        late.Add(((int)t.Left, (int)t.Top, (int)t.Right, (int)t.Bottom));
                    }
                }
            }

            var lateReads = ReadBatch(page, width, height, late, pixels, resizers, degree, cancellationToken);
            int at = 0;
            foreach ((int window, int count) in owners)
            {
                lateTiles[window] = lateReads[at..(at + count)];
                at += count;
            }
        }

        for (int wi = 0; wi < windows.Count; wi++)
        {
            WindowBox w = windows[wi];
            cancellationToken.ThrowIfCancellationRequested();
            Trace?.Invoke($"window {w.Left:F0},{w.Top:F0},{w.Right:F0},{w.Bottom:F0} derived={w.Derived}");
            List<DetectedLine> found = reads[plan[wi].Main];
            List<DetectedLine> candidates =
                plan[wi].Tiles is not { } tileRects ? []
                : TileSkipLines <= 0 ? TileCandidates(tileRects, reads, plan[wi].FirstTile, found)
                : lateTiles[wi] is { } tileReads ? TileCandidates(tileRects, tileReads, 0, found) : [];
            if (found.Count > 0)
            {
                Merge(lines, found, w);
                windowLines.AddRange(found);
                if (Trace is { } trace)
                {
                    foreach (DetectedLine f in found)
                    {
                        trace(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"wfound\t{f.Left:F0}\t{f.Top:F0}\t{f.Right:F0}\t{f.Bottom:F0}\t{f.Score:F3}"));
                    }
                }
            }

            // A tile candidate is added after the merge and never removes a page line, because the page reader may still drop it.
            foreach (DetectedLine c in candidates)
            {
                if (!lines.Any(l => Same(l, c)))
                {
                    lines.Add(c);
                    Trace?.Invoke(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"tile\t{c.Left:F0}\t{c.Top:F0}\t{c.Right:F0}\t{c.Bottom:F0}\t{c.Score:F3}"));
                }
            }

            AddWindowRegion(regions, w.Left, w.Top, w.Right, w.Bottom);
        }

        if (grid)
        {
            ScanPage(page, width, height, lines, regions, GridAddOnly != 0 || main.Lines.Count > ReplaceMaxLines, strict, windowLines, pixels, resizers, degree, cancellationToken);
        }

        return new PageDetection
        {
            Lines = lines, Regions = regions, Quarter = main.Quarter, OrientationConfidence = main.OrientationConfidence,
            Sigma = main.Sigma, Junk = main.Junk, RuleApplied = main.RuleApplied,
        };
    }

    /// <summary>Default 0: the four tiles of a large window are always read. Above 0: they are read only when the read of the whole window found fewer lines than this.</summary>
    internal static int TileSkipLines;

    /// <summary>The most window and tile crops read at the same time: each read holds a detector's activations, so this bounds the peak memory of a display photo at many threads (the remaining threads go to each read).</summary>
    internal static int CropReadsAtOnce = 2;

    // Reads every crop, side by side on the threads there are (the reads do not depend on each other); a crop that never ran still owes its array to the pool.
    private List<DetectedLine>[] ReadBatch(
        ReadOnlySpan<Gray8> page, int width, int height, List<(int X0, int Y0, int X1, int Y1)> rects, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        // The crops are copied a group at a time, as many as are read together, so a photo never holds a copy of every crop at once.
        var reads = new List<DetectedLine>[rects.Count];
        int outer = Math.Min(Math.Min(rects.Count, Math.Max(1, degree)), Math.Max(1, CropReadsAtOnce));
        for (int start = 0; start < rects.Count; start += Math.Max(1, outer))
        {
            int count = Math.Min(outer, rects.Count - start);
            var group = new CropPixels?[count];
            try
            {
                for (int i = 0; i < count; i++)
                {
                    (int x0, int y0, int x1, int y1) = rects[start + i];
                    group[i] = CopyCrop(page, width, height, x0, y0, x1, y1, pixels);
                }

                int inner = Math.Max(1, degree / count);
                int first = start;
                ParallelRun.For(
                    count, count,
                    i => reads[first + i] = group[i] is { } c ? ReadCopied(c, pixels, resizers, inner, cancellationToken).Lines : [],
                    cancellationToken);
            }
            finally
            {
                // A read that never ran (cancelled, or another read failed) still owes its array to the pool.
                foreach (CropPixels? c in group)
                {
                    if (c is { Returned: false })
                    {
                        pixels.Return(c.Pixels);
                        c.Returned = true;
                    }
                }
            }
        }

        return reads;
    }

    // The lines that only a four-tile read of the window crop [x0, x1) x [y0, y1) finds: tiles of TileSize of the side start at 0 and at TileOffset on each axis; a line that
    // ends on a cut a tile made is partial and dropped; of the rest, the single read's lines win, then the larger of two lines that are the same readout.
    private readonly record struct TileRect(double Left, double Top, double Right, double Bottom, bool OffsetX, bool OffsetY);

    private static List<TileRect> TileRects(int x0, int y0, int x1, int y1)
    {
        double w = x1 - x0, h = y1 - y0, tw = TileSize * w, th = TileSize * h;
        var rects = new List<TileRect>(4);
        foreach (double ox in new[] { 0.0, TileOffset })
        {
            foreach (double oy in new[] { 0.0, TileOffset })
            {
                double tl = x0 + Math.Round(ox * w), tt = y0 + Math.Round(oy * h);
                rects.Add(new TileRect(tl, tt, tl + Math.Round(tw), tt + Math.Round(th), ox > 0, oy > 0));
            }
        }

        return rects;
    }

    private static List<DetectedLine> TileCandidates(List<TileRect> rects, List<DetectedLine>[] reads, int first, List<DetectedLine> single)
    {
        var extra = new List<DetectedLine>();
        for (int k = 0; k < rects.Count; k++)
        {
            TileRect t = rects[k];
            foreach (DetectedLine l in reads[first + k])
            {
                bool cut = (t.OffsetX && l.Left < t.Left + TileCutReach) || (!t.OffsetX && l.Right > t.Right - TileCutReach)
                    || (t.OffsetY && l.Top < t.Top + TileCutReach) || (!t.OffsetY && l.Bottom > t.Bottom - TileCutReach);
                bool same = !cut && single.Any(s => Same(s, l));
                if (!cut && !same)
                {
                    extra.Add(l with { TileCandidate = true });
                }

                Trace?.Invoke(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"tileread\t{l.Left:F0}\t{l.Top:F0}\t{l.Right:F0}\t{l.Bottom:F0}\t{l.Score:F3}\t{(cut ? "cut" : same ? "single" : "new")}"));
            }
        }

        extra.Sort(static (a, b) => ((b.Right - b.Left) * (b.Bottom - b.Top)).CompareTo((a.Right - a.Left) * (a.Bottom - a.Top)));
        var kept = new List<DetectedLine>(extra.Count);
        foreach (DetectedLine l in extra)
        {
            if (!kept.Any(k => Same(k, l)))
            {
                kept.Add(l);
            }
        }

        return kept;
    }

    // Whether two lines are the same readout: a high intersection over union, or most of the smaller one inside the other.
    private static bool Same(DetectedLine a, DetectedLine b)
    {
        double iw = Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left), ih = Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top);
        if (iw <= 0 || ih <= 0)
        {
            return false;
        }

        double inter = iw * ih, areaA = (a.Right - a.Left) * (a.Bottom - a.Top), areaB = (b.Right - b.Left) * (b.Bottom - b.Top);
        return inter / (areaA + areaB - inter) >= TileSameIou || inter / Math.Min(areaA, areaB) >= TileContained;
    }

    private static void AddWindowRegion(List<DetectedRegion> regions, double l, double t, double r, double b)
    {
        if (!regions.Any(x => x.Name == "display" && Overlap(x.Left, x.Top, x.Right, x.Bottom, l, t, r, b) >= 0.5))
        {
            regions.Add(new DetectedRegion(-1, "display", l, t, r, b, 1f));
        }
    }

    // Reads square tiles of the page at several sizes; the refiner's lines inside the display regions it reports are kept, the strongest first,
    // and the page's own lines under them are dropped.
    private void ScanPage(
        ReadOnlySpan<Gray8> page, int width, int height, List<DetectedLine> lines, List<DetectedRegion> regions, bool addOnly, bool strict,
        List<DetectedLine> protect, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        int longSide = Math.Max(width, height);
        var found = new List<DetectedLine>();
        var shown = new List<DetectedRegion>();
        foreach (double level in _options.ScanLevels)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int side = (int)Math.Round(level * longSide);
            int tw = Math.Min(width, side), th = Math.Min(height, side);
            int stepX = Math.Max(1, (int)Math.Round(tw * GridStride)), stepY = Math.Max(1, (int)Math.Round(th * GridStride));
            for (int y = 0; ; y += stepY)
            {
                int y0 = Math.Min(y, height - th);
                for (int x = 0; ; x += stepX)
                {
                    int x0 = Math.Min(x, width - tw);
                    (List<DetectedLine> f, List<DetectedRegion> r) = ReadCrop(page, width, height, x0, y0, x0 + tw, y0 + th, pixels, resizers, degree, cancellationToken);
                    found.AddRange(f);
                    shown.AddRange(r);
                    if (x0 + tw >= width)
                    {
                        break;
                    }
                }

                if (y0 + th >= height)
                {
                    break;
                }
            }
        }

        // Strongest first; a line that overlaps a stronger one by half of the smaller area is a repeat from another tile.
        found.Sort(static (a, b) => b.Score.CompareTo(a.Score));
        var kept = new List<DetectedLine>();
        foreach (DetectedLine l in found)
        {
            if (!kept.Any(k => Overlap(l.Left, l.Top, l.Right, l.Bottom, k.Left, k.Top, k.Right, k.Bottom, smaller: true) >= 0.5))
            {
                kept.Add(l);
            }
        }

        if (Trace is { } trace)
        {
            double pageArea = (double)width * height;
            foreach (DetectedLine k in kept)
            {
                double cx = (k.Left + k.Right) / 2, cy = (k.Top + k.Bottom) / 2;
                DetectedRegion? reg = null;
                foreach (DetectedRegion r in shown)
                {
                    if (cx >= r.Left && cx <= r.Right && cy >= r.Top && cy <= r.Bottom && (reg is null || r.Score > reg.Value.Score))
                    {
                        reg = r;
                    }
                }

                int hits = lines.Count(l => Overlap(l.Left, l.Top, l.Right, l.Bottom, k.Left, k.Top, k.Right, k.Bottom, smaller: true) >= 0.3);
                trace(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"kept\t{k.Left:F0}\t{k.Top:F0}\t{k.Right:F0}\t{k.Bottom:F0}\t{k.Score:F3}\t{reg?.Score ?? 0:F3}\t{(reg is { } g ? (g.Right - g.Left) * (g.Bottom - g.Top) / pageArea : 0):F4}\t{hits}"));
            }
        }

        if (!strict)
        {
            // Printed text around the display: only a line in a region that is a visible part of the picture counts (see RelaxedMaxLines).
            double pageArea = (double)width * height;
            kept.RemoveAll(k =>
            {
                double cx = (k.Left + k.Right) / 2, cy = (k.Top + k.Bottom) / 2;
                DetectedRegion? best = null;
                foreach (DetectedRegion r in shown)
                {
                    if (cx >= r.Left && cx <= r.Right && cy >= r.Top && cy <= r.Bottom && (best is null || r.Score > best.Value.Score))
                    {
                        best = r;
                    }
                }

                return best is not { } g || (g.Right - g.Left) * (g.Bottom - g.Top) < RelaxedMinRegionArea * pageArea;
            });
        }

        if (kept.Count == 0 || kept.Count > GridMaxKept)
        {
            return;
        }

        if (protect.Count > 0)
        {
            // A readout the windows already gave is not read twice.
            kept.RemoveAll(k => protect.Any(p => Overlap(p.Left, p.Top, p.Right, p.Bottom, k.Left, k.Top, k.Right, k.Bottom, smaller: true) >= 0.3));
        }

        if (addOnly)
        {
            kept.RemoveAll(k => lines.Any(l => Overlap(l.Left, l.Top, l.Right, l.Bottom, k.Left, k.Top, k.Right, k.Bottom, smaller: true) >= 0.3));
        }
        else
        {
            lines.RemoveAll(l => kept.Any(k => Overlap(l.Left, l.Top, l.Right, l.Bottom, k.Left, k.Top, k.Right, k.Bottom) >= 0.5));
        }

        lines.AddRange(kept);
        foreach (DetectedRegion r in shown)
        {
            if (kept.Any(k => (k.Left + k.Right) / 2 >= r.Left && (k.Left + k.Right) / 2 <= r.Right && (k.Top + k.Bottom) / 2 >= r.Top && (k.Top + k.Bottom) / 2 <= r.Bottom))
            {
                AddWindowRegion(regions, r.Left, r.Top, r.Right, r.Bottom);
            }
        }
    }

    // The refiner's lines and display regions for the crop [x0, x1) x [y0, y1) of the page (clipped), in page pixels.
    private (List<DetectedLine> Lines, List<DetectedRegion> Regions) ReadCrop(
        ReadOnlySpan<Gray8> page, int width, int height, int x0, int y0, int x1, int y1, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        CropPixels? crop = CopyCrop(page, width, height, x0, y0, x1, y1, pixels);
        return crop is null ? ([], []) : ReadCopied(crop, pixels, resizers, degree, cancellationToken);
    }

    // A crop of the page copied into a pooled array (clipped to the page); null when it is too small to read.
    private sealed record CropPixels(Gray8[] Pixels, int Width, int Height, int X0, int Y0)
    {
        /// <summary>Set once the array is back in the pool.</summary>
        public bool Returned { get; set; }
    }

    private static CropPixels? CopyCrop(ReadOnlySpan<Gray8> page, int width, int height, int x0, int y0, int x1, int y1, BufferPool<Gray8> pixels)
    {
        x0 = Math.Max(0, x0);
        y0 = Math.Max(0, y0);
        x1 = Math.Min(width, x1);
        y1 = Math.Min(height, y1);
        int cw = x1 - x0, ch = y1 - y0;
        if (cw < 16 || ch < 16)
        {
            return null;
        }

        Gray8[] crop = pixels.Rent((long)cw * ch);
        for (int y = 0; y < ch; y++)
        {
            page.Slice((y0 + y) * width + x0, cw).CopyTo(crop.AsSpan(y * cw, cw));
        }

        return new CropPixels(crop, cw, ch, x0, y0);
    }

    // The refiner's lines and display regions for a copied crop, in page pixels; returns the crop's array to the pool.
    private (List<DetectedLine> Lines, List<DetectedRegion> Regions) ReadCopied(
        CropPixels cropPixels, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken)
    {
        Gray8[] crop = cropPixels.Pixels;
        int cw = cropPixels.Width, ch = cropPixels.Height, x0 = cropPixels.X0, y0 = cropPixels.Y0;
        try
        {
            long refineClock = StageClock.Start();
            PageDetection d = _refiner.Detect(crop.AsSpan(0, cw * ch), cw, ch, pixels, resizers, degree, cancellationToken);
            StageClock.Stop("det refiner crops", refineClock);
            var shown = new List<DetectedRegion>();
            foreach (DetectedRegion r in d.Regions)
            {
                if (r.Name == "display")
                {
                    shown.Add(r with { Left = r.Left + x0, Right = r.Right + x0, Top = r.Top + y0, Bottom = r.Bottom + y0 });
                }
            }

            var result = new List<DetectedLine>(d.Lines.Count);
            foreach (DetectedLine l in d.Lines)
            {
                if (l.Score < MinScore)
                {
                    Trace?.Invoke(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"weak\t{l.Left + x0:F0}\t{l.Top + y0:F0}\t{l.Right + x0:F0}\t{l.Bottom + y0:F0}\t{l.Score:F3}"));
                    continue;
                }

                double cx = (l.Left + l.Right) / 2 + x0, cy = (l.Top + l.Bottom) / 2 + y0;
                if (NeedRegion != 0 && !shown.Any(r => cx >= r.Left && cx <= r.Right && cy >= r.Top && cy <= r.Bottom))
                {
                    Trace?.Invoke(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"outside\t{l.Left + x0:F0}\t{l.Top + y0:F0}\t{l.Right + x0:F0}\t{l.Bottom + y0:F0}\t{l.Score:F3}"));
                    continue;
                }

                LineAxis? axis = l.Axis is { } a ? a with { CenterX = a.CenterX + x0, CenterY = a.CenterY + y0 } : null;
                result.Add(l with { Left = l.Left + x0, Right = l.Right + x0, Top = l.Top + y0, Bottom = l.Bottom + y0, Axis = axis, InDisplay = true });
            }

            return (result, shown);
        }
        finally
        {
            pixels.Return(crop);
            cropPixels.Returned = true;
        }
    }

    // Refiner lines win inside the window: page lines are dropped when they overlap one, or (KeepMode 0) when their centre lies in the window.
    private static void Merge(List<DetectedLine> lines, List<DetectedLine> found, WindowBox w)
    {
        lines.RemoveAll(l =>
        {
            double cx = (l.Left + l.Right) / 2, cy = (l.Top + l.Bottom) / 2;
            if (KeepMode == 0 && cx >= w.Left && cx <= w.Right && cy >= w.Top && cy <= w.Bottom)
            {
                return true;
            }

            foreach (DetectedLine f in found)
            {
                if (Overlap(l.Left, l.Top, l.Right, l.Bottom, f.Left, f.Top, f.Right, f.Bottom) >= 0.5)
                {
                    return true;
                }
            }

            return false;
        });
        lines.AddRange(found);
    }

    /// <summary>A candidate display window in page pixels.</summary>
    internal readonly record struct WindowBox(double Left, double Top, double Right, double Bottom, bool Derived);

    internal static List<WindowBox> FindWindows(PageDetection main, int width, int height, bool derive = false, IReadOnlyList<DetectedRegion>? finderRegions = null)
    {
        var windows = new List<WindowBox>();
        foreach (DetectedRegion r in main.Regions)
        {
            if (r.Name == "display" && windows.Count < 32)
            {
                windows.Add(new WindowBox(r.Left, r.Top, r.Right, r.Bottom, false));
            }
        }

        if (derive && main.Lines.Count <= MaxPageLines)
        {
            windows.AddRange(DerivedWindows(main.Lines, width, height));
        }

        bool fromFinder = finderRegions is { Count: > 0 };
        if (fromFinder)
        {
            foreach (DetectedRegion r in finderRegions!)
            {
                if (windows.Count < 32)
                {
                    windows.Add(new WindowBox(r.Left, r.Top, r.Right, r.Bottom, false));
                }
            }
        }

        double mergeOverlap = fromFinder ? FinderMergeOverlap : MergeOverlap;

        // Merge overlapping windows until none overlap.
        bool merged = true;
        while (merged)
        {
            merged = false;
            for (int i = 0; i < windows.Count && !merged; i++)
            {
                for (int j = i + 1; j < windows.Count && !merged; j++)
                {
                    WindowBox a = windows[i], b = windows[j];
                    if (Overlap(a.Left, a.Top, a.Right, a.Bottom, b.Left, b.Top, b.Right, b.Bottom, smaller: true) >= mergeOverlap)
                    {
                        windows[i] = new WindowBox(Math.Min(a.Left, b.Left), Math.Min(a.Top, b.Top), Math.Max(a.Right, b.Right), Math.Max(a.Bottom, b.Bottom), a.Derived && b.Derived);
                        windows.RemoveAt(j);
                        merged = true;
                    }
                }
            }
        }

        double pageArea = (double)width * height;
        if (!fromFinder)
        {
            // The finder has already looked at the whole picture: a display that fills most of a close-up is a window too.
            windows.RemoveAll(w => (w.Right - w.Left) * (w.Bottom - w.Top) > MaxAreaFraction * pageArea);
        }

        if (windows.Count > MaxWindows)
        {
            windows.Sort(static (a, b) => ((b.Right - b.Left) * (b.Bottom - b.Top)).CompareTo((a.Right - a.Left) * (a.Bottom - a.Top)));
            windows.RemoveRange(MaxWindows, windows.Count - MaxWindows);
        }

        return windows;
    }

    private static List<WindowBox> DerivedWindows(List<DetectedLine> lines, int width, int height)
    {
        double minHeight = MinHeightFraction * Math.Max(width, height);
        var seeds = new List<DetectedLine>();
        foreach (DetectedLine l in lines)
        {
            double h = l.Bottom - l.Top, w = l.Right - l.Left;
            if (h >= minHeight && w <= MaxAspect * h)
            {
                seeds.Add(l);
            }
        }

        var result = new List<WindowBox>();
        if (seeds.Count == 0)
        {
            return result;
        }

        int[] parent = new int[seeds.Count];
        for (int i = 0; i < parent.Length; i++)
        {
            parent[i] = i;
        }

        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }

            return x;
        }

        for (int i = 0; i < seeds.Count; i++)
        {
            for (int j = i + 1; j < seeds.Count; j++)
            {
                DetectedLine a = seeds[i], b = seeds[j];
                double gap = ClusterGap * Math.Max(a.Bottom - a.Top, b.Bottom - b.Top);
                double dx = Math.Max(0, Math.Max(a.Left, b.Left) - Math.Min(a.Right, b.Right));
                double dy = Math.Max(0, Math.Max(a.Top, b.Top) - Math.Min(a.Bottom, b.Bottom));
                if (dx <= gap && dy <= gap)
                {
                    parent[Find(i)] = Find(j);
                }
            }
        }

        var groups = new Dictionary<int, List<DetectedLine>>();
        for (int i = 0; i < seeds.Count; i++)
        {
            int root = Find(i);
            if (!groups.TryGetValue(root, out List<DetectedLine>? g))
            {
                groups[root] = g = [];
            }

            g.Add(seeds[i]);
        }

        foreach (List<DetectedLine> g in groups.Values.OrderBy(static g => g[0].Top).ThenBy(static g => g[0].Left))
        {
            if (g.Count < MinSeeds)
            {
                continue;
            }

            double l0 = double.MaxValue, t0 = double.MaxValue, r0 = double.MinValue, b0 = double.MinValue;
            var heights = new List<double>(g.Count);
            foreach (DetectedLine l in g)
            {
                l0 = Math.Min(l0, l.Left);
                t0 = Math.Min(t0, l.Top);
                r0 = Math.Max(r0, l.Right);
                b0 = Math.Max(b0, l.Bottom);
                heights.Add(l.Bottom - l.Top);
            }

            heights.Sort();
            double pad = Pad * heights[heights.Count / 2];
            result.Add(new WindowBox(Math.Max(0, l0 - pad), Math.Max(0, t0 - pad), Math.Min(width, r0 + pad), Math.Min(height, b0 + pad), true));
        }

        return result;
    }

    private static double Overlap(double al, double at, double ar, double ab, double bl, double bt, double br, double bb, bool smaller = false)
    {
        double iw = Math.Min(ar, br) - Math.Max(al, bl), ih = Math.Min(ab, bb) - Math.Max(at, bt);
        if (iw <= 0 || ih <= 0)
        {
            return 0;
        }

        double inter = iw * ih, areaA = (ar - al) * (ab - at), areaB = (br - bl) * (bb - bt);
        return smaller ? inter / Math.Min(areaA, areaB) : inter / areaA;
    }
}

/// <summary>Switches of a <see cref="DisplayRefiningDetector"/> that tests use: windows derived from clusters of short lines (off in the engine, where on document pages they changed output) and the sizes of the scan tiles.</summary>
internal sealed record DisplayRefineOptions(bool Derive = false, double[]? Levels = null, double? TileMin = null)
{
    /// <summary>The window size from which a window is also read in tiles; null takes <see cref="DisplayRefiningDetector.TileMinSide"/>.</summary>
    public double TileMinSide => TileMin ?? DisplayRefiningDetector.TileMinSide;

    /// <summary>Sizes of the square tiles of the page scan, as fractions of the page's long side (1 reads the whole page as one crop); empty switches the scan off.</summary>
    public double[] ScanLevels { get; } = Levels ?? [1.0, 0.5];
}
