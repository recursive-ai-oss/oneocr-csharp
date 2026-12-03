using OneOcr.Detection;

namespace OneOcr.Layout;

/// <summary>
/// Finds columns of vertical text among the lines the detector found, and puts back together what the text map cut apart in scripts that are
/// written without spaces (docs/spec/detector-v1.md, "Columns of vertical text" and "Lines of unspaced scripts"). It looks only at the
/// detected boxes and the ink inside them, so it does not depend on how the map was trained: a map that marks every column as one region
/// gives columns directly, a map that breaks a column or a line at the gaps between characters or joins two columns is repaired.
/// </summary>
/// <remarks>
/// The reader runs this only when an installed recognizer reads a script other than Latin, Greek and Cyrillic, so pages read with the
/// bundled recognizer alone are decided exactly as before.
/// </remarks>
internal static class ColumnFinder
{
    /// <summary>A column of vertical text is at least this many times as tall as it is wide (the ink inside the detected box).</summary>
    internal static double ColumnAspect = 2.5;

    /// <summary>
    /// A column's rows of ink, taken as runs of rows with ink in them (blank stretches of up to a tenth of the column's width do not end a
    /// run), are on average at least this share of the column's width long. Characters set vertically are about as tall as the column is
    /// wide; the lines of a narrow column of horizontal text are much flatter.
    /// </summary>
    internal static double RunShare = 0.45;

    /// <summary>At least this share of a column's rows hold ink: characters set one after another leave only small gaps, while the lines of a page of horizontal text, seen through a one-character-wide window, leave a line gap as wide as the line.</summary>
    internal static double Coverage = 0.75;

    /// <summary>The gap between two bands of ink that are columns of a vertical page is at least this share of the narrower band (<see cref="PageIsVertical"/>): the pieces of a horizontal page seen character by character sit closer.</summary>
    internal static double ColumnGap = 0.25;

    /// <summary>A single column on a page needs this aspect to count without a second one beside it.</summary>
    internal static double LoneColumnAspect = 4.0;

    /// <summary>The widths, in typical column widths, between which a very tall box that fails the column test still counts as a column when two others are found on the page.</summary>
    internal static (double Low, double High) WeakColumnWidth = (0.6, 1.6);

    /// <summary>A fragment joins a column when their widths overlap by at least this share of the narrower.</summary>
    internal static double FragmentOverlap = 0.6;

    /// <summary>A fragment joins a column when the stretch between them is at most this many times the narrower one's width.</summary>
    internal static double FragmentGap = 1.2;

    /// <summary>A fragment is at most this many times as wide as a typical column.</summary>
    internal static double FragmentWidth = 1.3;

    /// <summary>A group of fragments wider than this many typical columns is cut where the ink between the columns is empty.</summary>
    internal static double MergedWidth = 1.7;

    /// <summary>Two boxes on one text row join into a line when the gap is at most this share of the shorter one's height.</summary>
    internal static double JoinGap = 0.5;

    /// <summary>... and they share at least this share of the shorter one's height ...</summary>
    internal static double JoinRow = 0.7;

    /// <summary>... and the shorter is at least this share of the taller (a heading beside body text stays apart).</summary>
    internal static double JoinHeight = 0.7;

    /// <summary>... at least one of them is at most this many times as wide as it is tall (a piece of a few characters, not a line) ...</summary>
    internal static double JoinFragment = 4.0;

    /// <summary>... their vertical centres differ by at most this share of the shorter one's height ...</summary>
    internal static double JoinLevel = 0.25;

    /// <summary>... and the united box is at most this many times as tall as the taller.</summary>
    internal static double JoinGrowth = 1.3;

    /// <summary>Most boxes the fragment search compares pairwise; a page with more is left as it is.</summary>
    private const int MaxFragments = 4096;

    private static bool IsInk(byte v, int threshold, bool inkIsBright) => inkIsBright ? v > threshold : v <= threshold;

    /// <summary>
    /// Marks the detected lines that are columns of vertical text, joins pieces of one column, cuts columns the map joined, and joins pieces of
    /// one horizontal line that sit closer than the gap of a word. Lines that need no change are returned as they are.
    /// </summary>
    /// <param name="lines">The detected lines.</param>
    /// <param name="page">The 8-bit gray page the lines refer to.</param>
    /// <param name="width">Page width.</param>
    /// <param name="height">Page height.</param>
    /// <param name="threshold">The page's binarization level; negative when the page has no contrast.</param>
    /// <param name="inkIsBright">Whether ink is brighter than the level.</param>
    /// <returns>The lines, with columns marked <see cref="DetectedLine.Vertical"/>.</returns>
    public static List<DetectedLine> Apply(List<DetectedLine> lines, ReadOnlySpan<byte> page, int width, int height, int threshold, bool inkIsBright)
    {
        int n = lines.Count;
        if (threshold < 0 || n == 0)
        {
            return lines;
        }

        List<DetectedLine> afterColumns = FindColumns(lines, page, width, height, threshold, inkIsBright);
        return JoinRows(afterColumns, page, width, height, threshold, inkIsBright);
    }

    /// <summary>
    /// Whether the page is set in columns of vertical text: at least two narrow bands of ink, each a column by the test of <see cref="Apply"/>,
    /// that together hold most of the page's ink. A page of horizontal text, even one with narrow columns, fails it.
    /// </summary>
    public static bool PageIsVertical(ReadOnlySpan<byte> page, int width, int height, int threshold, bool inkIsBright)
    {
        if (threshold < 0 || width < 16 || height < 16)
        {
            return false;
        }

        var counts = new int[width];
        long total = 0;
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> row = page.Slice(y * width, width);
            for (int x = 0; x < width; x++)
            {
                if (IsInk(row[x], threshold, inkIsBright))
                {
                    counts[x]++;
                    total++;
                }
            }
        }

        if (total == 0)
        {
            return false;
        }

        int gap = Math.Max(3, width / 200);
        long columnInk = 0;
        int columns = 0, previousEnd = -1, previousWidth = 0;
        for (int x = 0; x < width;)
        {
            if (counts[x] == 0)
            {
                x++;
                continue;
            }

            int start = x, end = x, blank = 0;
            long mass = 0;
            for (; x < width && blank <= gap; x++)
            {
                if (counts[x] == 0)
                {
                    blank++;
                    continue;
                }

                blank = 0;
                end = x;
                mass += counts[x];
            }

            int bandWidth = end - start + 1;
            int before = previousEnd, beforeWidth = previousWidth;
            previousEnd = end;
            previousWidth = bandWidth;
            if (bandWidth < 6 || bandWidth > width / 4)
            {
                continue;
            }

            // A band right beside another, closer than a column gap, is a piece of a character row, not a column.
            if (before >= 0 && start - before - 1 < ColumnGap * Math.Min(bandWidth, beforeWidth))
            {
                continue;
            }

            if (InkBox(page, width, height, start, end + 1, 0, height, threshold, inkIsBright) is { } box && IsColumn(page, width, box, threshold, inkIsBright))
            {
                columns++;
                columnInk += mass;
            }
        }

        return columns >= 2 && columnInk * 10 >= total * 6;
    }

    // The ink inside the box [x0, x1) x [y0, y1) as a tight box (inclusive corners), or null when there is none.
    private static (int X0, int Y0, int X1, int Y1)? InkBox(ReadOnlySpan<byte> page, int width, int height, int x0, int x1, int y0, int y1, int threshold, bool inkIsBright)
    {
        x0 = Math.Clamp(x0, 0, width);
        x1 = Math.Clamp(x1, 0, width);
        y0 = Math.Clamp(y0, 0, height);
        y1 = Math.Clamp(y1, 0, height);
        int minX = int.MaxValue, maxX = -1, minY = int.MaxValue, maxY = -1;
        for (int y = y0; y < y1; y++)
        {
            ReadOnlySpan<byte> row = page.Slice(y * width, width);
            for (int x = x0; x < x1; x++)
            {
                if (IsInk(row[x], threshold, inkIsBright))
                {
                    minX = Math.Min(minX, x);
                    maxX = Math.Max(maxX, x);
                    minY = Math.Min(minY, y);
                    maxY = Math.Max(maxY, y);
                }
            }
        }

        return maxX < 0 ? null : (minX, minY, maxX, maxY);
    }

    // Whether the ink box is a column of vertical text: tall for its width, and made of runs of rows about as long as the column is wide.
    private static bool IsColumn(ReadOnlySpan<byte> page, int width, (int X0, int Y0, int X1, int Y1) box, int threshold, bool inkIsBright)
    {
        int w = box.X1 - box.X0 + 1, h = box.Y1 - box.Y0 + 1;
        if (h < ColumnAspect * w)
        {
            return false;
        }

        int tolerance = Math.Max(1, w / 10);
        int runs = 0, inRun = 0, blank = 0, covered = 0;
        long runRows = 0;
        for (int y = box.Y0; y <= box.Y1; y++)
        {
            ReadOnlySpan<byte> row = page.Slice((y * width) + box.X0, w);
            bool any = false;
            foreach (byte v in row)
            {
                if (IsInk(v, threshold, inkIsBright))
                {
                    any = true;
                    break;
                }
            }

            if (any)
            {
                inRun += blank > 0 && inRun > 0 && blank <= tolerance ? blank + 1 : 1;
                blank = 0;
                covered++;
            }
            else if (inRun > 0)
            {
                blank++;
                if (blank > tolerance)
                {
                    runs++;
                    runRows += inRun;
                    inRun = 0;
                    blank = 0;
                }
            }
        }

        if (inRun > 0)
        {
            runs++;
            runRows += inRun;
        }

        return runs > 0 && covered >= Coverage * h && (double)runRows / runs >= RunShare * w;
    }

    private static List<DetectedLine> FindColumns(List<DetectedLine> lines, ReadOnlySpan<byte> page, int width, int height, int threshold, bool inkIsBright)
    {
        int n = lines.Count;
        var seed = new bool[n];
        var aspect = new double[n];
        var weak = new List<int>();
        int seeds = 0;
        double bestAspect = 0;
        for (int i = 0; i < n; i++)
        {
            DetectedLine l = lines[i];
            double w = l.Right - l.Left, h = l.Bottom - l.Top;
            if (l.MinConfidence > 0 || l.Vertical || h < 1.5 * w)
            {
                continue;
            }

            if (InkBox(page, width, height, (int)Math.Floor(l.Left), (int)Math.Ceiling(l.Right), (int)Math.Floor(l.Top), (int)Math.Ceiling(l.Bottom), threshold, inkIsBright) is { } box)
            {
                if (IsColumn(page, width, box, threshold, inkIsBright))
                {
                    seed[i] = true;
                    seeds++;
                    aspect[i] = (double)(box.Y1 - box.Y0 + 1) / (box.X1 - box.X0 + 1);
                    bestAspect = Math.Max(bestAspect, aspect[i]);
                }
                else if (h >= LoneColumnAspect * w)
                {
                    // A narrow, very tall box that fails the run test: a column whose characters are mostly small marks or sideways Latin.
                    // It is judged against the columns found beside it below.
                    weak.Add(i);
                }
            }
        }

        if (seeds == 0 || (seeds == 1 && bestAspect < LoneColumnAspect))
        {
            return lines;
        }

        var seedWidths = new List<double>(seeds);
        for (int i = 0; i < n; i++)
        {
            if (seed[i])
            {
                seedWidths.Add(lines[i].Right - lines[i].Left);
            }
        }

        seedWidths.Sort();
        double typical = seedWidths[seedWidths.Count / 2];

        // With at least two columns on the page, a very tall box about as wide as they are is a column too, whatever its characters are.
        if (seeds >= 2)
        {
            foreach (int i in weak)
            {
                double w = lines[i].Right - lines[i].Left;
                if (w >= WeakColumnWidth.Low * typical && w <= WeakColumnWidth.High * typical)
                {
                    seed[i] = true;
                }
            }
        }

        // Candidates: the seeds and every other ordinary line that is not clearly horizontal and not wider than a column.
        var members = new List<int>();
        for (int i = 0; i < n; i++)
        {
            DetectedLine l = lines[i];
            double w = l.Right - l.Left, h = l.Bottom - l.Top;
            if (seed[i] || (l.MinConfidence <= 0 && !l.Vertical && w <= FragmentWidth * typical && w < 2 * h))
            {
                members.Add(i);
            }
        }

        if (members.Count > MaxFragments)
        {
            return lines;
        }

        var parent = new int[n];
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
        }

        int Find(int a)
        {
            while (parent[a] != a)
            {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }

            return a;
        }

        members.Sort((a, b) => lines[a].Top != lines[b].Top ? lines[a].Top.CompareTo(lines[b].Top) : a.CompareTo(b));
        for (int p = 0; p < members.Count; p++)
        {
            DetectedLine a = lines[members[p]];
            double aw = a.Right - a.Left;
            for (int q = p + 1; q < members.Count; q++)
            {
                DetectedLine b = lines[members[q]];
                double bw = b.Right - b.Left, narrower = Math.Min(aw, bw);
                // Sorted by top, so once a box starts further below than the gap allows, so does every later one.
                if (b.Top - a.Bottom > FragmentGap * Math.Max(typical, narrower))
                {
                    break;
                }

                double shared = Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left);
                double gap = Math.Max(0, Math.Max(a.Top, b.Top) - Math.Min(a.Bottom, b.Bottom));
                if (shared >= FragmentOverlap * narrower && gap <= FragmentGap * narrower)
                {
                    int ra = Find(members[p]), rb = Find(members[q]);
                    if (ra != rb)
                    {
                        parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
                    }
                }
            }
        }

        // A group is a column group when it holds a seed, or when its united boxes are a column by the same test (every piece of a column the
        // map cut into short pieces can be too short to pass it alone). Its boxes are united.
        var groupHasSeed = new bool[n];
        var groupSize = new int[n];
        var groupBox = new (double L, double T, double R, double B)[n];
        foreach (int i in members)
        {
            int root = Find(i);
            DetectedLine l = lines[i];
            groupBox[root] = groupSize[root] == 0
                ? (l.Left, l.Top, l.Right, l.Bottom)
                : (Math.Min(groupBox[root].L, l.Left), Math.Min(groupBox[root].T, l.Top), Math.Max(groupBox[root].R, l.Right), Math.Max(groupBox[root].B, l.Bottom));
            groupSize[root]++;
            if (seed[i])
            {
                groupHasSeed[root] = true;
            }
        }

        foreach (int i in members)
        {
            int root = Find(i);
            if (root == i && !groupHasSeed[root] && groupSize[root] >= 2
                && InkBox(page, width, height, (int)Math.Floor(groupBox[root].L), (int)Math.Ceiling(groupBox[root].R), (int)Math.Floor(groupBox[root].T), (int)Math.Ceiling(groupBox[root].B), threshold, inkIsBright) is { } joined
                && IsColumn(page, width, joined, threshold, inkIsBright))
            {
                groupHasSeed[root] = true;
            }
        }

        var boxes = new Dictionary<int, (double L, double T, double R, double B, float Score, int Count)>();
        foreach (int i in members)
        {
            int root = Find(i);
            if (!groupHasSeed[root])
            {
                continue;
            }

            DetectedLine l = lines[i];
            boxes[root] = boxes.TryGetValue(root, out var g)
                ? (Math.Min(g.L, l.Left), Math.Min(g.T, l.Top), Math.Max(g.R, l.Right), Math.Max(g.B, l.Bottom), Math.Max(g.Score, l.Score), g.Count + 1)
                : (l.Left, l.Top, l.Right, l.Bottom, l.Score, 1);
        }

        // Typical column width over the groups, to know which are two columns the map joined.
        var groupWidths = new List<double>(boxes.Count);
        foreach (var g in boxes.Values)
        {
            groupWidths.Add(g.R - g.L);
        }

        groupWidths.Sort();
        // The lower quartile: columns the map joined are wider than the rest, and several joins must not make a join look usual.
        double reference = groupWidths[groupWidths.Count / 4];

        var result = new List<DetectedLine>(n);
        var emitted = new HashSet<int>();
        var isMember = new bool[n];
        foreach (int i in members)
        {
            isMember[i] = true;
        }

        for (int i = 0; i < n; i++)
        {
            int root = isMember[i] ? Find(i) : -1;
            if (root < 0 || !boxes.TryGetValue(root, out var g))
            {
                result.Add(lines[i]);
                continue;
            }

            if (!emitted.Add(root))
            {
                continue;
            }

            foreach ((double l, double r) in SplitJoined(page, width, height, g.L, g.T, g.R, g.B, reference, threshold, inkIsBright))
            {
                result.Add(new DetectedLine(l, g.T, r, g.B, g.Score, null, 0, false, true));
            }
        }

        return result;
    }

    // The x ranges of the columns in a group's box: the box itself, or, when it is much wider than a column, the pieces between empty
    // stretches of ink.
    private static List<(double L, double R)> SplitJoined(ReadOnlySpan<byte> page, int width, int height, double left, double top, double right, double bottom, double reference, int threshold, bool inkIsBright)
    {
        var single = new List<(double, double)>(1) { (left, right) };
        if (right - left < MergedWidth * reference)
        {
            return single;
        }

        int x0 = Math.Clamp((int)Math.Floor(left), 0, width), x1 = Math.Clamp((int)Math.Ceiling(right), 0, width);
        int y0 = Math.Clamp((int)Math.Floor(top), 0, height), y1 = Math.Clamp((int)Math.Ceiling(bottom), 0, height);
        if (x1 - x0 < 4 || y1 <= y0)
        {
            return single;
        }

        var counts = new int[x1 - x0];
        for (int y = y0; y < y1; y++)
        {
            ReadOnlySpan<byte> row = page.Slice(y * width, width);
            for (int x = x0; x < x1; x++)
            {
                if (IsInk(row[x], threshold, inkIsBright))
                {
                    counts[x - x0]++;
                }
            }
        }

        var pieces = new List<(int S, int E)>();
        var work = new Stack<(int S, int E)>();
        work.Push((0, counts.Length - 1));
        int least = Math.Max(2, (int)(0.4 * reference));
        while (work.Count > 0)
        {
            (int s, int e) = work.Pop();
            int cut = e - s + 1 >= MergedWidth * reference ? DetectorLines.Valley(counts, s, e, least) : -1;
            if (cut < 0)
            {
                pieces.Add((s, e));
                continue;
            }

            // The cut belongs to neither side; blank stretches next to it go too.
            int e1 = cut - 1, s2 = cut + 1;
            while (e1 > s && counts[e1] == 0)
            {
                e1--;
            }

            while (s2 < e && counts[s2] == 0)
            {
                s2++;
            }

            work.Push((s2, e));
            work.Push((s, e1));
        }

        if (pieces.Count < 2)
        {
            return single;
        }

        pieces.Sort((a, b) => a.S.CompareTo(b.S));
        var result = new List<(double, double)>(pieces.Count);
        foreach ((int s, int e) in pieces)
        {
            // Each piece keeps the ink it holds, widened like the detector's own boxes would be on both sides by a quarter column.
            int a = s, b = e;
            while (a < b && counts[a] == 0)
            {
                a++;
            }

            while (b > a && counts[b] == 0)
            {
                b--;
            }

            double grow = 0.25 * reference;
            result.Add((Math.Max(left, x0 + a - grow), Math.Min(right, x0 + b + 1 + grow)));
        }

        return result;
    }

    /// <summary>The ink of two pieces of one line is at most this share of the ink height apart.</summary>
    internal static double JoinInkGap = 0.35;

    private static bool InkClose(DetectedLine a, DetectedLine b, ReadOnlySpan<byte> page, int width, int height, int threshold, bool inkIsBright)
    {
        (int X0, int Y0, int X1, int Y1)? ia = InkBox(page, width, height, (int)Math.Floor(a.Left), (int)Math.Ceiling(a.Right), (int)Math.Floor(a.Top), (int)Math.Ceiling(a.Bottom), threshold, inkIsBright);
        (int X0, int Y0, int X1, int Y1)? ib = InkBox(page, width, height, (int)Math.Floor(b.Left), (int)Math.Ceiling(b.Right), (int)Math.Floor(b.Top), (int)Math.Ceiling(b.Bottom), threshold, inkIsBright);
        if (ia is not { } x || ib is not { } y)
        {
            return false;
        }

        int gap = Math.Max(x.X0, y.X0) - Math.Min(x.X1, y.X1) - 1;
        int inkHeight = Math.Min(x.Y1 - x.Y0, y.Y1 - y.Y0) + 1;
        return gap <= JoinInkGap * inkHeight;
    }

    // Boxes of one horizontal line that the map broke at the gaps between characters: on one text row, of about one height, closer than a
    // word gap. Chains of them are united.
    private static List<DetectedLine> JoinRows(List<DetectedLine> lines, ReadOnlySpan<byte> page, int width, int height, int threshold, bool inkIsBright)
    {
        int n = lines.Count;
        var order = new List<int>(n);
        double tallest = 0;
        for (int i = 0; i < n; i++)
        {
            DetectedLine l = lines[i];
            if (l.MinConfidence <= 0 && !l.Vertical)
            {
                order.Add(i);
                tallest = Math.Max(tallest, l.Bottom - l.Top);
            }
        }

        if (order.Count < 2 || order.Count > MaxFragments)
        {
            return lines;
        }

        order.Sort((a, b) => lines[a].Left != lines[b].Left ? lines[a].Left.CompareTo(lines[b].Left) : a.CompareTo(b));
        var parent = new int[n];
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
        }

        int Find(int a)
        {
            while (parent[a] != a)
            {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }

            return a;
        }

        bool any = false;
        for (int p = 0; p < order.Count; p++)
        {
            DetectedLine a = lines[order[p]];
            double ah = a.Bottom - a.Top;
            for (int q = p + 1; q < order.Count; q++)
            {
                DetectedLine b = lines[order[q]];
                // Sorted by left, so once a box starts further right than a gap allows, so does every later one.
                if (b.Left - a.Right > JoinGap * tallest)
                {
                    break;
                }

                double bh = b.Bottom - b.Top, shorter = Math.Min(ah, bh), taller = Math.Max(ah, bh);
                double rows = Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top);
                double gap = Math.Max(a.Left, b.Left) - Math.Min(a.Right, b.Right);
                // Pieces of one line sit level and unite into a box about as tall as themselves; the boxes of two neighbouring lines that
                // lean over the page overlap in rows but are staggered, and unite into a taller box.
                double centres = Math.Abs(((a.Top + a.Bottom) / 2) - ((b.Top + b.Bottom) / 2));
                double unitedHeight = Math.Max(a.Bottom, b.Bottom) - Math.Min(a.Top, b.Top);
                // Only a piece that is no longer than a few characters is a fragment; two whole lines side by side (columns, cells) are not.
                double shortestWidth = Math.Min(a.Right - a.Left, b.Right - b.Left);
                if (shortestWidth <= JoinFragment * shorter && rows >= JoinRow * shorter && shorter >= JoinHeight * taller && gap <= JoinGap * shorter && centres <= JoinLevel * shorter && unitedHeight <= JoinGrowth * taller)
                {
                    // The boxes are grown past the ink, so the gap between them says little: the ink of the two pieces must itself be
                    // close, as the characters of one line are.
                    if (!InkClose(lines[order[p]], lines[order[q]], page, width, height, threshold, inkIsBright))
                    {
                        continue;
                    }

                    int ra = Find(order[p]), rb = Find(order[q]);
                    if (ra != rb)
                    {
                        parent[Math.Max(ra, rb)] = Math.Min(ra, rb);
                        any = true;
                    }
                }
            }
        }

        if (!any)
        {
            return lines;
        }

        var united = new Dictionary<int, (double L, double T, double R, double B, float Score, int Count)>();
        foreach (int i in order)
        {
            int root = Find(i);
            DetectedLine l = lines[i];
            united[root] = united.TryGetValue(root, out var g)
                ? (Math.Min(g.L, l.Left), Math.Min(g.T, l.Top), Math.Max(g.R, l.Right), Math.Max(g.B, l.Bottom), Math.Max(g.Score, l.Score), g.Count + 1)
                : (l.Left, l.Top, l.Right, l.Bottom, l.Score, 1);
        }

        var result = new List<DetectedLine>(n);
        var isHorizontal = new HashSet<int>(order);
        for (int i = 0; i < n; i++)
        {
            if (!isHorizontal.Contains(i))
            {
                result.Add(lines[i]);
                continue;
            }

            int root = Find(i);
            var g = united[root];
            if (g.Count == 1)
            {
                result.Add(lines[i]);
            }
            else if (root == i)
            {
                result.Add(new DetectedLine(g.L, g.T, g.R, g.B, g.Score));
            }
        }

        return result;
    }
}
