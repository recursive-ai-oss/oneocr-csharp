// Reading order on pages with text in scripts written without spaces (Chinese, Japanese).
// Web pages in those scripts set running text with wide gaps inside a line (a stripped footnote mark leaves a few em of space) and lay
// short lists out in columns. Both look like the columns and tables of a Latin page and were read wrongly: the end of a line after a
// gap came after the next line, and the columns of a list were read across as the rows of a table. Pages without such text never reach
// these rules, so their reading order is unchanged.

namespace OneOcr.Layout;

internal static partial class ReadingOrder
{
    /// <summary>The pitch between the left edges of a list's columns differs from the first pitch by at most this fraction of it.</summary>
    internal const double ListPitchTolerance = 0.1;

    /// <summary>A list's items are at most this fraction of the column pitch wide (cells that fill their column are a grid of captions or a table).</summary>
    internal const double ListItemShare = 0.6;

    /// <summary>The left edges of one list column's fragments lie within this many em of each other.</summary>
    internal const double ListEdgeEm = 0.75;

    /// <summary>Each column of a list has at least this many lines.</summary>
    internal const int ListMinLines = 3;

    /// <summary>The median item width of one column of a list is at most this multiple of another column's (and the reverse).</summary>
    internal const double ListWidthRatio = 1.7;

    /// <summary>More than this fraction of the cells being numbers makes the region a table of figures, whatever its shape.</summary>
    internal const double ListMaxNumberShare = 0.3;

    /// <summary>Whether the strip holds words of a script written without spaces (Chinese, Japanese, Thai).</summary>
    private static bool IsUnspaced(OrderStrip strip)
    {
        foreach (OcrWord w in strip.Words)
        {
            // A stray mark that a recognizer for ideographs reads on a page of another script carries that recognizer's script tag; only a
            // word with a character of its own counts.
            if (w.Script is not null && Scripts.ScriptCodes.IsUnspaced(w.Script) && HasUnspacedCharacter(w.Text))
            {
                return true;
            }
        }

        return false;
    }

    private static bool HasUnspacedCharacter(string text)
    {
        foreach (System.Text.Rune r in text.EnumerateRunes())
        {
            if (Scripts.ScriptCodes.IsUnspaced(r))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether any strip of the region holds words of a script written without spaces.</summary>
    private static bool HasUnspaced(List<OrderFragment> f, IReadOnlyList<OrderStrip> strips, int[] reg)
    {
        foreach (int id in reg)
        {
            if (IsUnspaced(strips[f[id].Strip]))
            {
                return true;
            }
        }

        return false;
    }

    // The detector cuts a line of text of other scripts into two strips of one region when the line has a wide gap in it. The strips are
    // on one row, so they are one line, read left to right; kept apart, the one whose centre is a pixel higher was read first, even when it
    // lay to the right. Only strips of scripts written without spaces that do not overlap sideways with the strips already on the row.
    private static bool SplitOfRow(IReadOnlyList<OrderStrip> strips, List<int> row, int candidate)
    {
        OrderStrip c = strips[candidate];
        if (!IsUnspaced(c))
        {
            return false;
        }

        foreach (int other in row)
        {
            OrderStrip o = strips[other];
            if (o.Leaf == c.Leaf && (!IsUnspaced(o) || (c.Box.Left < o.Box.Right && o.Box.Left < c.Box.Right)))
            {
                return false;
            }
        }

        return true;
    }

    // Lines of running text: the group has a fragment at least SoftColumnWidthEm wide. The cells of a table are shorter.
    private static bool HasLongLines(List<OrderFragment> f, int[] g, double ms)
    {
        var widths = new double[g.Length];
        for (int i = 0; i < g.Length; i++)
        {
            widths[i] = (f[g[i]].X1 - f[g[i]].X0) / Math.Max(ms, 1e-6);
        }

        Array.Sort(widths);
        return widths[^1] >= LayoutParameters.SoftColumnWidthEm;
    }

    // Columns cut at a wide gap inside a line of running text. When a column holds the end of one line (or the ends of lines that are not
    // neighbours: the other column's lines in between are shorter than the gap), it is not a column: the gap is inside the paragraph, and
    // the paragraph is read line by line. A real column has its lines one under the other; a column that holds a third or more of the region lines
    // (a box beside the text, with an empty stretch in it) is a column whatever its holes.
    private static bool InlineGapColumns(List<OrderFragment> f, int[] reg, List<int[]> columns, double ms)
    {
        if (columns.Count != 2)
        {
            return false;
        }

        var all = new SortedSet<int>();
        foreach (int id in reg)
        {
            all.Add(f[id].Line);
        }

        var rank = new Dictionary<int, int>();
        foreach (int line in all)
        {
            rank[line] = rank.Count;
        }

        foreach (int[] g in columns)
        {
            int lo = int.MaxValue, hi = int.MinValue;
            var seen = new HashSet<int>();
            foreach (int id in g)
            {
                int r = rank[f[id].Line];
                seen.Add(r);
                lo = Math.Min(lo, r);
                hi = Math.Max(hi, r);
            }

            bool ragged = hi - lo + 1 != seen.Count && seen.Count * 3 <= Math.Max(9, all.Count);
            bool lone = seen.Count == 1 && all.Count > 1;
            if ((ragged || lone) && columns.Exists(other => !ReferenceEquals(other, g) && HasLongLines(f, other, ms)))
            {
                return true;
            }
        }

        return false;
    }

    // The bands of a region cut at its empty horizontal stripes. A list in columns whose rows are a little apart falls into one band per row,
    // and each row was then read across. A run of consecutive bands whose fragments start at the same left edges, and which as a whole
    // are the columns of a list (see IsColumnedList), is replaced by those columns, one after the other.
    private static List<int[]> ColumnsOfListRuns(List<OrderFragment> f, List<int[]> bands, double ms)
    {
        var result = new List<int[]>(bands.Count);
        int i = 0;
        while (i < bands.Count)
        {
            List<double>? edges = LeftEdges(f, bands[i], ms, null);
            int j = i + 1;
            if (edges is { Count: >= 2 })
            {
                double pitch = edges[1] - edges[0];
                while (j < bands.Count && LeftEdges(f, bands[j], ms, edges) is not null && bands[j].All(id => f[id].X1 - f[id].X0 <= ListItemShare * pitch))
                {
                    j++;
                }
            }

            if (j - i >= ListMinLines && edges is not null)
            {
                int[] run = [.. bands.Skip(i).Take(j - i).SelectMany(b => b)];
                if (Partition(f, run, true, LayoutParameters.ColumnGutterEm * ms) is { } columns && IsColumnedList(f, columns))
                {
                    MarkList(f, columns);
                    result.AddRange(columns);
                    i = j;
                    continue;
                }
            }

            result.Add(bands[i]);
            i++;
        }

        return result;
    }

    // The distinct left edges of a band's fragments (within ListEdgeEm of each other they are one edge). With `known` given, null unless every
    // edge of the band is one of the known ones.
    private static List<double>? LeftEdges(List<OrderFragment> f, int[] band, double ms, List<double>? known)
    {
        var xs = band.Select(id => f[id].X0).OrderBy(x => x).ToList();
        var edges = new List<double>();
        foreach (double x in xs)
        {
            if (edges.Count == 0 || x - edges[^1] > ListEdgeEm * ms)
            {
                edges.Add(x);
            }
        }

        if (known is not null)
        {
            foreach (double e in edges)
            {
                if (!known.Exists(k => Math.Abs(k - e) <= ListEdgeEm * ms))
                {
                    return null;
                }
            }
        }

        return edges;
    }

    /// <summary>The box beside the body starts at about the height of the body's first line: within this many em of it.</summary>
    internal const double InfoboxTopEm = 6;

    /// <summary>The box is at most this fraction of the width of what the two columns cover, and at least <see cref="InfoboxMinWidth"/>.</summary>
    internal const double InfoboxMaxWidth = 0.4;

    /// <summary>The narrowest the box is, as a fraction of the two columns' width.</summary>
    internal const double InfoboxMinWidth = 0.15;

    /// <summary>The box has at least this many lines, and the body at least <see cref="InfoboxBodyLines"/>.</summary>
    internal const int InfoboxMinLines = 8;

    /// <summary>The body beside the box has at least this many lines.</summary>
    internal const int InfoboxBodyLines = 5;

    // An infobox: a narrow column at the right, as long as a list of facts, that starts beside the first lines of the body. In the page's
    // source order (and in the mobile layout) such a box comes before the text it floats beside, so it is read first: the reader meets the
    // summary box and then the article. Left to right the plain cut reads the whole body and then the box, which puts it far from where
    // the page's own order has it.
    private static bool InfoboxFirst(List<OrderFragment> f, List<int[]> columns)
    {
        if (columns.Count != 2)
        {
            return false;
        }

        int[] body = columns[0], box = columns[1];
        if (DistinctLineCount(f, box) < InfoboxMinLines || DistinctLineCount(f, body) < InfoboxBodyLines)
        {
            return false;
        }

        double bodyLeft = double.MaxValue, bodyRight = double.MinValue, bodyTop = double.MaxValue, boxLeft = double.MaxValue, boxRight = double.MinValue, boxTop = double.MaxValue;
        foreach (int id in body)
        {
            bodyLeft = Math.Min(bodyLeft, f[id].X0);
            bodyRight = Math.Max(bodyRight, f[id].X1);
            bodyTop = Math.Min(bodyTop, f[id].Top);
        }

        foreach (int id in box)
        {
            boxLeft = Math.Min(boxLeft, f[id].X0);
            boxRight = Math.Max(boxRight, f[id].X1);
            boxTop = Math.Min(boxTop, f[id].Top);
        }

        double size = Median(box.Select(i => f[i].Size).ToArray());
        double span = boxRight - bodyLeft;
        double boxWidth = boxRight - boxLeft;
        if (boxWidth > InfoboxMaxWidth * span || boxWidth < InfoboxMinWidth * span || boxRight < bodyRight)
        {
            return false;
        }

        if (boxTop < bodyTop - size || boxTop > bodyTop + (InfoboxTopEm * size))
        {
            return false;
        }

        // The body is running text: its lines are longer than the box is wide.
        return Median(body.Select(i => f[i].X1 - f[i].X0).ToArray()) >= boxWidth;
    }

    private static void MarkList(List<OrderFragment> f, List<int[]> columns)
    {
        foreach (int[] g in columns)
        {
            foreach (int id in g)
            {
                f[id].InList = true;
            }
        }
    }

    // Columns of a list: the items of a Wikipedia list set in CSS columns (a cast list, a table of terms with their translations) come in
    // the page's source order, which fills the first column top to bottom and then the next. Their shape: columns with evenly spaced left
    // edges, items that are short against the pitch, similar item widths, no figures.
    private static bool IsColumnedList(List<OrderFragment> f, List<int[]> columns)
    {
        if (columns.Count < 2)
        {
            return false;
        }

        var left = new double[columns.Count];
        var width = new double[columns.Count];
        int cells = 0, numbers = 0;
        for (int c = 0; c < columns.Count; c++)
        {
            int[] g = columns[c];
            if (DistinctLineCount(f, g) < ListMinLines)
            {
                return false;
            }

            double size = Median(g.Select(i => f[i].Size).ToArray());
            left[c] = Median(g.Select(i => f[i].X0).ToArray());
            width[c] = Median(g.Select(i => f[i].X1 - f[i].X0).ToArray());
            foreach (int id in g)
            {
                if (Math.Abs(f[id].X0 - left[c]) > ListEdgeEm * size)
                {
                    return false;
                }

                cells++;
                numbers += f[id].Numeric ? 1 : 0;
            }
        }

        if (numbers > ListMaxNumberShare * cells)
        {
            return false;
        }

        double pitch = left[1] - left[0];
        if (pitch <= 0)
        {
            return false;
        }

        for (int c = 1; c < columns.Count; c++)
        {
            if (Math.Abs(left[c] - left[c - 1] - pitch) > ListPitchTolerance * pitch)
            {
                return false;
            }

            double ratio = width[c] / Math.Max(width[0], 1e-6);
            if (ratio > ListWidthRatio || ratio < 1 / ListWidthRatio)
            {
                return false;
            }
        }

        foreach (int[] g in columns)
        {
            foreach (int id in g)
            {
                if (f[id].X1 - f[id].X0 > ListItemShare * pitch)
                {
                    return false;
                }
            }
        }

        return true;
    }
}
