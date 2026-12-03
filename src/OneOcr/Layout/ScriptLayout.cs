using OneOcr.Scripts;

namespace OneOcr.Layout;

/// <summary>
/// Reading order for pages that have right-to-left or vertical lines. The ordinary analysis (<see cref="ReadingOrder"/>) reads left to right
/// and top to bottom, so these pages are put into that frame first and the result is mapped back by index:
/// <list type="bullet">
/// <item>On a page whose horizontal lines are mostly right to left, the page is mirrored left to right (a line's words, which are in
/// logical order, then run left to right, and columns come out right to left).</item>
/// <item>Vertical lines (columns read top to bottom, columns from right to left) are turned a quarter turn counter-clockwise, which makes
/// each column a line that starts at the left and puts the rightmost column at the top.</item>
/// <item>Horizontal and vertical lines of one page are analysed apart and their blocks merged by the top edge, a horizontal block first on a tie.</item>
/// </list>
/// Tables are not inferred on these pages.
/// </summary>
internal static class ScriptLayout
{
    /// <summary>
    /// Whether the page needs this treatment: it has a vertical strip, or most of its horizontal strips are right to left. A page that
    /// reads left to right with a stray right-to-left strip (grain or a mark that a recognizer of another script took for letters) is
    /// arranged in the ordinary frame, which also reads its tables.
    /// </summary>
    public static bool NeedsTransform(IReadOnlyList<OrderStrip> strips)
    {
        int horizontal = 0, rtl = 0;
        foreach (OrderStrip s in strips)
        {
            // A strip that read as nothing (the remnant of a table rule, a speck) says nothing about the page's direction.
            if (!HasText(s.Words))
            {
                continue;
            }

            if (s.Vertical)
            {
                return true;
            }

            horizontal++;
            if (IsRightToLeft(s.Words))
            {
                rtl++;
            }
        }

        return rtl * 2 > horizontal;
    }

    private static bool HasText(IReadOnlyList<OcrWord> words)
    {
        foreach (OcrWord w in words)
        {
            if (w.Text.Length > 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether the words, in logical order, form a right-to-left line: they hold more right-to-left letters than left-to-right ones.</summary>
    public static bool IsRightToLeft(IReadOnlyList<OcrWord> words)
    {
        int rtl = 0, ltr = 0;
        foreach (OcrWord w in words)
        {
            if (w.Script is null || ScriptCodes.IsRightToLeft(w.Script) || w.Script == ScriptCodes.Latin)
            {
                (int r, int l) = Count(w.Text);
                rtl += r;
                ltr += l;
            }
            else
            {
                ltr += w.Text.Length;
            }
        }

        return rtl > ltr;
    }

    private static (int Rtl, int Ltr) Count(string text)
    {
        int rtl = 0, ltr = 0;
        foreach (System.Text.Rune r in text.EnumerateRunes())
        {
            Unicode.BidiClass c = Unicode.Bidi.GetClass(r.Value);
            if (Unicode.Bidi.IsRtl(c))
            {
                rtl++;
            }
            else if (c == Unicode.BidiClass.L)
            {
                ltr++;
            }
        }

        return (rtl, ltr);
    }

    /// <summary>The blocks of a page with right-to-left or vertical lines in reading order.</summary>
    public static List<OrderBlock> Arrange(List<OrderStrip> strips, int pageWidth, CancellationToken cancellationToken)
    {
        var horizontal = new List<int>();
        var vertical = new List<int>();
        int rtlStrips = 0;
        for (int i = 0; i < strips.Count; i++)
        {
            if (strips[i].Vertical)
            {
                vertical.Add(i);
            }
            else
            {
                horizontal.Add(i);
                if (IsRightToLeft(strips[i].Words))
                {
                    rtlStrips++;
                }
            }
        }

        bool mirror = rtlStrips * 2 > horizontal.Count;
        List<OrderBlock> a = ArrangeSubset(strips, horizontal, mirror ? Mirror(pageWidth) : null, cancellationToken);
        List<OrderBlock> b = ArrangeSubset(strips, vertical, Turn(pageWidth), cancellationToken);
        if (b.Count == 0)
        {
            return a;
        }

        if (a.Count == 0)
        {
            return b;
        }

        var merged = new List<OrderBlock>(a.Count + b.Count);
        int ia = 0, ib = 0;
        while (ia < a.Count || ib < b.Count)
        {
            bool takeA = ib >= b.Count || (ia < a.Count && Top(a[ia], strips) <= Top(b[ib], strips));
            merged.Add(takeA ? a[ia++] : b[ib++]);
        }

        return merged;
    }

    private static double Top(OrderBlock block, List<OrderStrip> strips)
    {
        double top = double.MaxValue;
        foreach (OrderLine line in block.Lines)
        {
            foreach (OrderFragment f in line.Fragments)
            {
                for (int k = 0; k < f.WordCount; k++)
                {
                    top = Math.Min(top, strips[f.Strip].Words[f.WordStart + k].Box.Top);
                }
            }
        }

        return top;
    }

    private static Func<OcrBox, OcrBox> Mirror(int width) => b => new OcrBox(width - b.Right, b.Top, width - b.Left, b.Bottom);

    // A quarter turn counter-clockwise: x' = y, y' = width - x.
    private static Func<OcrBox, OcrBox> Turn(int width) => b => new OcrBox(b.Top, width - b.Right, b.Bottom, width - b.Left);

    private static List<OrderBlock> ArrangeSubset(List<OrderStrip> all, List<int> indices, Func<OcrBox, OcrBox>? map, CancellationToken cancellationToken)
    {
        if (indices.Count == 0)
        {
            return [];
        }

        var view = new List<OrderStrip>(indices.Count);
        foreach (int i in indices)
        {
            OrderStrip s = all[i];
            if (map is null)
            {
                view.Add(s);
                continue;
            }

            var words = new List<OcrWord>(s.Words.Count);
            foreach (OcrWord w in s.Words)
            {
                words.Add(w with { Box = map(w.Box) });
            }

            view.Add(new OrderStrip { Leaf = s.Leaf, Box = map(s.Box), Size = s.Size, Words = words, Vertical = s.Vertical, NonLatin = s.NonLatin });
        }

        List<OrderBlock> blocks = ReadingOrder.Arrange(view, cancellationToken);
        foreach (OrderBlock block in blocks)
        {
            foreach (OrderLine line in block.Lines)
            {
                foreach (OrderFragment f in line.Fragments)
                {
                    f.Strip = indices[f.Strip];
                }
            }
        }

        return blocks;
    }
}
