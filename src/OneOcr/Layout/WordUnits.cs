using System.Text;
using OneOcr.Scripts;

namespace OneOcr.Layout;

/// <summary>
/// Puts the words of lines in scripts written without spaces together. The page stage works on short pieces of such a line (the noise rules, the
/// cells of a line and the columns of a page were all set on them), and each recognized piece says whether a word break lies before it
/// (<c>OcrWord.ContinuesPrevious</c>); once the page is read, the pieces with no break between them become one word: a run of characters between
/// gaps wider than 0.6 em, as <c>docs/spec/oneocr-page-v1.md</c> says. Text, boxes, characters, confidences and the indices that tables and key-value
/// pairs hold are carried over.
/// </summary>
internal static class WordUnits
{
    /// <summary>The page with its pieces put together; the page itself when it has nothing to join.</summary>
    public static OcrPage Group(OcrPage page)
    {
        bool any = false;
        foreach (OcrBlock b in page.Blocks)
        {
            foreach (OcrLine l in b.Lines)
            {
                for (int k = 1; k < l.Words.Count && !any; k++)
                {
                    any = l.Words[k].ContinuesPrevious;
                }
            }
        }

        if (!any)
        {
            return page;
        }

        var flat = new List<int>();
        var blocks = new List<OcrBlock>(page.Blocks.Count);
        int newBase = 0;
        foreach (OcrBlock b in page.Blocks)
        {
            var lines = new List<OcrLine>(b.Lines.Count);
            foreach (OcrLine l in b.Lines)
            {
                OcrLine grouped = GroupLine(l, out int[] oldToNew);
                foreach (int n in oldToNew)
                {
                    flat.Add(newBase + n);
                }

                newBase += grouped.Words.Count;
                lines.Add(grouped);
            }

            blocks.Add(b with { Lines = lines });
        }

        var tables = new List<OcrTable>(page.Tables.Count);
        foreach (OcrTable t in page.Tables)
        {
            var cells = new List<OcrTableCell>(t.Cells.Count);
            foreach (OcrTableCell c in t.Cells)
            {
                cells.Add(c with { WordIndices = Remap(c.WordIndices, flat) });
            }

            tables.Add(t with { Cells = cells });
        }

        var keyValues = new List<OcrKeyValue>(page.KeyValues.Count);
        foreach (OcrKeyValue kv in page.KeyValues)
        {
            keyValues.Add(kv with { KeyWordIndices = Remap(kv.KeyWordIndices, flat), ValueWordIndices = Remap(kv.ValueWordIndices, flat) });
        }

        return new OcrPage(
            page.Index, page.Width, page.Height, page.UnitsPerInch, blocks, page.Regions, tables, keyValues, page.Diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
    }

    private static List<int> Remap(IReadOnlyList<int> indices, List<int> flat)
    {
        var result = new List<int>(indices.Count);
        foreach (int i in indices)
        {
            int n = (uint)i < (uint)flat.Count ? flat[i] : i;
            if (result.Count == 0 || result[^1] != n)
            {
                result.Add(n);
            }
        }

        return result;
    }

    private static OcrLine GroupLine(OcrLine line, out int[] oldToNew)
    {
        oldToNew = new int[line.Words.Count];
        bool any = false;
        for (int k = 1; k < line.Words.Count && !any; k++)
        {
            any = line.Words[k].ContinuesPrevious;
        }

        if (!any || line.IsRightToLeft)
        {
            for (int k = 0; k < oldToNew.Length; k++)
            {
                oldToNew[k] = k;
            }

            return line;
        }

        var words = new List<OcrWord>(line.Words.Count);
        var cells = new List<int>(line.Cells.Count);
        int cell = 0;
        for (int k = 0; k < line.Words.Count; k++)
        {
            bool newCell = false;
            while (cell < line.Cells.Count && line.Cells[cell] <= k)
            {
                newCell |= line.Cells[cell] == k;
                cell++;
            }

            OcrWord w = line.Words[k];
            if (k > 0 && !newCell && w.ContinuesPrevious)
            {
                words[^1] = Merge(words[^1], w);
            }
            else
            {
                words.Add(w with { ContinuesPrevious = false });
                if (newCell)
                {
                    cells.Add(words.Count - 1);
                }
            }

            oldToNew[k] = words.Count - 1;
        }

        var text = new StringBuilder();
        var starts = new HashSet<int>(cells);
        for (int i = 0; i < words.Count; i++)
        {
            if (i > 0)
            {
                text.Append(starts.Contains(i) ? '\t' : ' ');
            }

            text.Append(words[i].Text);
        }

        return line with { Words = words, Cells = cells, Text = text.ToString() };
    }

    private static OcrWord Merge(OcrWord a, OcrWord b)
    {
        string text = a.Text + b.Text;
        int la = a.Text.Length, lb = b.Text.Length;
        float confidence = ((a.Confidence * la) + (b.Confidence * lb)) / (la + lb);
        float raw = ((a.RawConfidence * la) + (b.RawConfidence * lb)) / (la + lb);
        IReadOnlyList<OcrChar> chars = a.Chars.Count > 0 && b.Chars.Count > 0 ? [.. a.Chars, .. b.Chars] : [];
        OcrQuad? quad = a.Quad is { } qa && b.Quad is { } qb ? new OcrQuad(qa.P0, qb.P1, qb.P2, qa.P3) : null;
        return a with
        {
            Text = text,
            Box = OcrBox.Union(a.Box, b.Box),
            Confidence = confidence,
            RawConfidence = raw,
            Chars = chars,
            Quad = quad,
            Script = ScriptCodes.Dominant(text, a.Script ?? ScriptCodes.Han),
        };
    }
}
