using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>Reading order of pages with text in scripts written without spaces: gaps inside lines of running text and lists in columns.</summary>
public class ReadingOrderScriptTests
{
    private static int leaf = 1000;

    // One strip with its words at the given x positions (each word 6 wide per character); ink height 10.
    private static OrderStrip Strip(double y, bool unspaced, params (double X, string Text)[] words) => StripIn(Interlocked.Increment(ref leaf), y, unspaced, words);

    // Letters as ideographs, so that a word of the script has a character of it.
    private static string U(string text)
    {
        var sb = new System.Text.StringBuilder(text.Length);
        foreach (char c in text)
        {
            sb.Append(char.IsAsciiLetter(c) ? (char)(0x4E00 + c) : c);
        }

        return sb.ToString();
    }

    private static OrderStrip StripIn(int leafId, double y, bool unspaced, params (double X, string Text)[] words)
    {
        var list = new List<OcrWord>();
        foreach ((double x, string rawText) in words)
        {
            string text = unspaced ? U(rawText) : rawText;
            list.Add(new OcrWord(text, new OcrBox(x, y, x + (6 * text.Length), y + 10), 0.99f, 0.99f, OcrSource.Ocr, []) { Script = unspaced ? "Hani" : "Latn" });
        }

        return new OrderStrip
        {
            Leaf = leafId,
            Box = new OcrBox(words[0].X, y, list[^1].Box.Right, y + 10),
            Size = 10,
            Words = list,
            NonLatin = unspaced,
        };
    }

    private static string Read(params OrderStrip[] strips)
    {
        var parts = new List<string>();
        foreach (OrderBlock b in ReadingOrder.Arrange(strips, CancellationToken.None))
        {
            foreach (OrderLine l in b.Lines)
            {
                foreach (OrderFragment f in l.Fragments)
                {
                    for (int k = 0; k < f.WordCount; k++)
                    {
                        parts.Add(strips[f.Strip].Words[f.WordStart + k].Text);
                    }
                }
            }
        }

        return string.Join(' ', parts);
    }

    private static string Letters(string letter, int count) => string.Concat(Enumerable.Repeat(letter, count));

    private static OrderStrip[] Paragraph(bool unspaced) =>
    [
        // Two lines of a paragraph with a wide gap inside them; the line between them stops before the gap.
        Strip(100, unspaced, (20, "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"), (480, "BBBBBBBB")),
        Strip(114, unspaced, (20, "CCCCCCCCCCCCCC")),
        Strip(128, unspaced, (20, "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD"), (480, "EEEEEEEE")),
    ];

    [Fact]
    public void AGapInsideALineOfOtherScriptsDoesNotMakeItsEndAColumn()
    {
        Assert.Equal(U(Letters("A", 60) + " BBBBBBBB CCCCCCCCCCCCCC " + Letters("D", 60) + " EEEEEEEE"), Read(Paragraph(true)));
    }

    [Fact]
    public void LatinParagraphsAreReadAsBefore()
    {
        Assert.Equal(Letters("A", 60) + " BBBBBBBB CCCCCCCCCCCCCC " + Letters("D", 60) + " EEEEEEEE", Read(Paragraph(false)));
    }

    private static OrderStrip[] SplitLine(bool unspaced)
    {
        // The detector cut the first line in two strips of one region at the wide gap; the right one sits a pixel higher.
        int region = Interlocked.Increment(ref leaf);
        return
        [
            StripIn(region, 100, unspaced, (20, Letters("A", 60))),
            StripIn(region, 99, unspaced, (480, "BBBBBBBB")),
            StripIn(region, 114, unspaced, (20, Letters("C", 60))),
        ];
    }

    [Fact]
    public void TwoStripsOfOneRowAreOneLineReadLeftToRight()
    {
        Assert.Equal(U(Letters("A", 60) + " BBBBBBBB " + Letters("C", 60)), Read(SplitLine(true)));
    }

    [Fact]
    public void TheSameStripsOfAPageWithoutSuchTextKeepTheirOrder()
    {
        Assert.Equal("BBBBBBBB " + Letters("A", 60) + " " + Letters("C", 60), Read(SplitLine(false)));
    }

    private static OrderStrip[] Grid(bool unspaced, bool figures)
    {
        // Two columns of four short items, their left edges 400 apart: one row per line.
        var strips = new List<OrderStrip>();
        if (unspaced && figures)
        {
            // A caption in the script, so that the region has a word with a character of it.
            strips.Add(Strip(84, unspaced, (50, "CAP")));
        }

        for (int r = 0; r < 4; r++)
        {
            strips.Add(Strip(100 + (r * 16), unspaced, (50, figures ? $"1{r}.5" : $"L{r}xxxxx"), (450, figures ? $"2{r}.5" : $"R{r}xxxxx")));
        }

        return [.. strips];
    }

    [Fact]
    public void ItemsOfAListInColumnsAreReadColumnByColumn()
    {
        Assert.Equal(U("L0xxxxx L1xxxxx L2xxxxx L3xxxxx R0xxxxx R1xxxxx R2xxxxx R3xxxxx"), Read(Grid(true, false)));
    }

    [Fact]
    public void ARowTableOfOtherScriptsKeepsItsRows()
    {
        Assert.Equal(U("CAP") + " 10.5 20.5 11.5 21.5 12.5 22.5 13.5 23.5", Read(Grid(true, true)));
    }

    [Fact]
    public void LatinRowsStayRows()
    {
        Assert.Equal("L0xxxxx R0xxxxx L1xxxxx R1xxxxx L2xxxxx R2xxxxx L3xxxxx R3xxxxx", Read(Grid(false, false)));
    }
}
