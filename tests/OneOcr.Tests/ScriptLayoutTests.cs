using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>Which pages get the mirrored and turned frame, and the reading of wrapped table cells on pages of other scripts.</summary>
public class ScriptLayoutTests
{
    private static int leaf = 1 << 20;

    private static OrderStrip Strip(double x, double y, string text, bool vertical = false, string? script = null, bool nonLatin = true)
    {
        double width = 8 * Math.Max(1, text.Length);
        var words = text.Length == 0
            ? new List<OcrWord>()
            : [new OcrWord(text, new OcrBox(x, y, x + width, y + 10), 0.99f, 0.99f, OcrSource.Ocr, []) { Script = script }];
        return new OrderStrip
        {
            Leaf = Interlocked.Increment(ref leaf),
            Box = new OcrBox(x, y, x + width, y + 10),
            Size = 10,
            Words = words,
            Vertical = vertical,
            NonLatin = nonLatin,
        };
    }

    [Fact]
    public void A_strip_that_read_as_nothing_does_not_turn_the_page()
    {
        List<OrderStrip> strips = [Strip(0, 0, "abc"), Strip(0, 20, "def"), Strip(300, 0, string.Empty, vertical: true)];
        Assert.False(ScriptLayout.NeedsTransform(strips));
    }

    [Fact]
    public void A_vertical_strip_with_text_turns_the_page()
    {
        List<OrderStrip> strips = [Strip(0, 0, "abc"), Strip(300, 0, "def", vertical: true)];
        Assert.True(ScriptLayout.NeedsTransform(strips));
    }

    [Fact]
    public void A_lone_right_to_left_strip_among_left_to_right_ones_does_not_turn_the_page()
    {
        List<OrderStrip> strips = [Strip(0, 0, "abc"), Strip(0, 20, "def"), Strip(0, 40, "ghi"), Strip(0, 60, "\u05d0\u05d1\u05d2", script: "Hebr")];
        Assert.False(ScriptLayout.NeedsTransform(strips));
    }

    [Fact]
    public void Mostly_right_to_left_strips_mirror_the_page()
    {
        List<OrderStrip> strips = [Strip(0, 0, "\u05d0\u05d1", script: "Hebr"), Strip(0, 20, "\u05d2\u05d3", script: "Hebr"), Strip(0, 40, "abc")];
        Assert.True(ScriptLayout.NeedsTransform(strips));
    }

    [Fact]
    public void Strips_of_numbers_do_not_vote_on_the_direction()
    {
        // The table of a right-to-left page: a right-to-left label in the first and last cell of a row, numbers between.
        List<OrderStrip> strips =
        [
            Strip(0, 0, "אב", script: "Hebr"), Strip(100, 0, "12.5"), Strip(200, 0, "30-90"), Strip(300, 0, "גד", script: "Hebr"),
            Strip(0, 20, "אב", script: "Hebr"), Strip(100, 20, "8814"), Strip(200, 20, "5.9%"), Strip(300, 20, "גד", script: "Hebr"),
        ];
        Assert.True(ScriptLayout.NeedsTransform(strips));
    }

    private static OrderFragment Frag(int strip, double x, double y, int line) =>
        new() { Strip = strip, WordStart = 0, WordCount = 1, Line = line, Leaf = strip, X0 = x, X1 = x + 60, Top = y, Bot = y + 20, Base = y + 16, Size = 20 };

    // A borderless table of four columns as the reading order leaves it: the rows that share a baseline are table lines; the two lines of the
    // first cell of the second row, which sit above and below that row's single-line cells, are a block of their own.
    private static (List<OrderBlock> Plan, OrderFragment A, OrderFragment B, OrderFragment Beside) Wrapped()
    {
        var rows = new List<OrderLine>();
        int n = 0;
        OrderFragment beside = Frag(n++, 200, 190, 5);
        double[] ys = [100, 190, 280, 370];
        for (int r = 0; r < ys.Length; r++)
        {
            var cells = new List<OrderFragment>();
            for (int c = 0; c < 4; c++)
            {
                if (r == 1 && c == 0)
                {
                    continue;
                }

                cells.Add(r == 1 && c == 1 ? beside : Frag(n++, 200 * c, ys[r], (10 * r) + c));
            }

            if (r != 1)
            {
                cells.Insert(0, Frag(n++, 0, ys[r], (10 * r) + 9));
                cells.RemoveAt(1);
            }

            rows.Add(new OrderLine { Fragments = cells });
        }

        OrderFragment a = Frag(n++, 0, 160, 50), b = Frag(n++, 0, 220, 51);
        var wrap = new OrderBlock { IsTable = false, Columns = 0, Lines = [new OrderLine { Fragments = [a] }, new OrderLine { Fragments = [b] }] };
        return ([new OrderBlock { IsTable = true, Columns = 4, Lines = rows }, wrap], a, b, beside);
    }

    [Fact]
    public void A_wrapped_cell_is_read_with_its_row_on_a_page_of_other_scripts()
    {
        (List<OrderBlock> plan, OrderFragment a, OrderFragment b, OrderFragment beside) = Wrapped();
        List<OrderBlock> read = TableStructure.Infer(plan, [], null, null, wrapped: true);
        OrderBlock table = Assert.Single(read);
        Assert.True(table.IsTable);
        // The wrapped cell's two lines are one cell, apart from the cell beside them.
        Assert.Equal(a.Cell, b.Cell);
        Assert.NotEqual(a.Cell, beside.Cell);
    }

    [Fact]
    public void Without_the_option_the_wrapped_lines_stay_apart()
    {
        (List<OrderBlock> plan, _, _, _) = Wrapped();
        List<OrderBlock> read = TableStructure.Infer(plan, [], null);
        Assert.Equal(2, read.Count);
    }
}
