using OneOcr.Pdf;
using OnePdf.Text;

namespace OneOcr.Tests;

/// <summary>The text layer of right-to-left and vertical pages as OnePDF reads it back.</summary>
public class SearchablePdfScriptTests
{
    private const string Alef = "\u05D0\u05D1\u05D2", Dalet = "\u05D3\u05D4";

    // Words are in logical order and lie right to left on the page: the first word typed is the rightmost.
    internal static OcrPage HebrewPage()
    {
        string[] words = [Alef, "123", Dalet];
        var list = new List<OcrWord>();
        double x = 900;
        foreach (string t in words)
        {
            double w = (t.Length * 22) + 6;
            x -= w;
            list.Add(SearchablePdfWriterTests.Word(t, [x, 300, x + w, 300, x + w, 334, x, 334]) with { Quad = null, Script = t == "123" ? null : "Hebr" });
            x -= 16;
        }

        OcrBox box = list.Select(static w => w.Box).Aggregate(OcrBox.Union);
        var line = new OcrLine { Text = string.Join(' ', words), Words = list, Cells = [0], Box = box, Confidence = 1, Source = OcrSource.Ocr, IsRightToLeft = true };
        var block = new OcrBlock { Role = OcrBlockRole.Body, IsTable = false, Lines = [line], Box = box, Confidence = 1 };
        return new OcrPage { Index = 0, Width = 1200, Height = 800, UnitsPerInch = 144, Blocks = [block] };
    }

    [Fact]
    public void ARightToLeftLineIsExtractedInLogicalOrderWithItsBoxes()
    {
        OcrPage page = HebrewPage();
        byte[] pdf = SearchablePdfWriterTests.Write(page);
        List<PdfTextWord> got = SearchablePdfWriterTests.Extract(pdf);
        string text = string.Join(' ', got.Select(static w => w.Text));
        Assert.Equal($"{Alef} 123 {Dalet}", text);
        List<(OcrLine Line, OcrWord Word)> want = SearchablePdfWriterTests.WordsWithLines(page);
        for (int i = 0; i < got.Count; i++)
        {
            var e = SearchablePdfWriterTests.Expected(page, want[i].Line, want[i].Word);
            Assert.InRange(Math.Abs(e.Left - got[i].Bounds.Left), 0, 1.0);
            Assert.InRange(Math.Abs(e.Right - got[i].Bounds.Right), 0, 1.0);
        }
    }

    // One column of two words running down the page at x 600..634; the frame of a vertical word is the crop's, turned a quarter turn
    // counter-clockwise: its first corner is at the top of the column's right edge, its text runs down.
    private static OcrPage VerticalPage()
    {
        OcrWord Down(string t, double top, double length) =>
            SearchablePdfWriterTests.Word(t, [634, top, 634, top + length, 600, top + length, 600, top]) with { Script = "Hani" };
        OcrWord[] words = [Down("\u65E5\u672C\u8A9E", 300, 90), Down("\u6587\u5B57", 420, 60)];
        OcrBox box = words.Select(static w => w.Box).Aggregate(OcrBox.Union);
        OcrPoint tr = new(634, 300), br = new(634, 480), bl = new(600, 480), tl = new(600, 300);
        var line = new OcrLine { Text = "\u65E5\u672C\u8A9E \u6587\u5B57", Words = words, Cells = [0], Box = box, Confidence = 1, Source = OcrSource.Ocr, IsVertical = true, Quad = new OcrQuad(tr, br, bl, tl) };
        var block = new OcrBlock { Role = OcrBlockRole.Body, IsTable = false, Lines = [line], Box = box, Confidence = 1 };
        return new OcrPage { Index = 0, Width = 1200, Height = 800, UnitsPerInch = 144, Blocks = [block] };
    }

    [Fact]
    public void AVerticalColumnKeepsItsTextAndLiesOnItsBox()
    {
        OcrPage page = VerticalPage();
        byte[] pdf = SearchablePdfWriterTests.Write(page);
        List<PdfTextWord> got = SearchablePdfWriterTests.Extract(pdf);
        Assert.Equal("\u65E5\u672C\u8A9E\u6587\u5B57", string.Concat(got.OrderBy(static w => w.Bounds.Top).Reverse().Select(static w => w.Text)));
        // Every extracted piece is inside the column's frame (page units to points at 144 dpi: half).
        Assert.All(got, w =>
        {
            Assert.InRange(w.Bounds.Left, 300 - 1, 317 + 1);
            Assert.InRange(w.Bounds.Right, 300 - 1, 317 + 1);
        });
    }
}
