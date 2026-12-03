using OneImage;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Scripts;

namespace OneOcr.Tests;

/// <summary>
/// Stand-in recognizers for pages of several scripts. A glyph is a vertical stripe of one gray level; a recognizer reads the stripes whose
/// levels are in its own band as its characters and sees nothing in the others, so a page can be read end to end (crops, routing, logical
/// order, word cuts, boxes, reading order) without trained weights, and the text a test expects is exact.
/// </summary>
internal static class Stripes
{
    public const double Step = 0.012, Base = 0.50, Tolerance = 0.005;
    public const int Thin = 1000, Ink = 14, GlyphWidth = 10, Gap = 6;

    public static double Level(int index) => Base + (Step * index);

    public static byte Gray(int index) => (byte)(255 - (int)Math.Round(Level(index) * 255));

    internal sealed record Stand(LineRecognizer Recognizer, Dictionary<string, int> Index);

    /// <summary>A recognizer for <paramref name="scripts"/> whose characters <paramref name="chars"/> are the stripes at levels <paramref name="first"/>, <paramref name="first"/> + 1, ...</summary>
    public static Stand Family(string[]? scripts, string[] chars, int first, string? calibrationJson = null)
    {
        string[] charset = ["<blank>", .. chars];
        TestModels.Shape shape = TestModels.Small with { Classes = charset.Length };
        string? scriptsJson = scripts is null ? null : "[" + string.Join(",", scripts.Select(static s => "\"" + s + "\"")) + "]";
        byte[] file = TestContainerWriter.Write(
            "crnn-v0", shape.Height, charset, TestModels.ConfigJson(shape), TestModels.RandomTensors(shape, 7), calibrationJson: calibrationJson, scriptsJson: scriptsJson);
        LineRecognizer recognizer = LineRecognizer.FromContainer(ModelContainer.Parse(file)).WithLogitSource((gray, width, height) => Scores(gray, width, height, charset.Length, first));
        var index = new Dictionary<string, int>();
        for (int i = 0; i < chars.Length; i++)
        {
            index[chars[i]] = first + i;
        }

        return new Stand(recognizer, index);
    }

    // One-hot scores per column: the class whose level the middle row's gray matches, held for at least three columns (the resampling
    // at a stripe's edge passes through other levels for a column or two).
    private static float[] Scores(ReadOnlySpan<byte> gray, int width, int height, int classes, int first)
    {
        var column = new int[width];
        int mid = height / 2;
        for (int x = 0; x < width; x++)
        {
            double dark = (255 - gray[(mid * width) + x]) / 255.0;
            for (int k = 1; k < classes; k++)
            {
                if (Math.Abs(dark - Level(first + k - 1)) < Tolerance)
                {
                    column[x] = k;
                    break;
                }
            }
        }

        for (int x = 0; x < width;)
        {
            int y = x;
            while (y < width && column[y] == column[x])
            {
                y++;
            }

            if (y - x < 3)
            {
                Array.Fill(column, 0, x, y - x);
            }

            x = y;
        }

        var scores = new float[width * classes];
        for (int x = 0; x < width; x++)
        {
            scores[(x * classes) + column[x]] = 10f;
        }

        return scores;
    }

    /// <summary>Draws a row of stripes left to right starting at <paramref name="x"/>; an item's gap is the white space before it.</summary>
    public static int Row(byte[] page, int pageWidth, int x, int y, IEnumerable<(int Level, int GapBefore)> items)
    {
        foreach ((int rawLevel, int gap) in items)
        {
            // A level of Thin or more is a space glyph: a narrow stripe, so a printed word gap stays within one fragment.
            int level = rawLevel >= Thin ? rawLevel - Thin : rawLevel;
            int w = rawLevel >= Thin ? 6 : GlyphWidth;
            x += gap;
            for (int yy = y; yy < y + Ink; yy++)
            {
                for (int xx = x; xx < x + w; xx++)
                {
                    page[(yy * pageWidth) + xx] = Gray(level);
                }
            }

            x += w;
        }

        return x;
    }

    /// <summary>Draws a column of stripes top to bottom starting at <paramref name="y"/>.</summary>
    public static int Column(byte[] page, int pageWidth, int x, int y, IEnumerable<(int Level, int GapBefore)> items)
    {
        foreach ((int level, int gap) in items)
        {
            y += gap;
            for (int yy = y; yy < y + GlyphWidth; yy++)
            {
                for (int xx = x; xx < x + Ink; xx++)
                {
                    page[(yy * pageWidth) + xx] = Gray(level);
                }
            }

            y += GlyphWidth;
        }

        return y;
    }

    public static IEnumerable<(int, int)> Spaced(IEnumerable<int> levels, int gap = Gap)
    {
        bool afterThin = false;
        foreach (int l in levels)
        {
            bool thin = l >= Thin;
            yield return (l, thin || afterThin ? 2 : gap);
            afterThin = thin;
        }
    }

    public static Image PageImage(byte[] px, int width, int height) => Image.FromPixels<Gray8>(px.Select(static b => new Gray8(b)).ToArray(), width, height);

    public static byte[] White(int width, int height)
    {
        var px = new byte[width * height];
        Array.Fill(px, (byte)255);
        return px;
    }

    internal sealed class StubDetector(PageDetection detection) : IPageDetector
    {
        public PageDetection Detect(
            ReadOnlySpan<Gray8> page, int width, int height, BufferPool<Gray8> pixels, ResizerPool resizers, int degree, CancellationToken cancellationToken) => detection;
    }

    public static DetectedLine Around(int x, int y, int w, int h, bool vertical = false) => new(x - 4, y - 4, x + w + 4, y + h + 4, 0.9f, Vertical: vertical);

    public static PageDetection Detection(params DetectedLine[] lines) => new() { Lines = [.. lines], Regions = [], Quarter = 0, OrientationConfidence = 0.99f };

    public static OcrOptions Options(int degree = 1, IReadOnlyList<string>? languages = null) => new()
    {
        Dpi = 144, MaxDegreeOfParallelism = degree, DetectOrientation = false, Deskew = false, SearchAngle = false, Languages = languages,
    };

    public static OcrEngine Engine(Stand primary, PageDetection detection, params Stand[] others)
    {
        OcrEngine engine = OcrEngine.Create(primary.Recognizer);
        foreach (Stand other in others)
        {
            engine = engine.WithRecognizer(other.Recognizer);
        }

        return engine.WithDetector(new StubDetector(detection));
    }
}

public class MultiScriptTests : IDisposable
{
    // These tests are about the competition between recognizers for the lines of one page; the Latin-first look at the page has its own test.
    public MultiScriptTests() => ScriptRouting.LatinFirstGate = false;

    public void Dispose() => ScriptRouting.LatinFirstGate = true;

    [Fact]
    public void APageTheLatinRecognizerReadsWithConfidenceIsReadByItAlone()
    {
        ScriptRouting.LatinFirstGate = true;
        Stripes.Stand latin = Latin(), chinese = Stripes.Family(["Hani"], ["\u4E2D", "a", "b"], 10);
        byte[] px = Stripes.White(600, 160);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        int e2 = Stripes.Row(px, 600, 100, 100, Stripes.Spaced(Levels(latin, "d", "e", "f")));
        PageDetection detection = Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 100, e2 - 100, Stripes.Ink));
        OcrPage withFamily = Stripes.Engine(latin, detection, chinese).Ocr(Stripes.PageImage(px, 600, 160), Stripes.Options());
        OcrPage alone = Stripes.Engine(latin, detection).Ocr(Stripes.PageImage(px, 600, 160), Stripes.Options());

        Assert.Equal("abc\ndef", alone.ToText());
        Assert.Equal(alone.ToText(), withFamily.ToText());
    }

    private static readonly string[] LatinChars = ["a", "b", "c", "d", "e", "f", "g", "h", " "];
    private static readonly string[] HebrewChars = ["\u05D0", "\u05D1", "\u05D2", "\u05D3", "\u05D4", " ", "1", "2", "3"];

    private static IEnumerable<int> Levels(Stripes.Stand s, params string[] chars) => chars.Select(c => c == " " ? s.Index[c] + Stripes.Thin : s.Index[c]);

    private static Stripes.Stand Latin() => Stripes.Family(null, LatinChars, 0);

    [Fact]
    public void ARightToLeftLineWithANumberComesOutInLogicalOrder()
    {
        Stripes.Stand latin = Latin(), hebrew = Stripes.Family(["Hebr"], HebrewChars, 10);
        byte[] px = Stripes.White(500, 140);
        // Printed left to right: the typed text is "אבג 123 דה" (alef bet gimel, 123, dalet he), so the line shows "הד 123 גבא".
        string[] printed = ["\u05D4", "\u05D3", " ", "1", "2", "3", " ", "\u05D2", "\u05D1", "\u05D0"];
        int end = Stripes.Row(px, 500, 100, 60, Stripes.Spaced(Levels(hebrew, printed)));
        OcrEngine engine = Stripes.Engine(latin, Stripes.Detection(Stripes.Around(100, 60, end - 100, Stripes.Ink)), hebrew);

        OcrPage page = engine.Ocr(Stripes.PageImage(px, 500, 140), Stripes.Options());

        OcrLine line = Assert.Single(Assert.Single(page.Blocks).Lines);
        Assert.Equal("\u05D0\u05D1\u05D2 123 \u05D3\u05D4", line.Text);
        Assert.True(line.IsRightToLeft);
        Assert.False(line.IsVertical);
        Assert.Equal(3, line.Words.Count);
        // Logical order runs right to left across the page; each word keeps its own ink.
        Assert.True(line.Words[0].Box.Left > line.Words[1].Box.Right);
        Assert.True(line.Words[1].Box.Left > line.Words[2].Box.Right);
        Assert.All(line.Words, w => Assert.Equal("Hebr", w.Script));
        Assert.Equal("\u05D0\u05D1\u05D2", line.Words[0].Text);
        Assert.Equal("123", line.Words[1].Text);
        Assert.Equal("\u05D0\u05D1\u05D2 123 \u05D3\u05D4", page.ToText());
        Assert.DoesNotContain(page.Diagnostics, d => d.Severity == OcrDiagnosticSeverity.Warning);
    }

    [Fact]
    public void ARightToLeftPageReadsColumnsFromTheRight()
    {
        Stripes.Stand latin = Latin(), hebrew = Stripes.Family(["Hebr"], HebrewChars, 10);
        byte[] px = Stripes.White(700, 200);
        string[] right = ["\u05D2", "\u05D1", "\u05D0"], left = ["\u05D4", "\u05D3"];
        // Two columns of one line each, the right one holds the first word typed.
        int e1 = Stripes.Row(px, 700, 420, 60, Stripes.Spaced(Levels(hebrew, right)));
        int e2 = Stripes.Row(px, 700, 60, 60, Stripes.Spaced(Levels(hebrew, left)));
        OcrEngine engine = Stripes.Engine(latin, Stripes.Detection(Stripes.Around(420, 60, e1 - 420, Stripes.Ink), Stripes.Around(60, 60, e2 - 60, Stripes.Ink)), hebrew);

        OcrPage page = engine.Ocr(Stripes.PageImage(px, 700, 200), Stripes.Options());

        // One row of two fragments: the one on the right comes first.
        Assert.Equal("\u05D0\u05D1\u05D2\t\u05D3\u05D4", page.ToText());
    }

    [Fact]
    public void AVerticalJapanesePageReadsColumnsFromTheRightAndMapsBoxesBack()
    {
        Stripes.Stand latin = Latin(), japanese = Stripes.Family(["Hani", "Hira", "Kana"], ["\u65E5", "\u672C", "\u8A9E", "\u6587", "\u5B57"], 10);
        byte[] px = Stripes.White(420, 300);
        int e1 = Stripes.Column(px, 420, 300, 40, Stripes.Spaced(Levels(japanese, "\u65E5", "\u672C", "\u8A9E")));
        int e2 = Stripes.Column(px, 420, 200, 40, Stripes.Spaced(Levels(japanese, "\u6587", "\u5B57")));
        PageDetection ordered = Stripes.Detection(
            new DetectedLine(196, 36, 218, e2 + 4, 0.9f, Vertical: true), new DetectedLine(296, 36, 318, e1 + 4, 0.9f, Vertical: true));
        OcrEngine engine = Stripes.Engine(latin, ordered, japanese);

        OcrPage page = engine.Ocr(Stripes.PageImage(px, 420, 300), Stripes.Options());

        Assert.Equal("\u65E5\u672C\u8A9E\n\u6587\u5B57", page.ToText());
        Assert.Equal(2, page.Blocks.Sum(b => b.Lines.Count));
        OcrLine first = page.Blocks[0].Lines[0];
        Assert.True(first.IsVertical);
        Assert.False(first.IsRightToLeft);
        Assert.NotNull(first.Quad);
        OcrWord word = Assert.Single(first.Words);
        Assert.Equal("Hani", word.Script);
        // The word's quad and box are on the right-hand column, in page coordinates, and the text runs down it.
        Assert.InRange(word.Box.Left, 294, 304);
        Assert.InRange(word.Box.Right, 310, 320);
        Assert.InRange(word.Box.Top, 36, 48);
        Assert.InRange(word.Box.Bottom, 40 + 42, 40 + 60);
        OcrQuad q = word.Quad!.Value;
        // The text runs down the page: from the corner at the top of the column's right edge to the one at its bottom.
        Assert.True(q.P1.Y > q.P0.Y + 20, $"{q}");
        Assert.True(Math.Abs(q.P1.X - q.P0.X) < 3 && q.P2.X < q.P1.X - 10, $"{q}");
    }

    [Fact]
    public void AMixedChineseAndLatinPageSendsEachLineToItsRecognizer()
    {
        Stripes.Stand latin = Latin(), chinese = Stripes.Family(["Hani"], ["\u4E2D", "\u6587", "a", "b", "c"], 10);
        byte[] px = Stripes.White(600, 260);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(chinese, "\u4E2D", "\u6587", "\u4E2D"), 3));
        int e2 = Stripes.Row(px, 600, 100, 100, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        // A line of both: no space is printed, but the gap before the Latin letters is wide, so they are a word of their own.
        var mixed = new List<(int, int)> { (chinese.Index["\u4E2D"], 3), (chinese.Index["\u6587"], 3), (chinese.Index["a"], 12), (chinese.Index["b"], 3), (chinese.Index["c"], 3) };
        int e3 = Stripes.Row(px, 600, 100, 160, mixed);
        OcrEngine engine = Stripes.Engine(
            latin, Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 100, e2 - 100, Stripes.Ink), Stripes.Around(100, 160, e3 - 100, Stripes.Ink)), chinese);

        OcrPage page = engine.Ocr(Stripes.PageImage(px, 600, 260), Stripes.Options());

        Assert.Equal("\u4E2D\u6587\u4E2D\nabc\n\u4E2D\u6587 abc", page.ToText());
        IReadOnlyList<OcrLine> lines = page.Blocks.SelectMany(static b => b.Lines).ToList();
        // A line of ideographs is one word (no spaces are written), and its words carry the script.
        Assert.Single(lines[0].Words);
        Assert.Equal("Hani", lines[0].Words[0].Script);
        Assert.Null(lines[1].Words[0].Script);
        Assert.Equal(2, lines[2].Words.Count);
        Assert.Equal("Hani", lines[2].Words[0].Script);
        Assert.Equal("Latn", lines[2].Words[1].Script);
        Assert.False(lines[2].IsRightToLeft);
        Assert.Equal(lines.Count, lines.Select(l => l.Text).Distinct().Count());
    }

    [Fact]
    public void ALineWhoseScriptHasNoRecognizerIsLeftUnreadWithAWarning()
    {
        Stripes.Stand latin = Latin(), hebrew = Stripes.Family(["Hebr"], HebrewChars, 10);
        byte[] px = Stripes.White(500, 200);
        int e1 = Stripes.Row(px, 500, 60, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        // Arabic letters would be stripes of levels 30 and up: nothing installed reads them.
        int e2 = Stripes.Row(px, 500, 60, 100, Stripes.Spaced([30, 31, 32]));
        PageDetection detection = Stripes.Detection(Stripes.Around(60, 40, e1 - 60, Stripes.Ink), Stripes.Around(60, 100, e2 - 60, Stripes.Ink));
        OcrEngine engine = Stripes.Engine(latin, detection, hebrew).WithScriptIdentifier(new BandIdentifier());

        OcrPage page = engine.Ocr(Stripes.PageImage(px, 500, 200), Stripes.Options());

        Assert.Equal("abc", page.ToText());
        OcrDiagnostic note = Assert.Single(page.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);
        Assert.Equal(OcrDiagnosticSeverity.Warning, note.Severity);
        Assert.Contains("Arab", note.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void LanguagesRestrictTheRecognizersAndNameMissingOnes()
    {
        Stripes.Stand latin = Latin();
        byte[] px = Stripes.White(400, 140);
        int e1 = Stripes.Row(px, 400, 60, 50, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        OcrEngine engine = Stripes.Engine(latin, Stripes.Detection(Stripes.Around(60, 50, e1 - 60, Stripes.Ink)));
        Image image = Stripes.PageImage(px, 400, 140);

        OcrPage english = engine.Ocr(image, Stripes.Options(languages: ["en", "fr-CA"]));
        Assert.Equal("abc", english.ToText());
        Assert.DoesNotContain(english.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);

        OcrPage arabic = engine.Ocr(image, Stripes.Options(languages: ["ar"]));
        Assert.Equal(string.Empty, arabic.ToText());
        Assert.Contains(arabic.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled && d.Message.Contains("'ar'", StringComparison.Ordinal));

        Assert.Throws<ArgumentException>(() => engine.Ocr(image, Stripes.Options(languages: ["not a tag"])));
    }

    [Fact]
    public void ThePageIsTheSameAtEveryDegreeOfParallelism()
    {
        Stripes.Stand latin = Latin(), chinese = Stripes.Family(["Hani"], ["\u4E2D", "\u6587"], 10), hebrew = Stripes.Family(["Hebr"], HebrewChars, 20);
        byte[] px = Stripes.White(700, 380);
        var lines = new List<DetectedLine>();
        for (int i = 0; i < 6; i++)
        {
            int y = 40 + (i * 50);
            int e = (i % 3) switch
            {
                0 => Stripes.Row(px, 700, 80, y, Stripes.Spaced(Levels(latin, "a", "b", " ", "c", "d"))),
                1 => Stripes.Row(px, 700, 80, y, Stripes.Spaced(Levels(chinese, "\u4E2D", "\u6587", "\u4E2D"), 3)),
                _ => Stripes.Row(px, 700, 80, y, Stripes.Spaced(Levels(hebrew, "\u05D4", "\u05D3", " ", "1", "2", " ", "\u05D2", "\u05D1"))),
            };
            lines.Add(Stripes.Around(80, y, e - 80, Stripes.Ink));
        }

        OcrEngine engine = Stripes.Engine(latin, Stripes.Detection(lines.ToArray()), chinese, hebrew);
        Image image = Stripes.PageImage(px, 700, 380);
        string one = OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(1))]);
        string four = OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(4))]);
        Assert.Equal(one, four);
        Assert.Contains("\"script\":\"Hebr\"", one.Replace(" ", string.Empty), StringComparison.Ordinal);
        Assert.Contains("\"direction\":\"rtl\"", one.Replace(" ", string.Empty), StringComparison.Ordinal);
    }

    /// <summary>Tells the script from the level of the stripes: 0–9 Latin, 10–19 Hebrew, 30 and up Arabic.</summary>
    private sealed class BandIdentifier : IScriptIdentifier
    {
        public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
        {
            double darkest = 0;
            for (int x = 0; x < width; x++)
            {
                darkest = Math.Max(darkest, (255 - gray[(height / 2 * width) + x]) / 255.0);
            }

            int level = (int)Math.Round((darkest - Stripes.Base) / Stripes.Step);
            string script = level < 10 ? "Latn" : level < 20 ? "Hebr" : "Arab";
            return new ScriptGuess(script, 0.9f);
        }
    }

    [Fact]
    public void AnEngineReportsTheScriptsItReads()
    {
        Stripes.Stand latin = Latin(), chinese = Stripes.Family(["Hani", "Hira"], ["\u4E2D"], 10);
        OcrEngine engine = OcrEngine.Create(latin.Recognizer).WithRecognizer(chinese.Recognizer);
        Assert.Equal(["Latn", "Grek", "Cyrl", "Hani", "Hira"], engine.Scripts);
    }

    [Fact]
    public void ALatinOnlyEngineHasNoRoutingAndTheLatinCodePathIsUntouched()
    {
        Stripes.Stand latin = Latin();
        Assert.Null(ScriptRouting.Create(latin.Recognizer, [], null, null));
        Assert.NotNull(ScriptRouting.Create(latin.Recognizer, [], null, ["en"]));
        Assert.True(ScriptRouting.Create(latin.Recognizer, [], null, ["en"])!.IsPlain);
    }
}

public class InstalledFamiliesTests
{
    private static byte[] Container(string scripts) =>
        TestContainerWriter.Write("crnn-v0", TestModels.Small.Height, ["<blank>", "\u4E2D", "\u6587"], TestModels.ConfigJson(TestModels.Small with { Classes = 3 }), TestModels.RandomTensors(TestModels.Small with { Classes = 3 }, 3), scriptsJson: scripts);

    private static string Dir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "oneocr-families-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void Install(string dir, string name, byte[] data, string? hash = null)
    {
        File.WriteAllBytes(Path.Combine(dir, name + ".onm"), data);
        File.WriteAllText(Path.Combine(dir, name + ".onm.sha256"), hash ?? Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(data)) + "\n");
    }

    [Fact]
    public void AnInstalledFamilyIsAddedToTheEngine()
    {
        string dir = Dir();
        try
        {
            Install(dir, "cjk", Container("[\"Hani\",\"Hira\"]"));
            OcrEngine engine = OcrEngine.Create(Stripes.Family(null, ["a"], 0).Recognizer).WithInstalledRecognizers(dir);
            Assert.Equal(["Latn", "Grek", "Cyrl", "Hani", "Hira"], engine.Scripts);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void AnInstalledFamilyReadsItsWeightsOnFirstUseAndOnlyFromTheFileThatWasChecked()
    {
        string dir = Dir();
        try
        {
            byte[] data = Container("[\"Hani\"]");
            Install(dir, "cjk", data);
            OcrEngine engine = OcrEngine.Create(Stripes.Family(null, ["a"], 0).Recognizer).WithInstalledRecognizers(dir);
            LineRecognizer lazy = engine.ExtraRecognizers[0];
            LineRecognizer eager = OcrEngine.Create(Stripes.Family(null, ["a"], 0).Recognizer).WithRecognizer(ModelContainer.Parse(data)).ExtraRecognizers[0];
            Assert.Equal(eager.InputHeight, lazy.InputHeight);

            var pixels = new byte[TestModels.Small.Height * 64];
            for (int i = 0; i < pixels.Length; i++)
            {
                pixels[i] = (byte)((i * 37) % 251);
            }

            LineWords a = lazy.RecognizeWords(pixels, 64, 1, CancellationToken.None);
            LineWords b = eager.RecognizeWords(pixels, 64, 1, CancellationToken.None);
            Assert.Equal(b.Text, a.Text);
            Assert.Equal(b.RawConfidence, a.RawConfidence);

            // A file that changed after it was added is not read.
            OcrEngine second = OcrEngine.Create(Stripes.Family(null, ["a"], 0).Recognizer).WithInstalledRecognizers(dir);
            File.WriteAllBytes(Path.Combine(dir, "cjk.onm"), Container("[\"Hani\",\"Hira\"]"));
            Assert.Throws<OcrModelException>(() => second.ExtraRecognizers[0].RecognizeWords(pixels, 64, 1, CancellationToken.None));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void ADirectoryThatIsNotThereAddsNothingAndAWrongHashIsRefused()
    {
        OcrEngine engine = OcrEngine.Create(Stripes.Family(null, ["a"], 0).Recognizer);
        Assert.Equal(engine.Scripts, engine.WithInstalledRecognizers(Path.Combine(Path.GetTempPath(), "oneocr-no-such-dir")).Scripts);
        string dir = Dir();
        try
        {
            Install(dir, "cjk", Container("[\"Hani\"]"), new string('0', 64));
            Assert.Throws<OcrModelException>(() => engine.WithInstalledRecognizers(dir));
            File.Delete(Path.Combine(dir, "cjk.onm.sha256"));
            Assert.Throws<OcrModelException>(() => engine.WithInstalledRecognizers(dir));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }
}

public class ScriptUnitTests
{
    private static byte[] Container(string? scripts, string? calibration = null) =>
        TestContainerWriter.Write("crnn-v0", TestModels.Small.Height, ["<blank>", "a"], TestModels.ConfigJson(TestModels.Small with { Classes = 2 }), TestModels.RandomTensors(TestModels.Small with { Classes = 2 }, 3), calibrationJson: calibration, scriptsJson: scripts);

    [Theory]
    [InlineData("\u05D0\u05D1\u05D2 123 \u05D3\u05D4", true)]
    [InlineData("\u0627\u0644\u0639\u0631\u0628\u064A\u0629 2024", true)]
    [InlineData("plain text 12", false)]
    public void VisualAndLogicalOrderAreInversesOnALine(string logical, bool rtl)
    {
        string visual = OneOcr.Scripts.BidiText.ToVisual(logical, rtl);
        Assert.Equal(logical, OneOcr.Scripts.BidiText.ToLogical(visual, rtl));
        Assert.Equal(rtl, OneOcr.Scripts.BidiText.HasRightToLeft(logical));
    }

    [Fact]
    public void BracketsAreMirroredInARightToLeftRun()
    {
        // Typed "(אב)" is shown ")בא(" glyph by glyph, which the mirrored glyphs make read "(בא)" from the right.
        string visual = OneOcr.Scripts.BidiText.ToVisual("(\u05D0\u05D1)", true);
        Assert.Equal(")\u05D1\u05D0(".Replace(")", "\u0000").Replace("(", ")").Replace("\u0000", "("), visual);
    }

    [Theory]
    [InlineData("ja", new[] { "Hani", "Hira", "Kana" })]
    [InlineData("zh-Hant-TW", new[] { "Hani" })]
    [InlineData("ar", new[] { "Arab" })]
    [InlineData("he", new[] { "Hebr" })]
    [InlineData("sr-Latn", new[] { "Latn" })]
    public void LanguageTagsMapToScripts(string tag, string[] scripts)
    {
        string[]? got = OneOcr.Scripts.ScriptCodes.ForLanguage(tag);
        Assert.NotNull(got);
        Assert.Subset(new HashSet<string>(got!), new HashSet<string>(scripts));
        Assert.Null(OneOcr.Scripts.ScriptCodes.ForLanguage("not a tag"));
    }

    [Fact]
    public void ContainerScriptsAreValidatedAndDefaultToTheLatinFamily()
    {
        Assert.Equal(["Latn", "Grek", "Cyrl"], ModelContainer.Parse(Container(null)).Scripts);
        Assert.Equal(["Hani", "Hira"], ModelContainer.Parse(Container("[\"Hani\",\"Hira\"]")).Scripts);
        Assert.Throws<OcrModelException>(() => ModelContainer.Parse(Container("[]")));
        Assert.Throws<OcrModelException>(() => ModelContainer.Parse(Container("[\"han\"]")));
        Assert.Throws<OcrModelException>(() => ModelContainer.Parse(Container("[\"Hani\",\"Hani\"]")));
        string many = "[" + string.Join(",", Enumerable.Range(0, 40).Select(static i => "\"A" + (char)('a' + (i % 26)) + (char)('a' + (i / 26)) + "a\"")) + "]";
        Assert.Throws<OcrLimitException>(() => ModelContainer.Parse(Container(many)));
    }

    [Fact]
    public void CalibrationIsKeyedByScriptCode()
    {
        string cal = "{\"raw\":\"word-mean-max-run\",\"scripts\":{\"Hebr\":{\"x\":[0,1],\"y\":[0,0.5]}}}";
        ModelContainer c = ModelContainer.Parse(Container("[\"Hebr\"]", cal));
        Assert.NotNull(c.Calibration);
        Assert.Equal(0.25f, c.Calibration!.Apply("Hebr", 0.5f), 4);
        Assert.Equal(0.5f, c.Calibration.Apply("Arab", 0.5f), 4);
    }

    [Fact]
    public void TheScriptOfAWordSurvivesTheJsonRoundTripAndLatinPagesCarryNone()
    {
        OcrPage page = SearchablePdfWriterTests.Page(["abc def"], 0);
        Assert.DoesNotContain("\"script\"", OcrPageJson.ToJson([page]), StringComparison.Ordinal);
        OcrPage tagged = SearchablePdfScriptTests.HebrewPage();
        string json = OcrPageJson.ToJson([tagged]);
        Assert.Contains("\"script\":\"Hebr\"", json.Replace(" ", string.Empty), StringComparison.Ordinal);
        OcrPage back = OcrPageJson.Parse(json)[0];
        Assert.Equal("Hebr", back.Blocks[0].Lines[0].Words[0].Script);
        Assert.Null(back.Blocks[0].Lines[0].Words[1].Script);
        Assert.True(back.Blocks[0].Lines[0].IsRightToLeft);
    }
}
