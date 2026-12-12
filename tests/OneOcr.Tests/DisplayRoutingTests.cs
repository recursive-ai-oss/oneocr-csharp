using OneImage;
using OneOcr.Detection;
using OneOcr.Layout;
using OneOcr.Models;
using OneOcr.Scripts;

namespace OneOcr.Tests;

/// <summary>
/// Segmented-display lines with stand-in recognizers (see <see cref="Stripes"/>): the identifier's display class sends a line to the display
/// recognizer, and an engine without that recognizer, with displays switched off, or with a call's languages reads as it did before.
/// </summary>
public class DisplayRoutingTests
{
    private static readonly string[] LatinChars = ["a", "b", "c", "d", "e", "f", "g", "h", " "];
    private static readonly string[] DisplayChars = ["3", "6", ".", "0", ":", "1", "2"];
    private const int DisplayFirst = 25;

    private static Stripes.Stand Latin() => Stripes.Family(null, LatinChars, 0);

    private static Stripes.Stand Display() => Stripes.Family([ScriptCodes.Display], DisplayChars, DisplayFirst);

    private static IEnumerable<int> Levels(Stripes.Stand s, params string[] chars) => chars.Select(c => c == " " ? s.Index[c] + Stripes.Thin : s.Index[c]);

    /// <summary>Names a line from the level of its stripes: below 25 Latin, from 25 a display line.</summary>
    private sealed class DisplayIdentifier : IScriptIdentifier
    {
        public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
        {
            double darkest = 0;
            for (int x = 0; x < width; x++)
            {
                darkest = Math.Max(darkest, (255 - gray[(height / 2 * width) + x]) / 255.0);
            }

            int level = (int)Math.Round((darkest - Stripes.Base) / Stripes.Step);
            return new ScriptGuess(level >= DisplayFirst ? ScriptCodes.Display : ScriptCodes.Latin, 0.95f);
        }
    }

    // A page with one display line, which the ordinary detector finds too (it reads it as nothing: the stripes are not Latin levels), so the page is weakly read
    // and the display look runs. The display detector sees the same line.
    private static (Image Image, PageDetection Detection) Page(Stripes.Stand display)
    {
        byte[] px = Stripes.White(600, 200);
        int e = Stripes.Row(px, 600, 100, 110, Stripes.Spaced(Levels(display, "3", "6", ".", "0")));
        return (Stripes.PageImage(px, 600, 200), Stripes.Detection(Stripes.Around(100, 110, e - 100, Stripes.Ink)));
    }

    private static OcrEngine Engine(Stripes.Stand latin, PageDetection detection, Stripes.Stand display, IScriptIdentifier? identifier = null)
    {
        OcrEngine engine = Stripes.Engine(latin, detection).WithRecognizer(display.Recognizer).WithDisplayDetector(new Stripes.StubDetector(detection));
        return engine.WithScriptIdentifier(identifier ?? new DisplayIdentifier());
    }

    [Fact]
    public void ADisplayLineTheOrdinaryReadingMissesIsReadByTheDisplayRecognizer()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(display);

        Assert.Equal(string.Empty, Stripes.Engine(latin, detection).Ocr(image, Stripes.Options()).ToText());
        OcrPage page = Engine(latin, detection, display).Ocr(image, Stripes.Options());

        Assert.Equal("36.0", page.ToText());
        OcrLine line = Assert.Single(Assert.Single(page.Blocks).Lines);
        Assert.False(line.IsRightToLeft);
    }

    [Fact]
    public void ADisplayPageIsTheSameAtEveryDegreeOfParallelism()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(display);
        OcrEngine engine = Engine(latin, detection, display);
        Assert.Equal(OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(1))]), OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(4))]));
    }

    [Fact]
    public void WithDisplaysOffTheDisplayLineIsNotRead()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(display);
        OcrOptions off = new() { Dpi = 144, MaxDegreeOfParallelism = 1, DetectOrientation = false, Deskew = false, SearchAngle = false, ReadDisplays = false };

        Assert.Equal(string.Empty, Engine(latin, detection, display).Ocr(image, off).ToText());
    }

    [Fact]
    public void ADisplayLineTheIdentifierDoesNotNameIsLeftAlone()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(display);

        Assert.Equal(string.Empty, Engine(latin, detection, display, new AlwaysLatin()).Ocr(image, Stripes.Options()).ToText());
    }

    private sealed class AlwaysLatin : IScriptIdentifier
    {
        public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical) => new(ScriptCodes.Latin, 0.99f);
    }

    [Fact]
    public void ASparsePageTheOrdinaryReadingIsSureOfIsLookedAtForDisplays()
    {
        // One Latin line read with confidence: the page is not weak, but it holds a handful of words, as a panel does whose printed labels are read while its digits are not.
        Stripes.Stand latin = Latin(), display = Display();
        byte[] px = Stripes.White(600, 200);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        int e2 = Stripes.Row(px, 600, 100, 110, Stripes.Spaced(Levels(display, "3", "6", ".", "0")));
        PageDetection detection = Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 110, e2 - 100, Stripes.Ink));

        Assert.Equal("abc\n36.0", Engine(latin, detection, display).Ocr(Stripes.PageImage(px, 600, 200), Stripes.Options()).ToText());
    }

    [Fact]
    public void APageOfManyWordsTheOrdinaryReadingIsSureOfIsNotLookedAtForDisplays()
    {
        // A line of 13 Latin words read with confidence: no display look runs, and the page is what the Latin recognizer made of it.
        Stripes.Stand latin = Latin(), display = Display();
        var word = new[] { "a", "b", "c" };
        var chars = new List<string>();
        for (int i = 0; i < 13; i++)
        {
            chars.AddRange(word);
            if (i < 12)
            {
                chars.Add(" ");
            }
        }

        byte[] px = Stripes.White(1800, 200);
        int e1 = Stripes.Row(px, 1800, 100, 40, Stripes.Spaced(Levels(latin, [.. chars])));
        int e2 = Stripes.Row(px, 1800, 100, 110, Stripes.Spaced(Levels(display, "3", "6", ".", "0")));
        PageDetection detection = Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 110, e2 - 100, Stripes.Ink));

        string read = Engine(latin, detection, display).Ocr(Stripes.PageImage(px, 1800, 200), Stripes.Options()).ToText();
        Assert.StartsWith("abc abc", read, StringComparison.Ordinal);
        Assert.DoesNotContain("36.0", read, StringComparison.Ordinal);
    }

    [Fact]
    public void AnEngineWithADisplayRecognizerReadsOtherPagesAsWithoutIt()
    {
        Stripes.Stand latin = Latin(), display = Display();
        byte[] px = Stripes.White(600, 200);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        PageDetection detection = Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink));
        Image image = Stripes.PageImage(px, 600, 200);

        Assert.Equal(Stripes.Engine(latin, detection).Ocr(image, Stripes.Options()).ToText(), Engine(latin, detection, display).Ocr(image, Stripes.Options()).ToText());
        Assert.DoesNotContain("Qseg", Engine(latin, detection, display).Scripts);
    }

    [Fact]
    public void AnIdentifierThatNamesTheDisplayClassChangesNothingForAnEngineWithoutDisplays()
    {
        // Every line is named a display line, but nothing reads displays: the answer is taken as no answer and the Latin recognizer reads the lines.
        Stripes.Stand latin = Latin(), hebrew = Stripes.Family(["Hebr"], ["א"], 10);
        byte[] px = Stripes.White(600, 200);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        int e2 = Stripes.Row(px, 600, 100, 110, Stripes.Spaced(Levels(latin, "d", "e", "f")));
        PageDetection detection = Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 110, e2 - 100, Stripes.Ink));
        OcrEngine engine = Stripes.Engine(latin, detection, hebrew).WithScriptIdentifier(new AlwaysDisplay());

        Assert.Equal("abc\ndef", engine.Ocr(Stripes.PageImage(px, 600, 200), Stripes.Options()).ToText());
    }

    private sealed class AlwaysDisplay : IScriptIdentifier
    {
        public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical) => new(ScriptCodes.Display, 0.99f);
    }

    [Theory]
    [InlineData("36.0", true)]
    [InlineData("1", true)]
    [InlineData("OK", true)]
    [InlineData("O", false)]
    [InlineData("-", false)]
    [InlineData("", false)]
    public void ADisplayReadingNeedsADigitOrTwoLettersToConfirmALine(string text, bool confirmed)
    {
        var words = new Recognition.LineWords(text, 1f, text.Length == 0 ? [] : [new Recognition.RecognizedWord(text, 0, 10, 0.95f, 0.95f, Model.OcrScript.Latin, text.Length, [])]);
        Assert.Equal(confirmed, ScriptRouting.IsConfirmedDisplayReading(words));
    }

    [Fact]
    public void ABuildWithoutADisplayPinHasNoDisplayRecognizer()
    {
        // The manifest of a release that ships no display model pins none, and the package then reads displays like any other line.
        if (BundledModels.DisplayRecognizer is null)
        {
            Assert.False(BundledModels.HasDisplayRecognizer);
            Assert.False(BundledModels.TryReadDisplayRecognizer(out _, out string? reason));
            Assert.NotNull(reason);
        }
    }
}
