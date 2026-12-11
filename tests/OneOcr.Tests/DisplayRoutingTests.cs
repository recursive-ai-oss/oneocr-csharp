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
public class DisplayRoutingTests : IDisposable
{
    public DisplayRoutingTests() => ScriptRouting.LatinFirstGate = false;

    public void Dispose() => ScriptRouting.LatinFirstGate = true;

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

    // A Latin line over a display line, both detected.
    private static (Image Image, PageDetection Detection) Page(Stripes.Stand latin, Stripes.Stand display)
    {
        byte[] px = Stripes.White(600, 200);
        int e1 = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        int e2 = Stripes.Row(px, 600, 100, 110, Stripes.Spaced(Levels(display, "3", "6", ".", "0")));
        return (Stripes.PageImage(px, 600, 200), Stripes.Detection(Stripes.Around(100, 40, e1 - 100, Stripes.Ink), Stripes.Around(100, 110, e2 - 100, Stripes.Ink)));
    }

    [Fact]
    public void ADisplayLineIsReadByTheDisplayRecognizerAndOtherLinesAreNotChanged()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(latin, display);
        OcrEngine engine = Stripes.Engine(latin, detection, display).WithScriptIdentifier(new DisplayIdentifier());

        OcrPage page = engine.Ocr(image, Stripes.Options());

        Assert.Equal("abc\n36.0", page.ToText());
        OcrLine line = page.Blocks.SelectMany(static b => b.Lines).Last();
        Assert.Equal(ScriptCodes.Display, Assert.Single(line.Words).Script);
        Assert.False(line.IsRightToLeft);
    }

    [Fact]
    public void ADisplayPageIsTheSameAtEveryDegreeOfParallelism()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(latin, display);
        OcrEngine engine = Stripes.Engine(latin, detection, display).WithScriptIdentifier(new DisplayIdentifier());
        Assert.Equal(OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(1))]), OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(4))]));
    }

    [Fact]
    public void WithDisplaysOffTheDisplayLineIsReadLikeAnyOther()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(latin, display);
        OcrEngine engine = Stripes.Engine(latin, detection, display).WithScriptIdentifier(new DisplayIdentifier());
        OcrEngine without = Stripes.Engine(latin, detection);

        OcrOptions off = new() { Dpi = 144, MaxDegreeOfParallelism = 1, DetectOrientation = false, Deskew = false, SearchAngle = false, ReadDisplays = false };

        Assert.Equal(without.Ocr(image, Stripes.Options()).ToText(), engine.Ocr(image, off).ToText());
        Assert.Equal("abc", engine.Ocr(image, off).ToText());
    }

    [Fact]
    public void AnIdentifierThatNamesTheDisplayClassChangesNothingWithoutTheDisplayRecognizer()
    {
        // Every line is named a display line, but nothing reads displays: the answer is taken as no answer and the Latin recognizer reads the lines.
        Stripes.Stand latin = Latin(), hebrew = Stripes.Family(["Hebr"], ["\u05D0"], 10);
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

    [Fact]
    public void TheDisplayRecognizerNeverCompetesForLinesNoIdentifierNamedAsDisplay()
    {
        // Without an identifier every allowed recognizer reads each line; the display recognizer is left out, so a line only it could read stays unread.
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(latin, display);
        OcrEngine engine = Stripes.Engine(latin, detection, display).WithScriptIdentifier(null);

        Assert.Equal("abc", engine.Ocr(image, Stripes.Options()).ToText());
    }

    [Fact]
    public void ACallsLanguagesTakeTheDisplayRecognizerOutOfThePage()
    {
        Stripes.Stand latin = Latin(), display = Display();
        (Image image, PageDetection detection) = Page(latin, display);
        OcrEngine engine = Stripes.Engine(latin, detection, display).WithScriptIdentifier(new DisplayIdentifier());

        Assert.Equal("abc", engine.Ocr(image, Stripes.Options(languages: ["en"])).ToText());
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
