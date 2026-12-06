using OneImage;
using OneOcr.Detection;
using OneOcr.Recognition;
using OneOcr.Scripts;

namespace OneOcr.Tests;

/// <summary>
/// Words of lines in scripts written without spaces, and pages in scripts no installed recognizer reads, on the stand-in recognizers of
/// <see cref="Stripes"/>.
/// </summary>
public class WordUnitTests
{
    private static readonly string[] Han = ["\u6771", "\u4EAC", "\u99C5", "a"];

    // The words a recognizer makes of a line whose characters fire at the given steps (4 px per step), one-hot, blank elsewhere.
    private static List<string> Words(Stripes.Stand stand, int[] at, string[] text)
    {
        int steps = at[^1] + 8;
        int classes = stand.Index.Count + 1;
        var logits = new float[steps * classes];
        for (int t = 0; t < steps; t++)
        {
            logits[t * classes] = 1f;
        }

        for (int i = 0; i < at.Length; i++)
        {
            logits[at[i] * classes] = 0f;
            logits[(at[i] * classes) + stand.Index[text[i]] - stand.Index.Values.Min() + 1] = 1f;
        }

        // The recognizer cuts the line into short pieces and says which of them continue the one before; those make one word of the page.
        var phrases = new List<string>();
        foreach (RecognizedWord w in stand.Recognizer.SplitWords(logits, steps, steps * 4).Words)
        {
            if (w.ContinuesPrevious && phrases.Count > 0)
            {
                phrases[^1] += w.Text;
            }
            else
            {
                phrases.Add(w.Text);
            }
        }

        return phrases;
    }

    [Fact]
    public void TouchingIdeographsAreOneWordAndAWideGapEndsIt()
    {
        Stripes.Stand cjk = Stripes.Family(["Hani"], Han, 10);
        double em = cjk.Recognizer.InputHeight * 2.0 / 3.0;
        int pitch = (int)Math.Round(em / 4.0);
        // The first character fires at the first step whatever its place, so the line starts with a filler as real lines do.
        int[] touching = [0, pitch, 2 * pitch, 3 * pitch];
        Assert.Equal(["\u6771\u4EAC\u99C5a"], Words(cjk, touching, ["\u6771", "\u4EAC", "\u99C5", "a"]));

        // A gap of more than 0.6 em between the glyphs (centres 1.8 em apart less the half widths) cuts the line.
        int wide = (int)Math.Ceiling(2.0 * em / 4.0);
        int[] cut = [0, pitch, pitch + wide, pitch + wide + pitch];
        Assert.Equal(2, Words(cjk, cut, ["\u6771", "\u4EAC", "\u99C5", "\u4EAC"]).Count);
    }

    [Fact]
    public void TheFirstCharacterOfALineIsNeverCutFromTheSecondByItsPlace()
    {
        Stripes.Stand cjk = Stripes.Family(["Hani"], Han, 10);
        double em = cjk.Recognizer.InputHeight * 2.0 / 3.0;
        int pitch = (int)Math.Round(em / 4.0);
        // The network fires for the first character at step 0 even when the glyph is half an em further right: the pair is not a gap.
        int[] at = [0, (int)Math.Round(1.7 * em / 4.0), (int)Math.Round(1.7 * em / 4.0) + pitch];
        Assert.Single(Words(cjk, at, ["\u6771", "\u4EAC", "\u99C5"]));
    }

    private sealed class FixedIdentifier(string script, float confidence) : IScriptIdentifier
    {
        public int Calls;

        public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
        {
            Calls++;
            return new ScriptGuess(script, confidence);
        }
    }

    // One line of stripes at levels no Latin recognizer reads (an Arabic page for an engine with no recognizer for it).
    private static (OcrEngine Engine, Image Page) UncoveredPage(Stripes.Stand latin)
    {
        byte[] px = Stripes.White(500, 200);
        int e1 = Stripes.Row(px, 500, 60, 40, Stripes.Spaced([30, 31, 32]));
        int e2 = Stripes.Row(px, 500, 60, 100, Stripes.Spaced([33, 34, 35]));
        PageDetection detection = Stripes.Detection(Stripes.Around(60, 40, e1 - 60, Stripes.Ink), Stripes.Around(60, 100, e2 - 60, Stripes.Ink));
        return (Stripes.Engine(latin, detection), Stripes.PageImage(px, 500, 200));
    }

    [Fact]
    public void AnEngineWithNoOtherRecognizerLeavesAPageInAScriptNobodyReadsUnreadWithAWarning()
    {
        Stripes.Stand latin = Stripes.Family(null, ["a", "b", "c"], 0);
        (OcrEngine engine, Image page) = UncoveredPage(latin);
        var identifier = new FixedIdentifier("Arab", 0.95f);
        BundledIdentifier.Substitute = identifier;
        try
        {
            OcrPage read = engine.Ocr(page, Stripes.Options());

            Assert.Equal(string.Empty, read.ToText());
            OcrDiagnostic note = Assert.Single(read.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);
            Assert.Contains("Arab", note.Message, StringComparison.Ordinal);
            Assert.Contains("2 line(s)", note.Message, StringComparison.Ordinal);
            Assert.True(identifier.Calls > 0);
        }
        finally
        {
            BundledIdentifier.Substitute = null;
        }
    }

    [Fact]
    public void AnIdentifierThatIsOnlyHalfSureNeverLeavesLinesOfAPoorlyReadPageUnread()
    {
        // The identifier names short and odd Latin lines as Arabic or Hebrew with moderate confidence; that is not evidence that the page is in a script nobody reads.
        Stripes.Stand latin = Stripes.Family(null, ["a", "b", "c"], 0);
        (OcrEngine engine, Image page) = UncoveredPage(latin);
        BundledIdentifier.Substitute = new FixedIdentifier("Arab", 0.8f);
        try
        {
            OcrPage read = engine.Ocr(page, Stripes.Options());

            Assert.DoesNotContain(read.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);
        }
        finally
        {
            BundledIdentifier.Substitute = null;
        }
    }

    [Fact]
    public void APageTheLatinRecognizerReadsWithConfidenceNeverAsksTheIdentifier()
    {
        Stripes.Stand latin = Stripes.Family(null, ["a", "b", "c"], 0);
        byte[] px = Stripes.White(500, 140);
        int e1 = Stripes.Row(px, 500, 60, 50, Stripes.Spaced([0, 1, 2]));
        OcrEngine engine = Stripes.Engine(latin, Stripes.Detection(Stripes.Around(60, 50, e1 - 60, Stripes.Ink)));
        var identifier = new FixedIdentifier("Arab", 0.99f);
        BundledIdentifier.Substitute = identifier;
        try
        {
            OcrPage read = engine.Ocr(Stripes.PageImage(px, 500, 140), Stripes.Options());

            Assert.Equal("abc", read.ToText());
            Assert.Equal(0, identifier.Calls);
            Assert.DoesNotContain(read.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);
        }
        finally
        {
            BundledIdentifier.Substitute = null;
        }
    }

    [Fact]
    public void AWeakPageTheIdentifierCallsLatinIsNotMarkedUnread()
    {
        Stripes.Stand latin = Stripes.Family(null, ["a", "b", "c"], 0);
        (OcrEngine engine, Image page) = UncoveredPage(latin);
        BundledIdentifier.Substitute = new FixedIdentifier("Latn", 0.95f);
        try
        {
            OcrPage read = engine.Ocr(page, Stripes.Options());

            Assert.Equal(string.Empty, read.ToText());
            Assert.DoesNotContain(read.Diagnostics, d => d.Code == OcrDiagnosticCodes.ScriptNotInstalled);
        }
        finally
        {
            BundledIdentifier.Substitute = null;
        }
    }
}
