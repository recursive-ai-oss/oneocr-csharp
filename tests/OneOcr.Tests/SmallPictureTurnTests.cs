using OneImage;
using OneOcr.Layout;
using OneOcr.Model;

namespace OneOcr.Tests;

/// <summary>
/// A small picture of a few words (a bank card, a badge, a shipping label) that lies turned by a quarter reads as noise at the first reading; the page reader then reads the
/// other quarter turns and keeps one only by a clear margin. Pictures drawn here with <see cref="SmallLabels"/>.
/// </summary>
public class SmallPictureTurnTests
{
    private static OcrPage PageOf(params (string Text, float Confidence)[] words)
    {
        var list = new List<OcrWord>();
        foreach ((string text, float confidence) in words)
        {
            list.Add(new OcrWord(text, new OcrBox(0, 0, 10, 10), confidence, confidence, OcrSource.Ocr, []));
        }

        var line = new OcrLine(string.Join(' ', list.Select(w => w.Text)), list, [0], new OcrBox(0, 0, 10, 10), 1f, OcrSource.Ocr);
        return new OcrPage(0, 100, 100, 72, [new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 10, 10), [line], 1f)]);
    }

    private static readonly (string, float)[] Noise = [("c.", 0.3f), ("CC", 0.2f), ("o7", 0.4f), ("ON", 0.35f)];
    private static readonly (string, float)[] Good = [("SAMPLE", 0.99f), ("BANK", 0.98f), ("3782", 0.97f), ("VALID", 0.99f), ("THRU", 0.96f)];

    [Fact]
    public void ATurnIsAcceptedOnlyWhenItIsClearlyBetterAndReadsAsText()
    {
        OcrPage garbage = PageOf(Noise);
        Assert.True(PageAngleSearch.TurnAccepts(garbage, PageOf(Good)));
        // The turned reading is as bad as the first: nothing to take.
        Assert.False(PageAngleSearch.TurnAccepts(garbage, PageOf(Noise)));
        // Not by a clear margin over a first reading that already holds some confident text.
        Assert.False(PageAngleSearch.TurnAccepts(PageOf(Good), PageOf(Good)));
        // Too little confident text to tell from chance: one short word.
        Assert.False(PageAngleSearch.TurnAccepts(garbage, PageOf(("AB", 0.99f))));
        // Mostly doubtful words, even with some good ones among them.
        Assert.False(PageAngleSearch.TurnAccepts(garbage, PageOf(("SAMPLE", 0.99f), ("BANK", 0.98f), ("xxxxxxxxxxxxxxxxxxxxxxxxx", 0.4f))));
    }

    [Fact]
    public void QuarterTurnsAreSearchedOnlyWhenAskedAndTheBestAcceptedOneWins()
    {
        OcrPage first = PageOf(Noise);
        var asked = new List<int>();
        OcrPage? ReadQuarter(int q, int degree)
        {
            asked.Add(q);
            return q == 2 ? PageOf(Good) : PageOf(Noise);
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(first, (_, _) => null, light: false, ReadQuarter, 1, 1, CancellationToken.None, textQuarters: true);
        Assert.Equal(180, angle);
        Assert.Equal("SAMPLE", page.Words[0].Text);
        Assert.Equal([1, 2, 3], asked);

        // Nothing accepted: the search goes on with the angles as before (here none is readable), and the first reading stays.
        (OcrPage same, int? none) = PageAngleSearch.Search(first, (_, _) => null, light: false, (_, _) => PageOf(Noise), 1, 1, CancellationToken.None, textQuarters: true);
        Assert.Null(none);
        Assert.Same(first, same);
    }

    [Fact]
    public void ATriggerNeedsFewWords()
    {
        Assert.True(PageAngleSearch.TurnTrigger(PageOf(Noise)));
        Assert.False(PageAngleSearch.TurnTrigger(PageOf(Enumerable.Repeat(("ab", 0.3f), PageAngleSearch.TurnMaxWords + 1).ToArray())));
    }

    private static OcrEngine? Engine() => TemplateRenderedTests.Engine();

    [Theory]
    [InlineData(0, 90)]
    [InlineData(1, 180)]
    [InlineData(2, 270)]
    [InlineData(3, 180)]
    [InlineData(1, 90)]
    public void ASmallPictureTurnedByAQuarterIsReadUpright(int kind, int turned)
    {
        OcrEngine? engine = Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        Image upright = SmallLabels.Make(font!, kind, 4200 + kind, out string truth);
        OcrPage page = engine!.Ocr(SmallLabels.Turn(upright, turned / 90));
        Assert.Equal(turned, page.Orientation);
        Assert.True(SmallLabels.Recall(truth, page.Text) >= 0.8, page.Text);
        Assert.Equal(0, page.SkewDegrees);
    }

    [Fact]
    public void AnUprightSmallPictureIsNotTurnedAndNoTurnHappensWithoutOrientationDetection()
    {
        OcrEngine? engine = Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        for (int kind = 0; kind < SmallLabels.Kinds; kind++)
        {
            Image upright = SmallLabels.Make(font!, kind, 4300 + kind, out string truth);
            OcrPage page = engine!.Ocr(upright);
            Assert.Equal(0, page.Orientation);
            Assert.True(SmallLabels.Recall(truth, page.Text) >= 0.8, page.Text);
            foreach (int quarters in new[] { 1, 2, 3 })
            {
                Assert.Equal(0, engine.Ocr(SmallLabels.Turn(upright, quarters), new OcrOptions { DetectOrientation = false }).Orientation);
            }
        }
    }

    [Fact]
    public void FieldCropsAndBigDigitPicturesAreNeverTurnedByThisSearch()
    {
        OcrEngine? engine = Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        // A small crop (under 65,536 pixels) is a deliberate, upright crop: even turned by a half it is read as it lies.
        Image card = SmallLabels.Make(font!, 0, 4400, out _, 240, 150);
        Assert.Equal(0, engine!.Ocr(SmallLabels.Turn(card, 2)).Orientation);
        // Big digits and little else, upright: the kind of picture a display photo is.
        Image digits = SmallLabels.Make(font!, 3, 4401, out _, 900, 300);
        Assert.Equal(0, engine.Ocr(digits).Orientation);
    }
}
