using OneOcr.Layout;

namespace OneOcr.Tests;

public class DisplayReadingTests
{
    private static OcrPage Page(OcrRegionRole role, bool table)
    {
        var a = new OcrWord("36.0", new OcrBox(10, 20, 60, 40), 0.9f, 0.9f, OcrSource.Ocr, []);
        var b = new OcrWord("12:00", new OcrBox(100, 20, 170, 40), 0.7f, 0.7f, OcrSource.Ocr, []);
        var line = new OcrLine("36.0\t12:00", [a, b], [0, 1], new OcrBox(10, 20, 170, 40), 0.8f, OcrSource.Ocr);
        var block = new OcrBlock(OcrBlockRole.Body, table, new OcrBox(10, 20, 170, 40), [line], 0.8f);
        var region = new OcrRegion(role, new OcrBox(0, 0, 200, 60), 0.9f, OcrSource.Ocr, [0]);
        return new OcrPage(0, 300, 100, 72, [block], [region]);
    }

    [Fact]
    public void ALineOfADisplayRegionBecomesOneLinePerReadout()
    {
        OcrPage split = DisplayLines.Split(Page(OcrRegionRole.Display, false));
        IReadOnlyList<OcrLine> lines = split.Blocks[0].Lines;
        Assert.Equal(["36.0", "12:00"], lines.Select(l => l.Text).ToArray());
        Assert.Equal(new OcrBox(100, 20, 170, 40), lines[1].Box);
        Assert.Equal(0.7f, lines[1].Confidence);
        Assert.Equal(["36.0", "12:00"], split.Words.Select(w => w.Text).ToArray());
    }

    [Fact]
    public void OtherRegionsAndTablesAreLeftAlone()
    {
        OcrPage text = Page(OcrRegionRole.Text, false);
        Assert.Same(text, DisplayLines.Split(text));
        OcrPage table = Page(OcrRegionRole.Display, true);
        Assert.Same(table, DisplayLines.Split(table));
    }

    private static OcrLine Line(string text, OcrBox box) =>
        new(text, [new OcrWord(text, box, 0.9f, 0.9f, OcrSource.Ocr, [])], [0], box, 0.9f, OcrSource.Ocr);

    private static OcrPage JunkPage(params OcrLine[] lines)
    {
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 300, 100), lines, 0.9f);
        var region = new OcrRegion(OcrRegionRole.Display, new OcrBox(0, 0, 300, 100), 0.9f, OcrSource.Ocr, [0]);
        return new OcrPage(0, 400, 200, 72, [block], [region]);
    }

    [Fact]
    public void StrayCharactersOfADisplayRegionAreDropped()
    {
        OcrPage page = JunkPage(Line("36.0", new OcrBox(10, 20, 150, 80)), Line("1", new OcrBox(200, 40, 215, 80)), Line("AM", new OcrBox(220, 10, 250, 25)));
        OcrPage kept = DisplayLines.DropJunk(page);
        // The small two-letter line may be a second readout and stays; the lone digit goes.
        Assert.Equal(["36.0", "AM"], kept.Blocks[0].Lines.Select(l => l.Text).ToArray());
        Assert.Equal(new OcrBox(10, 10, 250, 80), kept.Blocks[0].Box);
    }

    [Fact]
    public void ASingleCharacterOutsideTheRegionsGoesAndPrintedTextWithADigitStays()
    {
        var region = new OcrBox(0, 0, 300, 100);
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 400, 200),
            [Line("36.0", new OcrBox(10, 20, 150, 80)), Line("3", new OcrBox(320, 150, 335, 180)), Line("Model 7 Digital", new OcrBox(10, 150, 250, 190))], 0.9f);
        var page = new OcrPage(0, 400, 200, 72, [block], [new OcrRegion(OcrRegionRole.Display, region, 0.9f, OcrSource.Ocr, [0])]);
        Assert.Equal(["36.0", "Model 7 Digital"], DisplayLines.DropJunk(page).Blocks[0].Lines.Select(l => l.Text).ToArray());
    }

    [Fact]
    public void ALabelWithNoDigitIsDroppedOnAPageWithADisplayRegion()
    {
        OcrPage page = JunkPage(Line("36.0", new OcrBox(10, 20, 150, 80)), Line("Express Wash", new OcrBox(10, 5, 120, 18)));
        Assert.Equal(["36.0"], DisplayLines.DropJunk(page).Blocks[0].Lines.Select(l => l.Text).ToArray());
    }

    [Fact]
    public void APrintedLabelOutsideTheDisplayRegionStays()
    {
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 400, 200),
            [Line("36.0", new OcrBox(10, 20, 150, 80)), Line("Express Wash", new OcrBox(10, 150, 250, 190))], 0.9f);
        var page = new OcrPage(0, 400, 200, 72, [block], [new OcrRegion(OcrRegionRole.Display, new OcrBox(0, 0, 300, 100), 0.9f, OcrSource.Ocr, [0])]);
        Assert.Same(page, DisplayLines.DropJunk(page));
    }

    [Fact]
    public void AGiantSingleMarkIsDroppedAndTheReadoutStays()
    {
        OcrPage page = JunkPage(Line("105", new OcrBox(10, 40, 100, 90)), Line("7", new OcrBox(120, 0, 160, 100)));
        Assert.Equal(["105"], DisplayLines.DropJunk(page).Blocks[0].Lines.Select(l => l.Text).ToArray());
    }

    [Fact]
    public void ALoneReadoutOfARegionIsKeptEvenWhenItIsOneCharacter()
    {
        OcrPage page = JunkPage(Line("8", new OcrBox(10, 20, 60, 80)));
        Assert.Same(page, DisplayLines.DropJunk(page));
    }

    [Fact]
    public void PagesWithoutADisplayRegionAreLeftAlone()
    {
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 300, 100), [Line("36.0", new OcrBox(10, 20, 150, 80)), Line("1", new OcrBox(200, 40, 215, 80))], 0.9f);
        var page = new OcrPage(0, 400, 200, 72, [block]);
        Assert.Same(page, DisplayLines.DropJunk(page));
    }

    [Fact]
    public void ADisplayLineBoxMovesTowardsTheDetectorBoxByTheBlendWeight()
    {
        var words = new List<OcrWord>
        {
            new("3", new OcrBox(20, 30, 40, 50), 0.9f, 0.9f, OcrSource.Ocr, []),
            new("6", new OcrBox(50, 32, 80, 48), 0.9f, 0.9f, OcrSource.Ocr, []),
        };
        OneOcr.Layout.DisplayFallback.ApplyBoxRule(words, 0, 20, 100, 60);
        // Default rule: each edge of the union (20, 30, 80, 50) moves 0.75 of the way to the detector's box (0, 20, 100, 60).
        Assert.Equal(new OcrBox(5, 22.5, 40, 57.5), words[0].Box with { Right = 40 });
        Assert.Equal(95, words[1].Box.Right);
        Assert.Equal(new OcrBox(5, 22.5, 95, 57.5), OcrBox.Union(words[0].Box, words[1].Box));
    }

    [Fact]
    public void OnlyALowConfidenceSingleCharacterIsAStrayMark()
    {
        Assert.True(OneOcr.Layout.DisplayFallback.IsStrayMark(1, 0.4));
        Assert.False(OneOcr.Layout.DisplayFallback.IsStrayMark(1, 0.95));
        Assert.False(OneOcr.Layout.DisplayFallback.IsStrayMark(2, 0.4));
    }

    [Fact]
    public void AQuarterTurnWinsOnTheSoftScoreAndEndsTheSearch()
    {
        // The first reading holds only unsure words (confidence under 0.9, so the usual score is 0); the second quarter turn reads a sure one.
        OcrPage Read(string text, float confidence) =>
            new(0, 100, 100, 72, [new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 40, 10),
                [new OcrLine(text, [new OcrWord(text, new OcrBox(0, 0, 40, 10), confidence, confidence, OcrSource.Ocr, [])], [0], new OcrBox(0, 0, 40, 10), confidence, OcrSource.Ocr)], confidence)]);
        OcrPage first = Read("x", 0.3f);
        var asked = new List<int>();
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, _ => throw new InvalidOperationException("small angles must not be read"), CancellationToken.None, false, q =>
        {
            asked.Add(q);
            return q == 2 ? Read("36.0", 0.8f) : Read("x", 0.2f);
        });
        Assert.Equal(180, angle);
        Assert.Equal("36.0", page.Text);
        Assert.Equal([1, 2, 3], asked);
    }

    [Fact]
    public void AQuarterTurnThatOnlyReadsACaptionDoesNotReplaceAReadout()
    {
        // A close-up of a display: the readout is read upright at moderate confidence, and the caption printed along its side reads sure when turned.
        OcrPage Read(string text, float confidence) =>
            new(0, 100, 100, 72, [new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 40, 10),
                [new OcrLine(text, [new OcrWord(text, new OcrBox(0, 0, 40, 10), confidence, confidence, OcrSource.Ocr, [])], [0], new OcrBox(0, 0, 40, 10), confidence, OcrSource.Ocr)], confidence)]);
        OcrPage first = Read("0413", 0.66f);
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, _ => null, CancellationToken.None, false, q => q == 3 ? Read("Displa", 0.98f) : Read("x", 0.2f));
        Assert.Null(angle);
        Assert.Same(first, page);
    }
    [Fact]
    public void DroppingABlockKeepsTheRegionsBlockIndicesInRange()
    {
        // Three blocks inside one display region; the first holds a label that is dropped, so the blocks after it move up one place.
        var region = new OcrBox(0, 0, 300, 100);
        OcrBlock Block(params OcrLine[] lines) => new(OcrBlockRole.Body, false, new OcrBox(0, 0, 300, 100), lines, 0.9f);
        var page = new OcrPage(
            0, 400, 200, 72,
            [Block(Line("Express Wash", new OcrBox(10, 5, 120, 18))), Block(Line("36.0", new OcrBox(10, 20, 150, 80))), Block(Line("105", new OcrBox(160, 20, 280, 80)))],
            [new OcrRegion(OcrRegionRole.Display, region, 0.9f, OcrSource.Ocr, [0, 1, 2])]);
        OcrPage kept = DisplayLines.DropJunk(page);
        Assert.Equal(2, kept.Blocks.Count);
        Assert.Equal([0, 1], kept.Regions[0].BlockIndices.ToArray());
    }

    [Fact]
    public void AReadoutIsKeptOnlyWhenADisplayLineHoldsADigitWordReadWithSomeConfidence()
    {
        OcrPage Read(string text, float raw, OcrRegionRole role)
        {
            var box = new OcrBox(10, 10, 90, 40);
            var word = new OcrWord(text, box, 0.2f, raw, OcrSource.Ocr, []);
            var line = new OcrLine(text, [word], [0], box, raw, OcrSource.Ocr);
            return new OcrPage(0, 100, 100, 72, [new OcrBlock(OcrBlockRole.Body, false, box, [line], raw)], [new OcrRegion(role, new OcrBox(0, 0, 100, 50), 0.9f, OcrSource.Ocr, [0])]);
        }

        Assert.True(DisplayFallback.HasReadout(Read("36.0", 0.97f, OcrRegionRole.Display)));
        Assert.False(DisplayFallback.HasReadout(Read("P", 0.97f, OcrRegionRole.Display)));
        Assert.False(DisplayFallback.HasReadout(Read("36.0", 0.1f, OcrRegionRole.Display)));
        Assert.False(DisplayFallback.HasReadout(Read("36.0", 0.97f, OcrRegionRole.Text)));
    }

    [Fact]
    public void ADisplayIsTheSubjectOnlyWhenItsWindowTakesALargeShareOfThePicture()
    {
        OcrPage Read(string text, OcrBox window, int width = 1000, int height = 800)
        {
            var box = new OcrBox(window.Left + 5, window.Top + 5, window.Right - 5, window.Bottom - 5);
            var word = new OcrWord(text, box, 0.2f, 0.9f, OcrSource.Ocr, []);
            var line = new OcrLine(text, [word], [0], box, 0.9f, OcrSource.Ocr);
            return new OcrPage(0, width, height, 72, [new OcrBlock(OcrBlockRole.Body, false, box, [line], 0.9f)], [new OcrRegion(OcrRegionRole.Display, window, 0.9f, OcrSource.Ocr, [0])]);
        }

        // A window of half the picture is the subject; a small one (a clock on a wall) is not, and a window with no readout in it never is.
        Assert.True(DisplayFallback.IsSubject(Read("36.0", new OcrBox(100, 100, 800, 500))));
        Assert.True(DisplayFallback.IsSubject(Read("36.0", new OcrBox(0, 0, 400, 300))));
        Assert.False(DisplayFallback.IsSubject(Read("12:00", new OcrBox(400, 50, 520, 110))));
        Assert.False(DisplayFallback.IsSubject(Read("Express", new OcrBox(100, 100, 800, 500))));
    }

    [Fact]
    public void ASmallWindowOnAPlainSurroundIsADeliberatePhotoWhateverTheResolution()
    {
        OcrPage Read(int scale, int windowWidth, int windowHeight)
        {
            var window = new OcrBox(1000 * scale, 800 * scale, (1000 + windowWidth) * scale, (800 + windowHeight) * scale);
            var box = new OcrBox(window.Left + 5, window.Top + 5, window.Right - 5, window.Bottom - 5);
            var word = new OcrWord("28.9", box, 0.2f, 0.9f, OcrSource.Ocr, []);
            var line = new OcrLine("28.9", [word], [0], box, 0.9f, OcrSource.Ocr);
            return new OcrPage(0, 4000 * scale, 3000 * scale, 72, [new OcrBlock(OcrBlockRole.Body, false, box, [line], 0.9f)], [new OcrRegion(OcrRegionRole.Display, window, 0.9f, OcrSource.Ocr, [0])]);
        }

        // 600 by 500 of 4000 by 3000 is 2.5 % of the frame and 17 % of its shorter side: deliberate on a plain surround, the same at a quarter of the size, and never on a busy one.
        foreach (int scale in new[] { 1, 4 })
        {
            Assert.True(DisplayFallback.IsSubject(Read(scale == 1 ? 4 : 1, scale == 1 ? 600 : 2400, scale == 1 ? 500 : 2000), _ => true));
        }

        Assert.False(DisplayFallback.IsSubject(Read(1, 600, 500), _ => false));
        Assert.False(DisplayFallback.IsSubject(Read(1, 600, 500)));
        // 1 % of the frame, or a sliver (6 % of the shorter side) is not.
        Assert.False(DisplayFallback.IsSubject(Read(1, 300, 400), _ => true));
        Assert.False(DisplayFallback.IsSubject(Read(1, 2000, 150), _ => true));
    }
}
