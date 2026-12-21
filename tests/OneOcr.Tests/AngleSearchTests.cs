using OneImage;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Model;

namespace OneOcr.Tests;

public class AngleSearchTests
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

    // A page whose score is the given number of confident characters.
    private static OcrPage Scored(int chars) => PageOf((new string('a', chars), 1f));

    [Fact]
    public void TheDisplayPassSearchesTiltsAgainOnlyWhenTheOrdinaryReadingNeededOne()
    {
        // The ordinary reading searched angles and none was needed: the display pass repeats only the quarter turns.
        Assert.True(OcrEngine.SkipDisplayTilts(ordinarySearched: true, ordinaryFoundTilt: false));
        // It had to tilt the picture (a skewed small text picture): the display pass searches tilts too.
        Assert.False(OcrEngine.SkipDisplayTilts(ordinarySearched: true, ordinaryFoundTilt: true));
        // No search ran in the ordinary reading: nothing to repeat.
        Assert.False(OcrEngine.SkipDisplayTilts(ordinarySearched: false, ordinaryFoundTilt: false));
    }

    [Fact]
    public void ADenseOrConfidentReadingIsADocumentAndSkipsTheDisplayStages()
    {
        // Twenty confident words: a document, whatever else is on the page.
        Assert.True(DisplayFallback.ReadsAsDocument(PageOf(Enumerable.Repeat(("total", 0.95f), 20).ToArray())));
        // Forty words of any confidence: a document (a receipt photographed badly).
        Assert.True(DisplayFallback.ReadsAsDocument(PageOf(Enumerable.Repeat(("x", 0.2f), 40).ToArray())));
        // Fifteen confident words, a third of them numbers: prices on a receipt.
        Assert.True(DisplayFallback.ReadsAsDocument(PageOf(Enumerable.Repeat(("$4.50", 0.95f), 5).Concat(Enumerable.Repeat(("total", 0.95f), 10)).ToArray())));
        // Fifteen confident words and no numbers: the printed text around a device's readout.
        Assert.False(DisplayFallback.ReadsAsDocument(PageOf(Enumerable.Repeat(("label", 0.95f), 15).ToArray())));
        // A device photo: a few readouts and a caption.
        Assert.False(DisplayFallback.ReadsAsDocument(PageOf(("36.0", 0.95f), ("Quad", 0.97f), ("Display", 0.92f))));
        Assert.False(DisplayFallback.ReadsAsDocument(PageOf(Enumerable.Repeat(("total", 0.95f), 14).Concat(Enumerable.Repeat(("x", 0.2f), 20)).ToArray())));
    }

    [Fact]
    public void TheScoreCountsOnlyConfidentWordsByLength()
    {
        OcrPage page = PageOf(("hello", 0.95f), ("noise", 0.5f), ("ab", 1f));
        Assert.Equal((0.95f * 5) + 2.0, PageAngleSearch.Score(page), 6);
        Assert.True(PageAngleSearch.IsWeak(page, out double share));
        Assert.Equal(7 / 12.0, share, 9);
        Assert.False(PageAngleSearch.IsWeak(PageOf(("hello", 0.99f)), out _));
        Assert.True(PageAngleSearch.IsWeak(PageOf(), out _));
    }

    [Fact]
    public void WordsOfTileLinesTakeNoPartInTheScoresOrInTheWeaknessOfAReading()
    {
        var own = new OcrWord("12.5", new OcrBox(0, 0, 10, 10), 1f, 1f, OcrSource.Ocr, []);
        var tile = new OcrWord("98.7", new OcrBox(20, 0, 30, 10), 1f, 1f, OcrSource.Ocr, []) { FromTile = true };
        var line = new OcrLine("12.5 98.7", [own, tile], [0], new OcrBox(0, 0, 30, 10), 1f, OcrSource.Ocr);
        var page = new OcrPage(0, 100, 100, 72, [new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 30, 10), [line], 1f)]);
        Assert.Equal(4.0, PageAngleSearch.Score(page), 6);
        Assert.Equal(4.0, PageAngleSearch.QuarterScore(page), 6);
        Assert.False(PageAngleSearch.IsWeak(page, out double share));
        Assert.Equal(1.0, share, 9);
    }

    [Fact]
    public void ASearchKeepsTheFirstReadingUnlessAnAngleClearlyBeatsIt()
    {
        OcrPage first = Scored(100);
        var tried = new List<int>();
        OcrPage? Read(int slope)
        {
            tried.Add(slope);
            return Scored(105);
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(first, Read, default);
        Assert.Same(first, page);
        Assert.Null(angle);
        // Coarse: 10, 20, 30 degrees, both signs, positive first; no fine step without a coarse winner.
        Assert.Equal([181, -181, 373, -373, 591, -591], tried);
    }

    [Fact]
    public void ADoubtfulReadingGetsTheLightSearchAndAWeakOneTheFullSearch()
    {
        // 8 of 10 characters are confident: searched, but only lightly. 5 of 10: the full search. 19 of 20: not searched.
        OcrPage doubtful = PageOf(("aaaaaaaa", 0.95f), ("bb", 0.3f));
        Assert.True(PageAngleSearch.IsWeak(doubtful, out double share));
        Assert.True(PageAngleSearch.IsLight(share));
        Assert.True(PageAngleSearch.IsWeak(PageOf(("aaaaa", 0.95f), ("bbbbb", 0.3f)), out share));
        Assert.False(PageAngleSearch.IsLight(share));
        Assert.False(PageAngleSearch.IsWeak(PageOf((new string('a', 19), 0.95f), ("b", 0.3f)), out _));

        var tried = new List<int>();
        OcrPage? Read(int slope)
        {
            tried.Add(slope);
            return Scored(slope == 181 ? 60 : 5);
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(Scored(10), Read, default, light: true);
        Assert.Equal(10, angle);
        // 10 and -10 degrees only, then 15 and 5 degrees around the winner (no 20 or 30 degrees).
        Assert.Equal([181, -181, 274, 90], tried);
        Assert.Equal(60, PageAngleSearch.Score(page), 6);

        tried.Clear();
        (_, angle) = PageAngleSearch.Search(Scored(100), s => { tried.Add(s); return Scored(105); }, default, light: true);
        Assert.Null(angle);
        Assert.Equal([181, -181], tried);
    }

    [Fact]
    public void ASearchWithoutTiltsReadsTheQuarterTurnsOnly()
    {
        OcrPage first = WordPage("12.5", 1f, display: true);
        OcrPage better = WordPage("12345.678", 1f, display: true);
        var tilted = new List<int>();
        var quarters = new List<int>();
        OcrPage? ReadAt(int slope, int degree)
        {
            tilted.Add(slope);
            return better;
        }

        OcrPage? ReadQuarter(int turns, int degree)
        {
            quarters.Add(turns);
            return turns == 2 ? better : first;
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(first, ReadAt, false, ReadQuarter, 1, 1, default, tilts: false);
        Assert.Equal([1, 2, 3], quarters);
        Assert.Empty(tilted);
        Assert.Equal(180, angle);
        Assert.Same(better, page);

        (page, angle) = PageAngleSearch.Search(first, ReadAt, false, (t, d) => first, 1, 1, default, tilts: false);
        Assert.Null(angle);
        Assert.Same(first, page);
        Assert.Empty(tilted);
    }

    [Fact]
    public void ASearchRefinesAroundTheBestCoarseAngle()
    {
        OcrPage first = Scored(10);
        var scores = new Dictionary<int, int> { [-373] = 60, [-274] = 90, [-477] = 70 };
        var tried = new List<int>();
        OcrPage? Read(int slope)
        {
            tried.Add(slope);
            return Scored(scores.GetValueOrDefault(slope, 5));
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(first, Read, default);
        Assert.Equal(-15, angle);
        Assert.Equal(90, PageAngleSearch.Score(page), 6);
        // The fine step looks 5 degrees either side of the coarse winner (-20 degrees): -15 and -25.
        Assert.Equal([-274, -477], tried.TakeLast(2));
    }

    [Fact]
    public void AnUnreadableAngleIsSkippedAndTiesGoToTheSmallerAngle()
    {
        OcrPage first = Scored(10);
        OcrPage? Read(int slope) => Math.Abs(slope) == 373 ? null : Scored(50);
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, Read, default);
        // 10 degrees (positive) is tried first and equal scores do not replace it.
        Assert.Equal(10, angle);
        Assert.Equal(50, PageAngleSearch.Score(page), 6);
    }

    [Fact]
    public void TheSearchStopsWhenCancelled()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() => PageAngleSearch.Search(Scored(1), _ => Scored(1), cts.Token));
    }

    // A page with one word of the given text and confidence, inside a display region when `display`.
    private static OcrPage WordPage(string text, float confidence, bool display)
    {
        var word = new OcrWord(text, new OcrBox(0, 0, 10, 10), confidence, confidence, OcrSource.Ocr, []);
        var line = new OcrLine(text, [word], [0], new OcrBox(0, 0, 10, 10), 1f, OcrSource.Ocr);
        var block = new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, 10, 10), [line], 1f);
        OcrRegion[] regions = display ? [new OcrRegion { Role = OcrRegionRole.Display, Box = new OcrBox(0, 0, 20, 20), Confidence = 1f, Source = OcrSource.Ocr, BlockIndices = [0] }] : [];
        return new OcrPage(0, 100, 100, 72, [block], regions);
    }

    [Fact]
    public void TheScoreOfReadoutsCountsDigitWordsInsideDisplayRegionsOnly()
    {
        Assert.Equal(4.0, PageAngleSearch.DisplayScore(WordPage("12.5", 1f, display: true)), 6);
        Assert.Equal(0.0, PageAngleSearch.DisplayScore(WordPage("12.5", 1f, display: false)), 6);
        Assert.Equal(0.0, PageAngleSearch.DisplayScore(WordPage("caption", 1f, display: true)), 6);
        Assert.Equal(0.0, PageAngleSearch.DisplayScore(WordPage("12.5", 0.4f, display: true)), 6);
    }

    [Theory]
    [InlineData("L6")]
    [InlineData("5L")]
    [InlineData("S6L")]
    public void ADigitAndLetterWordIsNotAReadoutWhenQuarterTurnsAreCompared(string text)
    {
        // 97 turned upside down reads as L6 and 75 as 5L, confidently: they must not outscore the digits read the right way up.
        Assert.Equal(0.0, PageAngleSearch.QuarterScore(WordPage(text, 1f, display: true)), 6);
        Assert.Equal(0.0, PageAngleSearch.DisplayScore(WordPage(text, 1f, display: true)), 6);
    }

    [Theory]
    [InlineData("97")]
    [InlineData("21.3")]
    [InlineData("25C")]
    [InlineData("00:00:58")]
    public void ANumberWithAtMostOneLetterForTwoDigitsIsAReadout(string text)
    {
        Assert.True(PageAngleSearch.QuarterScore(WordPage(text, 1f, display: true)) > 0);
    }

    [Fact]
    public void ADisplayWordThatMixesDigitsAndLettersIsNotASureReading()
    {
        // A confident L6 inside a display makes the reading weak (so the angles and quarter turns are tried); the same word on a page without a display does not.
        Assert.True(PageAngleSearch.IsWeak(WordPage("L6", 1f, display: true), out _));
        Assert.False(PageAngleSearch.IsWeak(WordPage("L6", 1f, display: false), out _));
        Assert.False(PageAngleSearch.IsWeak(WordPage("97", 1f, display: true), out _));
    }

    [Fact]
    public void TheReadoutsOfAPageReportTheirScoreAndTheirLowestConfidence()
    {
        (double score, float lowest) = PageAngleSearch.DisplayReadouts(WordPage("12.5", 0.95f, display: true));
        Assert.Equal(PageAngleSearch.DisplayScore(WordPage("12.5", 0.95f, display: true)), score, 6);
        Assert.Equal(0.95f, lowest);
        (double none, float noneLowest) = PageAngleSearch.DisplayReadouts(WordPage("12.5", 0.95f, display: false));
        Assert.Equal(0.0, none, 6);
        Assert.Equal(1f, noneLowest);
    }

    [Fact]
    public void ATurnedReadingWithoutTheReadoutsDoesNotReplaceAPageWhoseDisplayReads()
    {
        OcrPage first = WordPage("12.5", 1f, display: true);
        // The quarter turns and every angle read a long confident text with no display region: by the ordinary scores they win.
        OcrPage text = WordPage("a1234567890123456789", 1f, display: false);
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, _ => text, default, light: false, readQuarter: _ => text);
        Assert.Null(angle);
        Assert.Same(first, page);
    }

    [Fact]
    public void ATurnedReadingThatReadsMoreOfTheDisplayStillWins()
    {
        OcrPage first = WordPage("12.5", 1f, display: true);
        OcrPage better = WordPage("12345.678", 1f, display: true);
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, _ => first, default, light: false, readQuarter: q => q == 2 ? better : first);
        Assert.Equal(180, angle);
        Assert.Same(better, page);
    }

    // A tilted page with a random-weight recognizer: nothing is read with confidence, so the page is weak, the search runs, finds nothing
    // that beats the first reading, and the result is the one without the search, on every path and degree.
    [Fact]
    public void ASearchThatFindsNothingBetterChangesNothingOnAnyPathOrDegree()
    {
        byte[] pixels = EngineTests.SyntheticPage(600, 400, [.. Enumerable.Range(0, 10).Select(i => 40 + (30 * i))], 6, 8, plain: true).Pixels;
        Image image = Image.FromPixels<Gray8>([.. pixels.Select(b => new Gray8(b))], 600, 400);
        byte[] model = TestModels.RandomContainer(TestModels.Small, 5);
        OcrEngine scalar = OcrEngine.Create(ModelContainer.Parse(model), null, KernelPath.Scalar);
        OcrEngine best = OcrEngine.Create(ModelContainer.Parse(model), null, Dispatch.Best);
        string off = OcrPageJson.ToJson([scalar.Ocr(image, new OcrOptions { SearchAngle = false, MaxDegreeOfParallelism = 1 })]);
        Assert.Equal(off, OcrPageJson.ToJson([scalar.Ocr(image, new OcrOptions { MaxDegreeOfParallelism = 1 })]));
        Assert.Equal(off, OcrPageJson.ToJson([best.Ocr(image, new OcrOptions { MaxDegreeOfParallelism = 4 })]));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReadingsSideBySideChooseTheSameAngleAsOneByOne(bool light)
    {
        // The same scores whatever the order the readings finish in; the winner and the set of angles read are those of the serial search.
        var scores = new Dictionary<int, int> { [-373] = 60, [-274] = 90, [-477] = 70, [181] = 40 };
        var tried = new System.Collections.Concurrent.ConcurrentBag<int>();
        OcrPage? Read(int slope, int degree)
        {
            Assert.True(degree >= 1);
            tried.Add(slope);
            Thread.Sleep(Math.Abs(slope) % 7);
            return Scored(scores.GetValueOrDefault(slope, 5));
        }

        (OcrPage serialPage, int? serial) = PageAngleSearch.Search(Scored(10), Read, light, null, 1, 1, default);
        List<int> serialTried = [.. tried.Order()];
        tried.Clear();
        (OcrPage page, int? parallel) = PageAngleSearch.Search(Scored(10), Read, light, null, 4, 3, default);
        Assert.Equal(serial, parallel);
        Assert.Equal(PageAngleSearch.Score(serialPage), PageAngleSearch.Score(page), 6);
        Assert.Equal(serialTried, [.. tried.Order()]);
    }

    [Fact]
    public void AQuarterTurnThatWinsEndsTheSearchBeforeAnyCoarseAngleIsReadEvenSideBySide()
    {
        OcrPage first = WordPage("12.5", 1f, display: true);
        OcrPage better = WordPage("12345.678", 1f, display: true);
        var angles = new System.Collections.Concurrent.ConcurrentBag<int>();
        (OcrPage page, int? angle) = PageAngleSearch.Search(first, (s, _) => { angles.Add(s); return first; }, false, (q, _) => q == 2 ? better : first, 4, 3, default);
        Assert.Equal(180, angle);
        Assert.Same(better, page);
        Assert.Empty(angles);
    }
}
