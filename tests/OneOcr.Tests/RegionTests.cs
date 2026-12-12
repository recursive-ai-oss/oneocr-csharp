using OneImage;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Regions;
using OneOcr.Templates;

namespace OneOcr.Tests;

/// <summary>Reading parts of an image on their own: what comes back is what the crop alone reads, in the pixels of the whole image.</summary>
public class RegionTests
{
    private static OcrEngine NewEngine(OcrLimits? limits = null) =>
        OcrEngine.Create(ModelContainer.Parse(TestModels.RandomContainer(TestModels.Small, 5)), limits, KernelPath.Scalar);

    private static Image Page(int width = 900, int height = 420, int seed = 3) =>
        Image.FromPixels<Gray8>(EngineTests.SyntheticPage(width, height, [.. Enumerable.Range(0, (height - 20) / 60).Select(i => 30 + (60 * i))], 14, 8, seed: seed).Pixels.Select(b => new Gray8(b)).ToArray(), width, height);

    private static string Hash(OcrPage page) => OcrPageJson.ToJson([page]);

    [Fact]
    public void ARectangleReadsAsTheCropAloneAndComesBackInImageCoordinates()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        var box = new OcrBox(90, 85, 700, 250);
        OcrRegionResult result = Assert.Single(engine.OcrRegions(image, [new OcrReadRegion(box, "block")]));
        OcrPage alone = engine.Ocr(image.Crop(90, 85, 610, 165));
        Assert.Equal(alone.ToText(), result.Text);
        Assert.Equal("block", result.Name);
        Assert.Equal(new OcrBox(90, 85, 700, 250), result.ReadBox);
        Assert.Equal(900, result.Page.Width);
        Assert.Equal(420, result.Page.Height);
        Assert.NotEmpty(alone.Words);
        Assert.Equal(alone.Words.Select(w => new OcrBox(w.Box.Left + 90, w.Box.Top + 85, w.Box.Right + 90, w.Box.Bottom + 85)), result.Words.Select(w => w.Box));
        Assert.Equal(alone.Words.Select(w => w.Text), result.Words.Select(w => w.Text));
        Assert.Equal(alone.Words.Select(w => w.Confidence), result.Words.Select(w => w.Confidence));
        // Characters move with their words.
        Assert.Equal(alone.Words[0].Chars.Select(c => c.Box.Left + 90), result.Words[0].Chars.Select(c => c.Box.Left));
    }

    [Fact]
    public void AMarginIsBlankBackgroundAroundThePartAndBoxesStayInImageCoordinates()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        var part = new Gray8[610 * 165];
        image.CopyPixelsTo<Gray8>(part, new ImageRect(90, 85, 610, 165));
        // The same part by hand, inside 20 white pixels on every side.
        int w = 650, h = 205;
        var padded = new Gray8[w * h];
        Array.Fill(padded, new Gray8(255));
        for (int y = 0; y < 165; y++)
        {
            part.AsSpan(y * 610, 610).CopyTo(padded.AsSpan(((y + 20) * w) + 20, 610));
        }

        OcrPage alone = engine.Ocr(Image.FromPixels<Gray8>(padded, w, h));
        OcrRegionResult result = Assert.Single(engine.OcrRegions(image, [new OcrReadRegion(new OcrBox(90, 85, 700, 250)) { Margin = 20 }]));
        Assert.NotEmpty(alone.Words);
        Assert.Equal(alone.ToText(), result.Text);
        Assert.Equal(alone.Words.Select(x => new OcrBox(x.Box.Left + 70, x.Box.Top + 65, x.Box.Right + 70, x.Box.Bottom + 65)), result.Words.Select(x => x.Box));
        Assert.Throws<ArgumentOutOfRangeException>(() => new OcrReadRegion(new OcrBox(0, 0, 5, 5)) { Margin = -1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new OcrReadRegion(new OcrBox(0, 0, 5, 5)) { Margin = double.NaN });
    }

    [Fact]
    public void ResultsComeInTheOrderGivenAndRegionsMayOverlap()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        OcrReadRegion[] regions = [new(new OcrBox(0, 0, 900, 150), "a"), new(new OcrBox(50, 100, 800, 300), "b"), new(new OcrBox(0, 0, 900, 150), "c")];
        IReadOnlyList<OcrRegionResult> results = engine.OcrRegions(image, regions);
        Assert.Equal(["a", "b", "c"], results.Select(r => r.Name));
        Assert.Equal(results[0].Text, results[2].Text);
        Assert.Equal(Hash(results[0].Page), Hash(results[2].Page));
        Assert.Empty(engine.OcrRegions(image, []));
    }

    [Fact]
    public void AnAsyncCallAndADifferentDegreeGiveTheSamePages()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        OcrReadRegion[] regions = [new(new OcrBox(80, 20, 800, 200)), new(new OcrQuad(new OcrPoint(100, 60), new OcrPoint(700, 80), new OcrPoint(695, 240), new OcrPoint(95, 220)))];
        string one = string.Join('|', engine.OcrRegions(image, regions, Opt.Degree(1)).Select(r => Hash(r.Page)));
        string four = string.Join('|', engine.OcrRegions(image, regions, Opt.Degree(4)).Select(r => Hash(r.Page)));
        string async = string.Join('|', engine.OcrRegionsAsync(image, regions, Opt.Degree(2)).GetAwaiter().GetResult().Select(r => Hash(r.Page)));
        Assert.Equal(one, four);
        Assert.Equal(one, async);
    }

    [Fact]
    public void ATurnedRegionIsResampledUprightAndItsBoxesCarryTheTurn()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        // A parallelogram turned by about 2.3 degrees.
        var quad = new OcrQuad(new OcrPoint(100, 60), new OcrPoint(700, 84), new OcrPoint(696, 244), new OcrPoint(96, 220));
        OcrRegionResult r = Assert.Single(engine.OcrRegions(image, [new OcrReadRegion(quad)]));
        Assert.NotEmpty(r.Words);
        OcrBox bounds = new OcrReadRegion(quad).Bounds;
        foreach (OcrWord w in r.Words)
        {
            Assert.NotNull(w.Quad);
            Assert.InRange(w.Box.Left, bounds.Left - 2, bounds.Right + 2);
            Assert.InRange(w.Box.Top, bounds.Top - 2, bounds.Bottom + 2);
            // The word's quad leans like the region's top edge: down to the right.
            Assert.True(w.Quad!.Value.P1.Y > w.Quad.Value.P0.Y);
        }
    }

    [Fact]
    public void ARegionBeyondTheImageIsReadWhereItIsInsideAndOneWhollyOutsideReadsNothing()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        IReadOnlyList<OcrRegionResult> results = engine.OcrRegions(image, [new OcrReadRegion(new OcrBox(-50, -20, 500, 200), "edge"), new OcrReadRegion(new OcrBox(1000, 500, 1200, 600), "away")]);
        Assert.Equal(new OcrBox(0, 0, 500, 200), results[0].ReadBox);
        Assert.Equal(OcrDiagnosticCodes.RegionClipped, Assert.Single(results[0].Diagnostics).Code);
        Assert.Equal(engine.Ocr(image.Crop(0, 0, 500, 200)).ToText(), results[0].Text);
        Assert.Null(results[1].ReadBox);
        Assert.Equal("", results[1].Text);
        Assert.Equal(OcrDiagnosticCodes.RegionOutside, Assert.Single(results[1].Diagnostics).Code);
        Assert.Empty(results[1].Page.Blocks);
    }

    [Fact]
    public void LimitsAreCheckedBeforeAnyPixelIsRead()
    {
        OcrEngine few = NewEngine(new OcrLimits { MaxRegionsPerCall = 2 });
        Image image = Page();
        OcrReadRegion r = new(new OcrBox(0, 0, 100, 100));
        OcrLimitException e = Assert.Throws<OcrLimitException>(() => few.OcrRegions(image, [r, r, r]));
        Assert.Equal(nameof(OcrLimits.MaxRegionsPerCall), e.LimitName);

        // A region that would be enormous once cut out, from corners alone.
        var huge = new OcrReadRegion(new OcrQuad(new OcrPoint(0, 0), new OcrPoint(1e9, 1e3), new OcrPoint(1e9, 1e9), new OcrPoint(-1e3, 1e9)));
        e = Assert.Throws<OcrLimitException>(() => NewEngine().OcrRegions(image, [r, huge]));
        Assert.Equal(nameof(OcrLimits.MaxImagePixels), e.LimitName);
        // An upright box far beyond the image is clipped to it, not a limit error.
        Assert.Single(NewEngine().OcrRegions(image, [new OcrReadRegion(new OcrBox(-1e12, -1e12, 1e12, 1e12))]));
    }

    [Fact]
    public void ARegionWithBadCoordinatesIsRefused()
    {
        Assert.Throws<ArgumentException>(() => new OcrReadRegion(new OcrBox(0, 0, double.NaN, 10)));
        Assert.Throws<ArgumentException>(() => new OcrReadRegion(new OcrBox(10, 0, 5, 10)));
        Assert.Throws<ArgumentException>(() => new OcrReadRegion(new OcrBox(0, 0, double.PositiveInfinity, 10)));
        // Corners running anticlockwise are inside out.
        Assert.Throws<ArgumentException>(() => new OcrReadRegion(new OcrQuad(new OcrPoint(0, 0), new OcrPoint(0, 10), new OcrPoint(10, 10), new OcrPoint(10, 0))));
        Assert.Throws<ArgumentNullException>(() => NewEngine().OcrRegions(Page(), [null!]));
    }

    [Fact]
    public void SingleLineJoinsTheWordsAcrossThePartWithASpace()
    {
        OcrEngine engine = NewEngine();
        Image image = Page();
        var box = new OcrBox(0, 0, 900, 420);
        OcrRegionResult plain = engine.OcrRegions(image, [new OcrReadRegion(box)])[0];
        string joined = engine.OcrRegions(image, [new OcrReadRegion(box) { SingleLine = true }])[0].Text;
        Assert.Contains('\n', plain.Text);
        Assert.DoesNotContain('\n', joined);
        Assert.Equal(string.Join(' ', plain.Words.OrderBy(w => w.Box.Left + w.Box.Right).Select(w => w.Text)), joined);
    }

    // ---- the anchor search and alignment, on pages built from known words ----------------------------------------------------

    private static OcrPage WordsPage(double width, double height, params (string Text, double Cx, double Cy, double W, double H)[] words)
    {
        var blocks = new List<OcrBlock>();
        foreach (var (text, cx, cy, w, h) in words)
        {
            // One line: the words share the width in proportion to their letters.
            string[] parts = text.Split(' ');
            double left = cx - (w / 2), per = w / text.Length;
            var line = new List<OcrWord>();
            foreach (string part in parts)
            {
                var wordBox = new OcrBox(left, cy - (h / 2), left + (per * part.Length), cy + (h / 2));
                line.Add(new OcrWord(part, wordBox, 0.99f, 0.99f, OcrSource.Ocr, []));
                left += per * (part.Length + 1);
            }

            var box = new OcrBox(cx - (w / 2), cy - (h / 2), cx + (w / 2), cy + (h / 2));
            blocks.Add(new OcrBlock(OcrBlockRole.Body, false, box, [new OcrLine(text, line, [0], box, 0.99f, OcrSource.Ocr)], 0.99f));
        }

        return new OcrPage(0, width, height, 150, blocks);
    }

    private static OcrTemplate Card(string type, string name, params (string Text, OcrBox Box)[] anchors) =>
        new(type, name, [new OcrTemplateField("number", new OcrBox(0.1, 0.6, 0.6, 0.7))], [.. anchors.Select(a => new OcrTemplateAnchor(a.Text, a.Box))], aspectRatio: 1.6);

    [Fact]
    public void AnchorsPlaceTheFrameOnAPageThatIsShiftedScaledAndTurned()
    {
        OcrBox title = new(0.3, 0.05, 0.7, 0.12), surname = new(0.05, 0.25, 0.2, 0.3), birth = new(0.05, 0.55, 0.3, 0.6);
        OcrTemplate card = Card("card", "front", ("IDENTITY CARD", title), ("SURNAME", surname), ("DATE OF BIRTH", birth));
        // The card, 1.6 wide per unit of height, laid on a 1400 x 1000 canvas at scale 700, turned 2.5 degrees about its centre and shifted.
        double scale = 700, turn = 2.5 * Math.PI / 180, cos = Math.Cos(turn), sin = Math.Sin(turn);
        Affine truth = new(scale * cos, scale * sin, -scale * sin, scale * cos, 250, 130);
        OcrPoint Place(OcrBox b) => truth.Apply(new OcrPoint((b.Left + b.Right) / 2 * 1.6, (b.Top + b.Bottom) / 2));
        (string, double, double, double, double) Word(string text, OcrBox b) => (text, Place(b).X, Place(b).Y, 150 * (b.Right - b.Left) * 4, 30);
        OcrPage page = WordsPage(1400, 1000, Word("IDENTITY CARD", title), Word("SURNAME", surname), Word("DATE OF BIRTH", birth), Word("SURNAME", new OcrBox(0.7, 0.8, 0.85, 0.85)));
        TemplateMatch match = TemplateMatcher.Match(page, new OcrTemplateSet([card]), 1400, 1000);
        TemplateFit fit = Assert.Single(match.Fits);
        Assert.True(fit.Score > 0.9, $"score {fit.Score}");
        Assert.Equal(3, fit.AnchorsFound);
        foreach (OcrPoint corner in new[] { new OcrPoint(0, 0), new OcrPoint(1.6, 0), new OcrPoint(1.6, 1), new OcrPoint(0, 1), new OcrPoint(0.8, 0.5) })
        {
            OcrPoint want = truth.Apply(corner), got = fit.FrameToPixels.Apply(corner);
            Assert.InRange(Math.Abs(want.X - got.X), 0, 0.5);
            Assert.InRange(Math.Abs(want.Y - got.Y), 0, 0.5);
        }
    }

    [Fact]
    public void AMisreadAnchorStillCountsAndAnUnrelatedPageMatchesNothing()
    {
        OcrTemplate card = Card("card", "front", ("IDENTITY CARD", new OcrBox(0.3, 0.05, 0.7, 0.12)), ("DATE OF BIRTH", new OcrBox(0.05, 0.55, 0.3, 0.6)));
        OcrPage misread = WordsPage(1600, 1000, ("1DENTITY CARO", 800, 85, 400, 40), ("DATE OF BIRTH", 280, 575, 300, 40));
        TemplateFit fit = Assert.Single(TemplateMatcher.Match(misread, new OcrTemplateSet([card]), 1600, 1000).Fits);
        Assert.Equal(2, fit.AnchorsFound);
        Assert.InRange(fit.Score, 0.75, 0.99);
        OcrPage other = WordsPage(1600, 1000, ("INVOICE", 800, 85, 400, 40), ("TOTAL DUE", 280, 575, 300, 40));
        TemplateFit none = Assert.Single(TemplateMatcher.Match(other, new OcrTemplateSet([card]), 1600, 1000).Fits);
        Assert.Equal(0, none.AnchorsFound);
        Assert.True(none.Score < OcrTemplateSet.DefaultMinScore);
    }

    [Fact]
    public void AnchorsWithoutBoxesScoreAndTheAspectRatioBreaksTies()
    {
        var wide = new OcrTemplate("slip", "wide", [new OcrTemplateField("f", new OcrBox(0, 0, 0.5, 0.5))], [new OcrTemplateAnchor("RECEIPT")], aspectRatio: 2.0);
        var tall = new OcrTemplate("slip", "tall", [new OcrTemplateField("f", new OcrBox(0, 0, 0.5, 0.5))], [new OcrTemplateAnchor("RECEIPT")], aspectRatio: 0.5);
        OcrPage page = WordsPage(1000, 500, ("Receipt", 500, 60, 200, 40));
        TemplateMatch match = TemplateMatcher.Match(page, new OcrTemplateSet([tall, wide]), 1000, 500);
        Assert.True(match.Fits[1].Score > match.Fits[0].Score);
        Assert.InRange(match.Fits[1].Score, 0.95, 1.0);
    }
}
