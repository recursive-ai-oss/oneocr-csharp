using System.Globalization;
using System.Text;
using OneImage;

namespace OneOcr.Tests;

/// <summary>
/// Templates built from a reference image, on the same rendered card layouts as <see cref="TemplateRenderedTests"/>: one reference per
/// layout, then fresh renders at other scales, turns and offsets. Runs when the bundled models and the test font are available. The statistics
/// are written to the file named by ONEOCR_TEMPLATE_BUILD_REPORT when it is set.
/// </summary>
public class TemplateBuilderTests
{
    private const int W = TemplateRenderedTests.CardWidth, H = TemplateRenderedTests.CardHeight;

    private static OcrReferenceField[] FieldsOf(TemplateRenderedTests.Layout layout) =>
    [
        .. layout.Items.Select(i => new OcrReferenceField(i.Key, new OcrBox(i.X - 12.0, i.Y + 30.0, Math.Min(0.97 * W, i.X + 430.0), i.Y + 36 + (36 * 1.3) + 8)) { SingleLine = true }),
    ];

    private static Image Reference(string font, TemplateRenderedTests.Layout layout, int set = 0)
    {
        byte[] card = TemplateRenderedTests.Card(font, layout, set, 1.0, out int w, out int h);
        return Image.FromPixels<Gray8>(card.Select(b => new Gray8(b)).ToArray(), w, h);
    }

    private static OcrTemplateBuildResult Build(OcrEngine engine, string font, TemplateRenderedTests.Layout layout, OcrTemplateBuildOptions? options = null) =>
        engine.BuildTemplate(Reference(font, layout), FieldsOf(layout), options ?? new OcrTemplateBuildOptions { DocumentType = "id-card", Name = $"{layout.Name}-{layout.Face}" });

    [Fact]
    public void BuiltTemplatesPickTheRightLayoutAndReadItsFieldsOnShiftedScaledAndTurnedCards()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        var report = new StringBuilder();
        var results = TemplateRenderedTests.Layouts.Select(l => Build(engine!, font!, l)).ToList();
        foreach (OcrTemplateBuildResult r in results)
        {
            report.Append(r.Describe());
            Assert.True(r.IsReliable, r.Describe());
            Assert.True(r.Check!.IsMatch, r.Describe());
        }

        var set = new OcrTemplateSet(results.Select(r => r.Template));
        (double Scale, double Turn, double X, double Y)[] views = [(1.0, 0, 0, 0), (0.75, 0, 140, 90), (1.3, 2.5, 120, 70), (0.9, -3.0, 60, 150)];
        int pages = 0, picked = 0, wrongPick = 0, fieldsRead = 0, fieldsRight = 0;
        var failures = new List<string>();
        foreach (int valueSet in new[] { 0, 1 })
        {
            foreach (TemplateRenderedTests.Layout layout in TemplateRenderedTests.Layouts)
            {
                foreach ((double scale, double turn, double ox, double oy) in views)
                {
                    byte[] card = TemplateRenderedTests.Card(font!, layout, valueSet, scale, out int cw, out int ch);
                    int canvasW = (int)(cw * 1.45) + 40, canvasH = (int)(ch * 1.35) + 40;
                    if (scale == 1.0 && turn == 0)
                    {
                        canvasW = cw;
                        canvasH = ch;
                    }

                    OcrTemplateResult result = engine!.ReadTemplate(TemplateRenderedTests.OnCanvas(card, cw, ch, canvasW, canvasH, ox, oy, turn), set);
                    pages++;
                    string want = $"{layout.Name}-{layout.Face}";
                    if (result.TemplateName == want)
                    {
                        picked++;
                        foreach (TemplateRenderedTests.Item item in layout.Items)
                        {
                            fieldsRead++;
                            string got = TemplateRenderedTests.Norm(result.Text(item.Key) ?? "");
                            if (got == TemplateRenderedTests.ValueOf(valueSet, item.Key))
                            {
                                fieldsRight++;
                            }
                            else
                            {
                                failures.Add($"{want} set{valueSet} scale {scale} turn {turn}: {item.Key} '{got}'");
                            }
                        }
                    }
                    else
                    {
                        wrongPick += result.IsMatch ? 1 : 0;
                        failures.Add($"{want} set{valueSet} scale {scale} turn {turn}: picked {result.TemplateName ?? "nothing"}");
                    }
                }
            }
        }

        (string Name, Image Page)[] others =
        [
            ("invoice", TemplateRenderedTests.Plain(font!, ["INVOICE NO 4471", "BILL TO SAMPLE LTD", "ITEM QUANTITY PRICE", "TOTAL DUE 120.00"], 1000, 630, 34)),
            ("paragraph", TemplateRenderedTests.Plain(font!, ["The quick brown fox jumps over", "the lazy dog while the card", "reader looks for something else"], 1000, 630, 30)),
            ("blank", TemplateRenderedTests.Plain(font!, [], 1000, 630, 30)),
            ("other-card", TemplateRenderedTests.OnCanvas(TemplateRenderedTests.Card(font!, new TemplateRenderedTests.Layout("x", "front", "DRIVING LICENCE", 260, 44, [new("SURNAME", "surname", 60, 150), new("DATE OF BIRTH", "birth", 60, 370), new("VEHICLE CLASS", "class", 560, 370)]), 0, 1.0, out int ow, out int oh), ow, oh, ow, oh, 0, 0, 0)),
            ("one-label", TemplateRenderedTests.Plain(font!, ["SURNAME", "SAMPLE"], 1000, 630, 34)),
        ];
        int noMatch = 0;
        foreach ((string name, Image other) in others)
        {
            OcrTemplateResult r = engine!.ReadTemplate(other, set);
            if (!r.IsMatch && r.Fields.Count == 0)
            {
                noMatch++;
            }
            else
            {
                failures.Add($"{name}: picked {r.TemplateName} at {r.Score:0.00}");
            }
        }

        report.Append(CultureInfo.InvariantCulture, $"pages {pages}, picked right {picked}, picked wrong {wrongPick}, fields {fieldsRight}/{fieldsRead}, no-match pages {noMatch}/{others.Length}\n");
        foreach (string f in failures)
        {
            report.AppendLine(f);
        }

        string? path = Environment.GetEnvironmentVariable("ONEOCR_TEMPLATE_BUILD_REPORT");
        if (path is not null)
        {
            File.WriteAllText(path, report.ToString());
        }

        TestContext.Current.SendDiagnosticMessage(report.ToString());
        Assert.Equal(0, wrongPick);
        Assert.Equal(pages, picked);
        Assert.Equal(others.Length, noMatch);
        Assert.True(fieldsRight >= 0.95 * fieldsRead, report.ToString());
    }

    [Fact]
    public void ABuiltSetSurvivesTheJsonRoundTripAndBuildsTheSameAtEveryDegree()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        TemplateRenderedTests.Layout layout = TemplateRenderedTests.Layouts[0];
        OcrTemplateBuildResult built = Build(engine!, font!, layout);
        OcrTemplateSet set = built.AddTo();
        string json = set.ToJson();
        OcrTemplateSet back = OcrTemplateSet.Parse(json);
        Assert.Equal(json, back.ToJson());
        OcrTemplate a = set.Templates[0], b = back.Templates[0];
        Assert.Equal(a.DocumentType, b.DocumentType);
        Assert.Equal(a.AspectRatio, b.AspectRatio);
        Assert.Equal(a.Anchors.Select(x => (x.Text, x.Box, x.Weight)), b.Anchors.Select(x => (x.Text, x.Box, x.Weight)));
        Assert.Equal(a.Fields.Select(x => (x.Name, x.Box, x.SingleLine, x.Margin)), b.Fields.Select(x => (x.Name, x.Box, x.SingleLine, x.Margin)));

        string at1 = BuildAt(engine!, font!, layout, 1), at4 = BuildAt(engine!, font!, layout, 4);
        Assert.Equal(at1, at4);
        Assert.Equal(json, at1);

        // A file and bytes give the same template as the image they decode to.
        string dir = Path.Combine(Path.GetTempPath(), "oneocr-build-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string file = Path.Combine(dir, "ref.png");
            Reference(font!, layout).Save(file);
            var options = new OcrTemplateBuildOptions { DocumentType = "id-card", Name = $"{layout.Name}-{layout.Face}" };
            string fromFile = engine!.BuildTemplate(file, FieldsOf(layout), options).AddTo().ToJson();
            string fromBytes = engine.BuildTemplate(File.ReadAllBytes(file), FieldsOf(layout), options).AddTo().ToJson();
            Assert.Equal(fromFile, fromBytes);
            Assert.Equal(json, fromFile);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    private static string BuildAt(OcrEngine engine, string font, TemplateRenderedTests.Layout layout, int degree) =>
        engine.BuildTemplate(
            Reference(font, layout), FieldsOf(layout), new OcrTemplateBuildOptions { DocumentType = "id-card", Name = $"{layout.Name}-{layout.Face}" }, new OcrOptions { MaxDegreeOfParallelism = degree }).AddTo().ToJson();

    [Fact]
    public void ALabelThatAFieldBoxCutsThroughIsNotAnAnchorAndTheBuildSaysSo()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        TemplateRenderedTests.Layout layout = TemplateRenderedTests.Layouts[0];
        TemplateRenderedTests.Item surname = layout.Items[0];
        // The box starts in the middle of the printed label above the value.
        OcrReferenceField[] fields =
        [
            new("surname", new OcrBox(surname.X - 12.0, surname.Y + 10.0, surname.X + 430.0, surname.Y + 90.0)) { SingleLine = true },
            .. FieldsOf(layout).Skip(1),
        ];
        OcrTemplateBuildResult r = engine!.BuildTemplate(Reference(font!, layout), fields, new OcrTemplateBuildOptions { DocumentType = "id-card", Name = "cut" });
        Assert.DoesNotContain(r.Anchors, a => TemplateText(a.Text) == "surname");
        Assert.Contains(r.Diagnostics, d => d.Code == OcrDiagnosticCodes.TemplateFieldOverText && d.Message.Contains("SURNAME", StringComparison.Ordinal));
        Assert.True(r.Anchors.Count >= 3, r.Describe());

        // With the exclusion lifted the label may be used.
        OcrTemplateBuildResult lifted = engine.BuildTemplate(Reference(font!, layout), fields, new OcrTemplateBuildOptions { DocumentType = "id-card", Name = "cut", AllowAnchorsOverFields = true });
        Assert.Contains(lifted.Anchors, a => TemplateText(a.Text) == "surname");
    }

    private static string TemplateText(string s) => new([.. s.Where(char.IsLetterOrDigit).Select(char.ToLowerInvariant)]);

    [Fact]
    public void ARepeatedLabelIsNotAnAnchor()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        Image page = TemplateRenderedTests.Plain(font!, ["CLUB MEMBERSHIP", "ADDRESS", "ADDRESS", "TELEPHONE", "OCCUPATION"], 1000, 630, 34);
        OcrTemplateBuildResult r = engine!.BuildTemplate(page, [new OcrReferenceField("value", new OcrBox(520, 60, 960, 130))], new OcrTemplateBuildOptions { DocumentType = "form", MinAnchors = 3 });
        Assert.DoesNotContain(r.Anchors, a => TemplateText(a.Text) == "address");
        Assert.Contains(r.Anchors, a => TemplateText(a.Text) == "telephone");
        Assert.Contains(r.Anchors, a => TemplateText(a.Text) == "occupation");
    }

    [Fact]
    public void TooFewAnchorsAreADiagnosticAndAnErrorInStrictMode()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        Image page = TemplateRenderedTests.Plain(font!, ["SURNAME", "12 34 56"], 1000, 630, 34);
        OcrReferenceField[] fields = [new("value", new OcrBox(60, 150, 500, 220))];
        OcrTemplateBuildResult r = engine!.BuildTemplate(page, fields);
        Assert.Single(r.Anchors);
        Assert.False(r.IsReliable);
        Assert.Contains(r.Diagnostics, d => d.Code == OcrDiagnosticCodes.TemplateFewAnchors);
        ArgumentException e = Assert.Throws<ArgumentException>(() => engine.BuildTemplate(page, fields, new OcrTemplateBuildOptions { Strict = true }));
        Assert.Contains("anchors", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AFieldThatReadsNothingOnTheReferenceIsReported()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        TemplateRenderedTests.Layout layout = TemplateRenderedTests.Layouts[0];
        OcrReferenceField[] fields = [.. FieldsOf(layout), new OcrReferenceField("blank", new OcrBox(600, 540, 950, 610))];
        OcrTemplateBuildResult r = engine!.BuildTemplate(Reference(font!, layout), fields, new OcrTemplateBuildOptions { DocumentType = "id-card", Name = "x" });
        Assert.Contains(r.Diagnostics, d => d.Code == OcrDiagnosticCodes.TemplateFieldEmpty && d.Message.Contains("blank", StringComparison.Ordinal));
        Assert.Equal("", r.Check!.Fields.Single(f => f.Name == "blank").Text);
        Assert.True(r.Check.IsMatch);
    }

    [Fact]
    public void ABuildCheckedAgainstASetSeesAnotherLayoutThatFitsBetter()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        TemplateRenderedTests.Layout front = TemplateRenderedTests.Layouts[0], back = TemplateRenderedTests.Layouts[1];
        OcrTemplateSet set = Build(engine!, font!, front).AddTo();
        OcrTemplateBuildResult more = engine!.BuildTemplate(Reference(font!, back), FieldsOf(back), new OcrTemplateBuildOptions { DocumentType = "id-card", Name = "back", Against = set });
        Assert.True(more.Check!.IsMatch, more.Describe());
        OcrTemplateSet both = more.AddTo();
        Assert.Equal(2, both.Templates.Count);
        Assert.Equal(set.MinScore, both.MinScore);
        Assert.Throws<ArgumentException>(() => more.AddTo(both));

        // The same reference under a second name is an equal layout: the first template of the set matches it as well as the new one, or better.
        OcrTemplateBuildResult twin = engine.BuildTemplate(Reference(font!, front), FieldsOf(front), new OcrTemplateBuildOptions { DocumentType = "id-card", Name = "twin", Against = set });
        Assert.False(twin.Check!.IsMatch);
        Assert.Contains(twin.Diagnostics, d => d.Code == OcrDiagnosticCodes.TemplateCheckFailed);
    }

    [Fact]
    public void LimitsAreCheckedBeforeTheReferenceIsRead()
    {
        OcrEngine? bundled = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(bundled is null || font is null, "The bundled models or the test font are not available.");
        OcrEngine engine = OcrEngine.LoadBundled(new OcrLimits { MaxTemplateFields = 2, MaxTemplateAnchors = 4 });
        TemplateRenderedTests.Layout layout = TemplateRenderedTests.Layouts[0];
        Image reference = Reference(font!, layout);
        Assert.Throws<OcrLimitException>(() => engine.BuildTemplate(reference, FieldsOf(layout)));
        Assert.Throws<OcrLimitException>(() => engine.BuildTemplate(reference, FieldsOf(layout).Take(2), new OcrTemplateBuildOptions { MaxAnchors = 5 }));
        Assert.Throws<ArgumentException>(() => engine.BuildTemplate(reference, FieldsOf(layout).Take(1).Concat(FieldsOf(layout).Take(1))));
        Assert.Throws<ArgumentException>(() => engine.BuildTemplate(reference, []));
        Assert.Throws<ArgumentException>(() => engine.BuildTemplate(reference, [new OcrReferenceField("off", new OcrBox(5000, 5000, 5100, 5100))]));
        Assert.True(engine.BuildTemplate(reference, FieldsOf(layout).Take(2)).Anchors.Count <= 4);
    }

    [Fact]
    public void AReferenceFieldTakesTheBoundsOfItsCornersAndRefusesNothing()
    {
        var quad = new OcrQuad(new OcrPoint(10, 20), new OcrPoint(110, 22), new OcrPoint(108, 60), new OcrPoint(8, 58));
        var field = new OcrReferenceField("name", quad);
        Assert.Equal(new OcrBox(8, 20, 110, 60), field.Bounds);
        Assert.Equal(0.5, field.Margin);
        Assert.Throws<ArgumentException>(() => new OcrReferenceField(" ", new OcrBox(0, 0, 1, 1)));
        Assert.Throws<ArgumentException>(() => new OcrReferenceField("a", new OcrBox(5, 5, 5, 9)));
        Assert.Throws<ArgumentException>(() => new OcrReferenceField("a", new OcrBox(0, 0, double.NaN, 9)));
        Assert.Throws<ArgumentOutOfRangeException>(() => new OcrReferenceField("a", new OcrBox(0, 0, 4, 9)) { Margin = 5 });
    }
}
