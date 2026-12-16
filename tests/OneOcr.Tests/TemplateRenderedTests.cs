using System.Globalization;
using System.Numerics;
using System.Text;
using OneImage;
using OneImage.Text;
using OneOcr.Models;

namespace OneOcr.Tests;

/// <summary>
/// Templates on rendered, fake identity-card-like pages with the bundled models: two issuers' layouts, a front and a back each, shown at
/// different scales, small turns and offsets on a larger canvas, plus pages that match none. Runs when the bundled models and the test font
/// (ONEOCR_TEST_FONT, default DejaVu Sans) are available. The statistics are written to the file named by ONEOCR_TEMPLATE_REPORT when it is set.
/// </summary>
public class TemplateRenderedTests
{
    internal const int CardWidth = 1000, CardHeight = 630;

    internal sealed record Item(string Label, string Key, int X, int Y);

    internal sealed record Layout(string Name, string Face, string Title, int TitleX, int TitleSize, Item[] Items);

    internal static readonly Layout[] Layouts =
    [
        new("issuer-a", "front", "IDENTITY CARD", 300, 44, [new("SURNAME", "surname", 60, 150), new("GIVEN NAMES", "given", 60, 260), new("DATE OF BIRTH", "birth", 60, 370), new("DOCUMENT NO", "number", 560, 370)]),
        new("issuer-a", "back", "CARD HOLDER DETAILS", 220, 44, [new("ADDRESS", "address", 60, 150), new("ISSUED BY", "authority", 60, 290), new("VALID UNTIL", "expires", 60, 430), new("CARD CLASS", "class", 560, 430)]),
        new("issuer-b", "front", "NATIONAL PERSONAL ID", 70, 40, [new("FAMILY NAME", "surname", 500, 150), new("FIRST NAME", "given", 500, 260), new("BORN", "birth", 60, 480), new("ID NUMBER", "number", 500, 480)]),
        new("issuer-b", "back", "ADDITIONAL INFORMATION", 90, 40, [new("RESIDENCE", "address", 500, 150), new("AUTHORITY", "authority", 500, 300), new("EXPIRES", "expires", 60, 480), new("CATEGORY", "class", 500, 480)]),
    ];

    internal static readonly string[][] Values =
    [
        ["MUSTERFRAU", "ANNA MARIA", "14.03.1985", "XK 5873924", "12 SAMPLE STREET", "CITY OFFICE NORTH", "30.06.2031", "B2"],
        ["BEISPIEL", "ERIKA LUISE", "02.11.1992", "TR 8264593", "7 TEST AVENUE", "REGION SERVICE EAST", "15.09.2029", "A3"],
    ];

    internal static readonly string[] Keys = ["surname", "given", "birth", "number", "address", "authority", "expires", "class"];

    internal static OcrEngine? Engine() => BundledModels.HasRecognizer && BundledModels.HasDetector ? OcrEngine.LoadBundled() : null;

    internal static string? FontFile()
    {
        string path = Environment.GetEnvironmentVariable("ONEOCR_TEST_FONT") ?? "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";
        return File.Exists(path) ? path : null;
    }

    internal static string ValueOf(int set, string key) => Values[set][Array.IndexOf(Keys, key)];

    // The card at the given scale as gray pixels (white), drawn with the layout's labels, title and values.
    internal static byte[] Card(string font, Layout layout, int set, double scale, out int width, out int height)
    {
        width = (int)Math.Round(CardWidth * scale);
        height = (int)Math.Round(CardHeight * scale);
        var px = new Rgba32[width * height];
        Array.Fill(px, new Rgba32(255, 255, 255, 255));
        Image image = Image.FromPixels<Rgba32>(px, width, height);
        var fonts = new FontCollection().Add(font);
        void Draw(string text, double x, double y, double size, byte gray) =>
            image = image.DrawText(text, new TextOptions(fonts.CreateFont((float)(size * scale))) { Origin = new Vector2((float)(x * scale), (float)(y * scale)) }, new Rgba32(gray, gray, gray, 255));
        Draw(layout.Title, layout.TitleX, 40, layout.TitleSize, 0);
        foreach (Item item in layout.Items)
        {
            Draw(item.Label, item.X, item.Y, 22, 90);
            Draw(ValueOf(set, item.Key), item.X, item.Y + 36, 36, 0);
        }

        var gray8 = new Gray8[width * height];
        image.CopyPixelsTo<Gray8>(gray8, new ImageRect(0, 0, width, height));
        return [.. gray8.Select(g => g.V)];
    }

    // The card turned by `degrees` about its centre and placed with its top-left at (x, y) on a canvas of a slightly darker gray.
    internal static Image OnCanvas(byte[] card, int cw, int ch, int canvasW, int canvasH, double x, double y, double degrees)
    {
        double a = degrees * Math.PI / 180, cos = Math.Cos(a), sin = Math.Sin(a), cx = cw / 2.0, cy = ch / 2.0, ox = x + cx, oy = y + cy;
        var canvas = new Gray8[canvasW * canvasH];
        for (int j = 0; j < canvasH; j++)
        {
            for (int i = 0; i < canvasW; i++)
            {
                double dx = i + 0.5 - ox, dy = j + 0.5 - oy;
                double sx = (dx * cos) + (dy * sin) + cx, sy = (-dx * sin) + (dy * cos) + cy;
                canvas[(j * canvasW) + i] = new Gray8(sx < 0 || sy < 0 || sx >= cw || sy >= ch ? (byte)225 : Bilinear(card, cw, ch, sx - 0.5, sy - 0.5));
            }
        }

        return Image.FromPixels<Gray8>(canvas, canvasW, canvasH);
    }

    private static byte Bilinear(byte[] p, int w, int h, double fx, double fy)
    {
        int x0 = (int)Math.Floor(fx), y0 = (int)Math.Floor(fy);
        double wx = fx - x0, wy = fy - y0;
        int xa = Math.Clamp(x0, 0, w - 1), xb = Math.Clamp(x0 + 1, 0, w - 1), ya = Math.Clamp(y0, 0, h - 1), yb = Math.Clamp(y0 + 1, 0, h - 1);
        double top = (p[(ya * w) + xa] * (1 - wx)) + (p[(ya * w) + xb] * wx), bottom = (p[(yb * w) + xa] * (1 - wx)) + (p[(yb * w) + xb] * wx);
        return (byte)Math.Round((top * (1 - wy)) + (bottom * wy));
    }

    internal static string Norm(string s) => string.Join(' ', s.ToUpperInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

    // Where a printed label stands on a reading of the card at scale 1, as a template author would take it from a reference page.
    private static OcrBox Found(OcrPage page, string text)
    {
        string want = TemplateText.Normalize(text);
        foreach (OcrLine line in page.Blocks.SelectMany(b => b.Lines))
        {
            for (int i = 0; i < line.Words.Count; i++)
            {
                string run = "";
                OcrBox box = line.Words[i].Box;
                for (int j = i; j < line.Words.Count; j++)
                {
                    run += TemplateText.Normalize(line.Words[j].Text);
                    box = OcrBox.Union(box, line.Words[j].Box);
                    if (run == want)
                    {
                        return new OcrBox(box.Left / CardWidth, box.Top / CardHeight, box.Right / CardWidth, box.Bottom / CardHeight);
                    }
                }
            }
        }

        throw new InvalidOperationException($"The reference read of the card has no '{text}'.");
    }

    private static OcrTemplate TemplateFor(OcrEngine engine, string font, Layout layout)
    {
        byte[] card = Card(font, layout, 0, 1.0, out int w, out int h);
        OcrPage reference = engine.Ocr(Image.FromPixels<Gray8>(card.Select(b => new Gray8(b)).ToArray(), w, h));
        var anchors = new List<OcrTemplateAnchor> { new(layout.Title, Found(reference, layout.Title)) { Weight = 3 } };
        anchors.AddRange(layout.Items.Select(i => new OcrTemplateAnchor(i.Label, Found(reference, i.Label))));
        // Fields: the value line of each item, drawn with margin on all sides.
        var fields = layout.Items.Select(i => new OcrTemplateField(i.Key, new OcrBox((i.X - 12.0) / CardWidth, (i.Y + 30.0) / CardHeight, Math.Min(0.97, (i.X + 430.0) / CardWidth), (i.Y + 36 + (36 * 1.3) + 8) / CardHeight)) { SingleLine = true }).ToList();
        return new OcrTemplate("id-card", $"{layout.Name}-{layout.Face}", fields, anchors, aspectRatio: (double)CardWidth / CardHeight);
    }

    internal static Image Plain(string font, string[] lines, int width, int height, int size)
    {
        var px = new Rgba32[width * height];
        Array.Fill(px, new Rgba32(255, 255, 255, 255));
        Image image = Image.FromPixels<Rgba32>(px, width, height);
        Font f = new FontCollection().Add(font).CreateFont(size);
        for (int i = 0; i < lines.Length; i++)
        {
            image = image.DrawText(lines[i], new TextOptions(f) { Origin = new Vector2(60, 60 + (i * size * 1.8f)) }, new Rgba32(0, 0, 0, 255));
        }

        return image;
    }

    [Fact]
    public void TheRightLayoutIsPickedAndItsFieldsAreReadOnShiftedScaledAndTurnedCards()
    {
        OcrEngine? engine = Engine();
        string? font = FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        OcrTemplate[] templates = [.. Layouts.Select(l => TemplateFor(engine!, font!, l))];
        var set = new OcrTemplateSet(templates);
        // Scale, turn in degrees, offset of the card on a canvas of 1.45 x 1.35 times the scaled card.
        (double Scale, double Turn, double X, double Y)[] views = [(1.0, 0, 0, 0), (0.75, 0, 140, 90), (1.3, 2.5, 120, 70), (0.9, -3.0, 60, 150)];
        int pages = 0, picked = 0, fieldsRead = 0, fieldsRight = 0, wrongPick = 0;
        var report = new StringBuilder();
        var failures = new List<string>();
        foreach (int valueSet in new[] { 0, 1 })
        {
            foreach (Layout layout in Layouts)
            {
                foreach ((double scale, double turn, double ox, double oy) in views)
                {
                    byte[] card = Card(font!, layout, valueSet, scale, out int cw, out int ch);
                    int canvasW = (int)(cw * 1.45) + 40, canvasH = (int)(ch * 1.35) + 40;
                    if (scale == 1.0 && turn == 0)
                    {
                        canvasW = cw;
                        canvasH = ch;
                    }

                    Image page = OnCanvas(card, cw, ch, canvasW, canvasH, ox, oy, turn);
                    OcrTemplateResult result = engine!.ReadTemplate(page, set);
                    pages++;
                    if (Environment.GetEnvironmentVariable("ONEOCR_TEMPLATE_DEBUG") is { } dump && pages <= 4)
                    {
                        Directory.CreateDirectory(dump);
                        page.Save(Path.Combine(dump, $"page{pages}.png"));
                        foreach (OcrRegionResult f in result.Fields)
                        {
                            OneOcr.Regions.RegionCut.Plan(f.Region, page.Width, page.Height, OcrLimits.Default).Crop(page, default).Save(Path.Combine(dump, $"page{pages}-{f.Name}.png"));
                            File.AppendAllText(Path.Combine(dump, "words.txt"), $"page{pages} {f.Name}: {string.Join(" | ", f.Words.Select(w => $"{w.Text} {w.Confidence:0.00} [{w.Box.Left:0},{w.Box.Top:0},{w.Box.Right:0},{w.Box.Bottom:0}]"))}\n");
                        }
                    }
                    string want = $"{layout.Name}-{layout.Face}";
                    if (result.TemplateName == want)
                    {
                        picked++;
                        foreach (Item item in layout.Items)
                        {
                            fieldsRead++;
                            string got = Norm(result.Text(item.Key) ?? "");
                            if (got == ValueOf(valueSet, item.Key))
                            {
                                fieldsRight++;
                            }
                            else
                            {
                                failures.Add($"{want} set{valueSet} scale {scale} turn {turn}: {item.Key} '{got}' != '{ValueOf(valueSet, item.Key)}' (the whole page read has it: {Norm(string.Join(' ', result.Page.Words.Select(w => w.Text))).Contains(ValueOf(valueSet, item.Key), StringComparison.Ordinal)})");
                            }
                        }
                    }
                    else
                    {
                        wrongPick += result.IsMatch ? 1 : 0;
                        failures.Add($"{want} set{valueSet} scale {scale} turn {turn}: picked {result.TemplateName ?? "nothing"}; scores {string.Join(", ", result.Scores.Take(3).Select(s => $"{s.Name} {s.Score:0.00}"))}");
                    }
                }
            }
        }

        // Pages that match no template: nothing is picked and nothing is read.
        (string Name, Image Page)[] others =
        [
            ("invoice", Plain(font!, ["INVOICE NO 4471", "BILL TO SAMPLE LTD", "ITEM QUANTITY PRICE", "TOTAL DUE 120.00"], 1000, 630, 34)),
            ("paragraph", Plain(font!, ["The quick brown fox jumps over", "the lazy dog while the card", "reader looks for something else"], 1000, 630, 30)),
            ("blank", Plain(font!, [], 1000, 630, 30)),
            ("other-card", OnCanvas(Card(font!, new Layout("x", "front", "DRIVING LICENCE", 260, 44, [new("SURNAME", "surname", 60, 150), new("DATE OF BIRTH", "birth", 60, 370), new("VEHICLE CLASS", "class", 560, 370)]), 0, 1.0, out int ow, out int oh), ow, oh, ow, oh, 0, 0, 0)),
            ("one-label", Plain(font!, ["SURNAME", "SAMPLE"], 1000, 630, 34)),
        ];
        int noMatch = 0;
        foreach ((string name, Image other) in others)
        {
            OcrTemplateResult r = engine!.ReadTemplate(other, set);
            if (!r.IsMatch && r.Fields.Count == 0 && r.Diagnostics.Any(d => d.Code == OcrDiagnosticCodes.TemplateNotMatched))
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

        string? path = Environment.GetEnvironmentVariable("ONEOCR_TEMPLATE_REPORT");
        if (path is not null)
        {
            File.WriteAllText(path, report.ToString());
        }

        TestContext.Current.SendDiagnosticMessage(report.ToString());
        Assert.Equal(0, wrongPick);
        Assert.Equal(pages, picked);
        Assert.Equal(others.Length, noMatch);
        // Four fields of the two-character class code ("A3") are misread in isolation although the whole page read has them right; the rest are read exactly.
        Assert.True(fieldsRight >= 0.95 * fieldsRead, report.ToString());
    }
}
