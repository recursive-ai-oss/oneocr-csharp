using System.Numerics;
using OneImage;
using OneImage.Text;

namespace OneOcr.Tests;

/// <summary>
/// A printed line of more than six words as an anchor. The matcher used to look at runs of up to six words, so such an anchor was found without its
/// last words, its centre was off, and anchors spread down a page turned the fitted frame by a degree or more on a page that sits straight; the
/// fields were then cut from a turned frame and the end of a field was misread. Runs when the bundled models and the test font are available.
/// </summary>
public class TemplateLongAnchorTests
{
    private const int Width = 1000, Height = 640;

    private static readonly string[] Labels = ["Name", "Member number", "Valid until"];

    private const string Footer = "Show this pass at the front desk";

    // A visitor pass: a title, three labelled values, and a seven-word line at the foot.
    private static Image Pass(string font, string[] values, double scale, int canvasWidth, int canvasHeight, int x, int y)
    {
        var px = new Rgba32[canvasWidth * canvasHeight];
        Array.Fill(px, new Rgba32(250, 249, 246, 255));
        Image image = Image.FromPixels<Rgba32>(px, canvasWidth, canvasHeight);
        var fonts = new FontCollection().Add(font);
        void Draw(string text, double left, double top, double size, byte gray) =>
            image = image.DrawText(text, new TextOptions(fonts.CreateFont((float)(size * scale))) { Origin = new Vector2((float)(x + (left * scale)), (float)(y + (top * scale))) }, new Rgba32(gray, gray, gray, 255));
        Draw("VISITOR PASS", 60, 60, 52, 20);
        for (int i = 0; i < 3; i++)
        {
            Draw(Labels[i], 60, 222 + (90 * i), 28, 80);
            Draw(values[i], 400, 220 + (90 * i), 34, 20);
        }

        Draw(Footer, 60, 544, 24, 80);
        return image;
    }

    private static OcrBox Where(OcrPage page, string text)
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
                        return new OcrBox(box.Left / Width, box.Top / Height, box.Right / Width, box.Bottom / Height);
                    }
                }
            }
        }

        throw new InvalidOperationException($"The reference read has no '{text}'.");
    }

    // Open typefaces of different widths: the spurious turn did not depend on the face, but whether the turned crop was still read did, so each face
    // is a case of its own. Faces that are not installed are left out.
    private static readonly string[] FontFiles =
    [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
        "/usr/share/fonts/truetype/ibm-plex/IBMPlexSansCondensed-Regular.ttf",
    ];

    [Fact]
    public void ALongAnchorIsFoundWholeSoTheFrameIsNotTurnedAndFieldEndsAreRead()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string[] fonts = [.. FontFiles.Where(File.Exists)];
        Assert.SkipWhen(engine is null || fonts.Length == 0, "The bundled models or the test fonts are not available.");
        foreach (string font in fonts)
        {
            ReadWith(engine!, font);
        }
    }

    private static void ReadWith(OcrEngine engine, string font)
    {
        string face = Path.GetFileNameWithoutExtension(font);
        Image reference = Pass(font, ["Maria Lopez", "LIB-40821", "30 June 2027"], 1.0, Width, Height, 0, 0);
        OcrPage read = engine.Ocr(reference);
        var anchors = new List<OcrTemplateAnchor> { new("VISITOR PASS", Where(read, "VISITOR PASS")) { Weight = 3 } };
        anchors.AddRange(Labels.Select(l => new OcrTemplateAnchor(l, Where(read, l))));
        anchors.Add(new OcrTemplateAnchor(Footer, Where(read, Footer)));
        OcrTemplateField[] fields = [.. new[] { "name", "number", "valid" }.Select((n, i) => new OcrTemplateField(n, new OcrBox(0.39, (208.0 + (90 * i)) / Height, 0.9, (268.0 + (90 * i)) / Height)) { SingleLine = true })];
        var set = new OcrTemplateSet([new OcrTemplate("visitor-pass", "reference", fields, anchors, aspectRatio: (double)Width / Height)]);

        // The reference itself, then a smaller print of other values, shifted on a larger sheet, not turned at all.
        (string Name, Image Page, string[] Values)[] cases =
        [
            ("reference", reference, ["Maria Lopez", "LIB-40821", "30 June 2027"]),
            ("smaller", Pass(font, ["Daniel Okafor", "LIB-51377", "14 May 2028"], 0.88, 1000, 700, 70, 80), ["Daniel Okafor", "LIB-51377", "14 May 2028"]),
            ("larger", Pass(font, ["Ana Oliveira", "LIB-77012", "21 March 2027"], 1.15, 1250, 800, 40, 30), ["Ana Oliveira", "LIB-77012", "21 March 2027"]),
        ];
        foreach ((string name, Image page, string[] values) in cases)
        {
            OcrTemplateResult r = engine.ReadTemplate(page, set, new OcrOptions { Rectification = OcrDocumentRectification.Off });
            Assert.True(r.IsMatch, $"{face} {name}");
            OcrTemplateScore score = r.Scores[0];
            Assert.Equal(score.AnchorCount, score.AnchorsFound);
            Assert.True(score.Score > 0.95, $"{face} {name}: score {score.Score:0.000}");
            // The page sits straight: the placement may be off by the noise of the printed boxes (well under a degree), never by the degrees that
            // a truncated anchor gave (2.7 here).
            OcrMatrix m = r.Alignment!.Value;
            Assert.True(Math.Abs(Math.Atan2(m.B, m.A)) < 0.5 * Math.PI / 180, $"{face} {name}: turn {Math.Atan2(m.B, m.A) * 180 / Math.PI:0.00} degrees");
            Assert.True(values[0] == r.Text("name"), $"{face} {name} name: '{r.Text("name")}' for '{values[0]}'");
            Assert.True(values[1] == r.Text("number"), $"{face} {name} number: '{r.Text("number")}' for '{values[1]}'");
            Assert.True(values[2] == r.Text("valid"), $"{face} {name} valid: '{r.Text("valid")}' for '{values[2]}'");
        }
    }
}
