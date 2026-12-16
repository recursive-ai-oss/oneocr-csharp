using OneImage;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Model;
using OneOcr.Models;
using OneOcr.Recognition;

namespace OneOcr.Tests;

/// <summary>The second recognizer that reads the lines inside device-display regions.</summary>
public class DisplayRecognizerTests
{
    private static readonly string[] LatinChars = ["a", "b", "c", "d", "e", "f", " "];
    private static readonly string[] DigitChars = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "."];

    private static IEnumerable<int> Levels(Stripes.Stand s, params string[] chars) => chars.Select(c => c == " " ? s.Index[c] + Stripes.Thin : s.Index[c]);

    private static (OcrEngine Engine, byte[] Pixels) Setup(bool displayFlag, bool withDisplayRecognizer)
    {
        Stripes.Stand latin = Stripes.Family(null, LatinChars, 0);
        Stripes.Stand digits = Stripes.Family(["Qseg"], DigitChars, 30);
        byte[] px = Stripes.White(600, 160);
        // A printed label (letters, in the first recognizer's band) and a readout (digits, in the display recognizer's band).
        int labelEnd = Stripes.Row(px, 600, 100, 40, Stripes.Spaced(Levels(latin, "a", "b", "c")));
        int readoutEnd = Stripes.Row(px, 600, 100, 100, Stripes.Spaced(Levels(digits, "3", "6", ".", "0")));
        DetectedLine label = Stripes.Around(100, 40, labelEnd - 100, Stripes.Ink);
        DetectedLine readout = Stripes.Around(100, 100, readoutEnd - 100, Stripes.Ink) with { InDisplay = displayFlag };
        LineRecognizer first = withDisplayRecognizer ? latin.Recognizer.WithDisplay(digits.Recognizer) : latin.Recognizer;
        return (OcrEngine.Create(first).WithDetector(new Stripes.StubDetector(Stripes.Detection(label, readout))), px);
    }

    [Fact]
    public void ALineInsideADisplayRegionIsReadByTheDisplayRecognizer()
    {
        var (engine, px) = Setup(displayFlag: true, withDisplayRecognizer: true);
        OcrPage page = engine.Ocr(Stripes.PageImage(px, 600, 160), Stripes.Options());
        Assert.Equal("abc\n36.0", page.ToText());
    }

    [Fact]
    public void LinesOutsideDisplayRegionsStayWithTheFirstRecognizer()
    {
        // The readout is not flagged: the first recognizer sees nothing in the digit stripes, so only the label is read.
        var (engine, px) = Setup(displayFlag: false, withDisplayRecognizer: true);
        Assert.Equal("abc", engine.Ocr(Stripes.PageImage(px, 600, 160), Stripes.Options()).ToText());
    }

    [Fact]
    public void WithoutADisplayRecognizerADisplayLineIsReadLikeAnyOther()
    {
        var (engine, px) = Setup(displayFlag: true, withDisplayRecognizer: false);
        Assert.Equal("abc", engine.Ocr(Stripes.PageImage(px, 600, 160), Stripes.Options()).ToText());
    }

    [Fact]
    public void TheReadingIsTheSameAtEveryDegree()
    {
        var (engine, px) = Setup(displayFlag: true, withDisplayRecognizer: true);
        Image image = Stripes.PageImage(px, 600, 160);
        string one = OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(1))]);
        Assert.Equal(one, OcrPageJson.ToJson([engine.Ocr(image, Stripes.Options(4))]));
    }

    [Fact]
    public void AnEngineTakesTheRecognizerFromAContainerAndKeepsTheOriginalUnchanged()
    {
        var baseEngine = OcrEngine.Create(ModelContainer.Parse(TestModels.RandomContainer(TestModels.Small, 5)), null, KernelPath.Scalar);
        Assert.False(baseEngine.HasDisplayRecognizer);
        using var stream = new MemoryStream(TestModels.RandomContainer(TestModels.Small, 9));
        OcrEngine withDisplay = baseEngine.WithDisplayRecognizer(stream);
        Assert.True(withDisplay.HasDisplayRecognizer);
        Assert.False(baseEngine.HasDisplayRecognizer);
        Assert.Throws<ArgumentNullException>(() => baseEngine.WithDisplayRecognizer((Stream)null!));
    }

    [Fact]
    public void APageWithoutDisplayLinesReadsTheSameWithTheRecognizerInstalled()
    {
        var (px, _) = EngineTests.SyntheticPage(900, 420, [60, 130, 200, 270], 14, 8);
        Image page = Image.FromPixels<Gray8>(px.Select(b => new Gray8(b)).ToArray(), 900, 420);
        var plain = OcrEngine.Create(ModelContainer.Parse(TestModels.RandomContainer(TestModels.Small, 5)), null, KernelPath.Scalar);
        using var stream = new MemoryStream(TestModels.RandomContainer(TestModels.Small, 9));
        OcrEngine withDisplay = plain.WithDisplayRecognizer(stream);
        Assert.Equal(OcrPageJson.ToJson([plain.Ocr(page)]), OcrPageJson.ToJson([withDisplay.Ocr(page)]));
    }

    [Fact]
    public void ThePinNamesTheDisplayRecognizer()
    {
        BundledModel pin = BundledModels.DisplayRecognizer;
        Assert.Equal("crnn-v0", pin.Name);
        Assert.Equal("display-recognizer", pin.Role);
        Assert.Equal("seg7-v3-0.1.1", pin.Version);
        Assert.Equal("54cfd55591adfef1fad8809383c555b4fe71c73af5d5aebc2e76b881752e01bd", pin.Sha256);
        Assert.Equal(4617872, pin.Bytes);
        Assert.Equal("seg7-v3-0.1.1.onm", pin.Asset);
    }

    /// <summary>
    /// With ONEOCR_DISPLAY_PARITY_DIR naming a fixture directory of the display model (<c>model.onm</c>, <c>fixtures.json</c>, the layer files):
    /// every layer matches PyTorch on every kernel path, and the logits are bit-identical across paths and degrees.
    /// </summary>
    [Fact]
    public void TheDisplayModelMatchesPyTorchAndIsBitIdenticalAcrossPathsAndDegrees()
    {
        string? dir = Environment.GetEnvironmentVariable("ONEOCR_DISPLAY_PARITY_DIR");
        if (string.IsNullOrEmpty(dir))
        {
            Assert.Skip("ONEOCR_DISPLAY_PARITY_DIR is not set.");
        }

        foreach (KernelPath path in Dispatch.Available())
        {
            ParityFixtures.Run(dir, path);
        }

        var container = ModelContainer.Load(Path.Combine(dir, "model.onm"));
        int classes = CrnnModel.FromContainer(container, OcrLimits.Default).Classes;
        var scalar = new LineRecognizer(CrnnModel.FromContainer(container, OcrLimits.Default), OcrLimits.Default, KernelPath.Scalar);
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        foreach (System.Text.Json.JsonElement line in doc.RootElement.GetProperty("lines").EnumerateArray())
        {
            Image image = Image.Load(Path.Combine(dir, line.GetProperty("png").GetString()!));
            var px = new Gray8[image.Width * image.Height];
            image.CopyPixelsTo<Gray8>(px, new ImageRect(0, 0, image.Width, image.Height));
            byte[] gray = px.Select(p => p.V).ToArray();
            float[] reference = scalar.Forward(gray, image.Width, 1, null, CancellationToken.None, out int steps);
            foreach (KernelPath path in Dispatch.Available())
            {
                var other = new LineRecognizer(CrnnModel.FromContainer(container, OcrLimits.Default), OcrLimits.Default, path);
                foreach (int degree in new[] { 1, 4 })
                {
                    float[] got = other.Forward(gray, image.Width, degree, null, CancellationToken.None, out int gotSteps);
                    Assert.Equal(steps, gotSteps);
                    Assert.True(reference.AsSpan(0, steps * classes).SequenceEqual(got.AsSpan(0, steps * classes)), $"{path} degree {degree} differs on {line.GetProperty("id").GetString()}");
                }
            }
        }
    }
}
