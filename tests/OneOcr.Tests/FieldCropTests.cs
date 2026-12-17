using System.Numerics;
using OneImage;
using OneImage.Text;
using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>
/// A crop of a form field (a label and a typed entry, a few hundred pixels wide) is ordinary text: the display stages must not take it for
/// a device readout, and a picture read with <see cref="OcrOptions.DetectOrientation"/> off is never turned. Synthetic crops, drawn here.
/// </summary>
public class FieldCropTests
{
    [Fact]
    public void SmallPicturesAreFieldCropsAndLargeOnesAreNot()
    {
        Assert.True(DisplayFallback.IsFieldCrop(400, 51, null));
        Assert.True(DisplayFallback.IsFieldCrop(255, 255, null));
        Assert.False(DisplayFallback.IsFieldCrop(640, 640, null));
        Assert.False(DisplayFallback.IsFieldCrop(257, 257, null));
        // The declared resolution scales the area: the same pixels at 400 dpi are a quarter of the page area, at 100 dpi four times.
        Assert.True(DisplayFallback.IsFieldCrop(400, 400, 400));
        Assert.False(DisplayFallback.IsFieldCrop(400, 400, 100));
        Assert.False(DisplayFallback.IsFieldCrop(400, 400, 200));
    }

    private static Image Entry(string font, string label, string value, int width, int height, int size)
    {
        var px = new Rgba32[width * height];
        Array.Fill(px, new Rgba32(255, 255, 255, 255));
        Image image = Image.FromPixels<Rgba32>(px, width, height);
        Font f = new FontCollection().Add(font).CreateFont(size);
        image = image.DrawText(label, new TextOptions(f) { Origin = new Vector2(6, 6) }, new Rgba32(0, 0, 0, 255));
        return image.DrawText(value, new TextOptions(f) { Origin = new Vector2(6 + (size * (label.Length + 1) * 0.6f), 6) }, new Rgba32(0, 0, 0, 255));
    }

    private static string Describe(OcrPage page) =>
        page.Orientation + "|" + page.Text + "|" + string.Join(';', page.Blocks.SelectMany(b => b.Lines).SelectMany(l => l.Words).Select(w => $"{w.Text}@{w.Box.Left},{w.Box.Top},{w.Box.Right},{w.Box.Bottom}"));

    [Fact]
    public void AnUprightLabelAndEntryCropIsNotTurnedAndReadsLikeTheOrdinaryReading()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        (string Label, string Value)[] crops = [("Account", "0000-9156"), ("Date", "2025-05-13"), ("Name", "Anna Muster"), ("Phone", "555 0142")];
        foreach ((string label, string value) in crops)
        {
            Image crop = Entry(font!, label + ":", value, 360, 51, 26);
            OcrPage shown = engine!.Ocr(crop);
            OcrPage plain = engine.Ocr(crop, new OcrOptions { RefineDisplays = false });
            Assert.Equal(0, shown.Orientation);
            Assert.Equal(Describe(plain), Describe(shown));
            Assert.Contains(value[..1], shown.Text, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void NoOrientationDetectionMeansNoTurnOnAnyPath()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        var options = new OcrOptions { DetectOrientation = false };
        // Small crops, and a larger picture of big digits with little else on it (the kind the display stages look at).
        Image[] pictures =
        [
            Entry(font!, "Total:", "36.0", 360, 51, 26),
            Entry(font!, "", "12:00", 700, 400, 150),
            Entry(font!, "", "0000-9156", 900, 300, 120),
        ];
        foreach (Image picture in pictures)
        {
            Assert.Equal(0, engine!.Ocr(picture, options).Orientation);
            Assert.Equal(0, engine.Ocr(picture, new OcrOptions { DetectOrientation = false, RefineDisplays = false }).Orientation);
        }
    }

    [Fact]
    public void StrayMarksOnAPageWithoutADisplayWindowAreKept()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        // A page of text with a scatter of small marks: the reading is the ordinary one whether or not the display stages are on.
        Image page = Entry(font!, "Invoice", "number 4711 was paid on 2025-05-13", 900, 700, 30);
        Font f = new FontCollection().Add(font!).CreateFont(24);
        for (int i = 0; i < 16; i++)
        {
            page = page.DrawText("x", new TextOptions(f) { Origin = new Vector2(40 + ((i % 4) * 190), 120 + ((i / 4) * 130)) }, new Rgba32(0, 0, 0, 255));
        }

        Assert.Equal(Describe(engine!.Ocr(page, new OcrOptions { RefineDisplays = false })), Describe(engine.Ocr(page)));
    }
}
