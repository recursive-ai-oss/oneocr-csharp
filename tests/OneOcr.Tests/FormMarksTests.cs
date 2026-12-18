using OneImage;
using OneOcr.Layout;

namespace OneOcr.Tests;

/// <summary>Scanned forms with dust, ticked boxes, stamps and signatures read as ordinary documents: nothing on them is a device readout.</summary>
[Collection("DisplayConstants")]
public class FormMarksTests
{
    /// <summary>Writes the synthetic form set as PNG files to the folder named by ONEOCR_FORMS_OUT (for comparing releases); skipped when it is not set.</summary>
    [Fact]
    public void DumpForms()
    {
        string? outDir = Environment.GetEnvironmentVariable("ONEOCR_FORMS_OUT");
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(outDir is null || font is null, "ONEOCR_FORMS_OUT or the test font is not available.");
        Directory.CreateDirectory(outDir!);
        for (int seed = 1; seed <= 8; seed++)
        {
            for (int l = 0; l < RenderedForms.Looks.Length; l++)
            {
                for (int page = 0; page < (seed <= 2 ? 3 : 1); page++)
                {
                    RenderedForms.Page(font!, seed, page, RenderedForms.Looks[l]).Save(Path.Combine(outDir!, $"form-s{seed}-l{l}-p{page}.png"));
                }
            }
        }
    }

    /// <summary>Writes crops of the rows of some forms (narrow, medium and wide boxes, as a pipeline that re-reads form fields cuts them) to ONEOCR_FORMS_OUT/crops; skipped when it is not set.</summary>
    [Fact]
    public void DumpCrops()
    {
        string? outDir = Environment.GetEnvironmentVariable("ONEOCR_FORMS_OUT");
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(outDir is null || font is null, "ONEOCR_FORMS_OUT or the test font is not available.");
        string dir = Path.Combine(outDir!, "crops");
        Directory.CreateDirectory(dir);
        int[] rows = [110, 190, 300, 420, 540, 660, 790, 910, 1080, 1250];
        int[] rights = [900, 1100, 1600];
        foreach (int seed in new[] { 1, 2, 3, 4 })
        {
            foreach (int l in new[] { 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 })
            {
                Image page = RenderedForms.Page(font!, seed, 0, RenderedForms.Looks[l]);
                double s = RenderedForms.Looks[l].Dpi / 200.0;
                foreach (int row in rows)
                {
                    foreach (int right in rights)
                    {
                        int x0 = (int)(140 * s), x1 = (int)(right * s), y0 = (int)((row - 30) * s), y1 = (int)((row + 70) * s);
                        page.Crop(x0, y0, x1 - x0, y1 - y0).Save(Path.Combine(dir, $"crop-s{seed}-l{l}-r{row}-w{right}.png"));
                    }
                }
            }
        }
    }

    /// <summary>
    /// A scanned form is never read as a device display, however faint, sparse or speckled: reading it with the display stages switched on gives the text, boxes and confidences of reading it
    /// without them.
    /// </summary>
    [Fact]
    public void FaintAndSparseFormsReadAsWithoutTheDisplayStages()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        var off = new OcrOptions { RefineDisplays = false };
        for (int seed = 1; seed <= 3; seed++)
        {
            for (int l = 0; l < RenderedForms.Looks.Length; l++)
            {
                Image page = RenderedForms.Page(font!, seed, 0, RenderedForms.Looks[l]);
                Assert.True(Describe(engine!.Ocr(page, off)) == Describe(engine.Ocr(page)), $"seed {seed} look {l} reads differently with the display stages");
            }
        }
    }

    private static string Describe(OcrPage page) =>
        page.Orientation + "|" + page.Text + "|" + string.Join(';', page.Blocks.SelectMany(b => b.Lines).SelectMany(l => l.Words).Select(w => $"{w.Text}@{w.Box.Left},{w.Box.Top},{w.Box.Right},{w.Box.Bottom}:{w.Confidence:R}"));

    /// <summary>
    /// The clean-up of stray marks belongs to readings of device photos. A scanned form with a few stray marks (tick boxes, dust) is a document: with the clean-up
    /// made as eager as it can be, a form still reads with its marks and its printed labels, as it does with the clean-up off.
    /// </summary>
    [Fact]
    public void AFormWithStrayMarksKeepsItsLabelsWhateverTheCleanUpThreshold()
    {
        OcrEngine? engine = TemplateRenderedTests.Engine();
        string? font = TemplateRenderedTests.FontFile();
        Assert.SkipWhen(engine is null || font is null, "The bundled models or the test font are not available.");
        int before = DisplayFallback.SpeckPageMin;
        try
        {
            foreach ((int seed, int look) in new[] { (4, 14), (1, 13), (2, 14), (8, 14) })
            {
                Image page = RenderedForms.Page(font!, seed, 0, RenderedForms.Looks[look]);
                DisplayFallback.SpeckPageMin = 0;
                string off = Describe(engine!.Ocr(page));
                DisplayFallback.SpeckPageMin = 1;
                string eager = Describe(engine.Ocr(page));
                Assert.Equal(off, eager);
                Assert.Contains("Wholesale", eager, StringComparison.Ordinal);
            }
        }
        finally
        {
            DisplayFallback.SpeckPageMin = before;
        }
    }
}

[CollectionDefinition("DisplayConstants", DisableParallelization = true)]
public class DisplayConstantsCollection;
