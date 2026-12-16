using System;
using System.Linq;
using OneOcr;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Tests;

// Builds a small random-weight recognizer, runs it, and checks the failure paths, all under NativeAOT.
var shape = new TestModels.Shape(8, [(4, 2, 2), (4, 2, 2), (8, 2, 1)], 8, 2, 12);
byte[] file = TestModels.RandomContainer(shape, 1);
LineRecognizer recognizer = LineRecognizer.FromContainer(ModelContainer.Parse(file));
byte[] image = TestModels.RandomImage(8, 96, 2);
RecognizedLine a = recognizer.Recognize(image, 96, 1);
RecognizedLine b = recognizer.Recognize(image, 96, 4);
if (a != b)
{
    Console.Error.WriteLine("degrees disagree");
    return 1;
}

try
{
    ModelContainer.Parse(file.AsSpan(0, file.Length - 1));
    Console.Error.WriteLine("truncated file was accepted");
    return 1;
}
catch (OcrModelException)
{
}

// The pinned recognizer: the manifest is readable and the bundled file is either absent (a clear model error) or matches its pin.
if (OneOcr.Models.BundledModels.Recognizer.Sha256.Length != 64)
{
    Console.Error.WriteLine("bad pin");
    return 1;
}

try
{
    OcrEngine.LoadBundled();
}
catch (OcrModelException) when (!OneOcr.Models.BundledModels.HasRecognizer)
{
}

// A page of four text-like lines through the whole pipeline: line finding, scaling, recognition, and the default engine.
var pageShape = new TestModels.Shape(32, [(8, 2, 2), (16, 2, 2), (16, 2, 1), (32, 2, 1), (32, 2, 1)], 24, 2, 41);
OcrEngine engine = OcrEngine.Load(new System.IO.MemoryStream(TestModels.RandomContainer(pageShape, 3)), withBundledModels: false);
var pixels = new OneImage.Gray8[600 * 300];
Array.Fill(pixels, new OneImage.Gray8(255));
foreach (int top in new[] { 40, 110, 180 })
{
    for (int y = top; y < top + 30; y++)
    {
        for (int x = 60; x < 500; x++)
        {
            if ((x / 7) % 3 != 0)
            {
                pixels[(y * 600) + x] = new OneImage.Gray8(10);
            }
        }
    }
}

OneImage.Image page = OneImage.Image.FromPixels<OneImage.Gray8>(pixels, 600, 300);
string t1 = engine.ToText(page, new OcrOptions { MaxDegreeOfParallelism = 1 }), t4 = page.ToText(engine);
if (t1 != t4 || t1.Split('\n').Length != 3)
{
    Console.Error.WriteLine("ToText disagrees or found the wrong number of lines");
    return 1;
}

// The async twins run the same code: same text and page, and a cancelled token ends the task as cancelled.
if (await page.ToTextAsync(engine) != t1 || OcrPageJson.ToJson([await engine.OcrAsync(page)]) != OcrPageJson.ToJson([engine.Ocr(page)])
    || engine.Ocr([page, page]).Count != 2)
{
    Console.Error.WriteLine("async twins disagree with sync");
    return 1;
}

// Pages read from file bytes: the density reader and the typed errors for bad files.
using (var png = new System.IO.MemoryStream())
{
    page.Save(png, OneImage.PngFormat.Instance, new OneImage.SaveOptions(), default);
    System.Collections.Generic.IReadOnlyList<OcrPage> fromBytes = engine.OcrPages(png.ToArray());
    if (fromBytes.Count != 1 || fromBytes[0].ToText() != t1 || fromBytes[0].Diagnostics.Any(d => d.Code.Length != 6))
    {
        Console.Error.WriteLine("OcrPages(bytes) disagrees with Ocr(image)");
        return 1;
    }
}

try
{
    engine.OcrPages(new byte[] { 1, 2, 3, 4 });
    Console.Error.WriteLine("a file that is not an image was read");
    return 1;
}
catch (OcrFormatException)
{
}

using (var cancelled = new System.Threading.CancellationTokenSource())
{
    cancelled.Cancel();
    try
    {
        await engine.OcrAsync(page, null, cancelled.Token);
        Console.Error.WriteLine("cancelled token was ignored");
        return 1;
    }
    catch (OperationCanceledException)
    {
    }
}

// The page detector: a random-weight one finds lines, regions and an orientation; the page is the same at every degree.
OcrEngine withDetector = engine.WithDetector(new System.IO.MemoryStream(TestDetectorModels.Random(TestDetectorModels.Small, 4)));
OcrPage d1 = withDetector.Ocr(page, new OcrOptions { MaxDegreeOfParallelism = 1 }), d4 = withDetector.Ocr(page, new OcrOptions { MaxDegreeOfParallelism = 4 });
if (!withDetector.HasDetector || engine.HasDetector || OcrPageJson.ToJson([d1]) != OcrPageJson.ToJson([d4]))
{
    Console.Error.WriteLine("the page detector path disagrees across degrees");
    return 1;
}

// Beam search with a language model and a lexicon: same text at every degree of parallelism, and a model that fits the charset.
string[] charset = TestModels.Charset(41);
string[] alphabet = [.. charset.Skip(2).Take(12)];
var beam = new OneOcr.Decoding.DecodeOptions
{
    Mode = OneOcr.Decoding.CtcDecoding.Beam,
    BeamWidth = 4,
    LanguageModel = OneOcr.Decoding.CharLanguageModel.Parse(TestLm.Build("smoke", alphabet, [string.Concat(alphabet.Take(4)), string.Concat(alphabet.Skip(2).Take(5))], 3)),
    Lexicon = OneOcr.Decoding.Lexicon.FromWords([string.Concat(alphabet.Take(3)), "x1"]),
};
string b1 = engine.ToText(page, beam, new OcrOptions { MaxDegreeOfParallelism = 1 }), b4 = engine.WithDecoding(beam).ToText(page, new OcrOptions { MaxDegreeOfParallelism = 4 });
if (b1 != b4 || b1.Split('\n').Length != 3)
{
    Console.Error.WriteLine("beam decoding disagrees across degrees");
    return 1;
}

// Word breaks from pixels and a word model: the page is the same at every degree, and the switch turns the step off.
OcrEngine spaced = engine.WithWordModel(OneOcr.Decoding.CharLanguageModel.Parse(TestLm.Build("smoke", alphabet, [string.Concat(alphabet.Take(4)), string.Concat(alphabet.Skip(2).Take(5))], 3)));
string s1 = OcrPageJson.ToJson([spaced.Ocr(page, new OcrOptions { MaxDegreeOfParallelism = 1 })]), s4 = OcrPageJson.ToJson([spaced.Ocr(page, new OcrOptions { MaxDegreeOfParallelism = 4 })]);
if (!spaced.HasWordModel || engine.HasWordModel || s1 != s4 || spaced.Ocr(page, new OcrOptions { FixWordSpacing = false }).Blocks.Count == 0)
{
    Console.Error.WriteLine("word spacing disagrees across degrees");
    return 1;
}

// A version 1 container: calibration is parsed (source-generated JSON), applied, and words come back with boxes.
OcrEngine calibrated = OcrEngine.Load(new System.IO.MemoryStream(TestModels.RandomContainerV1(pageShape, 3,
    "{\"raw\":\"word-mean-max-run\",\"scripts\":{\"Latin\":{\"x\":[0,1],\"y\":[0,0.5]}}}")), withBundledModels: false);
OneOcr.OcrPage words = calibrated.Ocr(page, new OneOcr.OcrOptions { MaxDegreeOfParallelism = 1 });
if (words.ToText() != t1 || words.Blocks.Sum(bl => bl.Lines.Count) != 3 || calibrated.Ocr(page, new OneOcr.OcrOptions { MaxDegreeOfParallelism = 4 }).ToText() != t1)
{
    Console.Error.WriteLine("Ocr disagrees with ToText");
    return 1;
}

// Non-square pixels (a standard-mode fax): stretched to square pixels, boxes mapped back, both resolutions in the page and its JSON.
OneOcr.OcrPage fax1 = calibrated.Ocr(page, new OneOcr.OcrOptions { Dpi = 200, VerticalDpi = 100, MaxDegreeOfParallelism = 1 });
OneOcr.OcrPage fax4 = calibrated.Ocr(page, new OneOcr.OcrOptions { Dpi = 200, VerticalDpi = 100, MaxDegreeOfParallelism = 4 });
string faxJson = OneOcr.OcrPageJson.ToJson([fax1]);
if (fax1.VerticalUnitsPerInch != 100 || fax1.Height != words.Height || faxJson != OneOcr.OcrPageJson.ToJson([fax4]) || OneOcr.OcrPageJson.Parse(faxJson)[0].VerticalUnitsPerInch != 100)
{
    Console.Error.WriteLine("non-square pixels are not handled");
    return 1;
}

// The page model's JSON: write, read, write again (source-generated, no reflection), and a malformed document is a typed error.
string json = OneOcr.OcrPageJson.ToJson([words]);
System.Collections.Generic.IReadOnlyList<OneOcr.OcrPage> back = OneOcr.OcrPageJson.Parse(json);
if (back.Count != 1 || OneOcr.OcrPageJson.ToJson(back) != json || back[0].ToText() != t1)
{
    Console.Error.WriteLine("page JSON does not round trip");
    return 1;
}

try
{
    OneOcr.OcrPageJson.Parse(json.Replace("\"oneocr.page\"", "\"other\""));
    Console.Error.WriteLine("wrong format accepted");
    return 1;
}
catch (OneOcr.OcrFormatException)
{
}

OcrEngine.ConfigureDefault(engine);
if (page.ToText() != t1)
{
    Console.Error.WriteLine("default engine disagrees");
    return 1;
}

// The LLM layer: a typed extraction through a fake handler, with the schema exported from source-generated type information.
var ocrWord = new OneOcr.OcrWord("Total", new OneOcr.OcrBox(10, 10, 60, 30), 0.9f, 0.9f, OneOcr.OcrSource.Ocr, new System.Collections.Generic.List<OneOcr.OcrChar>());
var ocrLine = new OneOcr.OcrLine("Total", new[] { ocrWord }, new[] { 0 }, ocrWord.Box, 0.9f, OneOcr.OcrSource.Ocr);
var llmPage = new OneOcr.OcrPage(0, 600, 300, 72, new[] { new OneOcr.OcrBlock(OneOcr.OcrBlockRole.Body, false, ocrWord.Box, new[] { ocrLine }, 0.9f) });
var llmHandler = new SmokeHandler();
var anthropic = new OneOcr.Llm.AnthropicProvider("smoke-key", "smoke-model", http: new System.Net.Http.HttpClient(llmHandler));
using (var llm = new OneOcr.Llm.LlmClient(anthropic, new OneOcr.Llm.LlmOptions { Cache = new OneOcr.Llm.LlmResultCache() }))
{
    var typed = llm.ExtractAsync(page, llmPage, "Read the total.", SmokeContext.Default.SmokeAnswer).GetAwaiter().GetResult();
    if (typed.Value?.Total != "12.50" || typed.Fields.Count != 1 || llmHandler.Calls != 1)
    {
        Console.Error.WriteLine("LLM extraction failed");
        return 1;
    }
}

using (var offline = new OneOcr.Llm.LlmClient(anthropic, new OneOcr.Llm.LlmOptions { Offline = true }))
{
    try
    {
        offline.ExtractAsync(page, llmPage, "x", SmokeContext.Default.SmokeAnswer).GetAwaiter().GetResult();
        Console.Error.WriteLine("offline client sent a request");
        return 1;
    }
    catch (OneOcr.OcrProviderException e) when (e.Failure == OneOcr.LlmFailure.Offline)
    {
    }
}

foreach (var provider in new OneOcr.Llm.LlmProvider[]
{
    new OneOcr.Llm.OpenAiProvider("k", "m", http: new System.Net.Http.HttpClient(llmHandler)),
    new OneOcr.Llm.GeminiProvider("k", "m", http: new System.Net.Http.HttpClient(llmHandler)),
    new OneOcr.Llm.AzureOpenAiProvider(new Uri("https://x.openai.azure.com"), "d", "k", http: new System.Net.Http.HttpClient(llmHandler)),
    new OneOcr.Llm.OpenAiCompatibleProvider(new Uri("http://localhost:1/v1"), "m", http: new System.Net.Http.HttpClient(llmHandler)),
})
{
    using var c = new OneOcr.Llm.LlmClient(provider);
    var estimate = c.Estimate(new[] { new OneOcr.Llm.LlmPageInput(page, llmPage) }, "x", "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":[\"string\",\"null\"]}}}");
    if (estimate.InputTokens <= 0)
    {
        Console.Error.WriteLine("no estimate");
        return 1;
    }
}

// Grounded read: every requested output from one call, values checked against the page.
var readHandler = new ReadHandler();
using (var rc = new OneOcr.Llm.LlmClient(new OneOcr.Llm.AnthropicProvider("smoke-key", "smoke-model", http: new System.Net.Http.HttpClient(readHandler))))
{
    var read = rc.ReadAsync(page, llmPage, new OneOcr.Llm.LlmReadOptions
    {
        Outputs = OneOcr.Llm.LlmOutputs.Text | OneOcr.Llm.LlmOutputs.Markdown | OneOcr.Llm.LlmOutputs.Json | OneOcr.Llm.LlmOutputs.PageModel,
        JsonSchema = "{\"type\":\"object\",\"properties\":{\"word\":{\"type\":[\"string\",\"null\"]}}}",
    }).GetAwaiter().GetResult();
    if (read.Calls != 1 || readHandler.Calls != 1 || read.Text != "Total" || read.Markdown != "**Total**" || read.Json != "{\"word\":\"Total\"}"
        || read.Fields.Count != 1 || read.Fields[0].State != OneOcr.Llm.GroundingState.Grounded || read.Pages.Count != 1)
    {
        Console.Error.WriteLine("grounded read failed");
        return 1;
    }
}

// Fine-tuning: stored labels in, a tuned model and a report out, then the review queue both ways.
string trainRoot = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "oneocr-aot-" + Guid.NewGuid().ToString("N"));
System.IO.Directory.CreateDirectory(trainRoot);
try
{
    var trainShape = new TestModels.Shape(32, [(8, 2, 2), (16, 2, 2), (16, 2, 1), (32, 2, 1), (32, 2, 1)], 24, 2, 41);
    string startPath = System.IO.Path.Combine(trainRoot, "start.onm");
    System.IO.File.WriteAllBytes(startPath, TestModels.RandomContainer(trainShape, 5));
    string work = System.IO.Path.Combine(trainRoot, "work");
    string[] trainCharset = TestModels.Charset(41);
    var store = new OneOcr.Training.WorkStore(work, OcrLimits.Default);
    for (int d = 0; d < 3; d++)
    {
        var doc = new OneOcr.Training.DocLabelsDto { Id = "doc" + d, Document = "d" + d + ".png", Height = 32 };
        for (int i = 0; i < 3; i++)
        {
            doc.Lines.Add(new OneOcr.Training.LineLabelDto
            {
                Index = i, Local = "x", Llm = trainCharset[1 + i] + trainCharset[2 + i], State = i == 2 ? OneOcr.Training.LineAgreement.Disagreed : OneOcr.Training.LineAgreement.Agreed,
                CropWidth = 96, Width = 96, Height = 32, Crop = TestModels.RandomImage(32, 96, (d * 3) + i),
            });
        }

        store.Save(doc);
    }

    var trainOptions = new OneOcr.Training.OcrTrainerOptions { ModelPath = startPath, WorkDirectory = work, Steps = 3, BatchSize = 4, HeldOutFraction = 0.34 };
    OneOcr.Training.TrainingReport trained = new OneOcr.Training.OcrTrainer(trainOptions).Train();
    if (trained.TrainLines != 4 || trained.Evaluation is null || trained.Steps != 3 || !System.IO.File.Exists(trained.ModelPath)
        || !OneOcr.Training.OcrTrainer.ToJson(trained).Contains("\"agreementRate\"", StringComparison.Ordinal))
    {
        Console.Error.WriteLine("fine-tuning failed");
        return 1;
    }

    OcrEngine.Load(trained.ModelPath);
    OneOcr.Training.ReviewExport exported = OneOcr.Training.LineReview.Export(work, System.IO.Path.Combine(trainRoot, "export"));
    string edited = System.IO.File.ReadAllText(exported.ReviewFile).Replace("\"text\": null", "\"text\": \"ab\"", StringComparison.Ordinal);
    OneOcr.Training.ReviewImportResult imported = OneOcr.Training.LineReview.Import(work, System.Text.Encoding.UTF8.GetBytes(edited));
    if (exported.Items != 3 || imported.Accepted != 3 || imported.UnknownIds != 0)
    {
        Console.Error.WriteLine("review round trip failed");
        return 1;
    }
}
finally
{
    System.IO.Directory.Delete(trainRoot, true);
}

Console.WriteLine($"ok: {a.Text.Length} characters, confidence {a.Confidence:F3}");
// A PDF: the text layer of a generated page, and a page with a scanned insert and a garbled line through rendering and the recognizer.
var pdfFiles = OneOcr.Tests.PdfFixtures.Seeds().ToDictionary(s => s.Name, s => s.Bytes);
var pdfText = OneOcr.Pdf.PdfOcr.Read(pdfFiles["text-plain"], engine, new OneOcr.Pdf.PdfOcrOptions { ReadImages = false });
if (pdfText.Count != 1 || !pdfText[0].Text.Contains("Corner anchor alpha", StringComparison.Ordinal) || pdfText[0].Words.Any(w => w.Source != OneOcr.OcrSource.TextLayer))
{
    Console.Error.WriteLine("PDF text layer was not read");
    return 1;
}

var pdfMixed = OneOcr.Pdf.PdfOcr.Read(pdfFiles["mixed-small"], engine, new OneOcr.Pdf.PdfOcrOptions { RenderDpi = 150, CrossCheckLines = 0 });
if (pdfMixed.Count != 1 || !pdfMixed[0].Words.Any(w => w.Source == OneOcr.OcrSource.TextLayer))
{
    Console.Error.WriteLine("PDF page with a scanned insert was not read");
    return 1;
}

// Searchable PDFs: an image page and a PDF page each get an invisible text layer, written by the PDF layer's own font and writer.
var scanPixels = new OneImage.Gray8[300 * 120];
for (int i = 0; i < scanPixels.Length; i++)
{
    scanPixels[i] = new OneImage.Gray8((byte)(i / 300 is > 40 and < 60 && i % 300 is > 20 and < 200 ? 0 : 255));
}

using (var imagePdf = new System.IO.MemoryStream())
{
    OneOcr.Pdf.SearchablePdfExtensions.ToSearchablePdf(OneImage.Image.FromPixels<OneImage.Gray8>(scanPixels, 300, 120), engine, imagePdf, new OneOcr.Pdf.SearchablePdfOptions { Ocr = new OneOcr.OcrOptions { Dpi = 150 }, Conformance = OneOcr.Pdf.SearchablePdfConformance.PdfA2b });
    if (imagePdf.Length < 200 || System.Text.Encoding.Latin1.GetString(imagePdf.GetBuffer(), 0, 5) != "%PDF-")
    {
        Console.Error.WriteLine("searchable PDF from an image was not written");
        return 1;
    }
}

using (var madeSearchable = new System.IO.MemoryStream())
{
    OneOcr.Pdf.SearchablePdf.MakeSearchable(pdfFiles["mixed-small"], madeSearchable, engine, new OneOcr.Pdf.SearchablePdfOptions { Pdf = new OneOcr.Pdf.PdfOcrOptions { RenderDpi = 150, CrossCheckLines = 0 } });
    if (madeSearchable.Length < 200)
    {
        Console.Error.WriteLine("searchable PDF from a PDF was not written");
        return 1;
    }
}

// The command line's pdf command, in process: an image file in, a searchable PDF file out, one summary line.
string cliRoot = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "oneocr-aot-pdf-" + Guid.NewGuid().ToString("N"));
System.IO.Directory.CreateDirectory(cliRoot);
try
{
    string cliModel = System.IO.Path.Combine(cliRoot, "model.onm"), cliImage = System.IO.Path.Combine(cliRoot, "scan.png"), cliPdf = System.IO.Path.Combine(cliRoot, "scan.pdf");
    System.IO.File.WriteAllBytes(cliModel, TestModels.RandomContainer(pageShape, 3));
    using (var png = System.IO.File.Create(cliImage))
    {
        OneImage.Image.FromPixels<OneImage.Gray8>(scanPixels, 300, 120).Save(png, OneImage.PngFormat.Instance);
    }

    var cliOut = new System.IO.StringWriter();
    var cliErr = new System.IO.StringWriter();
    int cliCode = await OneOcr.Tool.Program.RunAsync(["pdf", cliImage, "--out", cliPdf, "--model", cliModel, "--dpi", "150"], cliOut, cliErr, default);
    if (cliCode != 0 || !cliOut.ToString().Contains("scan.pdf: 1 page", StringComparison.Ordinal) || new System.IO.FileInfo(cliPdf).Length < 200)
    {
        Console.Error.WriteLine("oneocr pdf failed: " + cliCode + " " + cliErr);
        return 1;
    }
}
finally
{
    System.IO.Directory.Delete(cliRoot, true);
}

try
{
    OneOcr.Pdf.PdfOcr.Read(new byte[] { 1, 2, 3 }, engine);
    Console.Error.WriteLine("garbage was accepted as a PDF");
    return 1;
}
catch (OneOcr.OcrFormatException)
{
}

// Local document extraction with a random-weight model: a page of 30 words (three windows of 12) gives the same fields at every degree.
OneOcr.Documents.DocumentExtractor extractor = OneOcr.Documents.DocumentExtractor.Load(TestDocModels.RandomContainer(TestDocModels.SmallWindow, 3));
(string[] docTexts, OcrBox[] docBoxes, double docWidth, double docHeight) = TestDocModels.Page(30, 5);
var docWords = new OcrWord[docTexts.Length];
for (int i = 0; i < docWords.Length; i++)
{
    docWords[i] = new OcrWord(docTexts[i], docBoxes[i], 0.9f, 0.9f, OcrSource.Ocr, []);
}

var docLines = docWords.Select(w => new OcrLine(w.Text, [w], [0], w.Box, 0.9f, OcrSource.Ocr)).ToArray();
var docPage = new OcrPage(0, docWidth, docHeight, 72, [new OcrBlock(OcrBlockRole.Body, false, new OcrBox(0, 0, docWidth, docHeight), docLines, 0.9f)]);
OneOcr.Documents.Invoice invoice1 = extractor.ExtractInvoice(docPage, new OneOcr.Documents.DocumentExtractionOptions { MaxDegreeOfParallelism = 1 }), invoice4 = extractor.ExtractInvoice(docPage, new OneOcr.Documents.DocumentExtractionOptions { MaxDegreeOfParallelism = 4 });
string Describe(OneOcr.Documents.Invoice v) => string.Join(";", v.Extraction.Fields.Select(f => f.Id + "=" + f.Text + "@" + f.Confidence.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
if (Describe(invoice1) != Describe(invoice4) || extractor.WithKeyValues(docPage).KeyValues.Count != extractor.FindKeyValues(docPage).Count)
{
    Console.Error.WriteLine("document extraction disagrees across degrees");
    return 1;
}

// When the document weights are embedded (a packed build), the pinned model loads and reads the page the same at every degree.
if (OneOcr.Models.Documents.DocumentModels.HasExtractor)
{
    OneOcr.Documents.DocumentExtractor bundled = OneOcr.Models.Documents.DocumentModels.LoadExtractor();
    if (Describe(bundled.ExtractInvoice(docPage, new OneOcr.Documents.DocumentExtractionOptions { MaxDegreeOfParallelism = 1 })) != Describe(bundled.ExtractInvoice(docPage, new OneOcr.Documents.DocumentExtractionOptions { MaxDegreeOfParallelism = 4 })))
    {
        Console.Error.WriteLine("bundled document extraction disagrees across degrees");
        return 1;
    }
}

// Fine-tuning a custom document type from hand-made labels: schema from source-generated type info, a few steps, a tuned model that fills the type.
var formSchema = OneOcr.Training.ExtractionSchema.From(SmokeContext.Default.SmokeForm);
string extractRoot = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "oneocr-aot-x-" + Guid.NewGuid().ToString("N"));
System.IO.Directory.CreateDirectory(extractRoot);
string extractModel = System.IO.Path.Combine(extractRoot, "docextract.onm");
System.IO.File.WriteAllBytes(extractModel, TestDocModels.RandomContainer(TestDocModels.Small, 3));
string extractWork = System.IO.Path.Combine(extractRoot, "extract-work");
System.IO.Directory.CreateDirectory(System.IO.Path.Combine(extractWork, "extract-labels"));
for (int d = 0; d < 6; d++)
{
    (string[] xt, OcrBox[] xb, double xw, double xh) = TestDocModels.Page(10, 20 + d);
    var label = new OneOcr.Training.ExtractLabelsDto { Id = "x" + d, Document = "p", Width = xw, Height = xh, Usable = true, Words = [.. xt] };
    foreach (OcrBox box in xb)
    {
        label.Boxes.AddRange([box.Left, box.Top, box.Right, box.Bottom]);
    }

    label.Fields.Add(new OneOcr.Training.ExtractLabelDto { Name = "total", Value = xt[2], Words = [2], Contiguous = true });
    System.IO.File.WriteAllBytes(
        System.IO.Path.Combine(extractWork, "extract-labels", "x" + d + ".json"),
        System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(label, OneOcr.Training.ExtractJsonContext.Default.ExtractLabelsDto));
}

OneOcr.Training.ExtractionReport extractReport = new OneOcr.Training.ExtractionTrainer(new OneOcr.Training.ExtractionTrainerOptions
{
    ModelPath = extractModel, Schema = formSchema, WorkDirectory = extractWork, Steps = 3, BatchSize = 2, HeldOutFraction = 0.34, MaxDegreeOfParallelism = 1,
}).Train();
OneOcr.Documents.ExtractionResult<SmokeForm> tunedForm = OneOcr.Documents.DocumentExtractor.Load(extractReport.ModelPath).Extract(docPage, SmokeContext.Default.SmokeForm, new OneOcr.Documents.DocumentExtractionOptions { MaxDegreeOfParallelism = 1 });
if (extractReport.Fields.Count != 1 || extractReport.HeldOutDocuments != 2 || tunedForm.Extraction is null
    || !OneOcr.Training.ExtractionTrainer.ToJson(extractReport).Contains("\"accuracyAfter\"", StringComparison.Ordinal))
{
    Console.Error.WriteLine("custom extraction fine-tuning failed");
    return 1;
}

System.IO.Directory.Delete(extractRoot, true);

// Several scripts: logical order, language tags and the family-package directory work without reflection.
if (OneOcr.Scripts.BidiText.ToLogical(OneOcr.Scripts.BidiText.ToVisual("\u05D0\u05D1\u05D2 123", true), true) != "\u05D0\u05D1\u05D2 123"
    || OneOcr.Scripts.ScriptCodes.ForLanguage("ja") is not { Length: > 0 })
{
    Console.Error.WriteLine("script helpers failed");
    return 1;
}

OcrEngine scripted = OcrEngine.Create(LineRecognizer.FromContainer(ModelContainer.Parse(file)));
if (scripted.WithInstalledRecognizers(System.IO.Path.Combine(System.IO.Path.GetTempPath(), "oneocr-no-such-directory")).Scripts.Count != 3)
{
    Console.Error.WriteLine("missing family directory changed the engine");
    return 1;
}

// Regions and templates: a region reads as its crop alone does, in image coordinates; a template document round-trips and is picked by its anchors or not at all.
OneOcr.OcrReadRegion part = new(new OneOcr.OcrBox(50, 40, 400, 200), "part");
OneOcr.OcrRegionResult regionResult = engine.OcrRegions(page, [part])[0];
if (regionResult.Text != engine.Ocr(page.Crop(50, 40, 350, 160)).ToText() || regionResult.Page.Width != 600 || (await page.OcrRegionsAsync(engine, [part]))[0].Text != regionResult.Text)
{
    Console.Error.WriteLine("region read differs from the crop");
    return 1;
}

OneOcr.OcrTemplateSet templates = OneOcr.OcrTemplateSet.Parse("{\"format\":\"oneocr.template\",\"version\":1,\"templates\":[{\"type\":\"t\",\"name\":\"n\",\"anchors\":[{\"text\":\"NOWHERE ON THIS PAGE\",\"box\":[0.1,0.1,0.5,0.2]}],\"fields\":[{\"name\":\"a\",\"box\":[0.1,0.1,0.5,0.5]}]}]}");
if (OneOcr.OcrTemplateSet.Parse(templates.ToJson()).ToJson() != templates.ToJson() || engine.ReadTemplate(page, templates).IsMatch)
{
    Console.Error.WriteLine("template document or match differs");
    return 1;
}

// A template built from a reference: it has the field, its JSON round-trips, and the build report is produced.
OneOcr.OcrTemplateBuildResult built = engine.BuildTemplate(page, [new OneOcr.OcrReferenceField("all", new OneOcr.OcrBox(50, 40, 400, 200))], new OneOcr.OcrTemplateBuildOptions { MinAnchors = 0 });
if (built.Template.Fields.Count != 1 || OneOcr.OcrTemplateSet.Parse(built.AddTo().ToJson()).ToJson() != built.AddTo().ToJson() || built.Describe().Length == 0)
{
    Console.Error.WriteLine("template build differs");
    return 1;
}

// Documents lying in a photo: a light sheet on a dark table is found, straightened to its own shape, and read with every box back in the picture's pixels.
var sheetPixels = new OneImage.Rgb24[400 * 300];
for (int y = 0; y < 300; y++)
{
    for (int x = 0; x < 400; x++)
    {
        bool onSheet = x >= 80 && x < 330 && y >= 60 && y < 240;
        // Printed lines on the sheet, as on any document.
        bool printed = onSheet && x >= 100 && x < 310 && y >= 80 && y < 220 && (y / 4) % 2 == 0 && (x / 3) % 7 < 5;
        sheetPixels[(y * 400) + x] = printed ? new OneImage.Rgb24(95, 90, 84) : onSheet ? new OneImage.Rgb24(235, 230, 222) : new OneImage.Rgb24(70, 62, 55);
    }
}

OneImage.Image sheetPicture = OneImage.Image.FromPixels<OneImage.Rgb24>(sheetPixels, 400, 300);
// The default search: the ranked one when the models package carries the document models, else the classical one.
OneOcr.OcrDocumentQuad? sheet = OneOcr.OcrDocuments.Find(sheetPicture);
if (sheet is null || OneOcr.OcrDocuments.Rectify(sheetPicture, sheet).Image.Width != sheet.Width || sheet.Confidence < 0.6 || engine.OcrDocument(sheetPicture, sheet).Page.Width != 400)
{
    Console.Error.WriteLine("document outline or rectification differs");
    return 1;
}

// The ranked finder: a random-weight candidate ranker scores the classical candidates; at a tiny threshold it answers, and it answers the same twice.
OneOcr.OcrDocumentRanker rankerModel = OneOcr.OcrDocumentRanker.FromContainer(ModelContainer.Parse(TestRankerModels.Container(1)));
var rankedOptions = new OneOcr.OcrDocumentFindOptions { Ranker = rankerModel, RankerThreshold = 1e-6 };
OneOcr.OcrDocumentQuad? ranked = OneOcr.OcrDocuments.Find(sheetPicture, rankedOptions);
OneOcr.OcrDocumentQuad? rankedAgain = OneOcr.OcrDocuments.Find(sheetPicture, rankedOptions);
if (ranked is null || rankedAgain is null || ranked.Corners != rankedAgain.Corners || ranked.Confidence != rankedAgain.Confidence || ranked.Confidence <= 0 || ranked.Confidence > 1)
{
    Console.Error.WriteLine("ranked document outline differs");
    return 1;
}

// The permissive operating point is a plain option: a lower threshold never changes the answer it gives when strict answers too.
var permissiveOptions = new OneOcr.OcrDocumentFindOptions { Ranker = rankerModel, Mode = OneOcr.OcrDocumentFindMode.Permissive };
var strictOptions = new OneOcr.OcrDocumentFindOptions { Ranker = rankerModel };
OneOcr.OcrDocumentQuad? permissiveFound = OneOcr.OcrDocuments.Find(sheetPicture, permissiveOptions);
OneOcr.OcrDocumentQuad? strictFound = OneOcr.OcrDocuments.Find(sheetPicture, strictOptions);
if (strictFound is not null && (permissiveFound is null || permissiveFound.Corners != strictFound.Corners))
{
    Console.Error.WriteLine("permissive document outline differs from strict");
    return 1;
}

return 0;

internal sealed record SmokeForm(string? Total);

internal sealed record SmokeAnswer(string? Total);

[System.Text.Json.Serialization.JsonSourceGenerationOptions(PropertyNamingPolicy = System.Text.Json.Serialization.JsonKnownNamingPolicy.CamelCase)]
[System.Text.Json.Serialization.JsonSerializable(typeof(SmokeAnswer))]
[System.Text.Json.Serialization.JsonSerializable(typeof(SmokeForm))]
internal sealed partial class SmokeContext : System.Text.Json.Serialization.JsonSerializerContext;

internal sealed class SmokeHandler : System.Net.Http.HttpMessageHandler
{
    public int Calls;

    protected override System.Threading.Tasks.Task<System.Net.Http.HttpResponseMessage> SendAsync(System.Net.Http.HttpRequestMessage request, System.Threading.CancellationToken cancellationToken)
    {
        Calls++;
        const string Body = "{\"type\":\"message\",\"content\":[{\"type\":\"tool_use\",\"name\":\"extraction\",\"input\":{\"data\":{\"total\":{\"value\":\"12.50\",\"words\":[],\"derived\":true}}}}],\"stop_reason\":\"tool_use\",\"usage\":{\"input_tokens\":100,\"output_tokens\":10}}";
        return System.Threading.Tasks.Task.FromResult(new System.Net.Http.HttpResponseMessage(System.Net.HttpStatusCode.OK)
        {
            Content = new System.Net.Http.StringContent(Body, System.Text.Encoding.UTF8, "application/json"),
        });
    }
}

internal sealed class ReadHandler : System.Net.Http.HttpMessageHandler
{
    public int Calls;

    protected override System.Threading.Tasks.Task<System.Net.Http.HttpResponseMessage> SendAsync(System.Net.Http.HttpRequestMessage request, System.Threading.CancellationToken cancellationToken)
    {
        Calls++;
        const string Body = "{\"type\":\"message\",\"content\":[{\"type\":\"tool_use\",\"name\":\"extraction\",\"input\":{\"pages\":[\"Total\"],\"markdown\":[\"**Total**\"],\"data\":{\"word\":{\"value\":\"Total\",\"words\":[\"w0\"],\"derived\":false}}}}],\"stop_reason\":\"tool_use\",\"usage\":{\"input_tokens\":100,\"output_tokens\":10}}";
        return System.Threading.Tasks.Task.FromResult(new System.Net.Http.HttpResponseMessage(System.Net.HttpStatusCode.OK)
        {
            Content = new System.Net.Http.StringContent(Body, System.Text.Encoding.UTF8, "application/json"),
        });
    }
}
