# OneOcr

[Website](https://recursiveai.org/oneocr/) · [Docs](https://recursiveai.org/oneocr/docs/) · [Cookbook](https://recursiveai.org/oneocr/cookbook/)

**Local OCR and document understanding for .NET: a pure-managed, deterministic reader with
small models of our own, a page model with boxes and calibrated confidences, invoices and
receipts as fields, and optional LLM vision that is checked against the page.** Pure C# with no
dependency beyond .NET itself (and the OneImage / OnePDF libraries for pixels and PDFs). No native
binaries, no `tessdata`, no network unless you configure a provider.

[![.NET 10](https://img.shields.io/badge/.NET-10.0-512BD4)](#install)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

Results against Tesseract, PaddleOCR, docTR and Apple Vision, per category, are in
[Benchmarks](#benchmarks). Every number there comes from one run of the release gate on one
machine; the method is written next to the tables so you can repeat it.

## Why OneOcr

- **Free, fast, local.** The recognizer (5 MB), the page detector (1.4 MB) and the two word models
  (1.4 MB and 1.3 MB) ship inside the `RecursiveAI.OneOcr.Models` package and run on the CPU through our own
  SIMD kernels. Scripts: Latin (including the EU languages, Turkish and Vietnamese), Greek and
  Cyrillic in one model; Chinese (Simplified and Traditional), Japanese (vertical too) and Korean,
  Arabic, Persian and Urdu, Hebrew, and nine Indic scripts through optional model packages, one
  per script family. Right-to-left and vertical text comes back in logical order.
- **A page, not a string.** The result is an `OcrPage`: blocks, lines, words and characters with
  boxes (and quads for rotated text), tables with row and column spans, key–value pairs, reading
  order, and a `Source` on every element. It serializes to a documented, versioned JSON format,
  `oneocr.page`, that shares its member names with
  [OnePDF's `onepdf.extraction`](https://www.nuget.org/packages/RecursiveAI.OnePdf)
  ([spec](docs/spec/oneocr-page-v1.md)).
- **Confidence you can use.** A word's `Confidence` is the calibrated probability that the word
  is exactly right, calibrated per script on held-out data. The release gate requires an expected
  calibration error of at most 0.05 in every category; on the scripts added in 1.2, Chinese, Japanese,
  Kannada and Persian miss it today (see [Benchmarks](#benchmarks)).
- **Same bytes everywhere.** Text, boxes and confidences are bit-identical on AVX-512, AVX2,
  128-bit vectors (SSE and NEON) and the scalar path, and at every degree of parallelism. The
  rules are written down in [docs/spec/numerics.md](docs/spec/numerics.md).
- **Documents as fields.** `ExtractInvoice()` and `ExtractReceipt()` return typed fields, each
  with the words and boxes it was read from; a small local model labels words on the page, so it
  cannot invent a value. Invoice fields carry their EN 16931 business-term ids.
- **LLM vision that is held to the page.** Opt-in providers (Anthropic, OpenAI, OpenAI-compatible
  servers, Gemini, Azure OpenAI) over plain `HttpClient`. Every value the model returns is
  checked against the words on the page and comes back `Grounded`, `GroundedNormalized`,
  `Derived` or `Ungrounded`, with boxes where it has them.
- **Train it on your documents.** Fine-tune the recognizer or a new extraction head from your
  own scans, on the CPU, deterministically and resumably, with a review queue for the lines a
  model and the reader disagree on.
- **Safe on files you did not write.** Model files, images, page JSON, PDFs, review files and LLM
  responses are read by bounds-checked managed code under limits checked before anything large is
  allocated, and each of those readers has a fuzz target. The only `unsafe` code is in the SIMD
  kernels, which run on buffers that safe callers validated. NativeAOT and trimming are
  supported.

## Install

```sh
dotnet add package RecursiveAI.OneOcr
```

`RecursiveAI.OneOcr` pulls in `RecursiveAI.OneOcr.Models` (the weights), so one install gives you
the one-liner. The rest is opt-in:

| Package | What it adds |
|---|---|
| `RecursiveAI.OneOcr` | Local OCR, the page model and `oneocr.page` JSON, local Markdown, invoice / receipt / custom extraction (inference). No networking code. |
| `RecursiveAI.OneOcr.Models` | The Latin/Greek/Cyrillic recognizer, page detector, word models and script identifier, embedded and checked against their SHA-256 pins on every load. |
| `RecursiveAI.OneOcr.Models.Documents` | The invoice and receipt extraction model. |
| `RecursiveAI.OneOcr.Models.Cjk` | Recognizer for Chinese (Simplified and Traditional), Japanese and Korean, horizontal and vertical (18.5 MB). |
| `RecursiveAI.OneOcr.Models.Arabic` | Recognizer for Arabic, Persian and Urdu (4.7 MB). |
| `RecursiveAI.OneOcr.Models.Hebrew` | Recognizer for Hebrew (4.7 MB). |
| `RecursiveAI.OneOcr.Models.Indic` | Recognizer for Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and Malayalam (9.4 MB). |
| `RecursiveAI.OneOcr.Llm` | LLM vision: providers, modes, grounding, cost controls, routing. The only package that uses the network. |
| `RecursiveAI.OneOcr.Training` | `OcrTrainer`, `ExtractionTrainer` and the review queue. |
| `RecursiveAI.OneOcr.Pdf` | PDF pages: text layer plus OCR of image regions; searchable PDFs from images and scans. |
| `RecursiveAI.OneOcr.Tool` | The `oneocr` command-line tool: `pdf`, `ocr`, `train`, `eval`, `review`. |

```sh
dotnet add package RecursiveAI.OneOcr.Llm
dotnet add package RecursiveAI.OneOcr.Pdf
dotnet add package RecursiveAI.OneOcr.Models.Documents
dotnet add package RecursiveAI.OneOcr.Models.Cjk          # likewise .Arabic, .Hebrew, .Indic
dotnet add package RecursiveAI.OneOcr.Training
dotnet tool install --global RecursiveAI.OneOcr.Tool
```

Target framework `net10.0`. Namespaces: `OneOcr` (core), `OneOcr.Documents`, `OneOcr.Decoding`,
`OneOcr.Models.Documents`, `OneOcr.Llm`, `OneOcr.Pdf`, `OneOcr.Training`. Pixels come from
[`RecursiveAI.OneImage`](https://www.nuget.org/packages/RecursiveAI.OneImage), so any `OneImage.Image`
(PNG, JPEG, WebP, TIFF and so on) is an input.

Dependencies, all the .NET libraries of the same family and nothing else: `RecursiveAI.OneOcr` needs `RecursiveAI.OneImage` 1.10.4 or later
(and `.Models`); `RecursiveAI.OneOcr.Pdf` needs `RecursiveAI.OnePdf` 1.25.0 and `RecursiveAI.OneImage.Pdf` 1.10.4; `.Llm`, `.Training` and
`.Models.Documents` need only the packages above; `.Models.Cjk`, `.Models.Arabic`, `.Models.Hebrew` and `.Models.Indic` hold only a
model file and need only `RecursiveAI.OneOcr`. The tool carries its assemblies. Moving from Tesseract? See the
[migration guide](docs/migrating-from-tesseract.md).

## Quick start

<!-- sample: QuickStart -->
```csharp
// Once at startup: the recognizer, the page detector and the word model that ship in RecursiveAI.OneOcr.Models.
OcrEngine engine = OcrEngine.LoadBundled();

Image image = Image.Load("invoice.png");
string text = image.ToText(engine);              // plain text in reading order
OcrPage page = image.Ocr(engine);                // the page model: blocks, lines, words, characters, tables
string markdown = image.ToMarkdown(engine);      // headings, lists and pipe tables
```

An `OcrEngine` is immutable and thread-safe; load it once and share it. If you would rather not
pass it around, set a process-wide default once (`OcrEngine.ConfigureDefault`) and use the
extension methods without an engine. Until you do, `OcrEngine.Default` throws
`InvalidOperationException`.

<!-- sample: DefaultEngine -->
```csharp
OcrEngine.ConfigureDefault();                    // once; the bundled models become OcrEngine.Default

string text = Image.Load("page.png").ToText();   // the extension methods without an engine use the default
OcrPage page = Image.Load("page.png").Ocr();
```

From the command line (`dotnet tool install --global RecursiveAI.OneOcr.Tool`):

```sh
oneocr ocr --in page.png                      # text to stdout
oneocr ocr --in scans/ --out text/ --json     # one .txt and one .page.json per image
```

`ocr` reads PNG and JPEG with the bundled models and never touches the network; `--degree N` caps
the threads (the text does not depend on it). The same tool trains models, see
[Training](#training).

## Reading a page: `OcrEngine` and options

`ToText` and `Ocr` run the same pipeline; `ToText` returns the page's text and `Ocr` returns the
whole page model. The pipeline finds the text lines with the page detector, turns the page upright if it came in
rotated by 90, 180 or 270 degrees, straightens tilted lines, reads every line, decides word
breaks from the line's pixels as well as from the network, drops specks that were read as text,
works out reading order across columns and sidebars, and finds tables.

An engine carries its options (`engine.Options`; `engine.WithOptions(...)` returns a copy with
other ones). Every call also takes an `OcrOptions?`; `null` means the engine's, and a value
replaces the engine's options as a whole (nothing is merged). An option out of range throws
`ArgumentOutOfRangeException` naming `options`.

<!-- sample: Options -->
```csharp
OcrPage page = image.Ocr(engine, new OcrOptions
{
    Dpi = 300,                    // when the file does not say; otherwise estimated, with a diagnostic
    MaxDegreeOfParallelism = 2,   // 0 = min(4, cores); the result does not depend on it
    IncludeChars = false,         // skip per-character boxes
    DetectOrientation = true,     // 0/90/180/270 (the default)
    Deskew = true,                // tilts up to about 15 degrees (the default)
});

foreach (OcrBlock block in page.Blocks)
{
    foreach (OcrLine line in block.Lines)
    {
        foreach (OcrWord word in line.Words)
        {
            Console.WriteLine($"{word.Text}  {word.Confidence:F3}  ({word.Box.Left:F0}, {word.Box.Top:F0})");
        }
    }
}
```

Other `OcrOptions` switches are `SearchAngle` (re-reads a badly tilted photo at other page angles when the first reading is weak), `DropNoise`, `FixWordSpacing`, `FixDigitLookalikes` (reads the
letter `O` as `0` inside identifiers and dates), `FixSeparators` (reads a middle dot, bullet or
vertical bar between words from its pixels when the network gave it as a hyphen or another small
mark) and `FixStrayAccents` (takes a speck read as an accent off an unsure common word, `thé` →
`the`). These three are the only steps after recognition that change a character. All are on by
default and documented on the type.

- **Errors.** Public methods throw only the typed exceptions (all derive from `OcrException`),
  argument exceptions, I/O exceptions and `OperationCanceledException`: `OcrFormatException`
  (bytes that are not what they claim to be), `OcrLimitException`, `OcrModelException`,
  `OcrProviderException` and `OcrBudgetException` (in the LLM package). Where something is
  recoverable the page says so in `page.Diagnostics` instead of throwing.
- **Threading and async.** Every local call takes a `CancellationToken`, checked between pages and
  between lines, and throws `OperationCanceledException`. Every local call also has an `Async`
  twin (`OcrAsync`, `ToTextAsync`, `ToMarkdownAsync`, `ExtractInvoiceAsync`, `ExtractReceiptAsync`,
  `ExtractAsync<T>`, and the same on PDF pages and documents). A twin runs the very same code on a
  thread-pool thread, so its result is byte-identical to the sync call, and a cancelled token ends
  the task as cancelled. Keep the `Image` alive until the task completes. `engine.Ocr(images)` and
  `engine.OcrAsync(images)` read several images in order, with consecutive `OcrPage.Index` values.
  The LLM package is async only.
- **Multi-page files.** `Ocr(Image)` reads one page and throws `ArgumentException` for an image
  with more than one frame, because silently reading the first frame of a TIFF loses pages.
  `OcrPages` reads every frame (`engine.OcrPages(path | stream | bytes | image)`, also as an
  extension on `Image`), and `ToText` and `ToMarkdown` on an image read all frames and join them
  with a blank line. The number of frames counts against `OcrLimits.MaxPagesPerCall`.
- **Untrusted images.** A file OneImage refuses surfaces as `OcrFormatException`, and a file over
  `OcrLimits.MaxImagePixels` (or too many frames) as `OcrLimitException`; the original exception
  is the inner one. The pixel and frame limits are applied before the pixels are decoded when you
  pass a path, a stream or bytes to `OcrPages`.
- **Resolution.** `OcrPages(path | stream | bytes)` takes the resolution a PNG (`pHYs`), JPEG
  (JFIF) or TIFF (`XResolution`, `YResolution`) declares as `UnitsPerInch` and `VerticalUnitsPerInch`. On an `Image` you loaded yourself the
  resolution is estimated from the size of the text, and a diagnostic says so; set
  `OcrOptions.Dpi` (and `VerticalDpi` for non-square pixels, see below) when you know it.

<!-- sample: AsyncOcr -->
```csharp
using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(30));
OcrPage page = await image.OcrAsync(engine, new OcrOptions { Deskew = false }, cts.Token);
string text = await image.ToTextAsync(engine, null, cts.Token);
IReadOnlyList<OcrPage> frames = await engine.OcrAsync([image, image], cancellationToken: cts.Token);
```
- **Decoding.** Page reading (`Ocr`, `ToMarkdown`) is always greedy CTC, because the word boxes come
  from the greedy alignment. `engine.WithDecoding(...)` sets the decoding the plain-text call
  `engine.ToText(image, engine.Decoding)` uses: beam search with a character language model or a
  lexicon.

<!-- sample: Decoding -->
```csharp
OcrEngine engine = OcrEngine.Load(modelPath).WithDecoding(new DecodeOptions
{
    Mode = CtcDecoding.Beam,
    BeamWidth = 8,
    LanguageModel = CharLanguageModel.Load(lmPath),
});
```

  Words that contain digits or code symbols are read exactly as greedy decoding reads them, so
  the language model never "corrects" an identifier. There is no word dictionary by default.
- **Your own model.** `OcrEngine.Load(path)` reads a model container (for example one you
  fine-tuned) and `.WithDetector(path)` adds a detector; without one the classical line finder
  runs.

## The page model and `oneocr.page` JSON

`OcrPage → OcrBlock → OcrLine → OcrWord → OcrChar`, plus `Regions` (roles such as title, list,
table or figure, where the detector reports them), `Tables` (cells with row and column spans that
point at words), `KeyValues` and `Diagnostics`.

| Member | Meaning |
|---|---|
| Coordinates | Top-left origin, y down, in page units: pixels for images, points for PDF pages. `Width`, `Height`, `UnitsPerInch`; PDF pages also carry `ToPdf`, the matrix back to PDF user space. |
| `Source` | `Ocr`, `TextLayer` or `Llm`, on every element. |
| `Confidence` | Calibrated probability that the word is exactly right. `RawConfidence` is the uncalibrated mean of the characters' best softmax probabilities. Lines and blocks average their words'. |
| Boxes and quads | Axis-aligned `OcrBox` everywhere; an `OcrQuad` where text was rotated or straightened. Character boxes from OCR are approximate (they come from the network's alignment) and say so. |
| `Orientation`, `SkewDegrees` | How far the page content was turned clockwise from upright (0, 90, 180 or 270) and how far it was straightened before reading. All coordinates stay in the image as you gave it, also on a page that came in rotated: boxes cover the words where they are in your image, and rotated text carries a quad that follows the text. |
| `Diagnostics` | What the reader decided on its own, as `OcrDiagnostic(Code, Severity, Message)`. Codes are stable (`OCR101` resolution estimated, `OCR102` resolution defaulted, `OCR103` page turned, `OCR104` page straightened, `OCR105` straightening skipped, `OCR106` angle searched, `OCR107` noise dropped, `OCR108` stray accents fixed, `OCR109` line skipped, `OCR110` no calibration, `OCR2xx` extraction, `OCR301` PDF, `OCR401` LLM). The JSON keeps the message only. |

<!-- sample: PageJson -->
```csharp
string json = OcrPageJson.ToJson([page], new OcrPageJsonOptions { Indented = true });
IReadOnlyList<OcrPage> again = OcrPageJson.Parse(json);   // checked against OcrLimits; throws OcrFormatException on bad input
```

The JSON is deterministic (the same pages give the same bytes), versioned (`"format":
"oneocr.page"`, `"version": 1`), and specified member by member in
[docs/spec/oneocr-page-v1.md](docs/spec/oneocr-page-v1.md), including how it differs from
`onepdf.extraction` (y runs down here, boxes are `[left, top, right, bottom]`).

Every element is a sealed record that compares by value. You can build a page yourself with
object initializers (`new OcrWord { Text = ..., Box = ..., Confidence = ..., Source = ... }`);
required members are enforced by the compiler.

`page.ToMarkdown()` turns a page into Markdown without any model call: headings from text size,
lists, pipe tables from detected tables, headers, footers and page numbers dropped (see
`MarkdownOptions`). `page.ToText()` joins lines with a newline and table cells with a tab; it is what
`image.ToText()` returns. `page.Text` (and the JSON `text` member) puts a blank line between blocks;
`page.ToText(OcrTextLayout.Paragraphs)` is the same thing as a method.

## Invoices, receipts and your own document types

A small layout-aware model tags the words of a page; deterministic code assembles the fields from
the tagged words. Each `ExtractedField` has the exact text, a normalized value (an ISO date, a
plain decimal amount, an ISO currency code), the word indices and the box.

<!-- sample: Documents -->
```csharp
DocumentModels.Configure();                      // the extraction model from RecursiveAI.OneOcr.Models.Documents, once

Invoice invoice = image.ExtractInvoice(engine);
Console.WriteLine($"{invoice.Number?.Value}  {invoice.IssueDate?.Value}  {invoice.Total?.Value} {invoice.Currency?.Value}");
foreach (InvoiceLine line in invoice.Lines)
{
    Console.WriteLine($"{line.Description?.Text}  {line.Quantity?.Value} x {line.UnitPrice?.Value} = {line.Amount?.Value}");
}

Receipt receipt = image.ExtractReceipt(engine);
Console.WriteLine($"{receipt.Merchant?.Text}  {receipt.Total?.Value}");
```

- **Invoice** fields follow EN 16931 business terms (`BT-1` number, `BT-2` issue date, `BT-5`
  currency, `BT-27` seller name, `BT-44` buyer name, `BT-84` IBAN, `BT-106` subtotal,
  `BT-110` tax, `BT-112` total, `BT-115` amount due, and so on), plus line items (`BT-126` to
  `BT-153`) and the tax breakdown per rate. Look any field up with `invoice.Extraction.Get("BT-112")`.
- **Receipt** fields: merchant, date, time, subtotal, tax, tip, total, payment method and items.
- A field the model did not find is `null`, never a guess. `Confidence` on an extracted field is
  the mean probability of its words' tags; it is not a calibrated probability.
- `page.FindKeyValues()` pairs keys with values on any page and `page.WithKeyValues()` returns the
  page with the pairs filled in.

Extraction takes a `DocumentExtractionOptions` (`MaxDegreeOfParallelism`, `Strict`) and
`DocumentExtractor.Default` is the process-wide extractor (`DocumentExtractor.ConfigureDefault()`).

For your own type, give `Extract<T>` a source-generated `JsonTypeInfo<T>` (no reflection, so it
works under NativeAOT) and a model you trained for it (see [Training](#training)). A property is
filled from the model class with the same JSON name, so name properties after the classes
(`[JsonPropertyName("BT-112")]` for the invoice total). A property with no class keeps its
default and a diagnostic says so (`OcrDiagnosticCodes.PropertyUnmapped`); with
`DocumentExtractionOptions.Strict` it throws, and it always throws when no property maps.
`result.WordBoxes(name)` throws `KeyNotFoundException` for a name that is not a property:

<!-- sample: CustomType -->
```csharp
public sealed record PurchaseOrder(string? Number, string? Supplier, decimal? Total);

[JsonSerializable(typeof(PurchaseOrder))]
internal sealed partial class OrderContext : JsonSerializerContext;
```

<!-- sample: CustomExtraction -->
```csharp
DocumentExtractor extractor = DocumentExtractor.Load("purchase-orders.onm");   // a model you fine-tuned (see Training)
ExtractionResult<PurchaseOrder> result = image.Extract(OrderContext.Default.PurchaseOrder, engine, extractor);

Console.WriteLine($"{result.Value.Number}  {result.Value.Total}");
IReadOnlyList<OcrBox> where = result.WordBoxes("Total");   // where on the page the value was read
```

The model format and its inference are specified in [docs/spec/docextract-v0.md](docs/spec/docextract-v0.md).

### Templates from a reference image

To read the same fields from every copy of a layout (a card, a form), build a template from one
reference image. You give the field boxes in pixels; the printed labels that place the template on a
new page are picked for you, and the build report says what each field read on the reference. The
template saves as JSON. Boxes are `OcrBox(left, top, right, bottom)` in the reference's pixels. New
pages need not be cropped like the reference: the anchors place the fields on scans and photos at
another size or position, and when no template matches the page, `result.Text(...)` is `null`. Steps, options and how
anchors are chosen: [docs/regions-and-templates.md](docs/regions-and-templates.md#build-a-template-in-three-steps).

<!-- sample: BuildTemplate -->
```csharp
OcrEngine engine = OcrEngine.LoadBundled();
Image reference = Image.Load("licence-front.png");   // straight, cropped to the card's edges

OcrTemplateBuildResult built = reference.BuildTemplate(engine,
[
    new OcrReferenceField("surname", new OcrBox(300, 205, 900, 265)) { SingleLine = true },   // boxes in pixels of the reference
    new OcrReferenceField("number", new OcrBox(300, 415, 700, 475)) { SingleLine = true },
],
new OcrTemplateBuildOptions { DocumentType = "driver-licence", Name = "front" });

Console.WriteLine(built.Describe());                           // the labels picked as anchors, and what each field read on the reference
File.WriteAllText("templates.json", built.AddTo().ToJson());   // build once, ship the JSON

OcrTemplateSet templates = OcrTemplateSet.Load("templates.json");
OcrTemplateResult result = Image.Load("photo.jpg").ReadTemplate(engine, templates);
Console.WriteLine(result.Text("surname"));
```

## PDF

`RecursiveAI.OneOcr.Pdf` reads each page as one `OcrPage`: text-layer words wherever the PDF has
them (from [OnePDF](https://www.nuget.org/packages/RecursiveAI.OnePdf)), and OCR of image regions
that the text does not cover, rendered at 300 DPI through
[`RecursiveAI.OneImage.Pdf`](https://www.nuget.org/packages/RecursiveAI.OneImage.Pdf). Every word
keeps its `Source`.

<!-- sample: Pdf -->
```csharp
IReadOnlyList<OcrPage> pages = PdfOcr.Read("contract.pdf", engine, new PdfOcrOptions { RenderDpi = 300 });
foreach (OcrPage page in pages)
{
    Console.WriteLine($"page {page.Index + 1}: {page.Words.Count} words");
}

string markdown = pages.ToMarkdown();
```

Extension methods on OnePDF's `PdfPage` and `PdfDocument` (`Ocr`, `ToText`, `ToMarkdown`,
`ExtractInvoice`, `ExtractReceipt`, each with an `Async` twin) do the same on a document you already hold.

- A text layer is not trusted blindly. An invisible layer laid over a scan (a previous OCR pass)
  is re-read with our engine unless you set `TrustExistingOcrLayer`. Lines that look garbled
  (U+FFFD, private-use code points, control characters) are re-read from a render, and a
  cross-check of a few sampled lines drops the whole layer when it disagrees with what the page
  looks like.
- Page coordinates are PDF points, y down; `ToPdf` maps them back to PDF user space.
- Not yet: text drawn as outlined glyphs, annotations.

### Searchable PDFs

Images become the pages of a PDF with an invisible text layer made from the page model, and a scanned PDF gets the same layer where it
needs one. Selection, search and copy in any PDF reader then match the words on the page.

```csharp
using OneOcr;
using OneOcr.Pdf;

OcrEngine.ConfigureDefault();

image.ToSearchablePdf("scan.pdf");                                       // one image, or a multi-frame TIFF: one page per frame
SearchablePdf.FromFiles(["p1.jpg", "p2.jpg", "p3.tif"], "book.pdf");    // many files, one PDF
SearchablePdf.MakeSearchable("scanned.pdf", "searchable.pdf");          // a PDF in, a PDF out
SearchablePdf.FromFiles(["p1.jpg"], "archive.pdf",
    options: new SearchablePdfOptions { Conformance = SearchablePdfConformance.PdfA2b });
```

`FromImages` and `FromData` take decoded images or bytes, `FromImages`, `FromFiles` and `MakeSearchable` have `Async` twins, and the result reports how many pages got a
layer, how many words were written and what could not be done. `PdfTextLayerWriter` draws one `OcrPage` into a page you already have.
From the command line:

```
oneocr pdf scan.jpg --out scan.pdf                       # one image, one page
oneocr pdf pages/ fax.tif --out book.pdf --pdfa          # a folder of images and a multi-frame TIFF, PDF/A-2b
oneocr pdf scanned.pdf --out searchable.pdf              # pages that need a layer get one, the rest is untouched
```

It prints one summary line (pages, pages given a text layer, words) and writes notes about the pages to stderr; bad input is one line and a
non-zero exit. Other options: `--title`, `--dpi`, `--keep-ocr-layer`, `--degree`.

**What is preserved**

- The page looks exactly as before: the layer is drawn invisibly (render mode 3) over the image, and rendering the result gives the same
  pixels. A JPEG is placed as its own bytes; a 1-bit scan stays 1-bit (Flate); nothing is re-encoded lossily.
- In a PDF you pass in, pages that already have trusted text are left alone. Everything outside the pages' content (fonts, forms,
  annotations, outlines, metadata) is as it was, and the original page content stays byte for byte: our layer is an added content stream. If
  no page needs a layer and you did not ask for PDF/A, the output is the input.
- An invisible layer from an earlier OCR step is replaced, not stacked on, so words are not found twice. `--keep-ocr-layer` (or
  `PdfOcrOptions.TrustExistingOcrLayer`) trusts it instead.
- Visible text whose character map cannot be trusted keeps painting as it did, but is marked with an empty `/ActualText`, so extraction and
  copy return the recognized words instead of garbage.
- The output is deterministic: the same input, options and engine give the same bytes.
- The layer follows the page model's boxes: words sit on their line's baseline, rotated and deskewed lines are mapped back to the input
  page, and a page's size comes from its resolution on both axes (see the fax section below). Written word boxes are within 0.003 pt of the
  page model's on upright and quarter-turned pages.

**Limits**

- **No CCITT output.** CCITT (G3/G4) pages are read, but written as Flate: OnePDF has no CCITT encoder. Pages stay 1-bit and small, not
  fax-compressed.
- **JPEG passthrough** only for a one-frame file whose EXIF orientation is 1 (a rotated JPEG is turned upright and stored losslessly); a PNG
  of one frame and orientation 1 is likewise passed through.
- **Skewed text.** The layer is exact (every glyph corner within 0.005 pt of the page model's quad), but whether a reader returns a tilted
  line as one line depends on that reader: extraction that groups glyphs with axis-aligned logic, OnePDF's included, can return a line
  tilted by a few degrees in fragments. Search and selection in a viewer use the glyph positions and are not affected.
- **PDF/A-2b** is produced by saving through OnePDF's PDF/A conversion; OnePDF is not a validator and neither is this library. A document
  that cannot be converted (a font that cannot be embedded, say) raises `OcrFormatException` with OnePDF's reasons and writes nothing to a path output.
- Text in form XObjects is not entered when removing an earlier layer or marking untrusted text; the result's diagnostics say so when it
  matters. Vertical and right-to-left layer layout is not done yet.

The layer's font is a glyphless TrueType font generated by the library, so there is no third-party font in your PDFs. Details and
tolerances are in [`docs/spec/searchable-pdf.md`](docs/spec/searchable-pdf.md).

## Other scripts: Chinese, Japanese, Korean, Arabic, Hebrew and Indic

The recognizer in `RecursiveAI.OneOcr.Models` reads Latin, Greek and Cyrillic. Each other script family is a package of its
own, so an application pays only for the scripts it reads: install `RecursiveAI.OneOcr.Models.Cjk`, `.Arabic`, `.Hebrew` or
`.Indic`, and the model file lands in `oneocr-models/` beside the application, where `OcrEngine.LoadBundled()` (and
`OcrEngine.ConfigureDefault()`) finds it, checks it against its SHA-256 pin and adds it. Trimmed and NativeAOT programs find
it the same way.

<!-- sample: OtherScripts -->
```csharp
OcrEngine engine = OcrEngine.LoadBundled();      // the bundled models plus every installed script family

OcrPage page = Image.Load("scan.png").Ocr(engine); // each line goes to the recognizer for its script
foreach (OcrWord word in page.Words)
{
    Console.WriteLine($"{word.Script ?? "Latn"} {word.Text}");   // text in logical order, right-to-left included
}

// A language hint restricts the recognizers a page may use and skips the script vote.
OcrPage japanese = Image.Load("scan.png").Ocr(engine, new OcrOptions { Languages = ["ja", "en"] });
```

- **Which recognizer reads a line.** A small script identifier (`script-id-v1`, 320 KB, in `.Models`) votes over the page
  first. A page it calls Latin is read exactly as with no family installed (the vote itself costs time, see Cost below); a page of another script is
  routed line by line, and a line of another script on a Latin page (a Chinese abstract, an Arabic address) is still read by
  its own recognizer once that recognizer confirms it. `OcrOptions.Languages` (BCP 47 tags) replaces the vote.
- **Order.** Right-to-left lines are put in logical order (Unicode bidirectional algorithm, digits and Latin runs kept in
  order); vertical columns are read top to bottom, right to left. Text, Markdown, `oneocr.page` JSON and searchable PDFs all
  carry logical order; a word read by a family recognizer has `OcrWord.Script` (ISO 15924).
- **Words.** Chinese and Japanese have no spaces, so a word is a run of characters between gaps wider than 0.6 em.
- **Missing family.** A line in a script with no installed recognizer is left unread with diagnostic `OCR114` (vertical text
  `OCR115`), never read as garbage by the Latin model. This holds with no family installed at all: when the Latin recognizer
  reads a page poorly, the identifier in `.Models` is asked, and a page of Arabic, Hebrew, Indic or CJK text comes back empty
  with `OCR114` naming the script. A page the Latin recognizer reads with confidence never runs the identifier, so Latin pages cost
  nothing extra without a family.
  With only the CJK family installed, a Hebrew page may still come back read as Han characters; install the Hebrew family.
- **Cost.** With the four family packages and the identifier installed, a Latin page pays for the vote: every line is shown to the identifier
  (about 60 % of the vote), and the page is found and cut once more. Measured on four sets of Latin pages (steady pages, JIT, 8-core
  shared host, indicative): at one thread +9 % on clean print (700 to 765 ms), +14 % on degraded scans, +16 % on layout, +7 % on screenshots;
  at four threads +17 %, +10 %, +17 % and +4 %. The vote is 87 ms of a clean page at one thread (identifier 57 ms) and 21 ms of a
  screenshot; confirming a doubtful line with a family recognizer costs under 3 ms and no family recognizer reads a Latin page. The output
  is byte-identical to an engine without families. A process also pays about 95 ms once to load the families and the identifier (129 ms
  without them, 224 ms with), so a one-page command line run is 20 to 30 % slower. Pass `Languages = ["en"]` (or any Latin language) to skip the vote:
  the same pages then measure within 3 % of an engine without families. A page of another script peaks at up to about 550 MB at four threads.

## Faxes, low-resolution scans and phone photos of financial documents

Statements, invoices and receipts arrive as faxes, 150 or 200 dpi scans, photocopies and phone photos. The reader handles each on purpose:

- **Non-square pixels.** A standard-mode fax is 200 dots per inch across and 100 down, so every letter is squashed to half its height. The
  reader takes both resolutions from the file (PNG `pHYs`, JFIF density, TIFF `XResolution` and `YResolution`). When they differ by more than
  5%, the page is stretched to square pixels before it is read (a ratio beyond 4:1 is taken as a bad header and ignored), and every box and
  quad is mapped back, so coordinates stay in the pixels of the image you passed in. A page with square pixels takes no extra step. The
  stretch is noted in the page diagnostics (`OCR112`); declared resolutions that could not be used are noted as `OCR113`.
- **1-bit pages.** A stretched bilevel page is lightly smoothed (two `[1 2 1]` passes) so that the edges of the doubled rows do not read as
  strokes. Fine-mode fax (200 by 200) needs neither. On generated standard-mode fax pages the share of amounts read wrongly fell from 40-50%
  to 11-16%.
- **Low-resolution scans and photocopies.** Noisy 150 to 300 dpi scans follow each line's ink past the end of the detector's box, so the
  last digit of a number or a trailing minus sign is not cut off. Quantities and one-digit table cells are recovered, and on phone photos
  small amounts and dates are not dropped as noise.
- **The page keeps the paper's shape.** `OcrPage.UnitsPerInch` and `OcrPage.VerticalUnitsPerInch` carry the two resolutions, the page JSON
  has `unitsPerInchY` when it differs, and searchable PDFs use both.

Files you give by path, stream or bytes (`OcrPages`, `oneocr ocr`, `SearchablePdf.FromFiles`) bring their declared resolution along. A
`OneImage.Image` you decoded yourself carries none, so set it:

```csharp
OcrPage page = image.Ocr(engine, new OcrOptions { Dpi = 200, VerticalDpi = 100 });   // standard-mode fax
```

`Dpi` alone means square pixels at that resolution. The beam-search `ToText` path does not stretch yet.

## LLM vision, held to the page

`RecursiveAI.OneOcr.Llm` sends a page image and the local reader's word list (id, text, box) to a
model and asks for text, Markdown, a page model or JSON for your schema in one call. Everything it
returns is checked against the page.

| Provider class | API |
|---|---|
| `AnthropicProvider` | Anthropic Messages |
| `OpenAiProvider` | OpenAI |
| `OpenAiCompatibleProvider` | Ollama, llama.cpp, vLLM, LM Studio and other OpenAI-style servers (a local model needs no key) |
| `GeminiProvider` | Google Gemini |
| `AzureOpenAiProvider` | Azure OpenAI (endpoint and deployment) |

There is no default model: you name the model string. Providers take an injected `HttpClient` (a
shared one that never follows redirects is used otherwise, so a key header cannot be sent to
another host), write requests with `Utf8JsonWriter` and read responses with `System.Text.Json` under
size and depth limits; no vendor SDKs, no reflection. Structured output uses each provider's own
mechanism (OpenAI `json_schema`, a single forced tool call for Anthropic, `responseSchema` for
Gemini), and the model is never offered tools to run.

<!-- sample: Llm -->
```csharp
OcrPage page = image.Ocr(engine);

LlmProvider provider = AnthropicProvider.FromEnvironment("your-model-name");   // reads ANTHROPIC_API_KEY, because you called it
using var llm = new LlmClient(provider, new LlmOptions { MaxCostPerCallUsd = 0.25m, SpendCapUsd = 5m });

LlmReadResult result = await llm.ReadAsync(image, page, new LlmReadOptions
{
    Outputs = LlmOutputs.Text | LlmOutputs.Json,   // one call produces every requested output
    JsonSchema = schemaJson,
    UngroundedPolicy = UngroundedPolicy.Flag,
});

foreach (GroundedField field in result.Fields)
{
    Console.WriteLine($"{field.Path} = {field.Value}  [{field.State}, {field.Confidence:F2}]  {field.Boxes.Count} box(es)");
}
```

**Outputs** (`LlmOutputs`, combine with `|`): `Text` (the model's transcription merged with the
local reading word by word: the local word wins where it is confident, the model's where the
reader is unsure, and each disagreement is listed), `Markdown` (the model's Markdown with the spans
where it disagrees with the local reader marked), `Json` (values for your schema, grounded) and
`PageModel` (the merged page, every word with its `Source`). `ExtractAsync<T>` takes a
source-generated `JsonTypeInfo<T>` instead of a schema string, derives the schema from it and is grounded the
same way: it returns `LlmReadResult<T>` with the `Value` and the grounded `Fields`.
Cost caps work with a local OpenAI-compatible server (host `localhost`, `127.x.x.x` or `[::1]`), which is priced at 0;
a server on another host needs an entry in the price table (`LlmPriceTable.With`).

**Grounding.** For every scalar the model returns it must cite the words it read. We check the
cited words against the value after normalizing dates, amounts, currency, whitespace and case; a
missing or wrong citation triggers a search of the page. Each value ends in one of five states:

| `GroundingState` | Meaning |
|---|---|
| `Grounded` | The value is the text of words on the page. Boxes provided. |
| `GroundedNormalized` | Equal to words on the page after normalization (for example "Oct 3" and `2026-10-03`). Boxes and `NormalizedValue` provided. |
| `Derived` | The model says it computed or inferred the value. Never boxed; confidence is high only when a sum, difference or product of the cited amounts reproduces it. |
| `Ungrounded` | Nothing on the page supports it: a possible hallucination. |
| `RoleConflict` | The value is on the page, but a local extraction model reads those words as a different field. Counts like `Ungrounded`. |

Ungrounded values are re-asked once in a second call that shows the mismatch (counted against
your spend), then `UngroundedPolicy` applies: `Flag` (default: keep and mark), `Null` or `Throw`.
The rules are in [docs/spec/grounding.md](docs/spec/grounding.md). One risk grounding cannot
remove, and the spec says so: a value that is printed on the page but sits in the wrong role can
ground. The role check catches this when a local extraction model is available.

**Cost controls.** An estimate before you call, per-call and per-client USD caps from a dated
price table you can replace (a warning appears when it is older than 180 days), a concurrency
limit, bounded retries with backoff, and an opt-in result cache keyed by image, prompt, model and
schema.

<!-- sample: Estimate -->
```csharp
LlmEstimate estimate = llm.Estimate([new LlmPageInput(image, page)], "Read the invoice.", schemaJson);
Console.WriteLine($"about {estimate.InputTokens} input tokens, at most ${estimate.WorstCaseCostUsd}");
```

**Routing.** `LlmRouting.LlmOnly` (default), `LocalOnly`, or `LocalFirst`: the local extraction
model answers the fields it is confident about and the model is called, with a reduced schema, only
for the rest. When every field is local, no call is made and nothing is sent.

<!-- sample: LocalFirst -->
```csharp
LlmReadResult result = await llm.ReadAsync(image, page, new LlmReadOptions
{
    Outputs = LlmOutputs.Json,
    JsonSchema = schemaJson,
    Routing = LlmRouting.LocalFirst,                          // the model is called only for fields the local model is unsure of
    LocalExtractor = new DocumentFieldExtractor(extractor),
    ConfidenceThreshold = 0.9f,
});
Console.WriteLine($"{result.Calls} call(s), ${result.CostUsd}");
```

**Privacy.**

- Nothing leaves the machine unless you configure a provider; local methods never touch the
  network, even with a provider configured. There is no telemetry.
- API keys are passed explicitly or through an explicit `FromEnvironment()` call; nothing reads
  environment variables behind your back. Keys are kept in a type that never prints them and are
  scrubbed from error messages.
- `LlmOptions.Offline = true` makes every call throw.
- A redaction hook masks regions before upload, and masked words are left out of grounding:

<!-- sample: Redaction -->
```csharp
var options = new LlmOptions
{
    Offline = false,                                          // true makes every call throw OcrProviderException
    Redactor = (page, pageNumber) =>                          // boxes to mask before upload; masked words are not grounded
        [.. page.Words.Where(w => w.Text.StartsWith("DE", StringComparison.Ordinal) && w.Text.Length > 15).Select(w => w.Box)],
};
using var llm = new LlmClient(OpenAiProvider.FromEnvironment("your-model-name"), options);
LlmReadResult result = await llm.ReadAsync(image, image.Ocr(engine), new LlmReadOptions { Outputs = LlmOutputs.Markdown });
```

- `LlmProvider.NoRetention` is on by default and sends `store: false` to OpenAI. Anthropic, Gemini
  and Azure OpenAI have no per-request switch, so retention there is set by your account
  agreement with them.
- Document text is sent as delimited, untrusted data and the model gets no tools. Grounding stops
  invented values; the remaining risk (the model picking a different printed number) is described
  in the grounding spec.

## Training

Training in C# is fine-tuning from the shipped weights, on the CPU, with our own backward passes
(convolution with folded batch norm, ReLU, max pooling, bidirectional LSTM, linear layers, CTC and
the extraction transformer), AdamW and checkpoints. Given the same labels, settings and seed, the
weights are the same on every machine and at every degree of parallelism, and a run resumed from a
checkpoint ends with exactly the weights an uninterrupted run would have. Base models are trained
in PyTorch by [`training/`](training/); every layer's forward and backward pass is tested against
PyTorch references.

**Recognition.** The local reader reads each page and the model you choose transcribes it. A line
becomes training data only when the two agree; disagreements go to a review queue you can export,
correct and import.

<!-- sample: TrainRecognizer -->
```csharp
var trainer = new OcrTrainer(new OcrTrainerOptions { ModelPath = "recognizer.onm", WorkDirectory = "run1" }, llm);
TrainingReport report = await trainer.RunAsync("scans/");
Console.WriteLine(OcrTrainer.ToJson(report));

LineReview.Export("run1", "review/");                       // lines the two readers disagreed on, with crops
// ...set "text" on the lines you checked in review/review.json, then:
LineReview.Import("run1", "review/review.json");
```

**Extraction.** Give a schema; the model reads your pages for its fields; only values that are
found on the page become labels (a page with a value that is not on the page is left out
entirely); a new tag head is trained on the shipped backbone, which is tuned gently along with it.

<!-- sample: TrainExtraction -->
```csharp
ExtractionSchema schema = ExtractionSchema.From(OrderContext.Default.PurchaseOrder);   // top-level scalar properties are the fields
var trainer = new ExtractionTrainer(
    new ExtractionTrainerOptions { ModelPath = "docextract.onm", Schema = schema, WorkDirectory = "po-run" }, llm);
ExtractionReport report = await trainer.RunAsync("purchase-orders/");

DocumentExtractor tuned = DocumentExtractor.Load(report.ModelPath);
```

Every run holds out a share of the documents (by content hash) and reports error rates or
per-field accuracy before and after, agreement with the labelling model, and a suggested
`LocalFirst` threshold. The held-out references are the labelling model's text or grounded values
(or your corrections), so the numbers measure agreement with them; read a few pages yourself before
you rely on them. The same runs are available from the command line:

```sh
oneocr train --model recognizer.onm --work run1 --docs scans/ \
    --provider openai --llm-model <model> --key-from-env OPENAI_API_KEY --budget-usd 2
oneocr review export --work run1 --out review/
oneocr review import --work run1 --file review/review.json
oneocr train --model recognizer.onm --work run1 --restart     # trains on the labels already in run1; no network
oneocr eval  --model run1/model.onm --work run1
oneocr train --extract schema.json --model docextract.onm --work po-run --docs purchase-orders/ \
    --provider openai-compatible --base-url http://localhost:8080/v1 --llm-model <local model>
```

`eval`, `review` and `train` without `--docs` never touch the network. `oneocr help` lists every
option.

**Provider terms.** Using a provider's output to train a model is governed by your own agreement
with that provider. As read on 2026-10-23: Anthropic's Commercial Terms of Service (section D.4)
bar using the services "to build a competing product or service, including to train competing AI
models"; OpenAI's Services Agreement bars using output "to develop artificial intelligence models
that compete with OpenAI's products and services", except a model "primarily intended to categorize,
classify, or organize data (e.g., embeddings or classifiers), if these models are not distributed
or made commercially available to third parties". A model you train for your own internal
extraction may fall under that exception; check your own agreement. A local open-weight model
behind the OpenAI-compatible provider avoids the question.

## Determinism

Text, boxes and confidences hash the same on every kernel path, every operating system and every
degree of parallelism. This is a design rule, not luck:

- Dot products and reductions use fused multiply-add with a fixed 16-lane accumulation order:
  element *k* always lands in partial sum *k mod 16*, whatever the vector width, and the 16
  partials reduce in one fixed tree. The scalar path uses `Math.FusedMultiplyAdd`; hardware without
  FMA takes the same scalar path (exact, slower).
- `exp`, `tanh`, `sigmoid`, `log` and softmax are our own polynomial implementations with a fixed
  operation order, never the platform's math library.
- Parallelism splits independent outputs; no sum crosses threads. Weights are stored as half
  precision and computed in single precision.
- Preprocessing, decoding and the page model are written down in [docs/spec/](docs/spec/) so another
  implementation can reproduce them.

Tests check every vector path against the scalar reference by hash, over randomized shapes
including odd sizes and tails, at degree 1 and at the default degree.

<!-- sample: KernelPath -->
```csharp
Console.WriteLine(engine.KernelPath);                       // Avx512, Avx2, Vector128 or Scalar: the text is the same on all four
if (engine.PerformanceNotice is { } notice)
{
    Console.WriteLine(notice);                              // the scalar path is running on a CPU that could do better
}
```

## Limits and security

> Nothing leaves the machine unless you configure a provider; local methods never touch the network.

- **Limits before allocation.** `OcrLimits` bounds image pixels (134 million by default), pages per
  call, lines, words and characters per page, model file and tensor sizes, page-JSON size, LLM
  response size, schema size, JSON depth and review-import size. Each bound is checked against the
  declared or running value before the work it guards, and a breach is an `OcrLimitException` that
  names the limit. Recursion never follows input depth.

<!-- sample: Limits -->
```csharp
var limits = new OcrLimits { MaxImagePixels = 50_000_000, MaxLinesPerPage = 1000 };
OcrEngine engine = OcrEngine.Load(modelPath, limits);       // OcrLimitException before anything large is allocated
```

- **Untrusted bytes.** Model containers, images, page JSON, PDFs, LLM responses, JSON Schemas and
  review files are parsed by safe, bounds-checked code with checked arithmetic on every size and
  offset taken from the input, and each has a fuzz target under [`fuzz/`](fuzz/README.md). No crash
  or hang on any input is a release requirement.
- **`unsafe` only in the kernels.** `unsafe`, `Unsafe.*` and `MemoryMarshal` appear only under
  `src/OneOcr/Kernels/`, over buffers that safe callers validated.
- **No networking in the core package.** `HttpClient` appears only in `RecursiveAI.OneOcr.Llm`.
  There is no telemetry.
- **No runtime dependencies** beyond the .NET base class library, OneImage (pixels) and, for the
  PDF package, OnePDF and OneImage.Pdf.

## NativeAOT

The libraries and the tool are trim- and AOT-clean (no reflection, no runtime code generation).
A NativeAOT binary is compiled for one instruction-set level, and .NET's default for x64
(`x86-64-v2`) has no AVX2 or FMA. At that level the kernels fall back to their exact scalar
path: the text is the same, but a page takes about a hundred times longer. The
`RecursiveAI.OneOcr` package therefore sets `IlcInstructionSet` to `x86-64-v3` (AVX2 and FMA, any
x86-64 CPU since about 2015) for x64 NativeAOT publishes whose project has not chosen a level; a
value in your project or on the command line always wins. Use `x86-64-v4` for the AVX-512 kernels.
A binary built for v3 refuses to start on an older CPU. Arm needs nothing.

To see what a process runs, read `OcrEngine.KernelPath`; `OcrEngine.PerformanceNotice` is non-null
when the scalar path is running on a CPU that could run AVX2 and says how to fix it (an app
published below v3, or `DOTNET_EnableAVX2=0` in the environment). With `DOTNET_EnableHWIntrinsic=0`
the runtime reports no vector support at all, so the scalar path runs and the notice stays null.
It never throws and is not part of the page, so page JSON is the same on every path.

The `oneocr` tool can be published the same way for fast starts in scripts:
`dotnet publish src/OneOcr.Tool -c Release -r linux-x64` (see [src/OneOcr.Tool](src/OneOcr.Tool/README.md)).

## Models and licences

Code and model weights are licensed `MIT OR Apache-2.0`. Weights are stored as half precision in
our own versioned container format ([docs/spec/model-container-v1.md](docs/spec/model-container-v1.md)),
which is the contract between the PyTorch exporter and the C# reader; user-trained models use the
same format.

| Model | Role | Architecture | Size | Package |
|---|---|---|---|---|
| `crnn-v0` 0.7.3 | Line recognizer: 622 classes (Latin, Greek, Cyrillic, punctuation, currency), per-script calibrated confidence | convolutions, 2-layer BiLSTM, CTC; 2.5 M parameters | 5.0 MB | `.Models` |
| `dbnet-lite-v1` 0.3.2 | Page detector: text lines (oriented), page orientation, layout classes | DBNet-style, 0.7 M parameters; [spec](docs/spec/detector-v1.md) | 1.4 MB | `.Models` |
| `charlm-v1` | Character n-gram model for word breaks and optional beam search; [spec](docs/spec/char-lm-v1.md) | interpolated Kneser–Ney, Latin + Greek + Cyrillic | 1.4 MB | `.Models` |
| `wordfreq-v2` | Word frequencies that take back a space the recognizer put inside a word; [spec](docs/spec/word-lm-v1.md) | counts of 219 k Latin-script words | 1.3 MB | `.Models` |
| `script-id-v1` 0.3.0 | Script identifier: which family a text line belongs to | convolutions, mean over columns, linear layer | 0.3 MB | `.Models` |
| `cjk` 0.1.7 | Line recognizer: 12,419 classes (Han, kana, Hangul), horizontal and vertical lines, per-script calibration | wide CRNN, 9.2 M parameters | 18.5 MB | `.Models.Cjk` |
| `arabic` 0.1.1 | Line recognizer: Arabic, Persian, Urdu (237 classes) | CRNN | 4.7 MB | `.Models.Arabic` |
| `hebrew` 0.1.0 | Line recognizer: Hebrew, unpointed (168 classes) | CRNN | 4.7 MB | `.Models.Hebrew` |
| `indic` 0.1.1 | Line recognizer: nine Indic scripts in one model (960 classes) | CRNN | 9.4 MB | `.Models.Indic` |
| `docextract-v0` | Invoice and receipt word tagger; [spec](docs/spec/docextract-v0.md) | character-CNN word embedding, 2-D position embedding, small transformer | about 4 MB | `.Models.Documents` |

Training-data attributions and font licences are in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## How the models were trained

Everything is reproducible from [`training/`](training/) (a Python project; pinned fetch scripts,
generator seeds and configs). Weights start from random initialization or from our own earlier
checkpoints; no third-party pretrained weights are used, and no weights, images or training data are
committed to the repository.

- **Recognizer.** Text lines rendered from public-domain books (Project Gutenberg) in 77 open font
  families (SIL OFL, Apache-2.0 and Ubuntu Font Licence), in Latin, Greek and Cyrillic, then degraded
  (blur, noise, JPEG, low resolution, faint ink, perspective, uneven light) with exact ground
  truth; plus word crops of the CORD v2 receipts training split with its labels, synthetic
  receipt and interface text, text lines cut from screenshots of public-domain US federal web pages
  (labels from the page's own text), and photos of receipts generated with an image model and
  transcribed by a language model (see Labels). Held-out font families, held-out books and
  held-out web sites form the evaluation sets.
- **Recognizers for other scripts and the script identifier.** Only synthetic text lines with exact truth: paragraphs of
  the Arabic, Persian, Urdu, Hebrew, Hindi, Bengali, Punjabi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam, Japanese,
  Korean and Chinese Wikipedias (CC BY-SA 4.0; Chinese split into Simplified and Traditional with OpenCC) rendered with full
  text shaping in 165 open font families (SIL OFL), horizontally and, for Chinese and Japanese, vertically, then degraded
  as above. Held-out fonts and articles form the evaluation sets.
- **Detector.** Page images and text-line boxes from DocLayNet and PubLayNet (only articles under
  CC0 and CC BY), CORD v2 word quads, synthetic pages (including light-on-dark ones) rendered in
  Chromium with exact word boxes, and windows of public-domain US federal web pages with the
  browser's own line boxes.
- **Extraction.** Generated invoices and receipts with exact field truth, plus CORD v2 training
  labels.
- **Labels.** Labels for shipped weights come from exact-truth synthetic data, text in the page
  source, dataset-provided labels (CORD, DocLayNet, PubLayNet) and permissively licensed
  open-weight models. The one exception is the generated receipt photos in the recognizer's
  receipt fine-tune, which a commercial language model transcribed; it is listed in
  THIRD-PARTY-NOTICES.md. Apart from that, commercial LLM APIs appear only as benchmark rows for
  the LLM layer. Nobody hand-labels images.
- **Clean room.** Other OCR systems were studied only through their papers, public documentation and
  the output of their released binaries. Their source code and model files were never read or used.

## Benchmarks

**Accuracy result for 1.0, stated as measured: OneOcr is the best engine we measured on five of the ten
gated categories and behind the best on five.** It beats Tesseract on every category except
clean real PDFs, where Tesseract is ahead by about 0.1 point. It is ahead on clean print, degraded scans, phone photos and real
scan-degraded and layout PDFs; it trails the best engine (PaddleOCR or Apple Vision) on synthetic
screenshots and complex layout (CER and WER; it wins their reading order), real web screenshots,
clean real PDFs (narrowly) and generated photos of US receipts.

One run of the release gate on a held-out (sealed) test set that no tuning step saw, scorer v3.1,
engine at the 1.0 commit with the bundled models; AMD Ryzen 9 7950X3D, 32 threads, load 5–8 before
and after; competitor outputs measured once on the same pages. The clean real-PDF row uses a fresh
cut of 27 pages: the first cut was opened up as a development set during development, so it was
replaced before this run.

*Accuracy, error rate %, CER / WER / reading order (lower is better). For PaddleOCR, docTR and
Apple Vision each cell is the best of their published configurations (PaddleOCR PP-OCRv6 and v5
mobile/server, docTR default/mobile, Vision accurate with and without language correction);
Tesseract 5.3.4 uses its best page-segmentation mode per metric.*

| Category | OneOcr | Tesseract (best) | Tesseract (fast) | PaddleOCR | docTR | Apple Vision | OneOcr vs best |
|---|---|---|---|---|---|---|---|
| Clean 300 DPI print | 0.05 / 0.10 / 0.10 | 0.16 / 0.62 / 0.62 | 0.24 / 0.83 / 0.83 | 0.07 / 0.11 / 0.11 | 0.94 / 2.57 / 2.61 | 0.37 / 0.76 / 0.78 | win / win / win |
| Degraded scans | 0.16 / 0.45 / 0.48 | 0.93 / 2.67 / 2.77 | 1.22 / 3.30 / 3.44 | 0.39 / 1.17 / 1.18 | 1.64 / 4.51 / 13.23 | 0.21 / 0.65 / 0.66 | win / win / win |
| Screenshots and UI | 0.35 / 0.67 / 0.73 | 6.33 / 9.90 / 25.14 | 5.86 / 9.29 / 24.50 | 0.12 / 0.40 / 17.14 | 1.88 / 6.51 / 22.69 | 0.33 / 1.50 / 25.35 | loss / loss / win |
| Complex layout | 0.14 / 0.27 / 0.70 | 13.57 / 11.69 / 13.62 | 13.58 / 11.94 / 13.96 | 0.08 / 0.12 / 62.32 | 1.14 / 3.20 / 63.33 | 0.60 / 1.23 / 22.82 | loss / loss / win |
| Phone photos | 0.21 / 0.67 / 0.81 | 9.34 / 16.48 / 17.87 | 9.40 / 16.21 / 17.48 | 0.39 / 0.83 / 0.83 | 3.41 / 10.54 / 38.07 | 1.16 / 1.90 / 2.45 | win / win / win |
| Receipt photos, US (generated images; recall-CER / recall-WER) | 8.14 / 14.24 | 29.37 / 47.43 | 27.41 / 44.77 | 3.74 / 8.72 | 4.59 / 8.63 | 3.93 / 8.03 | loss / loss |
| Real web screenshots (CER / WER) | 1.98 / 3.14 | 8.62 / 10.93 | 8.76 / 11.66 | 0.88 / 1.63 | 2.89 / 5.16 | 0.81 / 1.63 | loss / loss |
| Real born-digital PDFs: clean | 0.57 / 0.97 / 1.63 | 0.47 / 0.94 / 1.48 | 0.45 / 0.94 / 1.49 | 0.47 / 0.91 / 1.42 | 0.99 / 2.00 / 2.64 | 0.95 / 1.59 / 2.23 | loss / loss / loss |
| Real born-digital PDFs: layout | 0.52 / 1.63 / 3.63 | 1.42 / 4.68 / 6.60 | 1.34 / 4.79 / 6.72 | 0.99 / 4.20 / 84.23 | 1.34 / 5.20 / 84.37 | 2.25 / 5.27 / 8.11 | win / win / win |
| Real PDF pages, scan-degraded | 1.64 / 3.76 / 10.15 | 4.31 / 9.26 / 11.97 | 4.73 / 9.92 / 12.65 | 2.22 / 6.39 / 64.78 | 2.86 / 8.84 / 70.44 | 6.98 / 11.28 / 19.53 | win / win / win |
| Rendered receipts (recall-CER / recall-WER; information) | 0.14 / 0.44 | 5.62 / 10.24 | 5.93 / 10.97 | 1.13 / 1.80 | 3.11 / 10.22 | 0.38 / 1.03 | ahead / ahead |

The four "Real" rows use real pages (rendered public web pages and PDFs with a verified text layer); they
are reported apart from the synthetic rows because their truth and their difficulty differ. Receipt
photos are judged on recall over the annotated words, and reading order is shown only where it is gated.

*Calibration and detection.*

| Category | ECE (target ≤ 0.05) | Word-box F1 at IoU 0.5: OneOcr | Tesseract (best) |
|---|---|---|---|
| Clean 300 DPI print | 0.009 | 0.999 | 0.999 |
| Degraded scans | 0.011 | 0.998 | 0.989 |
| Screenshots and UI | 0.012 | 0.991 | 0.797 |
| Complex layout | 0.012 | 0.997 | 0.935 |
| Phone photos | 0.014 | 0.968 | 0.816 |
| Receipt photos, US (generated) | 0.041 (ECE-m; partial truth) | - | - |
| Real web screenshots | 0.012 | 0.980 | 0.904 |
| Real born-digital PDFs: clean | 0.007 | 0.994 | 0.996 |
| Real born-digital PDFs: layout | 0.014 | 0.872 | 0.927 |
| Real PDF pages, scan-degraded | 0.006 | 0.867 | 0.912 |
| Rendered receipts | 0.012 | 0.984 | 0.945 |

*Speed and memory, milliseconds per page for the whole process (start-up and model load included),
NativeAOT build of the `oneocr` tool for x86-64-v4, median of 3 runs. Tesseract 5.3.4 runs one
process per page with one thread and its best page-segmentation mode. Development pages of the same
six kinds (30–100 per set); AMD Ryzen 9 7950X3D, 32 threads, nothing else running (load 3.8 before,
at most 3.4 during, 1.5 after).*

| Category | OneOcr, 1 thread | OneOcr, 4 threads | Tesseract fast | Tesseract best | OneOcr peak RSS, MB (target ≤ 300) |
|---|---|---|---|---|---|
| Clean 300 DPI print | 528 | 210 | 677 | 1384 | 118 |
| Degraded scans | 536 | 209 | 540 | 1120 | 140 |
| Complex layout | 698 | 259 | 898 | 1704 | 197 |
| Phone photos | 577 | 232 | 661 | 1162 | 152 |
| Screenshots and UI | 196 | 78 | 226 | 389 | 127 |
| Receipts | 222 | 101 | 289 | 425 | 130 |

On one thread OneOcr is faster than Tesseract with its fast models in every category (degraded
scans only just), and about twice as fast as Tesseract with its best models.

**Method.**

- **Metrics.** CER and WER are order-free: each truth word is paired with its closest leftover
  output word. Reading-order error is the edit distance over the word sequence divided by the
  number of truth words (it includes recognition errors, so read it next to WER). Text is
  normalized by NFC, typographic quotes and dashes folded to ASCII, ligatures split, whitespace
  collapsed; case and punctuation are kept; two apostrophes in a row count as one double quote. The truth
  word sequence is built from the truth's word boxes where it has them (words a page wraps at a hyphen stay
  separate, a punctuation mark touching a word joins it), the same for every engine; the older text-based
  scoring is reported beside it. Receipts have partial truth (CORD leaves store and
  payment blocks unannotated), so they are judged on recall-CER and recall-WER, the error over truth
  words only. Word-box F1 uses boxes tight to the printed ink. ECE uses 15 equal-width bins over
  word confidence, a word being correct when it matches its truth exactly.
- **Truth.** Never produced by an OCR engine: browser layout geometry, the geometry of our own
  transforms, a dataset's shipped annotation, or a PDF's text layer checked by two independent
  readers. Pages and truth are hashed in manifests; the generators and seeds are in
  [`bench/`](bench/README.md).
- **Engines.** Tesseract is the distribution's 5.3.4 binary with its own `tessdata_best` and
  `tessdata_fast` models, run as a black box; for each metric the best of page-segmentation modes
  3, 4, 6 and 11 is taken (the hardest baseline). PaddleOCR (PP-OCRv5 mobile and server, PP-OCRv6),
  docTR (default and mobile) and Apple Vision (accurate) run as released packages with their stock
  models. Their output is a comparison row, never training data.
- **Rule.** An engine is judged against the best value any measured engine reaches per metric. On
  clean print, an error within 0.05 percentage points of the best is reported as a tie.
- **Speed.** One process per run, the shipped `oneocr ocr` published NativeAOT for the host, three
  runs, mean; peak RSS from the operating system. Tesseract is timed the same way at one thread and
  at the same thread count as OneOcr.
- **Reproduce.** `python -m oneocr_bench gate` in [`bench/`](bench/README.md) prints the quality
  and calibration table for an evaluation directory; `bench/scripts/full_run.sh` runs the whole
  comparison on one machine.

### Financial documents: faxes, scans, phone photos and tables

**Result for 1.1, stated as measured: OneOcr reads amounts exactly more often than any other engine we measured on scans, faxes and
tables, and less often than PaddleOCR on phone photos. On character and word error it is behind the best engine in all four categories**
(narrowly on scans, faxes and tables, clearly on phone photos). It is far ahead of Tesseract on every row.

The sets hold generated statements, invoices and receipts with exact truth (40 pages per category) plus pages of public US Treasury
financial reports (10 pages per category, 20 for tables), degraded as a fax (standard and fine mode), as a 150/200 dpi scan with skew,
photocopy and JPEG noise, as a phone photo, and as a table-heavy cut. Each category pools its generated and real pages. The test set is
sealed: no tuning step saw it, and it was run once, on the release commit with the bundled models, scorer v3.2. Competitor outputs were
measured once on the same pages; fax pages are given to every engine as the G3 TIFF files themselves.

*Amount exact match: the share of money values, dates and account-like numbers read exactly right where they are printed (a value with
any wrong character counts as wrong; higher is better). The text-only match, which ignores where the value is, is in brackets. CER and WER
are error rates in % (lower is better). "Best other" is the best value any other engine reaches per metric, so the columns can come from
different engines; Tesseract 5.3.4 is shown with its best page-segmentation mode per metric.*

| Category | Amount exact match: OneOcr | Best other | Tesseract (best) | CER / WER: OneOcr | Best other | Tesseract (best) | OneOcr vs best (amounts / CER / WER) |
|---|---|---|---|---|---|---|---|
| Scans (skew, 150/200 dpi, photocopy) | **97.9** (97.7) | 95.5 (96.9) PaddleOCR PP-OCRv6 | 63.3 | 5.47 / 8.72 | 5.07 / 7.92 PaddleOCR | 21.6 / 38.9 | win / loss / loss |
| Fax (G3, standard and fine mode) | **90.3** (89.9) | 85.7 (86.3) PaddleOCR PP-OCRv6 | 62.2 | 8.73 / 17.42 | 8.19 / 16.47 PaddleOCR | 17.2 / 35.6 | win / loss / loss |
| Phone photos | 88.3 (88.0) | **95.5** (95.6) PaddleOCR PP-OCRv6 | 50.3 | 11.26 / 15.51 | 6.60 / 10.51 PaddleOCR | 32.1 / 46.4 | loss / loss / loss |
| Tables (statements, invoices, receipts) | **89.4** (89.3) | 84.0 (84.8) PaddleOCR PP-OCRv6 | 52.2 | 9.50 / 15.99 | 9.27 / 15.70 PaddleOCR | 22.5 / 40.3 | win / loss / loss |

Statement running-balance reconciliation (opening balance plus every row equals the closing balance, on the generated statements),
OneOcr vs the best other engine: scans 95.9 vs 97.5, fax 92.1 vs 94.5, phone 79.6 vs 92.8, tables 89.6 vs 89.6 %. It is a measurement,
not a product feature. On phone photos about half of our missed values are separators and signs read wrongly (`,` as `.`, a minus
lost) and most of the rest wrong digits; few are undetected. Standard-mode faxes of the real Treasury pages are the hardest set for every engine.

One run on an AMD Ryzen 9 7950X3D, 32 threads, load 2.7 before and 3.8 after (accuracy only, so load does not change the numbers). Method
and generators are in [`bench/`](bench/README.md); `python -m oneocr_bench fin-report` prints the full table, every engine configuration
and set, with the causes of our misses.

The 1.0 test set above was run again on the 1.1 release commit: no row is worse, and generated US receipt photos improved from
8.14 / 14.24 to 7.49 / 12.82 recall-CER / recall-WER. The 1.0 table is kept as published. Speed on the six development sets is within
about 3% of the 1.0 row on every set, at one and four threads (clean print 528 → 522 ms at one thread).

### Other scripts (1.2.1)

**Result for 1.2.1, stated as measured: OneOcr is at or better than Tesseract's best models on 66 of 71 sealed sets** (1.2.0: 61).
It is ahead on every Hebrew set and on every synthetic Chinese, Japanese (including vertical) and Korean set, by a wide
margin. One set is a tie (Japanese web, reading order, 0.02 points behind, inside the 0.2-point tie rule). It loses five sets,
all named in the table:

- **Arabic web pages.** CER, word error rate and reading order all lose; letter dots and word spaces are still lost on some
  web fonts, although CER improved from 16.17 to 14.68.
- **Telugu.** Word error rate on mixed and web pages, and reading order on web pages (vowel signs and conjuncts).
- **Gujarati scan.** Word error rate (6.45 vs 5.20); reading order is 0.12 points behind, a tie.
- **Simplified Chinese web pages.** Reading order (1.17 vs 0.51).

Since 1.2.0, Traditional Chinese web pages (CER 73.05 → 3.26), Japanese web order, Kannada mixed and scan, and Telugu scan
have moved to wins or a tie, and no set moved the other way across the line. Persian and Urdu web CER got worse (Persian web
18.78 → 22.27, Urdu web 14.25 → 16.56) but still beat Tesseract.

Calibration (confidence higher than accuracy in every miss) misses the 0.05 target on Chinese, Japanese and Kannada and on
Persian (0.079, was 0.052). Telugu now meets it (0.046).

One run of the release gate on a held-out (sealed) set that no tuning step saw: 71 sets of 30 pages (one PDF set of 10) for 17
languages. Generated pages with exact truth (clean, scan-degraded, mixed with Latin, vertical) are drawn in fonts and from
articles no model saw. Wikipedia pages are rendered in Chromium with the browser's own text as truth, and an Urdu PDF set has a
verified text layer. Engine at the 1.2.1 commit with all four family packages, four threads; AMD Ryzen 9 7950X3D, 32 threads
(accuracy only, so machine load does not change the numbers). Tesseract 5.3.4 with its stock `tessdata_best` models, best
page-segmentation mode per metric. Scorer `ms1` in [`bench/`](bench/README.md) (Chinese and Japanese: sequence CER, no WER).

*Error rate %, CER / WER / reading order (lower is better). "tie": worse than Tesseract by at most 0.2 points.*

| Language | Set | OneOcr CER / WER / order | Tesseract (best) | vs Tesseract |
|---|---|---|---|---|
| Chinese (Simplified) | clean | 1.74 / – / 0.80 | 13.99 / – / 9.15 | win / win |
| Chinese (Simplified) | scan | 1.81 / – / 1.22 | 7.74 / – / 4.22 | win / win |
| Chinese (Simplified) | mixed | 1.33 / – / 0.78 | 6.00 / – / 1.54 | win / win |
| Chinese (Simplified) | web | 1.76 / – / 1.17 | 3.59 / – / 0.51 | win / loss |
| Chinese (Traditional) | clean | 2.88 / – / 2.03 | 20.59 / – / 9.74 | win / win |
| Chinese (Traditional) | scan | 4.23 / – / 2.20 | 26.26 / – / 10.87 | win / win |
| Chinese (Traditional) | mixed | 1.04 / – / 0.41 | 13.31 / – / 3.08 | win / win |
| Chinese (Traditional) | vertical | 1.87 / – / 0.06 | 41.20 / – / 3.44 | win / win |
| Chinese (Traditional) | web | 3.26 / – / 0.99 | 71.32 / – / 6.58 | win / win |
| Japanese | clean | 1.17 / – / 0.52 | 10.50 / – / 6.78 | win / win |
| Japanese | scan | 2.41 / – / 1.56 | 8.76 / – / 6.01 | win / win |
| Japanese | mixed | 0.62 / – / 0.32 | 3.07 / – / 0.53 | win / win |
| Japanese | vertical | 0.57 / – / 0.02 | 11.82 / – / 1.46 | win / win |
| Japanese | web | 1.47 / – / 0.37 | 4.18 / – / 0.35 | win / tie |
| Korean | clean | 1.37 / 1.88 / 2.36 | 10.16 / 11.38 / 37.09 | win / win / win |
| Korean | scan | 1.84 / 3.52 / 4.86 | 9.87 / 12.37 / 26.80 | win / win / win |
| Korean | mixed | 0.99 / 1.51 / 1.95 | 9.39 / 10.42 / 10.82 | win / win / win |
| Korean | web | 7.12 / 15.19 / 20.82 | 13.53 / 20.64 / 25.93 | win / win / win |
| Arabic | clean | 5.94 / 13.54 / 16.44 | 12.88 / 21.30 / 25.46 | win / win / win |
| Arabic | scan | 10.42 / 17.43 / 26.79 | 12.81 / 23.26 / 27.75 | win / win / win |
| Arabic | mixed | 5.51 / 12.83 / 17.86 | 11.71 / 19.70 / 25.02 | win / win / win |
| Arabic | web | 14.68 / 38.14 / 40.60 | 10.48 / 21.46 / 22.04 | loss / loss / loss |
| Persian | clean | 6.97 / 13.84 / 19.90 | 16.04 / 22.77 / 24.80 | win / win / win |
| Persian | scan | 6.99 / 14.36 / 23.89 | 12.71 / 23.17 / 27.52 | win / win / win |
| Persian | mixed | 6.86 / 12.97 / 16.08 | 19.47 / 25.53 / 26.99 | win / win / win |
| Persian | web | 22.27 / 35.49 / 37.02 | 24.45 / 37.95 / 39.57 | win / win / win |
| Urdu | clean | 5.57 / 12.26 / 22.14 | 18.05 / 22.86 / 25.95 | win / win / win |
| Urdu | scan | 7.55 / 16.45 / 28.58 | 16.63 / 22.69 / 28.58 | win / win / win |
| Urdu | mixed | 6.64 / 13.26 / 17.44 | 15.49 / 22.34 / 26.80 | win / win / win |
| Urdu | web | 16.56 / 27.65 / 28.52 | 23.81 / 34.09 / 34.41 | win / win / win |
| Urdu | PDF | 0.62 / 2.24 / 4.78 | 95.48 / 97.32 / 98.77 | win / win / win |
| Hebrew | clean | 1.36 / 4.29 / 8.24 | 8.41 / 10.61 / 14.78 | win / win / win |
| Hebrew | scan | 2.84 / 6.95 / 13.81 | 9.21 / 12.41 / 18.14 | win / win / win |
| Hebrew | mixed | 2.25 / 6.17 / 8.83 | 4.86 / 7.71 / 13.88 | win / win / win |
| Hebrew | web | 4.85 / 15.80 / 17.42 | 9.18 / 21.26 / 22.54 | win / win / win |
| Hindi | clean | 0.70 / 2.03 / 2.49 | 5.72 / 10.73 / 14.34 | win / win / win |
| Hindi | scan | 1.20 / 3.88 / 5.69 | 5.40 / 11.87 / 16.71 | win / win / win |
| Hindi | mixed | 0.39 / 1.40 / 1.50 | 6.97 / 11.43 / 12.18 | win / win / win |
| Hindi | web | 2.15 / 6.66 / 8.87 | 5.01 / 9.40 / 10.31 | win / win / win |
| Bengali | clean | 1.70 / 7.43 / 8.34 | 7.05 / 13.52 / 18.92 | win / win / win |
| Bengali | scan | 2.28 / 9.22 / 10.79 | 5.86 / 13.21 / 16.20 | win / win / win |
| Bengali | mixed | 1.62 / 6.31 / 6.40 | 5.68 / 12.03 / 12.93 | win / win / win |
| Bengali | web | 3.39 / 11.03 / 15.38 | 8.65 / 17.40 / 20.67 | win / win / win |
| Punjabi (Gurmukhi) | clean | 0.16 / 0.64 / 1.00 | 7.37 / 8.03 / 12.58 | win / win / win |
| Punjabi (Gurmukhi) | scan | 1.78 / 4.08 / 5.00 | 4.62 / 7.01 / 9.96 | win / win / win |
| Punjabi (Gurmukhi) | mixed | 0.19 / 0.72 / 0.85 | 6.00 / 7.09 / 7.81 | win / win / win |
| Punjabi (Gurmukhi) | web | 1.28 / 3.88 / 4.56 | 5.12 / 8.75 / 8.89 | win / win / win |
| Gujarati | clean | 0.55 / 2.08 / 2.48 | 4.14 / 5.66 / 7.25 | win / win / win |
| Gujarati | scan | 1.93 / 6.45 / 8.89 | 2.14 / 5.20 / 8.78 | win / loss / tie |
| Gujarati | mixed | 0.48 / 1.86 / 1.87 | 1.66 / 3.03 / 4.52 | win / win / win |
| Gujarati | web | 2.65 / 10.17 / 12.14 | 6.00 / 14.52 / 15.41 | win / win / win |
| Odia | clean | 0.77 / 3.11 / 4.68 | 11.16 / 24.77 / 31.14 | win / win / win |
| Odia | scan | 1.28 / 5.27 / 6.08 | 7.72 / 22.81 / 28.83 | win / win / win |
| Odia | mixed | 0.91 / 3.35 / 3.52 | 11.51 / 27.38 / 30.30 | win / win / win |
| Odia | web | 2.25 / 7.96 / 11.45 | 12.26 / 28.59 / 30.01 | win / win / win |
| Tamil | clean | 0.29 / 1.68 / 6.19 | 4.27 / 9.73 / 17.72 | win / win / win |
| Tamil | scan | 1.27 / 5.92 / 9.40 | 3.79 / 11.41 / 17.84 | win / win / win |
| Tamil | mixed | 0.37 / 1.38 / 2.90 | 2.88 / 6.51 / 9.33 | win / win / win |
| Tamil | web | 1.08 / 5.60 / 6.48 | 1.84 / 8.41 / 8.90 | win / win / win |
| Telugu | clean | 1.60 / 7.37 / 9.31 | 4.00 / 9.33 / 14.90 | win / win / win |
| Telugu | scan | 1.71 / 8.03 / 9.60 | 2.79 / 9.04 / 13.01 | win / win / win |
| Telugu | mixed | 3.33 / 14.24 / 14.34 | 5.65 / 12.62 / 15.93 | win / loss / win |
| Telugu | web | 4.26 / 16.81 / 18.77 | 4.92 / 12.67 / 13.30 | win / loss / loss |
| Kannada | clean | 5.87 / 29.40 / 29.85 | 11.64 / 32.20 / 35.12 | win / win / win |
| Kannada | scan | 6.67 / 29.85 / 33.85 | 10.83 / 33.15 / 35.84 | win / win / win |
| Kannada | mixed | 5.42 / 26.08 / 26.30 | 11.01 / 26.57 / 30.60 | win / win / win |
| Kannada | web | 7.20 / 33.90 / 35.67 | 13.84 / 36.68 / 37.59 | win / win / win |
| Malayalam | clean | 0.33 / 1.51 / 5.84 | 6.30 / 22.94 / 32.70 | win / win / win |
| Malayalam | scan | 1.34 / 5.42 / 15.61 | 8.28 / 30.53 / 34.23 | win / win / win |
| Malayalam | mixed | 0.26 / 1.29 / 2.26 | 6.89 / 22.26 / 23.12 | win / win / win |
| Malayalam | web | 1.80 / 7.97 / 12.53 | 7.33 / 26.92 / 31.15 | win / win / win |

*Calibration, pooled over each language's sets.*

| Language | ECE (target ≤ 0.05) |
|---|---|
| Chinese (Simplified) | 0.174 (miss) |
| Chinese (Traditional) | 0.257 (miss) |
| Japanese | 0.149 (miss) |
| Korean | 0.030 |
| Arabic | 0.041 |
| Persian | 0.079 (miss) |
| Urdu | 0.046 |
| Hebrew | 0.011 |
| Hindi | 0.006 |
| Bengali | 0.023 |
| Punjabi (Gurmukhi) | 0.008 |
| Gujarati | 0.013 |
| Odia | 0.007 |
| Tamil | 0.011 |
| Telugu | 0.046 |
| Kannada | 0.204 (miss) |
| Malayalam | 0.015 |

*Information rows.* PaddleOCR (its recognizer for each language it offers, and PP-OCRv6 on Chinese and Japanese) on the
first 10 pages of each set, mean CER against ours on the same pages: Chinese, Japanese and Korean 30.65 vs 1.88 (PaddleOCR is
ahead on the Traditional and Simplified Chinese web sets and on the Japanese mixed and web sets); Arabic, Persian and
Urdu 34.80 vs 8.86; Hindi, Tamil and Telugu 6.54 vs 1.43. It offers no Hebrew, Bengali, Gurmukhi, Gujarati, Odia or Malayalam
recognizer, and its Kannada recognizer did not load. Apple Vision (accurate) reads the Chinese, Japanese, Korean, Arabic and
Hindi sets: it is ahead of OneOcr on the Arabic clean, scan and web sets and on the Simplified Chinese web set (and level on Korean scan), and behind elsewhere
(Hindi clean 33.6 vs 0.6 % CER; it does not read vertical Japanese).

On the 1.0 and 1.1 test sets, including the financial sets, 1.2.1 reads every page byte for byte as 1.2.0 and 1.1 did, so
those tables stand. Speed on Latin pages is unchanged when no family package is installed.

## Not yet

int8 inference; Thai, Khmer and other scripts beyond the four families; handwriting; curved-page dewarping and scene text; text drawn as outlined glyphs in PDFs;
AWS Bedrock and Google Vertex providers; a built-in PII redactor (the redaction hook is yours to
fill); a word-level character whitelist.

## Where to go

- **Formats and rules** ([docs/spec/](docs/spec)): the [model container](docs/spec/model-container-v1.md),
  [page JSON](docs/spec/oneocr-page-v1.md), [numeric rules](docs/spec/numerics.md),
  [decoding](docs/spec/decoding.md), [text normalization](docs/spec/text-normalization-v1.md),
  [Markdown](docs/spec/markdown-v1.md), [tables](docs/spec/table-structure-v1.md),
  [orientation](docs/spec/page-orientation-v1.md), [grounding](docs/spec/grounding.md),
  [PDF bridge](docs/spec/pdf-bridge.md), [review queue](docs/spec/review-queue.md).
- **Migrating:** [from Tesseract](docs/migrating-from-tesseract.md).
- **Evidence:** [benchmark tooling](bench/README.md), [fuzzing](fuzz/README.md).
- **The API reference** is the XML documentation your IDE shows.

## License

Code and model weights are licensed under either of [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE) at your option.

Copyright (c) Recursive AI, LLC. Third-party data and fonts: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
