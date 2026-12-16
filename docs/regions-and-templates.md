# Reading regions and templates

Two ways to read part of an image instead of the whole page. Both are local: no model beyond the ones `RecursiveAI.OneOcr` already uses, no network.

## Regions

```csharp
var results = image.OcrRegions([
    new OcrReadRegion(new OcrBox(120, 340, 560, 410), "number"),
    new OcrReadRegion(new OcrBox(600, 340, 900, 410), "date") { SingleLine = true },
]);
string number = results[0].Text;
OcrBox firstWord = results[0].Words[0].Box;      // pixels of `image`, not of the part
```

`OcrEngine.OcrRegions(Image, IEnumerable<OcrReadRegion>, OcrOptions?, CancellationToken)` (and the `OcrRegionsAsync` twin and the `Image` extension methods) reads each region on its own and returns one `OcrRegionResult` per region, in the order given.

- **What a region is.** An `OcrReadRegion` is an upright rectangle (`new OcrReadRegion(OcrBox)`) or a parallelogram (`new OcrReadRegion(OcrQuad)`: corner 0 top-left, 1 top-right, 3 bottom-left; corner 2 is not used and no perspective is corrected here; for a card or sheet photographed at an angle see [Documents lying in a photo](#documents-lying-in-a-photo)), in pixels of the image. It carries an optional `Name` and hints: `SingleLine`, `Languages`, `Margin`, `DropSpecks`.
- **How it is read.** An upright rectangle is cut out with `Image.Crop` and read by `Ocr` with the call's options, so `Text` is exactly what `Ocr(image.Crop(...))` returns. A parallelogram is first resampled upright (bilinear, one pixel per pixel along its sides, plain double arithmetic, so the result is the same on every platform and at every degree of parallelism); what lies beyond the image edge is filled with the part's own background. With the default hints nothing else is changed.
- **Coordinates.** `Page`, `Words` and every box and quad in them are in pixels of the whole image; a rotated part gives words with quads that follow the turn. `Page.Width` and `Page.Height` are those of the whole image.
- **Edges.** A region reaching beyond the image is read where it lies inside (`ReadBox` says which part) with an `OCR501` note; a region wholly outside gives an empty result with `OCR502`. Neither throws.
- **Margin.** Text that touches the edge of a tight crop reads worse than text with room around it. `Margin` adds that many blank pixels (in the part's own background colour) around the part before reading; boxes stay in image coordinates. The default 0 reads the part as cut.
- **Specks.** `DropSpecks` lets one confidently read line stand as the reference for the noise filter, which on a page waits for three; small unsure marks beside a field's text are then dropped. Default false.
- **Limits.** The number of regions (`OcrLimits.MaxRegionsPerCall`, 1,024) and the size of every region once cut out (`MaxImagePixels`) are checked from the corners alone, before any pixel is copied; an `OcrLimitException` leaves nothing read. Coordinates must be finite and the part must have area, or the `OcrReadRegion` constructor throws `ArgumentException`.

## Templates

A template names the fields of one kind of page and the printed texts that identify it. Several templates can share a type: the two faces of a card, the layouts of different issuers. `ReadTemplate` picks the template that fits the page.

```csharp
OcrTemplateSet templates = OcrTemplateSet.Load("templates.json");
OcrTemplateResult result = image.ReadTemplate(templates);
if (result.IsMatch)
{
    Console.WriteLine($"{result.DocumentType} / {result.TemplateName}  score {result.Score:0.00}");
    Console.WriteLine(result.Text("surname"));
    OcrBox box = result.Field("surname")!.Words[0].Box;   // pixels of `image`
}
else
{
    // no template reached the minimum score: nothing was read from fields
}
```

- **Built in code or read from JSON.** `new OcrTemplate(type, name, fields, anchors, aspectRatio)` with `OcrTemplateField` and `OcrTemplateAnchor`, in page-relative coordinates (0 to 1 of the page's width and height, so any resolution works); or `OcrTemplateSet.Load/Parse`, `ToJson` for the `oneocr.template` document in [spec/template-v1.md](spec/template-v1.md).
- **Anchors** are printed texts (a title, a caption, a label) with, usually, the box they stand in. Written as they print, matched without case, spaces and punctuation and with a small tolerance for misread letters. Two anchors with boxes are enough to place the template on a page that is shifted, scaled or turned a little; one gives a shift. Take the boxes from a reference page read with `Ocr`.
- **What is returned.** `OcrTemplateResult`: the picked `Template` (null when none), `Score`, every template's score (`Scores`), the `Alignment` map from template coordinates to pixels, the fields' `OcrRegionResult`s (`Fields`, `Field(name)`, `Text(name)`), the whole page as read (`Page`) and notes (`Diagnostics`). `OCR503`: no template reached `OcrTemplateSet.MinScore`; `OCR504`: two templates of different types scored almost the same.
- **No guess.** When no template reaches the set's minimum score (default 0.6) the result has no template and no field was read. Raise `minScore` to be stricter; give distinctive anchors a larger `weight` (a card's title), so that a page that shares some labels with a template but not its title does not match it.
- **Fields** are read through the region API with `DropSpecks` on, a blank margin of half the field's height (`margin`), and the field's `singleLine`, and `languages`. A field set `singleLine` returns its words in order across the field, whatever line breaks the page reader chose.
- **Limits.** Template files and sets are bounded by `OcrLimits.MaxTemplateJsonBytes`, `MaxTemplatesPerSet`, `MaxTemplateFields`, `MaxTemplateAnchors` and `MaxTemplateTextLength`, checked before anything is built. The reader is safe code over `System.Text.Json` and has a fuzz target (`template`).

## Build a template in three steps

Writing a template by hand means measuring boxes and choosing anchors. The builder does the second part: you give the field boxes in pixels of a reference image, and it picks the printed labels that identify the layout and place it on a new page.

1. **Take a clean reference image.** A straight, sharp scan or photo, cropped to the card's or sheet's edges (the reference is read as it is, with no outline search, and its shape becomes the template's aspect ratio unless you pass `AspectRatio`). Pick a copy whose printed labels are all legible.
2. **Give the field boxes in pixels.** One `OcrReferenceField` per field: a name and an `OcrBox` (or an `OcrQuad`, of which the upright bounds are kept) drawn around where the value is printed, with a little room. `SingleLine`, `Margin` and `Languages` are as for `OcrTemplateField`. Print the reference's words once (`reference.Ocr()`; each word has its `Box`) if you need coordinates.
3. **Check the build report, save the JSON and read new pages with `ReadTemplate`.**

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

The `OcrTemplateBuildResult` holds the template, the anchors it picked (`Anchors`: text, box in reference pixels, confidence, weight), the reference as read (`Reference`), the read-back (`Check`: whether the reference matches its own template, its score, and what each field read) and `Diagnostics`; `Describe()` prints all of it. A build never throws for a weak reference unless `OcrTemplateBuildOptions.Strict` is set; it says so instead, and `IsReliable` is false:

- `OCR509` fewer anchors than `MinAnchors` (default 3) qualify, or they sit too close together to tell the page's scale and turn. Draw the reference with more printed labels, or lower `MinAnchorCharacters` or `MinConfidence`.
- `OCR510` the reference does not match the new template (or another template of `OcrTemplateBuildOptions.Against` matches it better). Two layouts that share their labels need a distinctive title, or different anchors.
- `OCR511` a field read nothing on the reference: its box is probably off.
- `OCR512` (information) a field box cuts through a printed label, or reaches beyond the image. A label that a field overlaps is never an anchor.

The template goes into a set with `built.AddTo()` (a new set holding it) or `built.AddTo(set)` (that set plus the template; `OcrTemplateSet.With` does the same for any template). Pass the set you already have as `Against` to have the check run against all of them. `engine.BuildTemplate` also takes a file path or the bytes of an encoded image, and `BuildTemplateAsync` runs it on a thread-pool thread. A build costs one page read plus one read of each field for the check (`SelfCheck` false skips the field reads).

How the anchors are chosen is in [spec/template-v1.md](spec/template-v1.md#building-a-template-from-a-reference).

## Documents lying in a photo

A card or receipt photographed on a table is a quadrilateral in the picture, not a rectangle, and fields placed by a similarity (shift, scale, small turn) drift when the camera was tilted. `ReadTemplate` therefore looks for the document's outline first, straightens it, and matches and reads the template on the straightened document. The same steps are public.

```csharp
OcrDocumentQuad? quad = image.FindDocument();          // outline, or null
if (quad is not null)
{
    Console.WriteLine($"{quad.Confidence:0.00} {quad.Corners} aspect {quad.AspectRatio:0.00}");
    OcrRectifiedDocument doc = OcrDocuments.Rectify(image, quad);   // doc.Image is upright, quad.Width x quad.Height
}

OcrDocumentResult read = image.OcrDocument();           // find, straighten, read; boxes are pixels of `image`
OcrDocumentResult known = engine.OcrDocument(image, OcrDocuments.Quad(image, myCorners, aspectRatio: 85.6 / 53.98));
```

- **Finding the outline.** `OcrDocuments.Find` (or `image.FindDocument()`) returns the best-supported convex quadrilateral whose sides are colour steps between a lighter or darker sheet and its surroundings, or null. Edges of the image (averaged down to at most 480 pixels) are traced with Sobel gradients, the strongest straight lines are collected with a Hough transform (Duda and Hart, 1972), every convex quadrilateral that four of them make is scored by how much of its sides the picture supports, and the sides are refitted to the edge pixels by total least squares. Larger quadrilaterals are favoured slightly over smaller ones of the same support. `OcrDocumentQuad.Confidence` (0 to 1) is that support; `OcrDocumentFindOptions.MinConfidence` (default 0.6) is the threshold, and `0` returns the best candidate whatever its support. It takes a few milliseconds on a 1280 by 960 picture and is the same on every platform and at every degree of parallelism (the trigonometry is our own).
- **Learned search, when the models package carries the models.** `RecursiveAI.OneOcr.Models` can ship four small outline models (`docoutline-v1`) and a candidate ranker (`docrank-v1`). When they are present, `OcrDocuments.Find`, `OcrEngine.OcrDocument` and `ReadTemplate` use them without any option: the classical search's best four quadrilaterals, up to eight from a second search for pale sheets, and, for each model, its outline and the classical search seeded with it are scored by the ranker, and the best is the outline if its probability reaches the ranker's threshold. `OcrDocumentQuad.Confidence` is then that probability (at least the ranker file's threshold, 0.84 for the shipped one, up to 1), and `MinConfidence` is not used. This finds pale sheets, receipts and cards the classical search misses, and answers "no document" on most pictures without one; it takes about 60 ms per picture at the default degree (150 ms at degree 1). A build of the models package without these files, or `OcrDocumentFindOptions.UseBundledModels = false`, gives the classical search described above, unchanged. Your own models and ranker go in `OcrDocumentFindOptions.Model` / `ExtraModels` / `Ranker` (`OcrOptions.DocumentOutlineModel` / `DocumentExtraModels` / `DocumentRanker` for template reads); a model without a ranker is used as a guide for the classical search. Sleeves (a card in a transparent plastic sleeve) were not part of the real-photo checks, so expect weaker results there.
- **Operating point: `Strict` or `Permissive`.** With the learned search, `OcrDocumentFindOptions.Mode` (and `OcrOptions.DocumentFindMode` for `ReadTemplate`) chooses how readily an outline is returned. `Strict`, the default, answers only when the best candidate is very likely the document (about 2 in 100 pictures without a document get an outline on our real-photo checks). `Permissive` lowers the threshold to a fixed 0.03 probability: more pictures that hold a document get an outline (pale sheets and tilted cards especially), at the price of outlines on some pictures that hold none (about 16 in 100 across our real-photo checks, fewer on easy backgrounds and more on harder ones), much as lowering a confidence threshold does. `OcrDocumentQuad.Confidence` is the ranker's probability either way, so you can also keep `Permissive` and drop answers below your own value. Use `Permissive` when you already know the picture holds a document and want it found; keep `Strict` when pictures without one are common. `ReadTemplate` only keeps a straightened read that fits a template better than the image as it is, so a wrong outline costs little there. An explicit `RankerThreshold` overrides the mode; without models the mode does nothing.
- **Aspect ratio.** The straightened document is `Width` by `Height` pixels with the shape of the sheet as it is printed: the ratio is recovered from the outline's perspective with a pinhole model whose principal point is the picture's centre (Zhang and He, 2007). When you know the ratio (a card, a sheet of paper) pass `AspectRatio` in `OcrDocumentFindOptions` or to `OcrDocuments.Quad`; it is exact where the estimate is not. The side of the larger dimension is capped at the pixel limits.
- **Straightening.** `OcrDocuments.Rectify` resamples the outline onto an upright rectangle with a homography (bilinear, plain double arithmetic). `OcrDocumentQuad.ToImage` and `ToDocument` map points both ways. Your own corners go through `OcrDocuments.Quad(image, corners, aspectRatio?)`, which throws `ArgumentException` for a degenerate or self-crossing outline and `OcrLimitException` for one far outside the pixel limits.
- **Reading.** `OcrEngine.OcrDocument` / `image.OcrDocument()` (and `OcrDocumentAsync`) read the straightened picture as any page and carry every box back: a word's `Box` is the upright box of its projected corners and its `Quad` holds the corners themselves, so tilted text keeps its shape. `OcrDocumentResult` has the `Quad`, the `Rectified` picture, the `Page` in pixels of the original image, `Diagnostics` and `Text`. With no outline the whole image is read as it is, with `OCR508`.
- **In `ReadTemplate`.** With `OcrOptions.Rectification` at its default `Auto`, `ReadTemplate` looks for an outline that is confident (0.6) and leaves a margin (under 90 % of the image). If there is one, the image is also read as it is and both reads are scored by their anchors: the straightened document is kept only when it fits a template better than the image as it is (by at least 0.02), so a wrong outline on a document that already fills the picture costs nothing (`OCR507` says the image was read as it is). Otherwise the template is matched and read on the straightened document (`OcrTemplateResult.Document` holds the outline, `Alignment` maps template coordinates to straightened-document pixels, `Fields` and `Page` are in pixels of the original image, `OCR506` notes it). If no template matches the straightened document, the image is read as it is, as before, with `OCR507`. With no confident outline nothing changes and nothing is noted. `Rectification = OcrDocumentRectification.Off` never looks. `Ocr` and `OcrRegions` never look for an outline.
- **Limits.** The search works on the pixels already decoded, under the image limits; the outline of a photo with no document is null, and an outline that fills the picture is not used by a template read. A sheet whose edge is nearly the colour of the table (white paper on a pale table), a card whose edge is hidden by a hand, or a picture of a document seen almost edge-on is often not found: pass the corners with `OcrDocuments.Quad` when you know them. Curved pages are not flattened.

Not included: learned field locations (that is `Extract<T>`) and dewarping of curved pages.
