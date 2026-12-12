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

- **What a region is.** An `OcrReadRegion` is an upright rectangle (`new OcrReadRegion(OcrBox)`) or a parallelogram (`new OcrReadRegion(OcrQuad)`: corner 0 top-left, 1 top-right, 3 bottom-left; corner 2 is not used and no perspective is corrected), in pixels of the image. It carries an optional `Name` and hints: `SingleLine`, `Languages`, `ReadDisplays`, `Margin`, `DropSpecks`.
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
- **Fields** are read through the region API with `DropSpecks` on, a blank margin of half the field's height (`margin`), and the field's `singleLine`, `languages` and `readDisplays`. A field set `singleLine` returns its words in order across the field, whatever line breaks the page reader chose.
- **Limits.** Template files and sets are bounded by `OcrLimits.MaxTemplateJsonBytes`, `MaxTemplatesPerSet`, `MaxTemplateFields`, `MaxTemplateAnchors` and `MaxTemplateTextLength`, checked before anything is built. The reader is safe code over `System.Text.Json` and has a fuzz target (`template`).

Not included: learned field locations (that is `Extract<T>`) and perspective correction beyond the similarity the anchors give.
