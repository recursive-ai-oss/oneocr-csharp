# Reading device displays

Seven-segment, LCD, LED and dot-matrix readouts (meters, thermometers, scales, clocks, glucose and blood-pressure monitors, panels) in a photo are read as ordinary lines and words. There is no extra call: `Ocr`, `ToText`, `OcrRegions` and `OcrDocument` read a photo of a device the way they read a page.

```csharp
var page = Image.Load("meter.jpg").Ocr();
foreach (var region in page.Regions.Where(r => r.Role == OcrRegionRole.Display))
    Console.WriteLine(region.Box);
string text = page.Text;                   // "36.0 12:00" and so on, in reading order
```

## What you get

- Each readout is a line with words, boxes (in pixels of the input image) and calibrated confidences, like any other line.
- The regions that hold readouts have the role `OcrRegionRole.Display`; in page JSON the role is `"display"`.
- Decimal points, minus signs and colons are kept as shown.
- Printed labels around the display are read as usual.

## The models

Three small optional files do the work: a window finder (looks over the whole photo for displays), a refiner (finds the readout lines inside a window) and a display recognizer (reads them). `RecursiveAI.OneOcr.Models` embeds them when they are present at pack time, and `OcrEngine.LoadBundled()` and `OneOcr.Configure()` use them when they are there. Together they are about 7 MB.

- Without the files an engine behaves as in 1.5: a photo of a device reads as ordinary text and nothing else changes.
- `OcrOptions.RefineDisplays` (default true) turns the display reading off for a call. The finder, refiner and recognizer can also be attached by hand with `WithDisplayWindowFinder`, `WithDisplayRefiner` and `WithDisplayRecognizer`.
- A page is first read as ordinary text. When that reading looks like a document (20 confidently read words, 40 words of any confidence, or 15 confident words of which a fifth hold digits), it is the result and the display stages never run, so document pages and photographed receipts are read exactly as before, byte for byte. A page that reads poorly to begin with goes on to the display stages. Even then the display reading stands only when a line inside a display region holds a number read with some confidence (a word with a digit, raw confidence 0.3 or more); otherwise the page keeps its ordinary reading, so a short list, a notice or a picture with no display on it is read as before. A display that shows only letters ("OFF") is read as ordinary text too.

## Cost

- A document page costs nothing beyond a count over its words.
- A photo with a display takes longer than a page: it is read as ordinary text first, then the window finder and the refiner each read it, and big windows are read again in four tiles. See the changelog for measured times.
- With the three models installed, peak memory on document pages grows by about 20 MB.

## What to expect

On a set of 111 real photos (166 readouts, small, dim and meter displays favoured) the engine reads about 60 % of the readouts exactly right and finds the box of about 55 % of them. It finds fewer readouts than the best detectors on cluttered scenes: a small secondary readout on a device that sits among other objects is the typical miss. Photos where the display fills a good part of the frame do much better. Readings stay local: nothing is sent anywhere.

Tips: a straight-on, well-lit photo with the display filling a third or more of the frame reads best; if a value matters, check the confidence of its words.
