# RecursiveAI.OneOcr.Models.Arabic

Recognizer for Arabic, Persian and Urdu text, which runs right to left, for [RecursiveAI.OneOcr](https://www.nuget.org/packages/RecursiveAI.OneOcr) (Arabic, Persian and Urdu). Install it beside RecursiveAI.OneOcr and the engine reads those scripts: `OcrEngine.LoadBundled()` and `OneOcr.Configure()` find the model file in `oneocr-models/` beside the application and add it to the engine.. Text comes back in logical order, with `OcrWord.Script` set on each word.

Without this package, a line in these scripts is left unread and the page carries diagnostic `OCR114` (`OCR115` for vertical text) naming the script.

The package holds no code. Its files are copied on build and publish, NativeAOT included; the engine checks each against the hash file shipped with it.
