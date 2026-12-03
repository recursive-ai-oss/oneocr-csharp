# RecursiveAI.OneOcr.Models.&lt;Family&gt;

Recognizer weights for one script family of [RecursiveAI.OneOcr](https://www.nuget.org/packages/RecursiveAI.OneOcr), for example CJK, Arabic, Hebrew or Indic. Install the families you read; `OcrEngine.LoadBundled()` and `OneOcr.Configure()` find them in `oneocr-models/` beside the application and add them to the engine. A page whose script has no installed recognizer reads the rest and carries a diagnostic naming the script.

The package holds no code. Its files are copied on build and publish, NativeAOT included; the engine checks each against the hash file shipped with it.
