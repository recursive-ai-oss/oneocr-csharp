using System.Text;
using OneImage;
using OneOcr.Decoding;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Layout;
using OneOcr.Model;
using OneOcr.Models;
using OneOcr.Recognition;
using OneOcr.Scripts;

namespace OneOcr;

/// <summary>
/// Reads text from images with a loaded recognition model. Immutable and thread-safe; create one and share it.
/// Output is bit-identical on every supported CPU path and at every degree of parallelism.
/// </summary>
public sealed partial class OcrEngine
{
    private readonly LineRecognizer _recognizer;
    private readonly OcrLimits _limits;
    private readonly BufferPool<Gray8> _pixels;
    private readonly BufferPool<byte> _masks;
    private readonly ResizerPool _resizers;
    private readonly DecodeOptions _decoding;
    private readonly IOrientationDetector _orientation;
    private readonly IPageDetector? _detector;
    private readonly bool _confirmTurns;
    private readonly OcrOptions _options;
    private readonly IReadOnlyList<LineRecognizer> _extras;

    /// <summary>The recognizers added to the first one (for tests).</summary>
    internal IReadOnlyList<LineRecognizer> ExtraRecognizers => _extras;
    private readonly IScriptIdentifier? _identifier;

    private static OcrEngine? s_default;

    // The clean-up of stray marks: made by an engine with the display stages, or by the ordinary reading of BuildPage while it asks whether the clean-up acted (see SpeckTally).
    private SpeckTally? _specks;

    // A first look at the display stages, made by the ordinary reading of a few-word picture just before its angle search (see EarlyDisplayMode).
    private EarlyDisplay? _early;

    // Whether a small, badly read picture is tried in the other quarter turns (see PageAngleSearch.TurnTrigger). Off in the engine of the display pass, which the ordinary pass has already covered.
    private bool _textTurns = true;

    // Set when the quarter-turn search of a small picture turned it: the picture is then a text picture, read upright, and the display stages leave it alone.
    private bool _textTurned;

    // The detector the early look reads with: the display detector sharing this reading's memo.
    private IPageDetector? _earlyDetector;

    /// <summary>A picture of more pixels than this is read by the display stages at a reduced size (0 reads at the picture's own size; the default is 4 million pixels); the boxes are mapped back to the picture's pixels.</summary>
    internal static long DisplayPassPixelCap = 4_000_000;

    /// <summary>Whether the display stages' angle search also tries tilted angles when the ordinary reading of the picture has already searched them (false, the default: it tries the quarter turns only, which the ordinary reading does not).</summary>
    internal static bool DisplayTiltSearch;

    /// <summary>
    /// Whether the display pass reads only quarter turns. Tilts are skipped when the ordinary reading searched angles and found none: the display pass would repeat that
    /// work. A picture that needed a tilt (a skewed small text picture) gets the full search, or the display stages would read its text as a readout.
    /// </summary>
    internal static bool SkipDisplayTilts(bool ordinarySearched, bool ordinaryFoundTilt) => ordinarySearched && !ordinaryFoundTilt && !DisplayTiltSearch;

    // Set on the engine of the display stages: the reduced size to read at (0: none), and whether the tilted angles were already searched by the ordinary reading.
    private long _pixelCap;
    private bool _skipTilts;
    private bool _searched;
    // Whether that search turned the picture to a tilted angle (not a quarter turn): a picture that needed one is read by the display stages with the tilts searched again, or a skewed page of text reads as a display.
    private bool _tiltFound;

    private sealed class EarlyDisplay(Func<OcrPage, Func<OcrPage?>, bool> decide)
    {
        /// <summary>Decides on the first reading; <c>look</c> reads the same prepared picture with the display stages.</summary>
        public bool Decide(OcrPage first, Func<OcrPage?> look) => decide(first, look);

        public bool Settled { get; set; }

        /// <summary>Set when the look found a display that is the subject of the picture, confident or not: the picture is then not also tried as a turned text picture.</summary>
        public bool SubjectSeen { get; set; }

        public OcrPage? Taken { get; set; }

        /// <summary>The first ordinary reading of the picture when the look settled it: the printed legends of the display are taken from it (see DisplayFallback.AddLegends).</summary>
        public OcrPage? First { get; set; }
    }

    /// <summary>
    /// 0: off. 1: a picture whose first ordinary reading is weak and holds few words (at most <see cref="EarlyMaxWords"/>) is first read with the display stages at its prepared angle only;
    /// when that reading is a display subject holding a readout of at least <see cref="EarlyMinScore"/>, it is the page and neither reading goes on to its angle search.
    /// Any other picture is read as it is without this.
    /// </summary>
    internal static int EarlyDisplayMode = 1;

    /// <summary>See <see cref="EarlyDisplayMode"/>: the most words the first ordinary reading may hold.</summary>
    internal static int EarlyMaxWords = 12;

    /// <summary>See <see cref="EarlyDisplayMode"/>: the least score of the confidently read readouts (PageAngleSearch.DisplayScore) that settles the reading.</summary>
    internal static double EarlyMinScore = 2.0;

    /// <summary>See <see cref="EarlyDisplayMode"/>: the least calibrated confidence every counted readout word needs. A reading that holds a doubtful word is left to the angle search, which may read it better turned.</summary>
    internal static float EarlyMinConfidence = 0.6f;

    /// <summary>True (default): when the early look settles a picture, the ordinary reading its printed legends come from goes through the angle search first.</summary>
    internal static bool EarlyLegendSearch = true;

    private SpeckTally? Specks => _specks ?? (_detector is DisplayRefiningDetector ? SpeckTally.Always : null);

    private OcrEngine(
        LineRecognizer recognizer, OcrLimits limits, BufferPool<Gray8> pixels, BufferPool<byte> masks, ResizerPool resizers, DecodeOptions decoding,
        IPageDetector? detector, bool confirmTurns, OcrOptions options, IReadOnlyList<LineRecognizer> extras, IScriptIdentifier? identifier)
    {
        _extras = extras;
        _identifier = identifier;
        _options = options;
        _detector = detector;
        _confirmTurns = confirmTurns;
        _resizers = resizers;
        _masks = masks;
        _recognizer = recognizer;
        _limits = limits;
        _pixels = pixels;
        _decoding = decoding;
        _orientation = new ClassicalOrientation(recognizer, pixels, masks, resizers, limits, ReadsVertical(extras), extras);
    }

    internal IOrientationDetector OrientationDetector => _orientation;

    // Whether any of the recognizers reads a script that may be set vertically.
    private static bool ReadsVertical(IReadOnlyList<LineRecognizer> recognizers)
    {
        foreach (LineRecognizer r in recognizers)
        {
            foreach (string code in r.Scripts)
            {
                if (ScriptCodes.CanBeVertical(code))
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>The bounds this engine enforces.</summary>
    public OcrLimits Limits => _limits;

    /// <summary>Whether this engine finds lines, regions and the page's orientation with a page detector (see <see cref="WithDetector(string, OcrLimits?)"/>).</summary>
    public bool HasDetector => _detector is not null;

    /// <summary>The instruction-set path this engine's kernels run on. The text, boxes and confidences are the same on every path; only the speed differs.</summary>
    public OcrKernelPath KernelPath => (OcrKernelPath)(int)_recognizer.UsedPath;

    /// <summary>
    /// A note for the user when the engine runs the slow scalar path on a CPU that supports AVX2 and FMA, otherwise null. The usual cause is a
    /// NativeAOT app published below <c>x86-64-v3</c>; the text says how to fix it. Fixed for the life of the process, never throws, and kept out
    /// of <see cref="OcrPage.Diagnostics"/> so that a page's JSON does not depend on the path.
    /// </summary>
    public string? PerformanceNotice => Dispatch.SlowPathNotice(_recognizer.UsedPath);

    /// <summary>
    /// The ISO 15924 codes of the scripts this engine can read: those its first recognizer declares (<c>Latn</c>, <c>Grek</c> and <c>Cyrl</c> for the
    /// bundled one) and those of every recognizer added with <see cref="WithRecognizer(ModelContainer)"/>, without repeats, in that order.
    /// </summary>
    public IReadOnlyList<string> Scripts
    {
        get
        {
            var codes = new List<string>(_recognizer.Scripts);
            foreach (LineRecognizer extra in _extras)
            {
                foreach (string code in extra.Scripts)
                {
                    if (!codes.Contains(code))
                    {
                        codes.Add(code);
                    }
                }
            }

            return codes;
        }
    }

    /// <summary>
    /// An engine that shares this one's models and also reads the scripts of <paramref name="container"/>, a recognizer (architecture <c>crnn-v0</c>) whose
    /// manifest names its scripts in a <c>scripts</c> member. Page methods send each line to the recognizer that reads it: with the call's
    /// <see cref="OcrOptions.Languages"/> when it has them, with the engine's <see cref="IScriptIdentifier"/> when it has one, and otherwise
    /// to whichever of the allowed recognizers reads the line with the highest calibrated confidence (the first one added wins a tie). The
    /// engine's own recognizer comes first; a line it already reads with confidence 0.95 or more is not offered to the others. Right-to-left
    /// lines come out in logical order, and recognizers for scripts written without spaces cut words at ink gaps wider than 0.6 em.
    /// A recognizer that declares Latin letters among its scripts is treated like the bundled one, including its word joins and noise rules.
    /// Beam decoding (<see cref="WithDecoding"/>) and <see cref="LineRecognizer"/>-level calls use the first recognizer only.
    /// Adding a recognizer for scripts beyond Latin, Greek and Cyrillic also gives the engine the script identifier that ships in the models package (when this
    /// engine has none yet), so that pages are voted Latin or not before any line goes to another recognizer; call <see cref="WithScriptIdentifier"/> with
    /// null afterwards to read every line with every allowed recognizer instead.
    /// </summary>
    /// <param name="container">The recognizer model.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="container"/> is null.</exception>
    /// <exception cref="OcrModelException">The container is not a <c>crnn-v0</c> recognizer or its shapes are inconsistent.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithRecognizer(ModelContainer container)
    {
        ArgumentNullException.ThrowIfNull(container);
        var extra = new LineRecognizer(CrnnModel.FromContainer(container, _limits), _limits, _recognizer.UsedPath, _recognizer.ScratchPool);
        return new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, [.. _extras, extra], _identifier ?? (extra.IsLatinFamily ? null : BundledIdentifier.Get()));
    }

    /// <summary>Like <see cref="WithRecognizer(ModelContainer)"/> with the model read from a file.</summary>
    /// <param name="modelPath">A model container file.</param>
    /// <param name="limits">Bounds to enforce when reading the file; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="modelPath"/> is null.</exception>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithRecognizer(string modelPath, OcrLimits? limits = null) => WithRecognizer(ModelContainer.Load(modelPath, limits ?? _limits));

    /// <summary>Like <see cref="WithRecognizer(ModelContainer)"/> with the model read from a stream, at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes.</summary>
    /// <param name="model">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce when reading; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> is null.</exception>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithRecognizer(Stream model, OcrLimits? limits = null) => WithRecognizer(ModelContainer.Load(model, limits ?? _limits));

    /// <summary>The script identifier this engine asks, or null when it has none.</summary>
    public IScriptIdentifier? ScriptIdentifier => _identifier;

    /// <summary>
    /// An engine that shares this one's models and asks <paramref name="identifier"/> which script each line is in, so that the line is read by the one
    /// recognizer that reads that script instead of by every allowed recognizer. A line whose script no allowed recognizer reads is left unread
    /// with a warning (<see cref="OcrDiagnosticCodes.ScriptNotInstalled"/>).
    /// </summary>
    /// <param name="identifier">The identifier, or null to read lines with every allowed recognizer and keep the most confident reading.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    public OcrEngine WithScriptIdentifier(IScriptIdentifier? identifier) =>
        new(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, _extras, identifier);

    /// <summary>The decoding this engine uses unless a call passes its own. Greedy unless <see cref="WithDecoding"/> changed it.</summary>
    public DecodeOptions Decoding => _decoding;

    /// <summary>An engine that shares this one's loaded model but decodes with <paramref name="decoding"/> by default.</summary>
    /// <param name="decoding">The decoding to use when a call does not pass one.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="decoding"/> is null.</exception>
    /// <exception cref="ArgumentException">A decoding setting is out of range.</exception>
    /// <exception cref="OcrLimitException">The beam is wider than <see cref="OcrLimits.MaxBeamWidth"/>.</exception>
    public OcrEngine WithDecoding(DecodeOptions decoding)
    {
        ArgumentNullException.ThrowIfNull(decoding);
        decoding.Validate(_limits);
        return new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, decoding, _detector, _confirmTurns, _options, _extras, _identifier);
    }

    /// <summary>
    /// An engine that shares this one's recognizer and finds text lines, layout regions and the page's orientation with a page detector
    /// model (architecture <c>dbnet-lite-v0</c> or <c>dbnet-lite-v1</c>) instead of the built-in classical line finding. Page methods (<see cref="Ocr(Image, OcrOptions?, CancellationToken)"/>,
    /// <see cref="ToText(Image, OcrOptions?, CancellationToken)"/>) use it: lines come from the detector, regions fill
    /// <see cref="OcrPage.Regions"/> and set header and footer blocks, and a page the detector is sure is rotated by 90, 180 or 270
    /// degrees is turned upright first (a diagnostic says so; positions stay in the image as given and rotated elements carry a quad). Layout classes the model was not
    /// trained on (<c>form_field</c> and <c>checkbox</c> unless the model's <c>layout_trained</c> lists them) are never reported.
    /// </summary>
    /// <param name="detectorModelPath">A model container with architecture <c>dbnet-lite-v0</c> or <c>dbnet-lite-v1</c>.</param>
    /// <param name="limits">Bounds to enforce when reading the file; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="detectorModelPath"/> is null.</exception>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDetector(string detectorModelPath, OcrLimits? limits = null) =>
        WithDetector(ModelContainer.Load(detectorModelPath, limits ?? _limits), Dispatch.Best);

    /// <summary>Like <see cref="WithDetector(string, OcrLimits?)"/> with the model read from a stream, at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes.</summary>
    /// <param name="detectorModel">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce when reading; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="detectorModel"/> is null.</exception>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDetector(Stream detectorModel, OcrLimits? limits = null) =>
        WithDetector(ModelContainer.Load(detectorModel, limits ?? _limits), Dispatch.Best);

    /// <summary>Whether this engine has a word model that helps decide where the spaces of a line go (see <see cref="WithWordModel"/>).</summary>
    public bool HasWordModel => _recognizer.HasWordModel;

    /// <summary>
    /// An engine that shares this one's models and uses <paramref name="model"/>, a character language model, to decide whether the
    /// network's space between two letters is real: when the empty stretch there is narrow and the letters read much more like one
    /// word than like two ("immedi ately"), the space is taken out. Only page methods with <see cref="OcrOptions.FixWordSpacing"/> use it, and
    /// only spaces change. <see cref="LoadBundled"/> sets the model that ships with the models package; <see langword="null"/> removes it.
    /// </summary>
    /// <param name="model">The model, for example from <see cref="CharLanguageModel.Load(string, OcrLimits?)"/>, or null for none.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    public OcrEngine WithWordModel(CharLanguageModel? model) =>
        new(_recognizer.WithWordModel(model is null ? null : new WordPlausibility(model)), _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, _extras, _identifier);

    /// <summary>Whether this engine has word frequencies that take back spaces the network put inside words (see <see cref="WithWordFrequencies"/>).</summary>
    public bool HasWordFrequencies => _recognizer.HasWordFrequencies;

    /// <summary>
    /// An engine that shares this one's models and uses <paramref name="frequencies"/> to take back a space the network put inside a
    /// word: when the empty stretch there is narrow and the joined letters are a word far more common than the two pieces together
    /// ("condition" "ally"), the space is taken out. Only page methods with <see cref="OcrOptions.FixWordSpacing"/> use it, only
    /// spaces change, and numbers, codes and words with capitals inside are never judged. <see cref="LoadBundled"/> sets the table that ships with
    /// the models package; <see langword="null"/> removes it.
    /// </summary>
    /// <param name="frequencies">The table, for example from <see cref="WordFrequencyModel.Load(string, OcrLimits?)"/>, or null for none.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    public OcrEngine WithWordFrequencies(WordFrequencyModel? frequencies) =>
        new(_recognizer.WithWordFrequencies(frequencies), _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, _extras, _identifier);

    /// <summary>An engine that shares this one's recognizer and has no page detector: lines come from the built-in classical finder.</summary>
    /// <returns>The new engine; this one is unchanged.</returns>
    public OcrEngine WithoutDetector() => new(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, null, true, _options, _extras, _identifier);

    internal OcrEngine WithDetector(ModelContainer container, KernelPath path) =>
        WithDetector(new PageDetector(DbNetModel.FromContainer(container, _limits), _limits, path, _recognizer.ScratchPool));

    // confirmTurns: whether a quarter turn the detector's head asks for is checked by the classical decision before it is acted on.
    internal OcrEngine WithDetector(IPageDetector detector, bool confirmTurns = true) =>
        new(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _detector is DisplayRefiningDetector r ? r.WithInner(detector) : detector, confirmTurns, _options, _extras, _identifier);

    /// <summary>Whether this engine has a display refiner (see <see cref="WithDisplayRefiner(string, OcrLimits?)"/>).</summary>
    public bool HasDisplayRefiner => _detector is DisplayRefiningDetector;

    /// <summary>
    /// An engine that shares this one's models and, after the page detector, reads every window that may be a device display with a second
    /// detector trained on display windows alone. A window is a <c>display</c> region of the page detector or a cluster of short lines it found; the crop
    /// (the window and 15% on each side, scaled to 512 pixels on its long side) is detected again and the second detector's lines replace the page detector's inside the window.
    /// Pages with no such window cost nothing extra. <see cref="OcrOptions.RefineDisplays"/> turns it off per call. The engine needs a page detector
    /// (<see cref="WithDetector(string, OcrLimits?)"/>) first.
    /// </summary>
    /// <param name="refinerModelPath">Path of a detector model container made for display windows.</param>
    /// <param name="limits">Bounds to enforce when reading the file; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="refinerModelPath"/> is null.</exception>
    /// <exception cref="InvalidOperationException">The engine has no page detector.</exception>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayRefiner(string refinerModelPath, OcrLimits? limits = null) =>
        WithDisplayRefiner(ModelContainer.Load(refinerModelPath, limits ?? _limits), Dispatch.Best);

    /// <summary>Like <see cref="WithDisplayRefiner(string, OcrLimits?)"/> with the model read from a stream, at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes.</summary>
    /// <param name="refinerModel">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce when reading; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="refinerModel"/> is null.</exception>
    /// <exception cref="InvalidOperationException">The engine has no page detector.</exception>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayRefiner(Stream refinerModel, OcrLimits? limits = null) =>
        WithDisplayRefiner(ModelContainer.Load(refinerModel, limits ?? _limits), Dispatch.Best);

    internal OcrEngine WithDisplayRefiner(ModelContainer container, KernelPath path)
    {
        if (_detector is null)
        {
            throw new InvalidOperationException("A display refiner needs a page detector: call WithDetector first.");
        }

        IPageDetector inner = _detector is DisplayRefiningDetector r ? r.Inner : _detector;
        var refiner = new PageDetector(DbNetModel.FromContainer(container, _limits), _limits, path, _recognizer.ScratchPool, DisplayRefiningDetector.CropLongSide) { PostprocessAdjust = DisplayRefiningDetector.RefinerAdjust };
        IPageDetector? finder = _detector is DisplayRefiningDetector previous ? previous.Finder : null;
        return new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, new DisplayRefiningDetector(inner, refiner, finder: finder), _confirmTurns, _options, _extras, _identifier);
    }

    /// <summary>Whether this engine has a display window finder (see <see cref="WithDisplayWindowFinder(string, OcrLimits?)"/>).</summary>
    public bool HasDisplayWindowFinder => _detector is DisplayRefiningDetector { Finder: not null };

    /// <summary>
    /// An engine that shares this one's models and, on pages that may be photos of a device, first reads the whole picture once with a small detector trained to find display
    /// windows. The windows it proposes are then read by the display refiner (<see cref="WithDisplayRefiner(string, OcrLimits?)"/>), which replaces the tile scan the refiner
    /// otherwise runs over such pages. Pages that are plainly documents never reach it. The engine needs a display refiner first.
    /// </summary>
    /// <param name="finderModelPath">Path of a detector model container made to find display windows in whole photographs.</param>
    /// <param name="limits">Bounds to enforce when reading the file; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="finderModelPath"/> is null.</exception>
    /// <exception cref="InvalidOperationException">The engine has no display refiner.</exception>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayWindowFinder(string finderModelPath, OcrLimits? limits = null) =>
        WithDisplayWindowFinder(ModelContainer.Load(finderModelPath, limits ?? _limits), Dispatch.Best);

    /// <summary>Like <see cref="WithDisplayWindowFinder(string, OcrLimits?)"/> with the model read from a stream, at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes.</summary>
    /// <param name="finderModel">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce when reading; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="finderModel"/> is null.</exception>
    /// <exception cref="InvalidOperationException">The engine has no display refiner.</exception>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayWindowFinder(Stream finderModel, OcrLimits? limits = null) =>
        WithDisplayWindowFinder(ModelContainer.Load(finderModel, limits ?? _limits), Dispatch.Best);

    internal OcrEngine WithDisplayWindowFinder(ModelContainer container, KernelPath path)
    {
        if (_detector is not DisplayRefiningDetector r)
        {
            throw new InvalidOperationException("A display window finder needs a display refiner: call WithDisplayRefiner first.");
        }

        var finder = new PageDetector(DbNetModel.FromContainer(container, _limits), _limits, path, _recognizer.ScratchPool, DisplayRefiningDetector.FinderLongSide) { PostprocessAdjust = DisplayRefiningDetector.FinderAdjust };
        return new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, r.WithFinder(finder), _confirmTurns, _options, _extras, _identifier);
    }

    /// <summary>Whether this engine has a display recognizer (see <see cref="WithDisplayRecognizer(string, OcrLimits?)"/>).</summary>
    public bool HasDisplayRecognizer => _recognizer.Display is not null;

    /// <summary>
    /// An engine that shares this one's models and reads the lines inside device-display regions (the page detector's <c>display</c> class and the lines the display refiner finds)
    /// with a second recognizer made for seven-segment and similar readouts, in place of the first one. Lines elsewhere on the page are read as before, so a page without a display is
    /// read exactly as it is without this recognizer. The recognizer has its own charset, input height and confidence curves.
    /// </summary>
    /// <param name="modelPath">Path of a recognizer model container (<c>crnn-v0</c> layer types) trained on displays.</param>
    /// <param name="limits">Bounds to enforce when reading the file; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="modelPath"/> is null.</exception>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayRecognizer(string modelPath, OcrLimits? limits = null) =>
        WithDisplayRecognizer(ModelContainer.Load(modelPath, limits ?? _limits));

    /// <summary>Like <see cref="WithDisplayRecognizer(string, OcrLimits?)"/> with the model read from a stream, at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes.</summary>
    /// <param name="model">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce when reading; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> is null.</exception>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public OcrEngine WithDisplayRecognizer(Stream model, OcrLimits? limits = null) =>
        WithDisplayRecognizer(ModelContainer.Load(model, limits ?? _limits));

    internal OcrEngine WithDisplayRecognizer(ModelContainer container)
    {
        ArgumentNullException.ThrowIfNull(container);
        var display = new LineRecognizer(CrnnModel.FromContainer(container, _limits), _limits, _recognizer.UsedPath, _recognizer.ScratchPool);
        return new OcrEngine(_recognizer.WithDisplay(display), _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, _extras, _identifier);
    }

    internal OcrEngine WithoutDisplayRefiner() =>
        _detector is DisplayRefiningDetector r ? new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, r.Inner, _confirmTurns, _options, _extras, _identifier) : this;

    // The engine a call with these options runs on: without the display refiner when the call turns it off.
    private OcrEngine For(OcrOptions options) =>
        !options.RefineDisplays && _detector is DisplayRefiningDetector r
            ? new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, r.Inner, _confirmTurns, _options, _extras, _identifier)
            : this;

    /// <summary>The engine set by <see cref="ConfigureDefault()"/>, used by the extension methods that take no engine.</summary>
    /// <exception cref="InvalidOperationException">No default engine has been configured.</exception>
    public static OcrEngine Default =>
        Volatile.Read(ref s_default) ?? throw new InvalidOperationException(
            "No default OCR engine is configured. Call OcrEngine.ConfigureDefault() (the bundled models) or OcrEngine.ConfigureDefault(OcrEngine.Load(modelPath)) once at startup, or pass an engine explicitly.");

    /// <summary>Sets <see cref="Default"/>. May be called once per process.</summary>
    /// <param name="engine">The engine to use by default.</param>
    /// <exception cref="ArgumentNullException"><paramref name="engine"/> is null.</exception>
    /// <exception cref="InvalidOperationException">A default engine was already configured.</exception>
    public static void ConfigureDefault(OcrEngine engine)
    {
        ArgumentNullException.ThrowIfNull(engine);
        if (Interlocked.CompareExchange(ref s_default, engine, null) is not null)
        {
            throw new InvalidOperationException("OcrEngine.Default is already configured.");
        }
    }

    /// <summary>Loads the models that ship in the models package (see <see cref="LoadBundled"/>) and sets them as <see cref="Default"/>. May be called once per process.</summary>
    /// <exception cref="OcrModelException">The package carries no weights, or they do not match their pin.</exception>
    /// <exception cref="InvalidOperationException">A default engine was already configured.</exception>
    public static void ConfigureDefault() => ConfigureDefault(LoadBundled());

    /// <summary>Loads a recognizer file (with the bundled page models, see <see cref="Load(string, OcrLimits?, bool)"/>) and sets it as <see cref="Default"/>. May be called once per process.</summary>
    /// <param name="modelPath">A model container file.</param>
    /// <exception cref="OcrModelException">The model is malformed.</exception>
    /// <exception cref="InvalidOperationException">A default engine was already configured.</exception>
    public static void ConfigureDefault(string modelPath) => ConfigureDefault(Load(modelPath));

    /// <summary>
    /// Loads a recognition model from a container file. The page models that ship with the models package (page detector, word model and
    /// word frequencies, when this build carries them) are attached, so a recognizer you tuned from the shipped one reads pages the way
    /// the shipped one does.
    /// </summary>
    /// <param name="modelPath">A model container (architecture <c>crnn-v0</c>).</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <param name="withBundledModels">False to get the recognizer alone: lines then come from the built-in classical finder and no word model is used.</param>
    /// <returns>The engine.</returns>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture, or a bundled model does not match its pin.</exception>
    /// <exception cref="OcrLimitException">The model exceeds <paramref name="limits"/>.</exception>
    public static OcrEngine Load(string modelPath, OcrLimits? limits = null, bool withBundledModels = true)
    {
        OcrEngine engine = Create(ModelContainer.Load(modelPath, limits), limits, Dispatch.Best);
        return withBundledModels ? AttachBundled(engine, limits) : engine;
    }

    /// <summary>Loads a recognition model from a stream, reading at most <see cref="OcrLimits.MaxModelFileBytes"/> bytes. Attaches the bundled page models like <see cref="Load(string, OcrLimits?, bool)"/>.</summary>
    /// <param name="model">A stream positioned at the start of a model container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <param name="withBundledModels">False to get the recognizer alone.</param>
    /// <returns>The engine.</returns>
    /// <exception cref="OcrModelException">The data is malformed or describes another architecture, or a bundled model does not match its pin.</exception>
    /// <exception cref="OcrLimitException">The model exceeds <paramref name="limits"/>.</exception>
    public static OcrEngine Load(Stream model, OcrLimits? limits = null, bool withBundledModels = true)
    {
        OcrEngine engine = Create(ModelContainer.Load(model, limits), limits, Dispatch.Best);
        return withBundledModels ? AttachBundled(engine, limits) : engine;
    }

    /// <summary>Loads the recognizer, the word model and the page detector that ship in the models package (pinned by SHA-256; checked on every load). A build of the package without the detector file reads pages with the built-in line finder.</summary>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The engine.</returns>
    /// <exception cref="OcrModelException">The package was built without its weights, or the embedded file does not match its pin.</exception>
    /// <exception cref="OcrLimitException">The model exceeds <paramref name="limits"/>.</exception>
    public static OcrEngine LoadBundled(OcrLimits? limits = null)
    {
        if (!BundledModels.TryReadRecognizer(out byte[] data, out string? problem))
        {
            throw new OcrModelException(problem!);
        }

        OcrEngine engine = AttachBundled(Create(ModelContainer.Parse(data, limits), limits, Dispatch.Best), limits);
        return engine.WithInstalledRecognizers(null, limits);
    }

    /// <summary>
    /// Adds the recognizers that model packages for other scripts installed in <c>oneocr-models/</c> beside the application (or in
    /// <paramref name="directory"/>). <see cref="LoadBundled"/> does this itself. Each model file must come with a <c>.sha256</c> file holding its hash.
    /// A missing directory adds nothing.
    /// </summary>
    /// <param name="directory">The directory to read; the application's <c>oneocr-models</c> directory when null.</param>
    /// <param name="limits">Bounds to enforce when reading the files; this engine's own limits when null.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="OcrModelException">A file has no hash file, does not match it, or is not a valid recognizer.</exception>
    /// <exception cref="OcrLimitException">A model exceeds the limits.</exception>
    public OcrEngine WithInstalledRecognizers(string? directory = null, OcrLimits? limits = null)
    {
        OcrEngine engine = this;
        OcrLimits use = limits ?? _limits;
        bool added = false;
        foreach ((ModelContainer container, Func<ModelContainer> reload) in InstalledFamilies.ReadLazy(directory, use))
        {
            // The weights of an installed family are read again, and checked against the same hash, when a page first needs it.
            var extra = new LineRecognizer(CrnnModel.FromContainer(container, use), use, engine._recognizer.UsedPath, engine._recognizer.ScratchPool, () => CrnnModel.FromContainer(reload(), use));
            engine = new OcrEngine(engine._recognizer, engine._limits, engine._pixels, engine._masks, engine._resizers, engine._decoding, engine._detector, engine._confirmTurns, engine._options, [.. engine._extras, extra], engine._identifier ?? (extra.IsLatinFamily ? null : BundledIdentifier.Get()));
            added = true;
        }

        if (added)
        {
            // Checking each family's file widened its weights once; they were dropped again, and this gives the memory back now instead of
            // leaving a hundred megabytes of large arrays for a collection that may be a long time coming.
            System.Runtime.GCSettings.LargeObjectHeapCompactionMode = System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
            GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        }

        return engine;
    }

    // The character model that helps place word breaks, the word frequencies and the page detector ship next to the recognizer. A build
    // of the models package without one keeps the evidence it has (a development build reads pages with the classical line finder); a
    // file that does not match its pin is an error.
    private static OcrEngine AttachBundled(OcrEngine engine, OcrLimits? limits)
    {
        string? problem;
        if (BundledModels.HasLanguageModel)
        {
            if (!BundledModels.TryReadLanguageModel(out byte[] words, out problem))
            {
                throw new OcrModelException(problem!);
            }

            engine = engine.WithWordModel(CharLanguageModel.Parse(words, limits));
        }

        if (BundledModels.HasWordFrequencies)
        {
            if (!BundledModels.TryReadWordFrequencies(out byte[] frequencies, out problem))
            {
                throw new OcrModelException(problem!);
            }

            engine = engine.WithWordFrequencies(WordFrequencyModel.Parse(frequencies, limits));
        }

        if (!BundledModels.HasDetector)
        {
            return engine;
        }

        if (!BundledModels.TryReadDetector(out byte[] detector, out problem))
        {
            throw new OcrModelException(problem!);
        }

        engine = engine.WithDetector(ModelContainer.Parse(detector, limits), Dispatch.Best);
        if (!BundledModels.HasDisplayRefiner)
        {
            return engine;
        }

        if (!BundledModels.TryReadDisplayRefiner(out byte[] refiner, out problem))
        {
            throw new OcrModelException(problem!);
        }

        engine = engine.WithDisplayRefiner(ModelContainer.Parse(refiner, limits), Dispatch.Best);
        if (BundledModels.HasDisplayWindowFinder)
        {
            if (!BundledModels.TryReadDisplayWindowFinder(out byte[] finder, out problem))
            {
                throw new OcrModelException(problem!);
            }

            engine = engine.WithDisplayWindowFinder(ModelContainer.Parse(finder, limits), Dispatch.Best);
        }

        if (!BundledModels.HasDisplayRecognizer)
        {
            return engine;
        }

        if (!BundledModels.TryReadDisplayRecognizer(out byte[] displayRecognizer, out problem))
        {
            throw new OcrModelException(problem!);
        }

        return engine.WithDisplayRecognizer(ModelContainer.Parse(displayRecognizer, limits));
    }

    internal static OcrEngine Create(LineRecognizer recognizer, OcrLimits? limits = null)
    {
        limits ??= OcrLimits.Default;
        return new OcrEngine(
            recognizer, limits, new BufferPool<Gray8>(limits.MaxPooledBufferBytes, 1), new BufferPool<byte>(limits.MaxPooledBufferBytes, 1), new ResizerPool(), DecodeOptions.Greedy, null, true,
            new OcrOptions(), [], null);
    }

    internal OcrEngine WithRecognizer(LineRecognizer extra) =>
        new(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, _options, [.. _extras, extra], _identifier);

    internal static OcrEngine Create(ModelContainer container, OcrLimits? limits, KernelPath path)
    {
        limits ??= OcrLimits.Default;
        return new OcrEngine(
            new LineRecognizer(CrnnModel.FromContainer(container, limits), limits, path), limits,
            new BufferPool<Gray8>(limits.MaxPooledBufferBytes, 1), new BufferPool<byte>(limits.MaxPooledBufferBytes, 1), new ResizerPool(), DecodeOptions.Greedy, null, true, new OcrOptions(), [], null);
    }

    /// <summary>
    /// The options a call uses when it passes none: the engine-wide defaults. A new engine has <c>new OcrOptions()</c>; change them with
    /// <see cref="WithOptions"/>. Options passed to a call replace these as a whole (they are not merged).
    /// </summary>
    public OcrOptions Options => _options;

    /// <summary>An engine that shares this one's models and uses <paramref name="options"/> for every call that passes none.</summary>
    /// <param name="options">The engine-wide defaults for <see cref="Ocr(Image, OcrOptions?, CancellationToken)"/>, <see cref="ToText(Image, OcrOptions?, CancellationToken)"/> and their relatives.</param>
    /// <returns>The new engine; this one is unchanged.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    public OcrEngine WithOptions(OcrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        return new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _detector, _confirmTurns, options, _extras, _identifier);
    }

    /// <summary>
    /// Reads the text of a page: finds the text lines, reads each, and joins the non-empty results in reading order with <c>\n</c>
    /// (cells of a line with a tab; no blank lines between blocks, see <see cref="OcrPage.ToText()"/>). Spaces within a line come
    /// from the recognizer, checked against the line's pixels (see <see cref="OcrOptions.FixWordSpacing"/>). An image with several frames
    /// (a multi-page TIFF) is read frame by frame and the texts are joined with a blank line, one per frame.
    /// Images are converted to 8-bit grayscale first (transparency is not composited; flatten such images yourself).
    /// </summary>
    /// <param name="image">The page, or a multi-frame image.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>. Only the options that affect the text are used.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The text; empty when no text lines were found.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    /// <exception cref="OcrLimitException">The image, the number of lines, the number of frames or a line's width exceeds the limits.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged or in a format the image library does not read.</exception>
    public string ToText(Image image, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        ToText(image, _decoding, options, cancellationToken);

    /// <summary>
    /// Like <see cref="ToText(Image, OcrOptions?, CancellationToken)"/>, on a thread-pool thread: the same code runs, so the text is identical.
    /// The caller must keep <paramref name="image"/> alive until the task completes.
    /// </summary>
    /// <param name="image">The page.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The text; empty when no text lines were found.</returns>
    public Task<string> ToTextAsync(Image image, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => ToText(image, _decoding, options, cancellationToken), cancellationToken);

    /// <summary>Like <see cref="ToText(Image, DecodeOptions, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same text.</summary>
    /// <param name="image">The page.</param>
    /// <param name="decoding">How each line's network output becomes text.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The text; empty when no text lines were found.</returns>
    public Task<string> ToTextAsync(Image image, DecodeOptions decoding, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => ToText(image, decoding, options, cancellationToken), cancellationToken);

    /// <summary>
    /// Like <see cref="ToText(Image, OcrOptions?, CancellationToken)"/> with the given decoding for this call instead of the engine's.
    /// </summary>
    /// <param name="image">The page, or a multi-frame image.</param>
    /// <param name="decoding">How each line's network output becomes text.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The text; empty when no text lines were found.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> or <paramref name="decoding"/> is null.</exception>
    /// <exception cref="ArgumentException">A decoding or option setting is out of range.</exception>
    /// <exception cref="OcrLimitException">The image, the number of lines, the number of frames, a line's width or the beam search exceed the limits.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged or in a format the image library does not read.</exception>
    public string ToText(Image image, DecodeOptions decoding, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(decoding);
        decoding.Validate(_limits);
        options ??= _options;
        options.Validate();
        int frames = ImageGuard.Run(() => image.FrameCount);
        if (frames <= 1)
        {
            return ToTextOfFrame(image, decoding, options, cancellationToken);
        }

        if (frames > _limits.MaxPagesPerCall)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxPagesPerCall), _limits.MaxPagesPerCall, frames);
        }

        var texts = new string[frames];
        for (int i = 0; i < frames; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            texts[i] = ToTextOfFrame(ImageGuard.Run(() => image.Frames[i].ToImage()), decoding, options, cancellationToken);
        }

        return string.Join("\n\n", texts);
    }

    private string ToTextOfFrame(Image image, DecodeOptions decoding, OcrOptions options, CancellationToken cancellationToken)
    {
        if (decoding.Mode != CtcDecoding.Beam)
        {
            // Only the text is wanted, so words are built without their characters.
            return For(options).BuildPage(
                image, 0, options.Dpi, options.VerticalDpi, options.MaxDegreeOfParallelism, includeChars: false, options.DetectOrientation, options.Deskew, JunkFor(options), options.FixWordSpacing,
                options.FixDigitLookalikes, options.FixSeparators, options.SearchAngle, options.Languages, cancellationToken).ToText();
        }

        string[] texts = [];
        ForEachLine(
            image, options.MaxDegreeOfParallelism, count => texts = new string[count],
            (index, _, _, pixels, cropWidth) =>
                // Lines are the unit of parallelism, so each is recognized on one thread.
                texts[index] = _recognizer.Recognize(pixels, cropWidth, decoding, 1, cancellationToken).Text,
            cancellationToken, orient: options.DetectOrientation);

        var result = new StringBuilder();
        foreach (string text in texts)
        {
            if (text.Length == 0)
            {
                continue;
            }

            if (result.Length > 0)
            {
                result.Append('\n');
            }

            result.Append(text);
        }

        return result.ToString();
    }

    /// <summary>
    /// Reads a page into the page model: finds the text lines (column by column, with ruling lines left out), reads each, and
    /// puts words, lines and blocks into reading order, with tables where a block is a grid of short cells. Words are always read
    /// with greedy decoding, whatever <see cref="Decoding"/> says, because beam search keeps no alignment and the boxes come from it.
    /// Images are converted to 8-bit grayscale first (transparency is not composited; flatten such images yourself).
    /// Word boxes are the ink extent of each word; character boxes are approximate and say so. Coordinates are those of the image as
    /// given, also when the page content is turned (see <see cref="OcrPage.Orientation"/>). Output is bit-identical on every
    /// supported CPU path and at every degree of parallelism.
    /// </summary>
    /// <param name="image">The page image. It must have one frame; use <see cref="OcrPages(Image, OcrOptions?, CancellationToken)"/> for a multi-page TIFF.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines.</param>
    /// <returns>The page; with no blocks when no text was found.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range, or <paramref name="image"/> has more than one frame.</exception>
    /// <exception cref="OcrLimitException">The image, the number of lines or a line's width exceeds the limits.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged or in a format the image library does not read.</exception>
    public OcrPage Ocr(Image image, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        options ??= _options;
        options.Validate();
        RequireOneFrame(image);
        return PageOf(image, options.PageIndex, options, cancellationToken);
    }

    /// <summary>Like <see cref="Ocr(Image, OcrOptions?, CancellationToken)"/>, on a thread-pool thread: the same code runs, so the page is identical.</summary>
    /// <param name="image">The page image; keep it alive until the task completes.</param>
    /// <param name="options">Options for this call; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between lines; the task then ends as cancelled.</param>
    /// <returns>The page.</returns>
    public Task<OcrPage> OcrAsync(Image image, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => Ocr(image, options, cancellationToken), cancellationToken);

    /// <summary>
    /// Reads every frame of an image, one page each, in order: the way to read a multi-page TIFF. A single-frame image gives one page.
    /// Page <c>i</c> gets <see cref="OcrPage.Index"/> = <c>options.PageIndex + i</c>.
    /// </summary>
    /// <param name="image">The image.</param>
    /// <param name="options">Options for every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines.</param>
    /// <returns>The pages in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="image"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    /// <exception cref="OcrLimitException">The image has more frames than <see cref="OcrLimits.MaxPagesPerCall"/>, or one of the limits of a single page is exceeded.</exception>
    /// <exception cref="OcrFormatException">The image data is damaged or in a format the image library does not read.</exception>
    public IReadOnlyList<OcrPage> OcrPages(Image image, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        options ??= _options;
        options.Validate();
        int frames = ImageGuard.Run(() => image.FrameCount);
        if (frames > _limits.MaxPagesPerCall)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxPagesPerCall), _limits.MaxPagesPerCall, frames);
        }

        if (frames <= 1)
        {
            return [PageOf(image, options.PageIndex, options, cancellationToken)];
        }

        var pages = new List<OcrPage>(frames);
        for (int i = 0; i < frames; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            pages.Add(PageOf(ImageGuard.Run(() => image.Frames[i].ToImage()), checked(options.PageIndex + i), options, cancellationToken));
        }

        return options.MarkHeadersAndFooters ? Furniture.MarkAcrossPages(pages) : pages;
    }

    /// <summary>
    /// Decodes an image file under this engine's <see cref="Limits"/> and reads every frame (see <see cref="OcrPages(Image, OcrOptions?, CancellationToken)"/>).
    /// Damaged data and exceeded image limits surface as <see cref="OcrFormatException"/> and <see cref="OcrLimitException"/> with the
    /// image library's exception as the inner exception, so one <c>catch (OcrException)</c> covers untrusted images.
    /// </summary>
    /// <param name="path">The file.</param>
    /// <param name="options">Options for every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines.</param>
    /// <returns>The pages in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    /// <exception cref="OcrFormatException">The data is damaged or in a format the image library does not read.</exception>
    /// <exception cref="OcrLimitException">The image or the number of frames exceeds the limits.</exception>
    /// <exception cref="IOException">The file cannot be read.</exception>
    public IReadOnlyList<OcrPage> OcrPages(string path, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(path);
        options ??= _options;
        options.Validate();
        (double, double)? declared = null;
        if (options.Dpi is null)
        {
            using FileStream file = File.OpenRead(path);
            declared = ImageDensity.TryReadPair(ReadPrefix(file));
        }

        return OcrPages(ImageGuard.Run(() => Image.Load(path, ImageGuard.LoadOptionsFor(_limits), cancellationToken)), options.WithDeclaredDpi(declared), cancellationToken);
    }

    /// <summary>Like <see cref="OcrPages(string, OcrOptions?, CancellationToken)"/>, decoding a stream (read to its end).</summary>
    /// <param name="stream">A stream positioned at the start of the image.</param>
    /// <param name="options">Options for every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines.</param>
    /// <returns>The pages in order.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    /// <exception cref="OcrFormatException">The data is damaged or in a format the image library does not read.</exception>
    /// <exception cref="OcrLimitException">The image or the number of frames exceeds the limits.</exception>
    public IReadOnlyList<OcrPage> OcrPages(Stream stream, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        options ??= _options;
        options.Validate();
        (double, double)? declared = null;
        if (options.Dpi is null && stream.CanSeek)
        {
            long start = stream.Position;
            declared = ImageDensity.TryReadPair(ReadPrefix(stream));
            stream.Position = start;
        }

        return OcrPages(ImageGuard.Run(() => Image.Load(stream, ImageGuard.LoadOptionsFor(_limits), cancellationToken)), options.WithDeclaredDpi(declared), cancellationToken);
    }

    /// <summary>Like <see cref="OcrPages(string, OcrOptions?, CancellationToken)"/>, decoding image bytes.</summary>
    /// <param name="data">The encoded image.</param>
    /// <param name="options">Options for every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines.</param>
    /// <returns>The pages in order.</returns>
    /// <exception cref="ArgumentException"><paramref name="options"/> holds a value out of range.</exception>
    /// <exception cref="OcrFormatException">The data is damaged or in a format the image library does not read.</exception>
    /// <exception cref="OcrLimitException">The image or the number of frames exceeds the limits.</exception>
    public IReadOnlyList<OcrPage> OcrPages(ReadOnlyMemory<byte> data, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        options ??= _options;
        options.Validate();
        (double, double)? declared = options.Dpi is null ? ImageDensity.TryReadPair(data.Span) : null;
        return OcrPages(ImageGuard.Run(() => Image.Load(data, ImageGuard.LoadOptionsFor(_limits), cancellationToken)), options.WithDeclaredDpi(declared), cancellationToken);
    }

    // The start of a file, as much as the density reader looks at.
    private static ReadOnlySpan<byte> ReadPrefix(Stream stream)
    {
        int size = stream.CanSeek ? (int)Math.Clamp(stream.Length - stream.Position, 0, ImageDensity.WindowBytes) : ImageDensity.WindowBytes;
        byte[] buffer = new byte[size];
        int filled = 0, read;
        while (filled < buffer.Length && (read = stream.Read(buffer, filled, buffer.Length - filled)) > 0)
        {
            filled += read;
        }

        return buffer.AsSpan(0, filled);
    }

    /// <summary>
    /// Reads several images, one page each, in order. Page <c>i</c> gets <see cref="OcrPage.Index"/> = <c>options.PageIndex + i</c>; each page is
    /// identical to what <see cref="Ocr(Image, OcrOptions?, CancellationToken)"/> gives for that image alone with that index. The token is checked before
    /// each page and between lines. Pages are read one after another, each at the options' degree of parallelism.
    /// </summary>
    /// <param name="images">The page images; each must have one frame (use <see cref="OcrPages(Image, OcrOptions?, CancellationToken)"/> for a multi-page file).</param>
    /// <param name="options">Options applied to every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines.</param>
    /// <returns>The pages in order; empty for no images.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="images"/> or one of its images is null.</exception>
    /// <exception cref="ArgumentException">An image has more than one frame.</exception>
    /// <exception cref="OcrLimitException">There are more images than <see cref="OcrLimits.MaxPagesPerCall"/>, or one of the limits of a single page is exceeded.</exception>
    public IReadOnlyList<OcrPage> Ocr(IEnumerable<Image> images, OcrOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(images);
        options ??= _options;
        options.Validate();
        var pages = new List<OcrPage>();
        foreach (Image image in images)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (pages.Count >= _limits.MaxPagesPerCall)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxPagesPerCall), _limits.MaxPagesPerCall, pages.Count + 1L);
            }

            ArgumentNullException.ThrowIfNull(image);
            RequireOneFrame(image);
            pages.Add(PageOf(image, checked(options.PageIndex + pages.Count), options, cancellationToken));
        }

        return options.MarkHeadersAndFooters ? Furniture.MarkAcrossPages(pages) : pages;
    }

    /// <summary>Like <see cref="Ocr(IEnumerable{Image}, OcrOptions?, CancellationToken)"/>, on a thread-pool thread, with the same pages.</summary>
    /// <param name="images">The page images; keep them alive until the task completes.</param>
    /// <param name="options">Options applied to every page; null for the engine's <see cref="Options"/>.</param>
    /// <param name="cancellationToken">Cancels between pages and lines; the task then ends as cancelled.</param>
    /// <returns>The pages in order.</returns>
    public Task<IReadOnlyList<OcrPage>> OcrAsync(IEnumerable<Image> images, OcrOptions? options = null, CancellationToken cancellationToken = default) =>
        Task.Run(() => Ocr(images, options, cancellationToken), cancellationToken);

    private static void RequireOneFrame(Image image)
    {
        int frames = ImageGuard.Run(() => image.FrameCount);
        if (frames > 1)
        {
            throw new ArgumentException(
                $"The image has {frames} frames and this call reads one page. Use OcrPages to read every frame, or pass a single frame.", nameof(image));
        }
    }

    private OcrPage PageOf(Image image, int pageIndex, OcrOptions o, CancellationToken cancellationToken)
    {
        OcrPage page = For(o).BuildPage(
            image, pageIndex, o.Dpi, o.VerticalDpi, o.MaxDegreeOfParallelism, o.IncludeChars, o.DetectOrientation, o.Deskew, JunkFor(o), o.FixWordSpacing, o.FixDigitLookalikes, o.FixSeparators,
            o.SearchAngle, o.Languages, cancellationToken);
        return o.MarkHeadersAndFooters ? Furniture.MarkWithinPage(page) : page;
    }

    // The noise cleanup of one call: off with DropNoise = false, and without the accent rule when FixStrayAccents is false.
    private static JunkParameters? JunkFor(OcrOptions options)
    {
        if (!options.DropNoise)
        {
            return null;
        }

        JunkParameters tuning = options.JunkTuning ?? new JunkParameters();
        return options.FixStrayAccents ? tuning : tuning with { AccentConfidence = 0 };
    }

    private OcrPage BuildPage(Image image, int pageIndex, double? dpi, double? verticalDpi, int maxDegreeOfParallelism, bool includeChars, bool orient, bool deskew, JunkParameters? junk, bool respace, bool digits, bool separators, bool searchAngle, IReadOnlyList<string>? languages, CancellationToken cancellationToken)
    {
        try
        {
            if (_detector is DisplayRefiningDetector refining)
            {
                // A page is read as a document first, with the page detector alone. Only a page that holds little confidently read text goes on to the display stages
                // (see DisplayFallback.DocumentWords), so a receipt or a form is read exactly as it is without them.
                // The gate sees the reading with the clean-up of stray marks, as every release since 1.6.0 has judged it; the page that is returned when no display read stands is read
                // without the clean-up, as 1.5.1 read it (only a page the clean-up acted on is read a second time).
                // The readings look at the same straightened pages: the page detector's findings are kept for the later ones.
                var seen = new CachingPageDetector(refining.Inner);
                var tally = new SpeckTally();
                long passClock = StageClock.Start();
                StageClock.Prefix = "ord/";
                var plain = new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, seen, _confirmTurns, _options, _extras, _identifier) { _specks = tally };
                DisplayRefiningDetector displayDetector = refining.WithInner(seen);
                EarlyDisplay? early = null;
                if (EarlyDisplayMode > 0 && searchAngle && !DisplayFallback.IsFieldCrop(image.Width, image.Height, dpi))
                {
                    early = new EarlyDisplay((first, readLook) =>
                    {
                        if (first.Words.Count > EarlyMaxWords || DisplayFallback.ReadsAsDocument(first))
                        {
                            return false;
                        }

                        long earlyClock = StageClock.Start();
                        string prefix = StageClock.Prefix;
                        StageClock.Prefix = "dsp/";
                        OcrPage? look = readLook();
                        StageClock.Prefix = prefix;
                        StageClock.Stop("early display look", earlyClock);
                        if (look is null || !DisplayFallback.IsSubject(look, w => SurroundIsPlain(image, w, cancellationToken)))
                        {
                            return false;
                        }

                        early!.SubjectSeen = true;
                        (double score, float lowest) = PageAngleSearch.DisplayReadouts(look);
                        if (score < EarlyMinScore || lowest < EarlyMinConfidence)
                        {
                            return false;
                        }

                        early!.Taken = look;
                        return true;
                    });
                    plain._early = early;
                    plain._earlyDetector = displayDetector;
                }

                OcrPage ordinary = plain.BuildPageCore(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, languages, cancellationToken);
                StageClock.Prefix = string.Empty;
                StageClock.Stop("pass ordinary", passClock);
                if (early is { Settled: true })
                {
                    // The look is the page, as when the display stages read it second; the printed words beside its readouts come from the ordinary reading of the same prepared picture.
                    return early.First is { } first ? DisplayFallback.AddLegends(first, ordinary) : ordinary;
                }

                if (!plain._textTurned && !DisplayFallback.ReadsAsDocument(ordinary) && !DisplayFallback.IsFieldCrop(image.Width, image.Height, dpi))
                {
                    // The display stages may only add to a picture whose subject is a display: unless they read a confident readout in a window that takes a large share of the
                    // picture (see DisplayFallback.SubjectMinShare), the ordinary reading is the page. A few-word picture such as a short list or a screenshot is not a document by the
                    // counts above, and a clock on a wall is not the subject of its photo; the stages would add specks and phantom readouts to both.
                    passClock = StageClock.Start();
                    StageClock.Prefix = "dsp/";
                    OcrPage withDisplays = new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, displayDetector, _confirmTurns, _options, _extras, _identifier)
                    {
                        _textTurns = false,
                        _pixelCap = DisplayPassPixelCap,
                        _skipTilts = SkipDisplayTilts(plain._searched, plain._tiltFound),
                    }
                        .BuildPageCore(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, languages, cancellationToken);
                    StageClock.Prefix = string.Empty;
                    StageClock.Stop("pass display", passClock);
                    if (DisplayFallback.IsSubject(withDisplays, w => SurroundIsPlain(image, w, cancellationToken)))
                    {
                        return DisplayFallback.AddLegends(ordinary, withDisplays);
                    }
                }

                if (!tally.Fired)
                {
                    return ordinary;
                }

                plain._specks = null;
                plain._early = null;
                return plain.BuildPageCore(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, languages, cancellationToken);
            }

            return BuildPageCore(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, languages, cancellationToken);
        }
        catch (OcrLimitException e) when (e.LimitName == nameof(OcrLimits.MaxLinesPerPage) && e.Limit != _limits.MaxLinesPerPage)
        {
            // A line finder gave up on its candidate cap (see OcrLimits.LineCandidateCap); the bound the caller set is the one to report.
            throw new OcrLimitException(e.LimitName, _limits.MaxLinesPerPage, e.Actual);
        }
    }

    private OcrPage BuildPageCore(Image image, int pageIndex, double? dpi, double? verticalDpi, int maxDegreeOfParallelism, bool includeChars, bool orient, bool deskew, JunkParameters? junk, bool respace, bool digits, bool separators, bool searchAngle, IReadOnlyList<string>? languages, CancellationToken cancellationToken)
    {
        // An engine with no recognizer for other scripts has no identifier either, but it still has to leave a page in an uncovered script unread
        // instead of reading it as Latin noise; the identifier in the models package is asked, for pages the Latin recognizer reads poorly.
        IScriptIdentifier? identifier = _identifier;
        bool checkMissing = false;
        if (_detector is not null && languages is not { Count: > 0 })
        {
            // An engine with some other recognizers is in the same position for the scripts it still lacks.
            if (identifier is null && _extras.Count == 0)
            {
                identifier = BundledIdentifier.Get();
            }

            checkMissing = identifier is not null;
        }

        ScriptRouting? routing = ScriptRouting.Create(_recognizer, _extras, identifier, languages, checkMissing);
        if (routing is { LatinFirst: true })
        {
            // Several recognizers and nothing to say which script a line is in: the page is read as an engine with only the Latin recognizer reads it,
            // and when most of its text is read confidently that is the page. Only a page the Latin recognizer cannot read goes to the other
            // recognizers, so a Latin page costs what it costs with no other recognizer installed and reads the same. The angle search stays
            // off for this look: it runs only for a page under the same confident share that sends the page to the other recognizers, so a page that
            // passes would not have been searched anyway, and a page of other scripts does not pay for up to eight useless readings.
            OcrPage latin = BuildPageRouted(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, false, routing.LatinOnly(), cancellationToken);
            if (ScriptRouting.IsLatinPage(latin))
            {
                return latin;
            }
        }

        return BuildPageRouted(image, pageIndex, dpi, verticalDpi, maxDegreeOfParallelism, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, routing, cancellationToken);
    }

    // Whether little else crowds the frame around a display window (see DisplayFallback.PlainMaxBusy): the picture is averaged down to 256 pixels on the long side in whole cells, the gradient
    // of each 8 by 8 block of cells is taken, and the blocks outside the window and a margin of its own size are counted when they are busy. Integer arithmetic only, so the answer is the same on every path.
    private bool SurroundIsPlain(Image image, OcrRegion window, CancellationToken cancellationToken)
    {
        int width = image.Width, height = image.Height;
        long pixels = (long)width * height;
        if (pixels <= 0 || pixels > _limits.MaxImagePixels)
        {
            return false;
        }

        int cellSize = Math.Max(1, (Math.Max(width, height) + 255) / 256);
        int cw = width / cellSize, ch = height / cellSize;
        if (cw < 16 || ch < 16)
        {
            return false;
        }

        var cells = new int[cw * ch];
        Gray8[] gray = _pixels.Rent(pixels);
        try
        {
            ImageGuard.Run(() => image.CopyPixelsTo<Gray8>(gray.AsSpan(0, (int)pixels), new ImageRect(0, 0, width, height), useRegionCache: false, 1, cancellationToken));
            ReadOnlySpan<byte> bytes = PixelSpans.AsBytes(gray.AsSpan(0, (int)pixels));
            int area = cellSize * cellSize;
            for (int cy = 0; cy < ch; cy++)
            {
                for (int cx = 0; cx < cw; cx++)
                {
                    int sum = 0;
                    for (int y = 0; y < cellSize; y++)
                    {
                        int row = (((cy * cellSize) + y) * width) + (cx * cellSize);
                        for (int x = 0; x < cellSize; x++)
                        {
                            sum += bytes[row + x];
                        }
                    }

                    cells[(cy * cw) + cx] = sum * 16 / area; // sixteenths of a grey level
                }
            }
        }
        finally
        {
            _pixels.Return(gray);
        }

        int bw = (cw - 1) / 8, bh = (ch - 1) / 8;
        if (bw < 2 || bh < 2)
        {
            return false;
        }

        double sx = (double)cw / width, sy = (double)ch / height;
        double wx0 = window.Box.Left * sx, wx1 = window.Box.Right * sx, wy0 = window.Box.Top * sy, wy1 = window.Box.Bottom * sy;
        double mx = wx1 - wx0, my = wy1 - wy0;
        int counted = 0, busy = 0;
        for (int by = 0; by < bh; by++)
        {
            for (int bx = 0; bx < bw; bx++)
            {
                double px = (bx * 8) + 4, py = (by * 8) + 4;
                if (px >= wx0 - mx && px <= wx1 + mx && py >= wy0 - my && py <= wy1 + my)
                {
                    continue;
                }

                long gradient = 0;
                for (int y = 0; y < 8; y++)
                {
                    for (int x = 0; x < 8; x++)
                    {
                        int i = (((by * 8) + y) * cw) + (bx * 8) + x;
                        gradient += Math.Abs(cells[i + 1] - cells[i]) + Math.Abs(cells[i + cw] - cells[i]);
                    }
                }

                counted++;
                if (gradient > 16L * 16 * 64)
                {
                    busy++;
                }
            }
        }

        return counted >= 4 && busy <= DisplayFallback.PlainMaxBusy * counted;
    }

    private OcrPage BuildPageRouted(Image image, int pageIndex, double? dpi, double? verticalDpi, int maxDegreeOfParallelism, bool includeChars, bool orient, bool deskew, JunkParameters? junk, bool respace, bool digits, bool separators, bool searchAngle, ScriptRouting? routing, CancellationToken cancellationToken)
    {
        long pixels = (long)image.Width * image.Height;
        if (pixels > _limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), _limits.MaxImagePixels, pixels);
        }

        int degree = maxDegreeOfParallelism > 0 ? maxDegreeOfParallelism : Math.Min(4, Environment.ProcessorCount);
        int width = image.Width, height = image.Height;
        Gray8[] gray = _pixels.Rent(pixels);
        try
        {
            int pixelCount = checked(width * height);
            long t = StageClock.Start();
            ImageGuard.Run(() => image.CopyPixelsTo<Gray8>(gray.AsSpan(0, pixelCount), new ImageRect(0, 0, width, height), useRegionCache: false, degree, cancellationToken));
            StageClock.Stop("1 decode+gray copy", t);
            var stretchNotes = new List<OcrDiagnostic>();
            if (_pixelCap > 0 && pixels > _pixelCap && (verticalDpi is null || verticalDpi == dpi))
            {
                // A large picture is read at a reduced size and the boxes are mapped back (see DisplayPassPixelCap).
                double shrink = Math.Sqrt((double)_pixelCap / pixels);
                int smallWidth = Math.Max(1, (int)(width * shrink)), smallHeight = Math.Max(1, (int)(height * shrink));
                Gray8[] small = _pixels.Rent((long)smallWidth * smallHeight);
                try
                {
                    long shrinkClock = StageClock.Start();
                    PageStretch.Resize(gray.AsSpan(0, pixelCount), width, height, small.AsSpan(0, smallWidth * smallHeight), smallWidth, smallHeight, _resizers, cancellationToken);
                    StageClock.Stop("2 reduce", shrinkClock);
                    OcrPage readSmall = ReadPrepared(small, smallWidth, smallHeight, pageIndex, dpi * shrink, degree, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, routing, cancellationToken);
                    OcrPage mapped = PageStretch.MapBack(readSmall, width, height, smallWidth, smallHeight, 1, 1, stretchNotes);
                    return WordUnits.Group(new OcrPage(
                        mapped.Index, width, height, readSmall.UnitsPerInch * ((double)width / smallWidth), mapped.Blocks, mapped.Regions, mapped.Tables, mapped.KeyValues, mapped.Diagnostics, mapped.ToPdf, mapped.Orientation, mapped.SkewDegrees, mapped.VerticalUnitsPerInch));
                }
                finally
                {
                    _pixels.Return(small);
                }
            }

            if (!PageStretch.Plan(dpi, verticalDpi, width, height, _limits.MaxImagePixels, stretchNotes, out int stretchedWidth, out int stretchedHeight))
            {
                OcrPage plain = WordUnits.Group(ReadPrepared(gray, width, height, pageIndex, dpi, degree, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, routing, cancellationToken));
                return stretchNotes.Count == 0 ? plain : WithNotes(plain, stretchNotes);
            }

            // Non-square pixels: read the page stretched to square ones, then map every box back to the pixels given.
            Gray8[] square = _pixels.Rent((long)stretchedWidth * stretchedHeight);
            try
            {
                long stretchClock = StageClock.Start();
                PageStretch.Resize(gray.AsSpan(0, pixelCount), width, height, square.AsSpan(0, stretchedWidth * stretchedHeight), stretchedWidth, stretchedHeight, _resizers, cancellationToken);
                if (PageStretch.IsBilevel(PixelSpans.AsBytes(gray.AsSpan(0, pixelCount))))
                {
                    PageStretch.Smooth(PixelSpans.AsWritableBytes(square.AsSpan(0, stretchedWidth * stretchedHeight)), stretchedWidth, stretchedHeight);
                }

                StageClock.Stop("2 stretch", stretchClock);
                OcrPage read = ReadPrepared(square, stretchedWidth, stretchedHeight, pageIndex, dpi, degree, includeChars, orient, deskew, junk, respace, digits, separators, searchAngle, routing, cancellationToken);
                return WordUnits.Group(PageStretch.MapBack(read, width, height, stretchedWidth, stretchedHeight, dpi!.Value, verticalDpi ?? dpi.Value, stretchNotes));
            }
            finally
            {
                _pixels.Return(square);
            }
        }
        finally
        {
            _pixels.Return(gray);
            GarbageBound.AfterPage();
        }
    }

    // The page with notes added to its diagnostics.
    private static OcrPage WithNotes(OcrPage page, IReadOnlyList<OcrDiagnostic> notes) =>
        new(page.Index, page.Width, page.Height, page.UnitsPerInch, page.Blocks, page.Regions, page.Tables, page.KeyValues, [.. page.Diagnostics, .. notes], page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);

    // The orientation decision in use: the detector's head when a detector is loaded, the classical one otherwise.
    private IOrientationDetector Seam => _detector is null ? _orientation : new HeadOrientation(_detector, _pixels, _resizers, _confirmTurns ? _orientation : null);

    // Turns and straightens the page (see PagePreparation), reads it, and puts the result in the frame the caller asked about.
    private OcrPage ReadPrepared(
        Gray8[] gray, int width, int height, int pageIndex, double? dpi, int degree, bool includeChars, bool orient, bool deskew, JunkParameters? junk, bool respace, bool digits, bool separators, bool searchAngle, ScriptRouting? routing, CancellationToken cancellationToken)
    {
        var evidence = new OrientationEvidence();
        if (StageTrace.On)
        {
            StageTrace.NextReading();
        }

        PreparedPage prepared = PagePreparation.Prepare(
            gray, width, height, orient, deskew, Seam, _limits, _pixels, degree, evidence, cancellationToken);
        try
        {
            // The head's first look is reusable when the pixels the reader gets are the ones it looked at.
            PageDetection? first = prepared.Detection ?? (ReferenceEquals(prepared.Pixels, gray) ? evidence.Detection : null);
            if (first is null && routing is { CheckingMissing: true } && _detector is not null)
            {
                // The reader would detect on these pixels itself; doing it here lets a page vote that may follow use the same look.
                first = _detector.Detect(prepared.Pixels.AsSpan(0, checked(prepared.Width * prepared.Height)), prepared.Width, prepared.Height, _pixels, _resizers, degree, cancellationToken);
            }

            OcrPage page = PageReader.Read(
                _recognizer, _limits, _pixels, _masks, _resizers, _detector, prepared.Pixels, prepared.Width, prepared.Height, pageIndex, dpi, degree, includeChars,
                first, turn: false, ReferenceEquals(prepared.Pixels, gray) ? evidence.Strips : null, cancellationToken, prepared.Level, junk, respace, digits, separators, routing, specks: Specks);
            long t = StageClock.Start();
            StageTrace.MapBack(prepared.Frame);
            OcrPage finished = prepared.Finish(page);
            StageClock.Stop("9 frame map", t);
            ScriptRouting.ProbeResult? doubtful = null;
            if (routing is { CheckingMissing: true } && _detector is not null && PageAngleSearch.IsWeak(finished, out _) && (routing.Families.Count == 1 || ReadsOnlyLatinFamily(finished)))
            {
                // No recognizer for other scripts is installed, and the Latin recognizer reads this page poorly: ask the identifier whether the page is in a
                // script it cannot read. If so the page is read again with the lines of those scripts left unread (a weak Latin reading of such lines is
                // noise), and the angle search, which would only turn noise, is skipped. A page the Latin recognizer reads with confidence never gets here.
                ScriptRouting.ProbeResult seen = PageReader.Vote(
                    _recognizer, _limits, _pixels, _resizers, _detector, prepared.Pixels, prepared.Width, prepared.Height, pageIndex, dpi, degree, ref first, false, prepared.Level,
                    routing.Voting(), cancellationToken);
                if (!seen.ConfidentlyNonLatin && seen.PossiblyNonLatin)
                {
                    // Neither a page of an unread script nor a Latin picture for sure: the search below gets its chance, and the page is left unread if it finds nothing.
                    doubtful = seen;
                }

                if (seen.ConfidentlyNonLatin)
                {
                    OcrPage unread = PageReader.Read(
                        _recognizer, _limits, _pixels, _masks, _resizers, _detector, prepared.Pixels, prepared.Width, prepared.Height, pageIndex, dpi, degree, includeChars,
                        first, turn: false, null, cancellationToken, prepared.Level, junk, respace, digits, separators, routing.Decided(seen), specks: Specks);
                    finished = prepared.Finish(unread);
                    searchAngle = false;
                }

                if (finished.Orientation != 0)
                {
                    // The orientation decision rests on a Latin reading and can turn a page of another script upside down. The turned page then shows the
                    // identifier lines it cannot name, so the page as it was given gets the vote too.
                    PreparedPage given = PagePreparation.Prepare(gray, width, height, false, deskew, Seam, _limits, _pixels, degree, new OrientationEvidence(), cancellationToken);
                    try
                    {
                        PageDetection? givenLook = given.Detection;
                        ScriptRouting.ProbeResult seenGiven = PageReader.Vote(
                            _recognizer, _limits, _pixels, _resizers, _detector, given.Pixels, given.Width, given.Height, pageIndex, dpi, degree, ref givenLook, false, given.Level,
                            routing.Voting(), cancellationToken);
                        if (seenGiven.ConfidentlyNonLatin)
                        {
                            OcrPage unreadGiven = PageReader.Read(
                                _recognizer, _limits, _pixels, _masks, _resizers, _detector, given.Pixels, given.Width, given.Height, pageIndex, dpi, degree, includeChars,
                                givenLook, turn: false, null, cancellationToken, given.Level, junk, respace, digits, separators, routing.Decided(seenGiven), specks: Specks);
                            finished = given.Finish(unreadGiven);
                            searchAngle = false;
                        }
                    }
                    finally
                    {
                        given.Release();
                    }
                }
            }

            if (searchAngle && prepared.Source is { } source && PageAngleSearch.IsWeak(finished, out double share) && (finished.Words.Count > 0 || PageAngleSearch.HasInk(source)))
            {
                if (_early is { } early && early.Decide(finished, () =>
                {
                    // The display stages read the picture as it is prepared here: the same pixels, so the page detector's findings are the ones the memo already holds.
                    var lookEngine = new OcrEngine(_recognizer, _limits, _pixels, _masks, _resizers, _decoding, _earlyDetector!, _confirmTurns, _options, _extras, _identifier);
                    return lookEngine.ReadPrepared(gray, width, height, pageIndex, dpi, degree, includeChars, orient, deskew, junk, respace, digits, separators, false, routing, cancellationToken);
                }))
                {
                    early.Settled = true;
                    if (EarlyLegendSearch)
                    {
                        // The printed words beside the readouts are read from the ordinary reading at the best angle of the page: a slightly tilted photo garbles them in the first reading.
                        long legendClock = StageClock.Start();
                        finished = SearchAngles(finished, source, pageIndex, dpi, degree, includeChars, junk, respace, digits, separators, PageAngleSearch.IsLight(share), orient, routing, cancellationToken);
                        StageClock.Stop("a legend angle search", legendClock);
                    }

                    early.First = ReportCurves(finished);
                    return early.Taken!;
                }

                long searchClock = StageClock.Start();
                finished = SearchAngles(finished, source, pageIndex, dpi, degree, includeChars, junk, respace, digits, separators, PageAngleSearch.IsLight(share), orient, routing, cancellationToken);
                StageClock.Stop("a angle search", searchClock);
            }

            if (doubtful is not null && !finished.Diagnostics.Any(static d => d.Code == OcrDiagnosticCodes.AngleSearched))
            {
                // The search found no better angle for a page whose lines the identifier mostly names in scripts nobody reads: left unread, as for a page of those scripts for sure.
                OcrPage unread = PageReader.Read(
                    _recognizer, _limits, _pixels, _masks, _resizers, _detector, prepared.Pixels, prepared.Width, prepared.Height, pageIndex, dpi, degree, includeChars,
                    first, turn: false, null, cancellationToken, prepared.Level, junk, respace, digits, separators, routing!.Decided(doubtful), specks: Specks);
                finished = prepared.Finish(unread);
            }

            // The filters, the joiner and the angle search have decided by now; only the reported confidence changes from here on.
            return ReportCurves(finished);
        }
        finally
        {
            prepared.Release();
        }
    }

    // Whether every letter on the page is Latin, Greek or Cyrillic: an engine with some other recognizers has nothing to look for on a page one of them
    // already read in its scripts.
    private static bool ReadsOnlyLatinFamily(OcrPage page)
    {
        foreach (OcrWord word in page.Words)
        {
            foreach (System.Text.Rune r in word.Text.EnumerateRunes())
            {
                string script = ScriptCodes.Of(r);
                if (script != ScriptCodes.Common && Array.IndexOf(ScriptCodes.LatinFamily, script) < 0)
                {
                    return false;
                }
            }
        }

        return true;
    }

    // The reporting curves of the recognizers: the first one's for words it reads as Latin, Greek or Cyrillic, and each other recognizer's for
    // the words in its scripts. An engine with only the bundled recognizer takes exactly the path it always took.
    private OcrPage ReportCurves(OcrPage page)
    {
        Dictionary<string, WordCalibration>? byScript = null;
        void Collect(LineRecognizer family)
        {
            if (family.ReportCalibration is not { } curve)
            {
                return;
            }

            byScript ??= new Dictionary<string, WordCalibration>(StringComparer.Ordinal);
            foreach (string code in family.Scripts)
            {
                byScript.TryAdd(code, curve);
            }
        }

        foreach (LineRecognizer extra in _extras)
        {
            Collect(extra);
        }

        if (!_recognizer.IsLatinFamily)
        {
            Collect(_recognizer);
        }

        if (_recognizer.Display is { } displayRecognizer)
        {
            Collect(displayRecognizer);
        }

        page = DisplayLines.DropJunk(DisplayLines.Split(page));
        WordCalibration? latin = _recognizer.IsLatinFamily ? _recognizer.ReportCalibration : null;
        return latin is null && byScript is null ? page : ReportedConfidence.Apply(page, latin, byScript);
    }

    /// <summary>How many readings of the angle search of a page read with the display stages are made side by side (1, the default: one by one). Side by side did not shorten a photo on a loaded machine and raised the peak memory by 100 MB or more at four threads. The ordinary reading of a page stays serial, so a document costs the memory it did.</summary>
    internal static int SideBySideReadings = 1;

    /// <summary>Whether the angle search also reads the other quarter turns of a weakly read page that has a device display on it.</summary>
    internal static int QuarterSearchForDisplays = 1;

    // The angle search (see PageAngleSearch): the page is read again turned by other whole-page angles and the best reading is kept.
    private OcrPage SearchAngles(
        OcrPage first, SearchSource source, int pageIndex, double? dpi, int degree, bool includeChars, JunkParameters? junk, bool respace, bool digits, bool separators, bool light,
        bool orient, ScriptRouting? routing, CancellationToken cancellationToken)
    {
        // The quarter turns are an orientation decision: with DetectOrientation off a page is never turned by a quarter, whatever is on it.
        bool display = orient && (QuarterSearchForDisplays == 2 ? _detector is { HasDisplayClass: true } : QuarterSearchForDisplays == 1 && first.Regions.Any(static r => r.Role == OcrRegionRole.Display));
        // A small, badly read picture of a few words (a card or a label photographed upside down) is read in the other quarter turns too. Field crops are deliberate, upright crops and
        // never searched; the display pass leaves it to the ordinary pass.
        bool textTurn = orient && !display && _textTurns && !light && PageAngleSearch.TurnTrigger(first) && _early is not { SubjectSeen: true } && !DisplayFallback.IsFieldCrop(source.FrameWidth, source.FrameHeight, dpi);
        // The page's background value is the same for every angle tried.
        byte background = PageRotation.Background(PixelSpans.AsBytes(source.Pixels.AsSpan(0, source.Width * source.Height)));
        OcrPage? ReadAt(int slope, int readDegree)
        {
            var frame = new PageFrame(source.FrameWidth, source.FrameHeight, source.FrameQuarter, slope);
            long canvas = (long)frame.DeskewedWidth * frame.DeskewedHeight;
            if (canvas > _limits.MaxImagePixels)
            {
                return null;
            }

            Gray8[] turned = _pixels.Rent(canvas);
            try
            {
                if (StageTrace.On)
                {
                    StageTrace.NextReading();
                }

                long warpClock = StageClock.Start();
                PageRotation.Deskew(source.Pixels, source.Width, source.Height, frame.Sin, frame.Cos, background, turned, frame.DeskewedWidth, frame.DeskewedHeight, readDegree, cancellationToken);
                StageClock.Stop("a search warp", warpClock);
                OcrPage page = PageReader.Read(
                    _recognizer, _limits, _pixels, _masks, _resizers, _detector, turned, frame.DeskewedWidth, frame.DeskewedHeight, pageIndex, dpi, readDegree, includeChars,
                    null, turn: false, null, cancellationToken, null, junk, respace, digits, separators, routing, specks: Specks);
                var notes = new List<OcrDiagnostic>(source.Notes);
                StageTrace.MapBack(frame);
                return frame.MapPage(page, notes);
            }
            finally
            {
                _pixels.Return(turned);
            }
        }

        OcrPage? ReadQuarter(int extra, int readDegree)
        {
            try
            {
                return ReadQuarterUnguarded(extra, readDegree);
            }
            catch (OcrLimitException) when (textTurn)
            {
                // A look at the other turns of a page that reads fine as it lies must not fail it: a turn that breaks a limit (the garbage of a sideways page has hundreds of line candidates)
                // simply does not read. The first reading was inside the limits, and the caller's limits are checked on every reading that is kept.
                return null;
            }
        }

        OcrPage? ReadQuarterUnguarded(int extra, int readDegree)
        {
            Gray8[] rotated = PageOrientation.Rotate(source.Pixels.AsSpan(0, source.Width * source.Height), source.Width, source.Height, extra, _pixels, out int rw, out int rh);
            try
            {
                if (StageTrace.On)
                {
                    StageTrace.NextReading();
                }

                var frame = new PageFrame(source.FrameWidth, source.FrameHeight, (source.FrameQuarter + extra) & 3, 0);
                OcrPage page = PageReader.Read(
                    _recognizer, _limits, _pixels, _masks, _resizers, _detector, rotated, rw, rh, pageIndex, dpi, readDegree, includeChars,
                    null, turn: false, null, cancellationToken, null, junk, respace, digits, separators, routing, specks: Specks);
                StageTrace.MapBack(frame);
                return frame.MapPage(page, [.. source.Notes]);
            }
            finally
            {
                _pixels.Return(rotated);
            }
        }

        (OcrPage page, int? angle) = PageAngleSearch.Search(first, ReadAt, light, display || textTurn ? ReadQuarter : null, degree, _detector is DisplayRefiningDetector ? SideBySideReadings : 1, cancellationToken, textTurn, tilts: !_skipTilts);
        _searched = true;
        _tiltFound = angle is int tilted && tilted % 90 != 0;
        if (angle is int a)
        {
            _textTurned |= textTurn && a % 90 == 0;
            var diagnostics = new List<OcrDiagnostic>(page.Diagnostics) { PageAngleSearch.Note(a) };
            return new OcrPage(
                page.Index, page.Width, page.Height, page.UnitsPerInch, page.Blocks, page.Regions, page.Tables, page.KeyValues, diagnostics, page.ToPdf, page.Orientation, page.SkewDegrees, page.VerticalUnitsPerInch);
        }

        return page;
    }

    /// <summary>One text line of a page as the line finder sees it, with the crop the recognizer reads and its greedy reading.</summary>
    internal sealed record LineSample(int X, int Y, int Width, int Height, string Text, float Confidence, byte[] Gray, int CropWidth);

    /// <summary>
    /// Finds the page's lines and reads each with greedy decoding, keeping the crop (scaled to the model's input height) so a caller
    /// can train on it. Lines come back in the finder's order (top to bottom).
    /// </summary>
    internal List<LineSample> ReadLineSamples(Image image, int maxDegreeOfParallelism, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(image);
        LineSample?[] samples = [];
        ForEachLine(
            image, maxDegreeOfParallelism, count => samples = new LineSample?[count],
            (index, ink, _, pixels, cropWidth) =>
            {
                RecognizedLine read = _recognizer.Recognize(pixels, cropWidth, null, 1, cancellationToken);
                samples[index] = new LineSample(ink.X, ink.Y, ink.Width, ink.Height, read.Text, read.Confidence, pixels.ToArray(), cropWidth);
            },
            cancellationToken);
        return [.. samples.Select(static s => s!)];
    }

    private delegate void LineVisitor(int index, LineBox ink, LineBox crop, ReadOnlySpan<byte> pixels, int cropWidth);

    // Finds the page's lines and calls visit once per line, in parallel at the given degree, with the line's ink box, its crop box
    // in page pixels and the crop scaled to the model's input height.
    private void ForEachLine(Image image, int maxDegreeOfParallelism, Action<int> start, LineVisitor visit, CancellationToken cancellationToken, bool orient = false)
    {
        long pixels = (long)image.Width * image.Height;
        if (pixels > _limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), _limits.MaxImagePixels, pixels);
        }

        int degree = maxDegreeOfParallelism > 0 ? maxDegreeOfParallelism : Math.Min(4, Environment.ProcessorCount);
        int width = image.Width, height = image.Height;
        // One pooled copy of the page as 8-bit gray; lines are cut from it, so no line triggers a second decode.
        Gray8[] rented = _pixels.Rent(pixels);
        Gray8[] grayPixels = rented;
        PreparedPage? prepared = null;
        try
        {
            int pixelCount = checked(width * height);
            ImageGuard.Run(() => image.CopyPixelsTo<Gray8>(rented.AsSpan(0, pixelCount), new ImageRect(0, 0, width, height), useRegionCache: false, degree, cancellationToken));
            var evidence = new OrientationEvidence();
            prepared = orient
                ? PagePreparation.Prepare(grayPixels, width, height, true, true, Seam, _limits, _pixels, degree, evidence, cancellationToken)
                : null;
            if (prepared is not null)
            {
                grayPixels = prepared.Pixels;
                (width, height) = (prepared.Width, prepared.Height);
                pixelCount = width * height;
            }

            LocatedPage? located = null;
            Gray8[] work = grayPixels;
            int workWidth = width, workHeight = height;
            List<LineBox> lines;
            if (_detector is null)
            {
                lines = LineFinder.Find(PixelSpans.AsBytes(grayPixels.AsSpan(0, pixelCount)), width, height, _limits.LineCandidateCap);
            }
            else
            {
                located = DetectorLines.Locate(
                    _detector, grayPixels, width, height, _pixels, _resizers, degree, cancellationToken,
                    first: ReferenceEquals(grayPixels, rented) ? evidence.Detection : null, turn: !orient);
                work = located.Gray;
                workWidth = located.Width;
                workHeight = located.Height;
                lines = [.. located.Strips.Select(static s => s.Box)];
            }

            try
            {
                if (lines.Count > _limits.MaxLinesPerPage)
                {
                    throw new OcrLimitException(nameof(OcrLimits.MaxLinesPerPage), _limits.MaxLinesPerPage, lines.Count);
                }

                start(lines.Count);
                if (lines.Count == 0)
                {
                    return;
                }

                int typical = LinePreprocessor.TypicalHeight(lines);
                int modelHeight = _recognizer.InputHeight;

                void Read(int index)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    LineBox box = LinePreprocessor.CropBox(lines[index], typical, workWidth, workHeight);
                    Gray8[] crop = LinePreprocessor.Prepare(PixelSpans.AsBytes(work.AsSpan(0, pixelCount)), workWidth, box, modelHeight, _pixels, _resizers, out int cropWidth);
                    try
                    {
                        visit(index, lines[index], box, PixelSpans.AsBytes(crop.AsSpan(0, cropWidth * modelHeight)), cropWidth);
                    }
                    finally
                    {
                        _pixels.Return(crop);
                    }
                }

                ParallelRun.For(lines.Count, degree, Read, cancellationToken);
            }
            finally
            {
                located?.Release(_pixels);
            }
        }
        finally
        {
            prepared?.Release();
            _pixels.Return(rented);
        }
    }
}
