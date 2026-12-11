using System.Text;
using OneImage;
using OneOcr.Decoding;
using OneOcr.Kernels;
using OneOcr.Model;

namespace OneOcr.Recognition;

/// <summary>The text read from one line image.</summary>
/// <param name="Text">The decoded text; empty when nothing was read.</param>
/// <param name="Confidence">
/// A score in 0..1: the mean, over the emitted characters, of the highest softmax probability seen while that character was
/// the winning class. 0 for an empty line. Not yet calibrated.
/// </param>
public readonly record struct RecognizedLine(string Text, float Confidence);

/// <summary>
/// Reads a single line of text from a grayscale image with a <c>crnn-v0</c> model: convolutional features, a bidirectional LSTM,
/// a per-step classifier and greedy CTC decoding. Instances are immutable and thread-safe.
/// Output is bit-identical on every supported CPU path and at every degree of parallelism.
/// </summary>
public sealed class LineRecognizer
{
    private readonly ModelHolder _holder;
    private readonly KernelPath _path;

    // The network; for a recognizer added with a way to read its file again, its weights are widened on the first line it reads, not when it is added.
    private CrnnModel M => _holder.Get();
    private readonly OcrLimits _limits;
    private readonly BufferPool<float> _pool;
    private readonly bool[] _isSpace;
    private readonly bool[] _isUnspaced;
    private readonly bool[] _isFullWidth;
    private readonly bool[] _isStray;
    private readonly string[] _scripts;
    private readonly bool _latinFamily;
    private readonly bool _splitsByGap;
    private WordPlausibility? _words;
    private WordFrequencyModel? _frequencies;
    private LogitSource? _logitSource;

    /// <summary>Gives the per-step class scores of a line image in place of the network (a test stand-in): <c>steps * classes</c> values, step by step.</summary>
    internal delegate float[] LogitSource(ReadOnlySpan<byte> gray, int width, int height);

    /// <summary>A recognizer that shares this one's charset and calibration and takes its scores from <paramref name="source"/> in page reads (null: the network).</summary>
    internal LineRecognizer WithLogitSource(LogitSource? source)
    {
        var copy = (LineRecognizer)MemberwiseClone();
        copy._logitSource = source;
        return copy;
    }

    /// <summary>The scratch pool of this recognizer, for a page detector to share (it is thread-safe).</summary>
    internal BufferPool<float> ScratchPool => _pool;

    internal KernelPath UsedPath => _path;

    internal bool HasWordModel => _words is not null;

    internal bool HasWordFrequencies => _frequencies is not null;

    /// <summary>The word frequency table, or null when the recognizer has none.</summary>
    internal WordFrequencyModel? WordFrequencies => _frequencies;

    /// <summary>A recognizer that shares this one's weights and buffers and lets <paramref name="frequencies"/> take back spaces inside words (null: none).</summary>
    internal LineRecognizer WithWordFrequencies(WordFrequencyModel? frequencies)
    {
        var copy = (LineRecognizer)MemberwiseClone();
        copy._frequencies = frequencies;
        return copy;
    }

    /// <summary>A recognizer that shares this one's weights and buffers and lets <paramref name="words"/> judge word breaks (null: pixels only).</summary>
    internal LineRecognizer WithWordModel(WordPlausibility? words)
    {
        var copy = (LineRecognizer)MemberwiseClone();
        copy._words = words;
        return copy;
    }

    /// <param name="model">The network.</param>
    /// <param name="limits">Bounds to enforce.</param>
    /// <param name="path">The kernel path.</param>
    /// <param name="reload">When given, the model is validated now and its weights dropped; this reads the same model again on first use (see <see cref="ModelHolder"/>).</param>
    /// <param name="scratch">Scratch pool to use; an engine passes the first recognizer's to every other one, so the engine keeps one pool's worth of scratch arrays instead of one per model (a page is read by one recognizer at a time per line group, and the arrays are only scratch). A private pool when null.</param>
    internal LineRecognizer(CrnnModel model, OcrLimits limits, KernelPath path, BufferPool<float>? scratch = null, Func<CrnnModel>? reload = null)
    {
        _holder = new ModelHolder(model, reload);
        _limits = limits;
        _path = Dispatch.Require(path);
        _pool = scratch ?? new BufferPool<float>(limits.MaxPooledBufferBytes, sizeof(float));
        _isSpace = new bool[model.Charset.Count];
        _isUnspaced = new bool[model.Charset.Count];
        _isFullWidth = new bool[model.Charset.Count];
        _isStray = new bool[model.Charset.Count];
        for (int i = 1; i < _isSpace.Length; i++)
        {
            _isSpace[i] = IsWhitespaceEntry(model.Charset[i]);
            foreach (System.Text.Rune r in model.Charset[i].EnumerateRunes())
            {
                _isUnspaced[i] |= OneOcr.Scripts.ScriptCodes.IsUnspaced(r);
                _isFullWidth[i] |= OneOcr.Scripts.ScriptCodes.IsFullWidth(r);
            }

            _isStray[i] = StrayMarks.IsStrayEntry(model.Charset[i]);
        }

        _scripts = [.. model.Scripts];
        _latinFamily = Array.IndexOf(_scripts, OneOcr.Scripts.ScriptCodes.Latin) >= 0;
        _splitsByGap = Array.Exists(_isUnspaced, static b => b);
    }

    /// <summary>
    /// The recognizer for segmented displays that belongs to the engine this recognizer is the first of, and the page detector tuned to find display lines; see
    /// <see cref="OcrEngine"/>. The slot sits on the first recognizer because every engine copy keeps it, so the many ways of making an engine from another need no change.
    /// Neither takes part in the ordinary reading of a page.
    /// </summary>
    internal LineRecognizer? DisplayRecognizer { get; private set; }

    /// <summary>The page detector that looks for display lines (null: the ordinary detector's lines are all there are).</summary>
    internal OneOcr.Detection.IPageDetector? DisplayDetector { get; private set; }

    /// <summary>A recognizer that shares this one's weights and has the given display recognizer and detector (null keeps the current one).</summary>
    internal LineRecognizer WithDisplay(LineRecognizer? recognizer, OneOcr.Detection.IPageDetector? detector)
    {
        var copy = (LineRecognizer)MemberwiseClone();
        copy.DisplayRecognizer = recognizer ?? DisplayRecognizer;
        copy.DisplayDetector = detector ?? DisplayDetector;
        return copy;
    }

    /// <summary>The ISO 15924 codes of the scripts this recognizer reads (its container's <c>scripts</c> member).</summary>
    internal IReadOnlyList<string> Scripts => _scripts;

    /// <summary>
    /// Whether this is a Latin-script recognizer. Only such a recognizer's words go through the steps that know Latin spelling (word joins,
    /// stray accents, digit look-alikes, separator glyphs, the noise rules) and are left as the model read them otherwise; every other
    /// recognizer's lines are put in logical order and, where its script has no spaces, cut into words by ink gaps.
    /// </summary>
    internal bool IsLatinFamily => _latinFamily;

    /// <summary>
    /// Whether this is the recognizer for segmented displays (its <c>scripts</c> member names <see cref="OneOcr.Scripts.ScriptCodes.Display"/>). It only ever reads a
    /// line the identifier names as a display line: it never competes for lines the identifier is unsure of, and a call's languages do not exclude it.
    /// </summary>
    internal bool IsDisplay => Array.IndexOf(_scripts, OneOcr.Scripts.ScriptCodes.Display) >= 0;

    // A class whose text is only whitespace separates words.
    private static bool IsWhitespaceEntry(string entry)
    {
        foreach (char ch in entry)
        {
            if (!char.IsWhiteSpace(ch))
            {
                return false;
            }
        }

        return entry.Length > 0;
    }

    internal bool HasCalibration => _holder.Meta.Calibration is not null;

    /// <summary>The curve that maps raw word confidence to the confidence a page reports, or null when the model reports its decision confidence.</summary>
    internal WordCalibration? ReportCalibration => _holder.Meta.ReportCalibration;

    /// <summary>The height, in pixels, line images must have.</summary>
    public int InputHeight => _holder.Meta.Input.Height;

    /// <summary>Loads a recognizer from a model file.</summary>
    /// <param name="path">A container file with architecture <c>crnn-v0</c>.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The recognizer.</returns>
    /// <exception cref="OcrModelException">The file is malformed or describes another architecture.</exception>
    /// <exception cref="OcrLimitException">The file or model exceeds <paramref name="limits"/>.</exception>
    public static LineRecognizer Load(string path, OcrLimits? limits = null) =>
        FromContainer(ModelContainer.Load(path, limits), limits);

    /// <summary>Builds a recognizer from a parsed container.</summary>
    /// <param name="container">A container with architecture <c>crnn-v0</c>.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The recognizer.</returns>
    /// <exception cref="OcrModelException">The container describes another architecture or inconsistent shapes.</exception>
    /// <exception cref="OcrLimitException">The model exceeds <paramref name="limits"/>.</exception>
    public static LineRecognizer FromContainer(ModelContainer container, OcrLimits? limits = null)
    {
        limits ??= OcrLimits.Default;
        return new LineRecognizer(CrnnModel.FromContainer(container, limits), limits, Dispatch.Best);
    }

    /// <summary>Reads one line.</summary>
    /// <param name="gray">8-bit grayscale pixels, row-major, <see cref="InputHeight"/> rows of <paramref name="width"/> pixels.</param>
    /// <param name="width">Width in pixels, at most <see cref="OcrLimits.MaxLineWidth"/>.</param>
    /// <param name="maxDegreeOfParallelism">Most threads to use; 0 means min(4, cores). The result does not depend on it.</param>
    /// <param name="cancellationToken">Cancels between layers.</param>
    /// <returns>The text and its confidence. A line too narrow for the network (fewer columns than its receptive field) reads as empty.</returns>
    /// <exception cref="ArgumentException">The pixel count is not height times width, or the width is not positive.</exception>
    /// <exception cref="OcrLimitException">The width or the activations it implies exceed the limits.</exception>
    public RecognizedLine Recognize(ReadOnlySpan<byte> gray, int width, int maxDegreeOfParallelism = 0, CancellationToken cancellationToken = default) =>
        Recognize(gray, width, null, maxDegreeOfParallelism, cancellationToken);

    /// <summary>Reads one line with the given decoding.</summary>
    /// <param name="gray">8-bit grayscale pixels, row-major, <see cref="InputHeight"/> rows of <paramref name="width"/> pixels.</param>
    /// <param name="width">Width in pixels, at most <see cref="OcrLimits.MaxLineWidth"/>.</param>
    /// <param name="decoding">How to turn the network output into text; null or <see cref="DecodeOptions.Greedy"/> for greedy decoding.</param>
    /// <param name="maxDegreeOfParallelism">Most threads to use; 0 means min(4, cores). The result does not depend on it.</param>
    /// <param name="cancellationToken">Cancels between layers.</param>
    /// <returns>The text and its confidence. With beam search the confidence is the per-character geometric mean of the probability of the text summed over alignments.</returns>
    /// <exception cref="ArgumentException">The pixel count is not height times width, or the width is not positive.</exception>
    /// <exception cref="ArgumentException">A decoding setting is out of range.</exception>
    /// <exception cref="OcrLimitException">The width, the activations it implies or the beam search exceed the limits.</exception>
    public RecognizedLine Recognize(
        ReadOnlySpan<byte> gray, int width, DecodeOptions? decoding, int maxDegreeOfParallelism = 0, CancellationToken cancellationToken = default)
    {
        decoding?.Validate(_limits);
        float[] logits = Forward(gray, width, maxDegreeOfParallelism, null, cancellationToken, out int steps);
        try
        {
            return decoding is { Mode: CtcDecoding.Beam } ? DecodeBeam(logits, steps, decoding) : Decode(logits, steps);
        }
        finally
        {
            if (logits.Length > 0)
            {
                _pool.Return(logits);
            }
        }
    }

    internal float[] Forward(
        ReadOnlySpan<byte> gray, int width, int maxDegreeOfParallelism, ForwardTrace? trace, CancellationToken cancellationToken, out int steps)
    {
        if (width < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(width), "The width must be positive.");
        }

        if (width > _limits.MaxLineWidth)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxLineWidth), _limits.MaxLineWidth, width);
        }

        if (gray.Length != (long)width * InputHeight)
        {
            throw new ArgumentException($"Expected {InputHeight} rows of {width} pixels ({(long)width * InputHeight} bytes), got {gray.Length}.", nameof(gray));
        }

        int degree = maxDegreeOfParallelism > 0 ? maxDegreeOfParallelism : Math.Min(4, Environment.ProcessorCount);
        float[] input = _pool.Rent(gray.Length);
        try
        {
            CrnnForward.NormalizeInto(gray, new ModelInputView(M.Input.Mean, M.Input.Std, M.Input.Invert), input);
            return CrnnForward.Run(M, _path, degree, _pool, input, width, _limits, trace, out steps, cancellationToken);
        }
        finally
        {
            _pool.Return(input);
        }
    }

    internal RecognizedLine DecodeBeam(float[] logits, int steps, DecodeOptions options)
    {
        long nodes = BeamDecoder.MaxNodes(options, steps);
        if (nodes > _limits.MaxBeamNodes)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxBeamNodes), _limits.MaxBeamNodes, nodes);
        }

        return BeamDecoder.Decode(options, options.Prepare(M.Charset), logits, steps, M.Classes, _path, Decode(logits, steps));
    }

    internal RecognizedLine Decode(float[] logits, int steps)
    {
        List<CharRun> runs = RentRuns(steps);
        CollectRuns(logits, steps, runs);
        return Decode(runs);
    }

    // Each thread keeps one list of runs and two string builders for the lines it reads, so that a line leaves no scratch behind.
    // Characters are about two steps apiece, which is what the list is sized to.
    [ThreadStatic]
    private static List<CharRun>? t_runs;

    [ThreadStatic]
    private static StringBuilder? t_lineText;

    [ThreadStatic]
    private static StringBuilder? t_wordText;

    private static List<CharRun> RentRuns(int steps)
    {
        List<CharRun> runs = t_runs ??= [];
        runs.Clear();
        runs.EnsureCapacity(Math.Max(4, (steps / 2) + 1));
        return runs;
    }

    private RecognizedLine Decode(List<CharRun> runs)
    {
        StringBuilder text = t_lineText ??= new StringBuilder();
        text.Clear();
        float total = 0f;
        foreach (CharRun run in runs)
        {
            text.Append(M.Charset[run.Class]);
            total += run.MaxProbability;
        }

        return new RecognizedLine(text.ToString(), runs.Count == 0 ? 0f : total / runs.Count);
    }

    /// <summary>Reads a line and splits it into words with boxes (in pixels of the line image) and calibrated confidences. Greedy decoding.</summary>
    internal LineWords RecognizeWords(ReadOnlySpan<byte> gray, int width, int maxDegreeOfParallelism, CancellationToken cancellationToken, bool withChars = true)
    {
        float[] logits = Forward(gray, width, maxDegreeOfParallelism, null, cancellationToken, out int steps);
        try
        {
            return SplitWords(logits, steps, width, withChars);
        }
        finally
        {
            if (logits.Length > 0)
            {
                _pool.Return(logits);
            }
        }
    }

    /// <summary>
    /// Reads several lines together on the calling thread: the convolutions run line by line, the recurrent layers run all the lines
    /// as one batch, so the weights are read once per step for the whole group. Each line's result is bit for bit what
    /// <see cref="RecognizeWords"/> gives it alone, whichever lines share a group.
    /// </summary>
    /// <param name="lines">The line images, <see cref="InputHeight"/> rows each.</param>
    /// <param name="cancellationToken">Cancels between layers and between chunks of steps.</param>
    /// <param name="withChars">Whether to keep the per-character list of each word.</param>
    /// <returns>One result per line, in order.</returns>
    internal LineWords[] RecognizeWordsGroup(ReadOnlySpan<LineImage> lines, CancellationToken cancellationToken, bool withChars = true)
    {
        int n = lines.Length;
        var results = new LineWords[n];
        if (_logitSource is not null)
        {
            for (int i = 0; i < n; i++)
            {
                int w = lines[i].Width;
                float[] scores = _logitSource(PixelSpans.AsBytes(lines[i].Pixels.AsSpan(0, checked(w * InputHeight))), w, InputHeight);
                results[i] = SplitWords(scores, scores.Length / M.Classes, w, withChars, lines[i].Vertical);
            }

            return results;
        }

        var current = new float[]?[n];
        var steps = new int[n];
        try
        {
            var live = new List<int>(n);
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int width = lines[i].Width;
                ReadOnlySpan<byte> gray = PixelSpans.AsBytes(lines[i].Pixels.AsSpan(0, checked(width * InputHeight)));
                if (width < 1)
                {
                    throw new ArgumentOutOfRangeException(nameof(lines), "The width must be positive.");
                }

                if (width > _limits.MaxLineWidth)
                {
                    throw new OcrLimitException(nameof(OcrLimits.MaxLineWidth), _limits.MaxLineWidth, width);
                }

                float[] input = _pool.Rent(gray.Length);
                try
                {
                    long clock = StageClock.Start();
                    CrnnForward.NormalizeInto(gray, new ModelInputView(M.Input.Mean, M.Input.Std, M.Input.Invert), input);
                    current[i] = CrnnForward.ConvStack(M, _path, 1, _pool, input, width, _limits, null, out steps[i], cancellationToken);
                    StageClock.Stop("r1 conv stack", clock);
                }
                finally
                {
                    _pool.Return(input);
                }

                if (current[i] is null)
                {
                    results[i] = SplitWords([], 0, width, withChars, lines[i].Vertical);
                }
                else
                {
                    live.Add(i);
                }
            }

            if (live.Count == 0)
            {
                return results;
            }

            // Only the lines with a sequence go through the recurrent layers; they are packed so that the batch has no gaps.
            int m = live.Count;
            var x = new float[]?[m];
            var t = new int[m];
            for (int k = 0; k < m; k++)
            {
                x[k] = current[live[k]];
                t[k] = steps[live[k]];
                current[live[k]] = null;
            }

            var y = new float[]?[m];
            try
            {
                for (int l = 0; l < M.Lstm.Length; l++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    Array.Clear(y);
                    long lstmClock = StageClock.Start();
                    try
                    {
                        CrnnForward.BiLstmGroup(M.Lstm[l], _path, _pool, x, t, y, M.Hidden, cancellationToken);
                    }
                    catch
                    {
                        ReturnAll(y);
                        throw;
                    }

                    StageClock.Stop("r2 lstm", lstmClock);
                    ReturnAll(x);
                    (x, y) = (y, x);
                }

                for (int k = 0; k < m; k++)
                {
                    long fcClock = StageClock.Start();
                    var winners = new int[t[k]];
                    var probability = new float[t[k]];
                    CrnnForward.ClassifyWinners(M, _path, _pool, x[k]!, t[k], winners, probability);
                    StageClock.Stop("r3 classifier", fcClock);
                    fcClock = StageClock.Start();
                    results[live[k]] = SplitWords(winners, probability, t[k], lines[live[k]].Width, withChars, lines[live[k]].Vertical);
                    StageClock.Stop("r4 softmax+words", fcClock);
                }
            }
            finally
            {
                ReturnAll(x);
                ReturnAll(y);
            }

            return results;
        }
        finally
        {
            ReturnAll(current);
        }
    }

    private void ReturnAll(float[]?[] arrays)
    {
        for (int i = 0; i < arrays.Length; i++)
        {
            if (arrays[i] is { } a)
            {
                _pool.Return(a);
                arrays[i] = null;
            }
        }
    }

    // The number of groups of non-space characters.
    private int CountWords(List<CharRun> runs)
    {
        int words = 0;
        bool inWord = false;
        foreach (CharRun run in runs)
        {
            bool space = _isSpace[run.Class];
            if (!space && !inWord)
            {
                words++;
            }

            inWord = !space;
        }

        return words;
    }

    internal LineWords SplitWords(float[] logits, int steps, int width, bool withChars = true, bool vertical = false)
    {
        var best = new int[steps];
        var probability = new float[steps];
        for (int t = 0; t < steps; t++)
        {
            best[t] = CrnnForward.StepWinner(_path, logits.AsSpan(t * M.Classes, M.Classes), out probability[t]);
        }

        return SplitWords(best, probability, steps, width, withChars, vertical);
    }

    // The words of a line from the winning class and probability of each step (see CrnnForward.StepWinner).
    private LineWords SplitWords(int[] best, float[] probability, int steps, int width, bool withChars, bool vertical)
    {
        List<CharRun> runs = RentRuns(steps);
        CollectRuns(best, probability, steps, runs);
        RecognizedLine line = Decode(runs);
        if (!_latinFamily)
        {
            if (_splitsByGap && !vertical && StrayMarks.Drop(runs, _isStray, _isUnspaced))
            {
                line = Decode(runs);
            }

            return SplitWordsOfFamily(runs, line, steps, width, withChars, vertical);
        }

        var words = new List<RecognizedWord>(CountWords(runs));
        StringBuilder text = t_wordText ??= new StringBuilder();
        text.Clear();
        float total = 0f;
        double stepWidth = steps == 0 ? 0 : (double)width / steps;
        int first = -1;
        for (int i = 0; i <= runs.Count; i++)
        {
            bool boundary = i == runs.Count || _isSpace[runs[i].Class];
            if (!boundary)
            {
                if (first < 0)
                {
                    first = i;
                    text.Clear();
                    total = 0f;
                }

                text.Append(M.Charset[runs[i].Class]);
                total += runs[i].MaxProbability;
                continue;
            }

            if (first < 0)
            {
                continue;
            }

            int last = i - 1;
            // A character is a run of steps; its box edge toward a neighbour is halfway across the gap between the two runs, so
            // neighbouring words tile the line. The ends of the line stop at the first and last step that fired.
            double left = first == 0 ? runs[first].First : (runs[first - 1].Last + 1 + runs[first].First) / 2.0;
            double right = last == runs.Count - 1 ? runs[last].Last + 1 : (runs[last].Last + 1 + runs[last + 1].First) / 2.0;
            string word = text.ToString();
            float raw = total / (last - first + 1);
            OcrScript script = ScriptDetector.Of(word);
            float calibrated = M.Calibration is { } c ? c.Apply(script, raw, vertical) : raw;
            // Callers that only want the text and the word boxes skip the per-character list.
            IReadOnlyList<RecognizedChar> chars = [];
            if (withChars)
            {
                var list = new List<RecognizedChar>(last - first + 1);
                for (int k = first; k <= last; k++)
                {
                    list.Add(new RecognizedChar(M.Charset[runs[k].Class], runs[k].First * stepWidth, (runs[k].Last + 1) * stepWidth, runs[k].MaxProbability));
                }

                chars = list;
            }

            words.Add(new RecognizedWord(word, (float)(left * stepWidth), (float)(right * stepWidth), calibrated, raw, script, last - first + 1, chars));
            first = -1;
        }

        return new LineWords(line.Text, line.Confidence, words);
    }

    // The share of the line image's height that one em takes: the line crop is the ink band with a quarter of its height added above and
    // below, so the ink is two thirds of the crop.
    private const double EmShare = 2.0 / 3.0;

    // Words of a recognizer for other scripts. A word ends at a space class and, where either neighbour is a character of a script written
    // without spaces (ideographs, kana, Thai), also at an empty stretch wider than 0.6 em, the same bound OnePDF uses to cut such text
    // layers into words; without it a Chinese line would be one word. Calibration is by the word's own script code.
    private LineWords SplitWordsOfFamily(List<CharRun> runs, RecognizedLine line, int steps, int width, bool withChars, bool vertical)
    {
        var words = new List<RecognizedWord>();
        double stepWidth = steps == 0 ? 0 : (double)width / steps;
        double gapBound = OneOcr.Scripts.ScriptCodes.CjkWordGapEm * EmShare * InputHeight;
        int first = -1;
        bool continues = false;
        for (int i = 0; i <= runs.Count; i++)
        {
            bool space = i < runs.Count && _isSpace[runs[i].Class];
            if (first >= 0 && i < runs.Count && !space && _splitsByGap && (_isUnspaced[runs[i].Class] || _isUnspaced[runs[i - 1].Class])
                && (runs[i].First - runs[i - 1].Last - 1) * stepWidth > gapBound)
            {
                // The pieces the page stage works on (noise rules, line cells, columns) stay as short as they always were; whether the cut is a word
                // break in the page model is decided by the stretch between the glyphs, and the pieces that are not breaks are put back together at
                // the end (see WordUnits).
                words.Add(MakeFamilyWord(runs, first, i - 1, stepWidth, withChars, vertical, continues));
                first = -1;
                continues = FiredAtEdge(runs, i) || InkGap(runs, i, stepWidth) <= gapBound;
            }

            if (i == runs.Count || space)
            {
                if (first >= 0)
                {
                    words.Add(MakeFamilyWord(runs, first, i - 1, stepWidth, withChars, vertical, continues));
                    first = -1;
                }

                continues = false;
                continue;
            }

            if (first < 0)
            {
                first = i;
            }
        }

        return new LineWords(line.Text, line.Confidence, words);
    }

    // The empty stretch between the characters of runs[i - 1] and runs[i], in pixels of the line image. A CTC run is where the network fired for a
    // character, and for these models that is a step or two near the glyph's middle with blanks on both sides, so the distance from one run to the
    // next is about a whole glyph even when the glyphs touch. The stretch is therefore taken between the glyphs' own edges: the distance between
    // the runs' centres less half the width of each glyph, a full em for ideographs, kana, Hangul and full-width marks and half an em for the rest.
    private double InkGap(List<CharRun> runs, int i, double stepWidth)
    {
        double em = EmShare * InputHeight;
        double centres = ((runs[i].First + runs[i].Last + 1) - (runs[i - 1].First + runs[i - 1].Last + 1)) / 2.0 * stepWidth;
        double halves = (((_isFullWidth[runs[i].Class] ? 1.0 : 0.5) + (_isFullWidth[runs[i - 1].Class] ? 1.0 : 0.5)) / 2.0) * em;
        return centres - halves;
    }

    // A line's first character is read at the very first step whatever the glyph's place in the crop (the network has no context to its left),
    // so its position says nothing about the gap to the second one and the pair is never cut by a gap.
    private static bool FiredAtEdge(List<CharRun> runs, int i) => i == 1 && runs[0].First <= 1;

    private RecognizedWord MakeFamilyWord(List<CharRun> runs, int first, int last, double stepWidth, bool withChars, bool vertical, bool continuesPrevious)
    {
        var text = new StringBuilder();
        float total = 0f;
        for (int k = first; k <= last; k++)
        {
            text.Append(M.Charset[runs[k].Class]);
            total += runs[k].MaxProbability;
        }

        // Edges as in the Latin split: halfway across the gap to a neighbouring run, the first and last step that fired at the line's ends.
        double left = first == 0 ? runs[first].First : (runs[first - 1].Last + 1 + runs[first].First) / 2.0;
        double right = last == runs.Count - 1 ? runs[last].Last + 1 : (runs[last].Last + 1 + runs[last + 1].First) / 2.0;
        string word = text.ToString();
        float raw = total / (last - first + 1);
        string code = OneOcr.Scripts.ScriptCodes.Dominant(word, _scripts[0]);
        float calibrated = M.Calibration is { } c ? c.Apply(code, raw, vertical) : raw;
        IReadOnlyList<RecognizedChar> chars = [];
        if (withChars)
        {
            var list = new List<RecognizedChar>(last - first + 1);
            for (int k = first; k <= last; k++)
            {
                list.Add(new RecognizedChar(M.Charset[runs[k].Class], runs[k].First * stepWidth, (runs[k].Last + 1) * stepWidth, runs[k].MaxProbability));
            }

            chars = list;
        }

        return new RecognizedWord(word, (float)(left * stepWidth), (float)(right * stepWidth), calibrated, raw, OcrScript.Latin, last - first + 1, chars, code, continuesPrevious);
    }

    /// <summary>
    /// Re-decides where the spaces of a line go from its pixels (see <see cref="WordSegmenter"/>): words the network cut across
    /// continuous ink are joined and words it fused across an empty stretch are cut. The characters are untouched. Returns
    /// <paramref name="line"/> itself when nothing changes. The line needs its per-character lists.
    /// </summary>
    internal LineWords Resegment(LineWords line, ReadOnlySpan<byte> gray, int width, int height)
    {
        int n = 0;
        foreach (RecognizedWord w in line.Words)
        {
            n += w.Chars.Count;
            if (w.Chars.Count != w.Characters)
            {
                return line;
            }
        }

        if (n < 2)
        {
            return line;
        }

        var chars = new List<RecognizedChar>(n);
        var wasSpace = new bool[n - 1];
        foreach (RecognizedWord w in line.Words)
        {
            if (chars.Count > 0)
            {
                wasSpace[chars.Count - 1] = true;
            }

            chars.AddRange(w.Chars);
        }

        bool[]? plan = WordSegmenter.Plan(chars, wasSpace, gray, width, height, _words, _frequencies);
        if (plan is null)
        {
            return line;
        }

        var words = new List<RecognizedWord>(line.Words.Count + 2);
        int original = 0, originalStart = 0;
        int first = 0;
        for (int i = 0; i < n; i++)
        {
            if (i < n - 1 && !plan[i])
            {
                continue;
            }

            // chars[first..i] is one word. It is kept as it was when it is exactly one of the network's words.
            while (original < line.Words.Count && originalStart + line.Words[original].Chars.Count <= first)
            {
                originalStart += line.Words[original].Chars.Count;
                original++;
            }

            if (original < line.Words.Count && originalStart == first && line.Words[original].Chars.Count == i - first + 1)
            {
                words.Add(line.Words[original]);
            }
            else
            {
                words.Add(BuildWord(chars, first, i));
            }

            first = i + 1;
        }

        return new LineWords(line.Text, line.RawConfidence, words);
    }

    // A word from the characters first..last of a line, with the edges of SplitWords: halfway across the gap to a neighbouring
    // character, the line's own first and last edge at the ends.
    private RecognizedWord BuildWord(List<RecognizedChar> chars, int first, int last)
    {
        var text = new StringBuilder();
        float total = 0f;
        var list = new List<RecognizedChar>(last - first + 1);
        for (int k = first; k <= last; k++)
        {
            text.Append(chars[k].Text);
            total += chars[k].Probability;
            list.Add(chars[k]);
        }

        double left = first == 0 ? chars[first].X0 : (chars[first - 1].X1 + chars[first].X0) / 2.0;
        double right = last == chars.Count - 1 ? chars[last].X1 : (chars[last].X1 + chars[last + 1].X0) / 2.0;
        string word = text.ToString();
        float raw = total / (last - first + 1);
        OcrScript script = ScriptDetector.Of(word);
        float calibrated = M.Calibration is { } c ? c.Apply(script, raw) : raw;
        return new RecognizedWord(word, (float)left, (float)right, calibrated, raw, script, last - first + 1, list);
    }

    // Greedy CTC (Graves et al. 2006, sec. 3.1): arg-max per step (lowest index on ties), merge repeats, drop blanks. A run is
    // the steps of one emitted character; its probability is the largest softmax probability of its class over the run.
    private void CollectRuns(float[] logits, int steps, List<CharRun> runs)
    {
        var best = new int[steps];
        var probability = new float[steps];
        for (int t = 0; t < steps; t++)
        {
            best[t] = CrnnForward.StepWinner(_path, logits.AsSpan(t * M.Classes, M.Classes), out probability[t]);
        }

        CollectRuns(best, probability, steps, runs);
    }

    private static void CollectRuns(int[] winners, float[] probability, int steps, List<CharRun> runs)
    {
        int last = 0;
        int runFirst = 0;
        float runMax = 0f;
        for (int t = 0; t < steps; t++)
        {
            int best = winners[t];
            if (best != last && last != 0)
            {
                runs.Add(new CharRun(last, runFirst, t - 1, runMax));
            }

            if (best != 0)
            {
                float p = probability[t];
                if (best != last)
                {
                    runFirst = t;
                    runMax = p;
                }
                else if (p > runMax)
                {
                    runMax = p;
                }
            }

            last = best;
        }

        if (last != 0)
        {
            runs.Add(new CharRun(last, runFirst, steps - 1, runMax));
        }
    }
}

/// <summary>One emitted character of a greedy decoding: its class, the first and last step of its run, and the run's largest probability.</summary>
internal readonly record struct CharRun(int Class, int First, int Last, float MaxProbability);

/// <summary>A word of a line: x edges in pixels of the line image, calibrated and raw confidence, script, and the number of characters it was built from.</summary>
internal readonly record struct RecognizedWord(
    string Text, float X0, float X1, float Confidence, float RawConfidence, OcrScript Script, int Characters, IReadOnlyList<RecognizedChar> Chars, string? ScriptCode = null, bool ContinuesPrevious = false);

/// <summary>One character of a recognized word: its text, the extent of its run of steps in pixels of the line image, and the run's largest probability.</summary>
internal readonly record struct RecognizedChar(string Text, double X0, double X1, float Probability);

/// <summary>A decoded line with its words. <c>RawConfidence</c> is the whole-line rule of <see cref="RecognizedLine"/>.</summary>
internal sealed record LineWords(string Text, float RawConfidence, IReadOnlyList<RecognizedWord> Words);

/// <summary>
/// The network of a recognizer. Without a loader it is the model as given. With one, only the metadata (charset, scripts, input, curves) is kept after the
/// model was validated, and the weights, which are most of the memory of a model, are read again by the loader on the first line the recognizer reads;
/// an engine with several families then holds only the weights of the families its pages use. Thread-safe.
/// </summary>
internal sealed class ModelHolder
{
    private readonly Lazy<CrnnModel>? _lazy;
    private readonly CrnnModel? _model;

    public ModelHolder(CrnnModel model, Func<CrnnModel>? reload)
    {
        if (reload is null)
        {
            _model = model;
            Meta = model;
            return;
        }

        Meta = new CrnnModel
        {
            Input = model.Input,
            Charset = model.Charset,
            Scripts = model.Scripts,
            Calibration = model.Calibration,
            ReportCalibration = model.ReportCalibration,
            Conv = [],
            Hidden = model.Hidden,
            Lstm = [],
            FcWeight = [],
            FcBias = [],
        };
        _lazy = new Lazy<CrnnModel>(
            () =>
            {
                CrnnModel loaded = reload();
                // Reading the file left its bytes and the half-precision tensors behind as large arrays; give them back now rather than carry them
                // through the rest of the page.
                GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: false);
                return loaded;
            },
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    /// <summary>The model without weights when it is read lazily; the model itself otherwise.</summary>
    public CrnnModel Meta { get; }

    public CrnnModel Get() => _model ?? _lazy!.Value;
}

/// <summary>A line image for <see cref="LineRecognizer.RecognizeWordsGroup"/>: grayscale pixels (the first <c>height * width</c> are the line) and the width.</summary>
/// <remarks><c>Vertical</c> marks a line that was cut turned a quarter turn: its words take the calibration curve named for vertical lines when the model has one.</remarks>
internal readonly record struct LineImage(Gray8[] Pixels, int Width, bool Vertical = false);
