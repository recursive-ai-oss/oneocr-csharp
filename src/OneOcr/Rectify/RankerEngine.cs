using System.Text.Json;
using OneOcr.Decoding;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;

namespace OneOcr.Rectify;

/// <summary>
/// A <c>docrank-v1</c> model: the probability that one candidate outline is the document, from the candidate's two straightened crops (a tight one and a wider one that shows
/// its surroundings), four strips of the picture along its sides and a vector of candidate features (docs/spec/document-ranker-v1.md). Every layer type exists in the kernels
/// already: convolution blocks of the recognizers (one trunk over the two-channel crops, one over each strip), means and maxima over columns and sides, two linear layers, a softmax.
/// Immutable apart from its scratch pool; thread-safe; the same result on every kernel path and at every degree of parallelism.
/// </summary>
internal sealed class RankerEngine
{
    /// <summary>Width and height of the two crops.</summary>
    public const int CropSize = DocumentCrop.Size;

    private readonly ConvBlock[]? _crop;
    private readonly ConvBlock[]? _strip;
    private readonly ModelInput _input;
    private readonly float[] _fc1Weight, _fc1Bias, _fc2Weight, _fc2Bias;
    private readonly int _hidden, _stripWidth, _cropWidth;
    private readonly bool _colMeanMax, _sideMeanMax;
    private readonly float _temperature;
    private readonly KernelPath _path;
    private readonly OcrLimits _limits;
    private readonly BufferPool<float> _pool = new(1L << 24, sizeof(float));

    private RankerEngine(
        ConvBlock[]? crop, ConvBlock[]? strip, ModelInput input, float[] fc1Weight, float[] fc1Bias, float[] fc2Weight, float[] fc2Bias, int hidden, int features, bool colMeanMax,
        bool sideMeanMax, float temperature, IReadOnlyList<string> sources, int[] sourceFeature, int candidateMax, int paleKeep, float threshold, float? strictThreshold, OcrLimits limits)
    {
        SourceFeature = sourceFeature;
        CandidateMax = candidateMax;
        PaleKeep = paleKeep;
        _crop = crop;
        _strip = strip;
        _input = input;
        _fc1Weight = fc1Weight;
        _fc1Bias = fc1Bias;
        _fc2Weight = fc2Weight;
        _fc2Bias = fc2Bias;
        _hidden = hidden;
        Features = features;
        _colMeanMax = colMeanMax;
        _sideMeanMax = sideMeanMax;
        _temperature = temperature;
        Sources = sources;
        Threshold = threshold;
        StrictThreshold = strictThreshold;
        _limits = limits;
        _path = Dispatch.Best;
        _cropWidth = crop is null ? 0 : crop[^1].Out;
        _stripWidth = strip is null ? 0 : strip[^1].Out * (colMeanMax ? 2 : 1) * (sideMeanMax ? 2 : 1);
        InputWidth = _stripWidth + _cropWidth + features;
    }

    /// <summary>The number of candidate features the model reads.</summary>
    public int Features { get; }

    /// <summary>The candidate sources in the order of their one-hot slots (<c>config.sources</c>).</summary>
    public IReadOnlyList<string> Sources { get; }

    /// <summary>The index of each source slot's one-hot feature (<c>config.source_feature</c>; slot i is feature i when the file gives none).</summary>
    public IReadOnlyList<int> SourceFeature { get; }

    /// <summary>The most candidates of one picture that are scored (<c>config.candidates.max</c>; 12 when the file gives none).</summary>
    public int CandidateMax { get; }

    /// <summary>The most pale-sheet candidates that join the list after the others (<c>config.candidates.pale_keep</c>); 0 when the file has no <c>pale</c> source.</summary>
    public int PaleKeep { get; }

    /// <summary>The least probability at which a picture's best candidate counts as the document (<c>config.postprocess.threshold</c>).</summary>
    public float Threshold { get; }

    /// <summary>The stricter operating point (<c>config.postprocess.thresholds.fp1</c>), or null when the file has none.</summary>
    public float? StrictThreshold { get; }

    /// <summary>Whether the model reads the four edge strips.</summary>
    public bool UsesStrips => _strip is not null;

    /// <summary>Whether the model reads the two crops.</summary>
    public bool UsesCrops => _crop is not null;

    private int InputWidth { get; }

    public static RankerEngine FromContainer(ModelContainer container, OcrLimits limits)
    {
        ArgumentNullException.ThrowIfNull(container);
        ArgumentNullException.ThrowIfNull(limits);
        if (container.Architecture != ModelContainer.DocRankArchitecture)
        {
            throw new OcrModelException($"Unknown architecture '{container.Architecture}'; the candidate ranker reads '{ModelContainer.DocRankArchitecture}'.");
        }

        RankConfigDto config;
        try
        {
            config = container.ConfigElement.Deserialize(ManifestJsonContext.Default.RankConfigDto) ?? throw new OcrModelException("The model configuration is null.");
        }
        catch (JsonException ex)
        {
            throw new OcrModelException("The model configuration is not valid: " + ex.Message, ex);
        }

        if (container.Input.Channels != 2)
        {
            throw new OcrModelException("input.channels must be 2 (the tight and the wide crop).");
        }

        if (container.Input.Height != CropSize)
        {
            throw new OcrModelException($"A candidate ranker reads {CropSize} x {CropSize} crops: input.height must be {CropSize}.");
        }

        if (config.Classes != 2 || container.Charset.Count != 3)
        {
            throw new OcrModelException("config.classes must be 2 (not-document, document) and the charset a blank entry and the two names.");
        }

        if (!(config.Temperature > 0) || !double.IsFinite(config.Temperature))
        {
            throw new OcrModelException("config.temperature must be a positive number.");
        }

        if (config.Hidden < 1 || config.Hidden > limits.MaxLayerWidth)
        {
            throw new OcrModelException($"config.hidden must be between 1 and {limits.MaxLayerWidth}.");
        }

        if (config.ColPool is not (null or "mean" or "meanmax") || config.SidePool is not (null or "mean" or "meanmax"))
        {
            throw new OcrModelException("config.col_pool and config.side_pool must be mean or meanmax.");
        }

        if (!config.UseCrops && !config.UseStrips)
        {
            throw new OcrModelException("The model must read the crops, the strips or both.");
        }

        // Sources: the model's one-hot slots. Names are plain text; the count is bounded so a feature vector can hold them.
        List<string> sources = config.Sources ?? [];
        if (sources.Count > RankerFeatures.MaxSources || sources.Any(s => s is null or { Length: 0 or > 64 }))
        {
            throw new OcrModelException($"config.sources holds at most {RankerFeatures.MaxSources} names of 1 to 64 characters.");
        }

        if (sources.Distinct(StringComparer.Ordinal).Count() != sources.Count || sources.Count is not (RankerFeatures.SourceSlots or RankerFeatures.SourceSlots + 1))
        {
            throw new OcrModelException($"config.sources must list {RankerFeatures.SourceSlots} or {RankerFeatures.SourceSlots + 1} distinct slots.");
        }

        // Each slot's one-hot feature: the first nine slots sit at features 0 to 8, a tenth (the pale-sheet source) at 35, after the 26 shared features.
        int[] sourceFeature;
        if (config.SourceFeature is { } given)
        {
            if (given.Count != sources.Count || given.Distinct().Count() != given.Count || given.Any(i => i < 0 || (i >= RankerFeatures.SourceSlots && i < RankerFeatures.Count) || i >= RankerFeatures.Count + 1))
            {
                throw new OcrModelException("config.source_feature must give each source a distinct feature index in 0 to 8 or 35.");
            }

            sourceFeature = [.. given];
        }
        else
        {
            if (sources.Count != RankerFeatures.SourceSlots)
            {
                throw new OcrModelException("config.source_feature is required when the model lists more than nine sources.");
            }

            sourceFeature = [.. Enumerable.Range(0, sources.Count)];
        }

        int expectedFeatures = RankerFeatures.Count + (sourceFeature.Any(i => i >= RankerFeatures.Count) ? 1 : 0);
        if (config.NFeatures != expectedFeatures)
        {
            throw new OcrModelException($"This reader computes {expectedFeatures} candidate features for these sources; the model declares {config.NFeatures}.");
        }

        int candidateMax = RankerFeatures.MaxCandidates, paleKeep = 0;
        bool hasPale = sources.Contains("pale");
        if (config.Candidates is { } list)
        {
            if (list.Max < 1 || list.Max > RankerFeatures.MaxListed || list.PaleKeep < 0 || list.PaleKeep > RankerFeatures.MaxListed)
            {
                throw new OcrModelException($"config.candidates.max must be 1 to {RankerFeatures.MaxListed} and pale_keep 0 to {RankerFeatures.MaxListed}.");
            }

            if (hasPale && list.PaleKeep > 0 && !list.PaleLast)
            {
                throw new OcrModelException("config.candidates.pale_last must be true: the pale-sheet candidates follow the others.");
            }

            candidateMax = list.Max;
            paleKeep = hasPale ? list.PaleKeep : 0;
        }

        ConvBlock[]? crop = null, strip = null;
        int features = config.NFeatures;
        int cropWidth = 0, stripWidth = 0;
        if (config.UseCrops)
        {
            crop = CrnnModel.ReadConvBlocks(container, config.Conv, limits, 2, CropSize, "conv");
            RequireOneColumn(crop, CropSize, "crop");
            cropWidth = crop[^1].Out;
        }

        bool colMeanMax = config.ColPool == "meanmax", sideMeanMax = config.SidePool == "meanmax";
        if (config.UseStrips)
        {
            if (config.StripConv is not { Count: > 0 } sc)
            {
                throw new OcrModelException("config.strip_conv is required when the model reads the strips.");
            }

            strip = CrnnModel.ReadConvBlocks(container, sc, limits, 1, DocumentStrips.Rows, "strip");
            stripWidth = strip[^1].Out * (colMeanMax ? 2 : 1) * (sideMeanMax ? 2 : 1);
            // The strips must leave at least one column; the activation size is checked again by the forward pass.
            int w = DocumentStrips.Length;
            foreach (ConvBlock b in strip)
            {
                w = (w + (2 * b.PadW) - b.KernelW + 1) / b.PoolW;
            }

            if (w < 1)
            {
                throw new OcrModelException("The strip convolution blocks leave no columns for a 24 x 96 strip.");
            }
        }

        int inWidth = checked(stripWidth + cropWidth + features);
        float threshold = Probability(config.Postprocess?.Threshold, "threshold") ?? throw new OcrModelException("config.postprocess.threshold is required.");
        float? strict = null;
        if (config.Postprocess?.Thresholds is { } named && named.TryGetValue("fp1", out double fp1))
        {
            strict = Probability(fp1, "thresholds.fp1");
        }

        return new RankerEngine(
            crop, strip, container.Input, CrnnModel.ReadChecked(container, "fc1.weight", config.Hidden, inWidth), CrnnModel.ReadChecked(container, "fc1.bias", config.Hidden),
            CrnnModel.ReadChecked(container, "fc2.weight", 2, config.Hidden), CrnnModel.ReadChecked(container, "fc2.bias", 2), config.Hidden, features, colMeanMax, sideMeanMax,
            (float)config.Temperature, sources, sourceFeature, candidateMax, paleKeep, threshold, strict, limits);
    }

    private static void RequireOneColumn(ConvBlock[] blocks, int size, string name)
    {
        int w = size;
        foreach (ConvBlock b in blocks)
        {
            w = (w + (2 * b.PadW) - b.KernelW + 1) / b.PoolW;
        }

        if (w != 1)
        {
            throw new OcrModelException($"The {name} convolution blocks must reduce the {size} x {size} crop to one column.");
        }
    }

    private static float? Probability(double? value, string name)
    {
        if (value is null)
        {
            return null;
        }

        if (!(value > 0 && value < 1))
        {
            throw new OcrModelException($"config.postprocess.{name} must be a probability between 0 and 1.");
        }

        return (float)value.Value;
    }

    /// <summary>Normalizes 8-bit gray with the model's mean and standard deviation (a 256-entry table).</summary>
    private float[] Table()
    {
        var table = new float[256];
        for (int p = 0; p < 256; p++)
        {
            table[p] = ((p / 255f) - _input.Mean) / _input.Std;
        }

        return table;
    }

    /// <summary>The crop trunk's input: the tight and the wide crop as two channels, channels-last.</summary>
    internal float[] BuildCropInput(ReadOnlySpan<byte> tight, ReadOnlySpan<byte> wide)
    {
        int n = CropSize * CropSize;
        var input = new float[n * 2];
        float[] table = Table();
        for (int i = 0; i < n; i++)
        {
            input[2 * i] = table[tight[i]];
            input[(2 * i) + 1] = table[wide[i]];
        }

        return input;
    }

    /// <summary>
    /// Runs the network and returns the class scores before the softmax (not-document, document), recording the layers in <paramref name="trace"/> when given
    /// (<c>strip.&lt;i&gt;</c> as <c>[4, C, H, W]</c>, <c>strips</c>, <c>conv.&lt;i&gt;</c>, <c>mean</c>, <c>fc1</c>).
    /// </summary>
    /// <param name="tight">96 x 96 gray: the candidate's crop with the standard margin.</param>
    /// <param name="wide">96 x 96 gray: the same quad with the wide margin.</param>
    /// <param name="strips">4 x 24 x 96 gray: the edge strips of the four sides.</param>
    /// <param name="features">The candidate's features, <see cref="Features"/> values.</param>
    /// <param name="degree">Degree of parallelism inside the network.</param>
    /// <param name="trace">Receives the layers when not null.</param>
    /// <param name="cancellationToken">Cancels the pass.</param>
    /// <param name="path">A kernel path to force, or null for the best available.</param>
    internal float[] Logits(
        ReadOnlySpan<byte> tight, ReadOnlySpan<byte> wide, ReadOnlySpan<byte> strips, ReadOnlySpan<float> features, int degree, ForwardTrace? trace, CancellationToken cancellationToken,
        KernelPath? path = null)
    {
        KernelPath kernel = path ?? _path;
        int cropPixels = CropSize * CropSize;
        if (tight.Length != cropPixels || wide.Length != cropPixels)
        {
            throw new ArgumentException("Each crop must be 96 x 96 pixels.");
        }

        if (strips.Length != 4 * DocumentStrips.Rows * DocumentStrips.Length)
        {
            throw new ArgumentException("The strips must be 4 x 24 x 96 pixels.");
        }

        if (features.Length != Features)
        {
            throw new ArgumentException($"The model reads {Features} features.", nameof(features));
        }

        var joined = new float[InputWidth];
        int at = 0;
        if (_strip is not null)
        {
            StripVector(strips, kernel, degree, trace, cancellationToken).CopyTo(joined, at);
            at += _stripWidth;
        }

        if (_crop is not null)
        {
            float[] input = BuildCropInput(tight, wide);
            float[]? sequence = CrnnForward.ConvStack(
                _crop, CropSize, _ => { }, kernel, degree, _pool, input, CropSize, _limits, trace, out int steps, cancellationToken, 2)
                ?? throw new OcrModelException("The convolution blocks leave no columns for a 96 x 96 crop.");
            try
            {
                // Mean over the remaining columns: float32 sum left to right per channel, divided by the column count.
                var mean = new float[_cropWidth];
                for (int t = 0; t < steps; t++)
                {
                    for (int c = 0; c < _cropWidth; c++)
                    {
                        mean[c] += sequence[(t * _cropWidth) + c];
                    }
                }

                for (int c = 0; c < _cropWidth; c++)
                {
                    mean[c] /= steps;
                }

                trace?.Add("mean", mean, _cropWidth);
                mean.CopyTo(joined, at);
            }
            finally
            {
                _pool.Return(sequence);
            }

            at += _cropWidth;
        }

        features.CopyTo(joined.AsSpan(at));
        var hidden = new float[_hidden];
        Gemm.NT(kernel, joined, InputWidth, _fc1Weight, InputWidth, 1, _hidden, InputWidth, _fc1Bias, hidden, _hidden, 1);
        for (int i = 0; i < hidden.Length; i++)
        {
            // ReLU; a NaN becomes 0 like in the convolution blocks (a comparison with NaN is false).
            hidden[i] = hidden[i] > 0f ? hidden[i] : 0f;
        }

        trace?.Add("fc1", hidden, _hidden);
        var logits = new float[2];
        Gemm.NT(kernel, hidden, _hidden, _fc2Weight, _hidden, 1, 2, _hidden, _fc2Bias, logits, 2, 1);
        trace?.Add("logits", logits, 2);
        return logits;
    }

    // The strip trunk on each of the four sides, a mean (and maximum) over the columns, then a mean (and maximum) over the sides.
    private float[] StripVector(ReadOnlySpan<byte> strips, KernelPath kernel, int degree, ForwardTrace? trace, CancellationToken cancellationToken)
    {
        ConvBlock[] blocks = _strip!;
        int per = DocumentStrips.Rows * DocumentStrips.Length;
        float[] table = Table();
        int c = blocks[^1].Out;
        int side = c * (_colMeanMax ? 2 : 1);
        var sides = new float[4 * side];
        ForwardTrace?[] traces = trace is null ? new ForwardTrace?[4] : [new(), new(), new(), new()];
        for (int k = 0; k < 4; k++)
        {
            var input = new float[per];
            for (int i = 0; i < per; i++)
            {
                input[i] = table[strips[(k * per) + i]];
            }

            float[]? sequence = CrnnForward.ConvStack(
                blocks, DocumentStrips.Rows, _ => { }, kernel, degree, _pool, input, DocumentStrips.Length, _limits, traces[k], out int steps, cancellationToken, 1)
                ?? throw new OcrModelException("The strip convolution blocks leave no columns for a 24 x 96 strip.");
            try
            {
                for (int ch = 0; ch < c; ch++)
                {
                    float sum = 0f, max = float.NegativeInfinity;
                    for (int t = 0; t < steps; t++)
                    {
                        float v = sequence[(t * c) + ch];
                        sum += v;
                        max = v > max ? v : max;
                    }

                    sides[(k * side) + ch] = sum / steps;
                    if (_colMeanMax)
                    {
                        sides[(k * side) + c + ch] = max;
                    }
                }
            }
            finally
            {
                _pool.Return(sequence);
            }
        }

        if (trace is not null)
        {
            for (int i = 0; i < blocks.Length; i++)
            {
                // [4, C, H, W]: the four sides' layer outputs one after the other.
                (int[] shape, float[] first) = traces[0]!.Layers[$"conv.{i}"];
                var all = new float[4 * first.Length];
                for (int k = 0; k < 4; k++)
                {
                    traces[k]!.Layers[$"conv.{i}"].Data.CopyTo(all, k * first.Length);
                }

                trace.Add($"strip.{i}", all, [4, .. shape]);
            }
        }

        // Over the four sides: mean (sum in side order, divided by four), then, with meanmax, the maximum; mean first.
        int outWidth = side * (_sideMeanMax ? 2 : 1);
        var result = new float[outWidth];
        for (int j = 0; j < side; j++)
        {
            float sum = 0f, max = float.NegativeInfinity;
            for (int k = 0; k < 4; k++)
            {
                float v = sides[(k * side) + j];
                sum += v;
                max = v > max ? v : max;
            }

            result[j] = sum / 4f;
            if (_sideMeanMax)
            {
                result[side + j] = max;
            }
        }

        trace?.Add("strips", result, outWidth);
        return result;
    }

    /// <summary>The probability that the candidate is the document: <c>softmax(logits / temperature)[1]</c> with the library's own exponential, in float32.</summary>
    public float Probability(ReadOnlySpan<byte> tight, ReadOnlySpan<byte> wide, ReadOnlySpan<byte> strips, ReadOnlySpan<float> features, int degree, CancellationToken cancellationToken)
    {
        float[] l = Logits(tight, wide, strips, features, degree, null, cancellationToken);
        return Softmax(l[0], l[1], _temperature);
    }

    internal static float Softmax(float notDocument, float document, float temperature)
    {
        // p(document) = 1 / (1 + exp((l0 - l1) / T)); written with the smaller exponent so that tiny probabilities keep their precision.
        float d = (notDocument - document) / temperature;
        return d >= 0f ? FastMath.Exp(-d) / (1f + FastMath.Exp(-d)) : 1f / (1f + FastMath.Exp(d));
    }
}
