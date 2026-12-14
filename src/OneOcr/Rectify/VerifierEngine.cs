using System.Text.Json;
using OneOcr.Decoding;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;

namespace OneOcr.Rectify;

/// <summary>
/// A <c>docverify-v1</c> model: the probability that a straightened candidate outline (a 96 x 96 gray crop plus the candidate's aspect ratio) is the document.
/// The convolution blocks of the recognizers over a two-channel input, a mean over the remaining columns, a linear layer and a softmax; every layer type exists in the
/// kernels already. Immutable apart from its scratch pool; thread-safe; the same result on every kernel path and at every degree of parallelism.
/// </summary>
internal sealed class VerifierEngine
{
    private readonly ConvBlock[] _conv;
    private readonly ModelInput _input;
    private readonly float[] _fcWeight, _fcBias;
    private readonly float _temperature;
    private readonly int _features;
    private readonly bool _aspectChannel;
    private readonly KernelPath _path;
    private readonly OcrLimits _limits;
    private readonly BufferPool<float> _pool = new(1L << 24, sizeof(float));

    private VerifierEngine(ConvBlock[] conv, ModelInput input, float[] fcWeight, float[] fcBias, float temperature, bool aspectChannel, float threshold, float? strictThreshold, OcrLimits limits)
    {
        _conv = conv;
        _input = input;
        _fcWeight = fcWeight;
        _fcBias = fcBias;
        _temperature = temperature;
        _features = conv[^1].Out;
        _aspectChannel = aspectChannel;
        Threshold = threshold;
        StrictThreshold = strictThreshold;
        _limits = limits;
        _path = Dispatch.Best;
    }

    /// <summary>The least probability at which the best candidate counts as the document (<c>config.postprocess.threshold</c>).</summary>
    public float Threshold { get; }

    /// <summary>The stricter operating point (<c>config.postprocess.thresholds.fp1</c>), or null when the file has none.</summary>
    public float? StrictThreshold { get; }

    public static VerifierEngine FromContainer(ModelContainer container, OcrLimits limits)
    {
        ArgumentNullException.ThrowIfNull(container);
        ArgumentNullException.ThrowIfNull(limits);
        if (container.Architecture != ModelContainer.DocVerifyArchitecture)
        {
            throw new OcrModelException($"Unknown architecture '{container.Architecture}'; the candidate verifier reads '{ModelContainer.DocVerifyArchitecture}'.");
        }

        VerifyConfigDto config;
        try
        {
            config = container.ConfigElement.Deserialize(ManifestJsonContext.Default.VerifyConfigDto) ?? throw new OcrModelException("The model configuration is null.");
        }
        catch (JsonException ex)
        {
            throw new OcrModelException("The model configuration is not valid: " + ex.Message, ex);
        }

        int channels = config.AspectChannel ? 2 : 1;
        if (container.Input.Channels != channels)
        {
            throw new OcrModelException($"input.channels must be {channels} for this configuration.");
        }

        if (container.Input.Height != DocumentCrop.Size)
        {
            throw new OcrModelException($"A candidate verifier reads {DocumentCrop.Size} x {DocumentCrop.Size} crops: input.height must be {DocumentCrop.Size}.");
        }

        if (config.Classes != 2 || container.Charset.Count != 3)
        {
            throw new OcrModelException("config.classes must be 2 (not-document, document) and the charset a blank entry and the two names.");
        }

        if (!(config.Temperature > 0) || !double.IsFinite(config.Temperature))
        {
            throw new OcrModelException("config.temperature must be a positive number.");
        }

        // The activations of the widest block are checked against the limits by the forward pass; the blocks must leave exactly one column.
        ConvBlock[] conv = CrnnModel.ReadConvBlocks(container, config.Conv, limits);
        int w = DocumentCrop.Size;
        foreach (ConvBlock b in conv)
        {
            w = (w + (2 * b.PadW) - b.KernelW + 1) / b.PoolW;
        }

        if (w != 1)
        {
            throw new OcrModelException("The convolution blocks must reduce the 96 x 96 crop to one column.");
        }

        float threshold = Probability(config.Postprocess?.Threshold, "threshold") ?? throw new OcrModelException("config.postprocess.threshold is required.");
        float? strict = null;
        if (config.Postprocess?.Thresholds is { } named && named.TryGetValue("fp1", out double fp1))
        {
            strict = Probability(fp1, "thresholds.fp1");
        }

        int features = conv[^1].Out;
        return new VerifierEngine(
            conv, container.Input, CrnnModel.ReadChecked(container, "fc.weight", 2, features), CrnnModel.ReadChecked(container, "fc.bias", 2),
            (float)config.Temperature, config.AspectChannel, threshold, strict, limits);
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

    /// <summary>The input of the network for a crop: channel 0 is the normalized gray crop, channel 1 the constant plane <c>clamp(ln(aspect), -2, 2) / 2</c>; channels-last.</summary>
    internal float[] BuildInput(ReadOnlySpan<byte> crop, double aspect)
    {
        int n = DocumentCrop.Size * DocumentCrop.Size;
        var input = new float[n * (_aspectChannel ? 2 : 1)];
        Span<float> table = stackalloc float[256];
        for (int p = 0; p < 256; p++)
        {
            table[p] = ((p / 255f) - _input.Mean) / _input.Std;
        }

        float plane = 0f;
        if (_aspectChannel)
        {
            // The library's own logarithm, so the plane does not depend on the platform's math library.
            double ln = double.IsFinite(aspect) && aspect > 0 ? DetMath.Log(aspect) : 0.0;
            plane = (float)(Math.Clamp(ln, -2.0, 2.0) / 2.0);
        }

        for (int i = 0; i < n; i++)
        {
            if (_aspectChannel)
            {
                input[2 * i] = table[crop[i]];
                input[(2 * i) + 1] = plane;
            }
            else
            {
                input[i] = table[crop[i]];
            }
        }

        return input;
    }

    /// <summary>Runs the network and returns the class scores before the softmax (not-document, document), recording the layers in <paramref name="trace"/> when given.</summary>
    internal float[] Logits(ReadOnlySpan<byte> crop, double aspect, int degree, ForwardTrace? trace, CancellationToken cancellationToken, KernelPath? path = null)
    {
        KernelPath kernel = path ?? _path;
        if (crop.Length != DocumentCrop.Size * DocumentCrop.Size)
        {
            throw new ArgumentException("The crop must be 96 x 96 pixels.", nameof(crop));
        }

        float[] input = BuildInput(crop, aspect);
        float[]? sequence = CrnnForward.ConvStack(
            _conv, DocumentCrop.Size, _ => { }, kernel, degree, _pool, input, DocumentCrop.Size, _limits, trace, out int steps, cancellationToken, _aspectChannel ? 2 : 1);
        if (sequence is null)
        {
            throw new OcrModelException("The convolution blocks leave no columns for a 96 x 96 crop.");
        }

        try
        {
            // Mean over the remaining columns: float32 sum left to right per channel, divided by the column count.
            var mean = new float[_features];
            for (int t = 0; t < steps; t++)
            {
                for (int c = 0; c < _features; c++)
                {
                    mean[c] += sequence[(t * _features) + c];
                }
            }

            for (int c = 0; c < _features; c++)
            {
                mean[c] /= steps;
            }

            trace?.Add("mean", mean, _features);
            var logits = new float[2];
            Gemm.NT(kernel, mean, _features, _fcWeight, _features, 1, 2, _features, _fcBias, logits, 2, 1);
            trace?.Add("fc", logits, 2);
            return logits;
        }
        finally
        {
            _pool.Return(sequence);
        }
    }

    /// <summary>The probability that the crop shows the document: <c>softmax(logits / temperature)[1]</c> with the library's own exponential, in float32.</summary>
    public float Probability(ReadOnlySpan<byte> crop, double aspect, int degree, CancellationToken cancellationToken)
    {
        float[] l = Logits(crop, aspect, degree, null, cancellationToken);
        return Softmax(l[0], l[1], _temperature);
    }

    internal static float Softmax(float notDocument, float document, float temperature)
    {
        // p(document) = 1 / (1 + exp((l0 - l1) / T)); written with the smaller exponent so that tiny probabilities keep their precision.
        float d = (notDocument - document) / temperature;
        return d >= 0f ? FastMath.Exp(-d) / (1f + FastMath.Exp(-d)) : 1f / (1f + FastMath.Exp(d));
    }
}
