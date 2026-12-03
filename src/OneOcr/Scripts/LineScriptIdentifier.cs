using System.Text.Json;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Scripts;

namespace OneOcr;

/// <summary>
/// An <see cref="IScriptIdentifier"/> that runs a <c>script-id-v0</c> model: the convolution blocks of the recognizers, a mean over the line's columns,
/// a linear layer and a softmax with a fitted temperature. The model's classes name the script of the recognizer that reads the line (several
/// classes may share one script, for example Simplified and Traditional Chinese). Results are the same on every kernel path and at every
/// degree of parallelism, and an instance can be shared by any number of threads.
/// </summary>
public sealed class LineScriptIdentifier : IScriptIdentifier
{
    private readonly ConvBlock[] _conv;
    private readonly ModelInput _input;
    private readonly float[] _fcWeight, _fcBias;
    private readonly string[] _scripts;
    private readonly float _temperature;
    private readonly int _features;
    private readonly KernelPath _path;
    private readonly OcrLimits _limits;
    private readonly BufferPool<float> _pool = new(1L << 26, sizeof(float));

    private LineScriptIdentifier(ConvBlock[] conv, ModelInput input, float[] fcWeight, float[] fcBias, string[] scripts, float temperature, OcrLimits limits)
    {
        _conv = conv;
        _input = input;
        _fcWeight = fcWeight;
        _fcBias = fcBias;
        _scripts = scripts;
        _temperature = temperature;
        _features = conv[^1].Out;
        _limits = limits;
        _path = Dispatch.Best;
    }

    /// <summary>The input height in pixels the model reads; a line given at another height is not identified.</summary>
    public int InputHeight => _input.Height;

    /// <summary>The scripts the model's classes route to, one entry per class, in class order.</summary>
    public IReadOnlyList<string> ClassScripts => _scripts;

    /// <summary>Loads a <c>script-id-v0</c> model file.</summary>
    /// <param name="path">The model container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The identifier.</returns>
    /// <exception cref="OcrModelException">The file is malformed or is not a <c>script-id-v0</c> model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static LineScriptIdentifier Load(string path, OcrLimits? limits = null) => FromContainer(ModelContainer.Load(path, limits), limits);

    /// <summary>Loads a <c>script-id-v0</c> model from a stream.</summary>
    /// <param name="model">A stream positioned at the start of the container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The identifier.</returns>
    /// <exception cref="OcrModelException">The data is malformed or is not a <c>script-id-v0</c> model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static LineScriptIdentifier Load(Stream model, OcrLimits? limits = null) => FromContainer(ModelContainer.Load(model, limits), limits);

    /// <summary>Builds the identifier from a parsed container.</summary>
    /// <param name="container">The container; its architecture must be <c>script-id-v0</c>.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The identifier.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="container"/> is null.</exception>
    /// <exception cref="OcrModelException">The container is not a valid <c>script-id-v0</c> model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static LineScriptIdentifier FromContainer(ModelContainer container, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(container);
        limits ??= OcrLimits.Default;
        if (container.Architecture != "script-id-v0")
        {
            throw new OcrModelException($"Unknown architecture '{container.Architecture}'; the script identifier reads 'script-id-v0'.");
        }

        if (container.Input.Channels != 1)
        {
            throw new OcrModelException("script-id-v0 reads grayscale input; input.channels must be 1.");
        }

        ScriptIdConfigDto config;
        try
        {
            config = container.ConfigElement.Deserialize(ManifestJsonContext.Default.ScriptIdConfigDto) ?? throw new OcrModelException("The model configuration is null.");
        }
        catch (JsonException ex)
        {
            throw new OcrModelException("The model configuration is not valid: " + ex.Message, ex);
        }

        if (config.Classes < 1 || config.Labels.Count != config.Classes || container.Charset.Count != config.Classes + 1)
        {
            throw new OcrModelException("config.classes, config.labels and the charset (a blank entry, then one name per class) must agree.");
        }

        if (!(config.Temperature > 0) || !double.IsFinite(config.Temperature))
        {
            throw new OcrModelException("config.temperature must be a positive number.");
        }

        ConvBlock[] conv = CrnnModel.ReadConvBlocks(container, config.Conv, limits);
        int features = conv[^1].Out;
        var scripts = new string[config.Classes];
        for (int i = 0; i < scripts.Length; i++)
        {
            string code = config.Labels[i].Script;
            if (!ScriptCodes.IsWellFormed(code))
            {
                throw new OcrModelException($"Label {i} names '{code}', which is not an ISO 15924 script code.");
            }

            scripts[i] = code;
        }

        return new LineScriptIdentifier(
            conv, container.Input, CrnnModel.ReadChecked(container, "fc.weight", config.Classes, features), CrnnModel.ReadChecked(container, "fc.bias", config.Classes),
            scripts, (float)config.Temperature, limits);
    }

    /// <inheritdoc />
    public ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
    {
        float[] probabilities = Probabilities(gray, width, height);
        if (probabilities.Length == 0)
        {
            return new ScriptGuess(null, 0f);
        }

        int best = 0;
        for (int i = 1; i < probabilities.Length; i++)
        {
            if (probabilities[i] > probabilities[best])
            {
                best = i;
            }
        }

        return new ScriptGuess(_scripts[best], probabilities[best]);
    }

    /// <summary>The probability of each class for a line: <c>softmax(logits / temperature)</c>. Empty when the line cannot be read (wrong height, no pixels, too wide).</summary>
    /// <param name="gray">The line as 8-bit grayscale, row-major, <paramref name="height"/> rows of <paramref name="width"/> pixels.</param>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels; must equal <see cref="InputHeight"/>.</param>
    /// <returns>One probability per class, summing to 1.</returns>
    public float[] Probabilities(ReadOnlySpan<byte> gray, int width, int height)
    {
        float[] logits = Logits(gray, width, height);
        if (logits.Length == 0)
        {
            return logits;
        }

        // Softmax with the library's own exp so that the result does not depend on the platform's math library.
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > logits[best])
            {
                best = i;
            }
        }

        var p = new float[logits.Length];
        float sum = 0f;
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = FastMath.Exp((logits[i] - logits[best]) / _temperature);
            sum += p[i];
        }

        for (int i = 0; i < p.Length; i++)
        {
            p[i] /= sum;
        }

        return p;
    }

    /// <summary>The class scores before the temperature and the softmax; empty when the line cannot be read.</summary>
    internal float[] Logits(ReadOnlySpan<byte> gray, int width, int height)
    {
        if (width < 1 || height != _input.Height || gray.Length != (long)width * height || width > _limits.MaxLineWidth)
        {
            return [];
        }

        float[] input = _pool.Rent(gray.Length);
        try
        {
            CrnnForward.NormalizeInto(gray, new ModelInputView(_input.Mean, _input.Std, _input.Invert), input);
            float[]? sequence = CrnnForward.ConvStack(
                _conv, height, w => CheckSequence(w), _path, 1, _pool, input, width, _limits, null, out int steps, CancellationToken.None);
            if (sequence is null)
            {
                // Narrower than the network allows: no columns, no evidence.
                return [];
            }

            try
            {
                // Mean over the columns: float32 sum left to right per channel, then divided by the column count.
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

                var logits = new float[_scripts.Length];
                Gemm.NT(_path, mean, _features, _fcWeight, _features, 1, _scripts.Length, _features, _fcBias, logits, _scripts.Length, 1);
                return logits;
            }
            finally
            {
                _pool.Return(sequence);
            }
        }
        finally
        {
            _pool.Return(input);
        }
    }

    private void CheckSequence(int steps)
    {
        if ((long)steps * _features > _limits.MaxActivationElements)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxActivationElements), _limits.MaxActivationElements, (long)steps * _features);
        }
    }
}
