using System.Text.Json;
using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Model;

namespace OneOcr.Rectify;

/// <summary>Values of <c>config.postprocess</c> of an outline model (docs/spec/document-outline-v1.md), with the defaults the spec gives.</summary>
internal readonly record struct OutlineThresholds(double Seg, double Corner, double Present, double MinArea, double Gate)
{
    public static OutlineThresholds Default => new(0.5, 0.3, 0.5, 0.01, 0.5);
}

/// <summary>
/// The validated weights of a <c>docoutline-v1</c> model: shapes are checked against the configuration and sizes against
/// <see cref="OcrLimits"/> before anything is allocated from them. Immutable and safe to share between threads.
/// </summary>
internal sealed class OutlineModel
{
    /// <summary>Taps of the first convolution (3 x 3 x 3 colour channels) rounded up to the multiple of 16 the GEMM wants.</summary>
    internal const int StemTaps = 32;

    /// <summary>The name of the confidence curve in the container's calibration (a private-use script code).</summary>
    internal const string CurveKey = "Qdoc";

    public required int Canvas { get; init; }
    public required int Margin { get; init; }
    public required float Mean { get; init; }
    public required float Std { get; init; }
    public required int StemChannels { get; init; }

    /// <summary>The first convolution as a matrix product over the 27 taps in (ky, kx, channel) order, padded to 32.</summary>
    public required PointwiseConv Stem { get; init; }

    public required DwBlock[][] Stages { get; init; }
    public required PointwiseConv[] Lateral { get; init; }
    public required DwBlock Smooth8 { get; init; }
    public required DwBlock Smooth4 { get; init; }
    public required DwBlock Trunk { get; init; }
    public required PointwiseConv SegOut { get; init; }
    public required PointwiseConv CornerOut { get; init; }
    public required PointwiseConv OffsetOut { get; init; }
    public required float[] PresentWeight { get; init; }
    public required float PresentBias { get; init; }
    public required OutlineThresholds Thresholds { get; init; }

    /// <summary>The curve that maps the raw confidence to the reported one, or null for the raw value.</summary>
    public WordCalibration? Calibration { get; init; }

    /// <summary>Cells per side of the output maps.</summary>
    public int Cells => Canvas / 4;

    public static OutlineModel FromContainer(ModelContainer container, OcrLimits limits)
    {
        ArgumentNullException.ThrowIfNull(container);
        ArgumentNullException.ThrowIfNull(limits);
        if (container.Architecture != ModelContainer.DocOutlineArchitecture)
        {
            throw new OcrModelException($"Unknown architecture '{container.Architecture}'; the outline finder reads '{ModelContainer.DocOutlineArchitecture}'.");
        }

        OutlineConfigDto config;
        try
        {
            config = container.ConfigElement.Deserialize(ManifestJsonContext.Default.OutlineConfigDto) ?? throw new OcrModelException("The model configuration is null.");
        }
        catch (JsonException ex)
        {
            throw new OcrModelException("The model configuration is not valid: " + ex.Message, ex);
        }

        if (config.Widths is null || config.Depths is null || config.Widths.Count != 4 || config.Depths.Count != 4)
        {
            throw new OcrModelException("config.widths and config.depths must each have four entries.");
        }

        if (container.Input.Channels != 3)
        {
            throw new OcrModelException("An outline model reads colour: input.channels must be 3.");
        }

        if (config.Canvas < 64 || config.Canvas % 32 != 0 || container.Input.Height != config.Canvas)
        {
            throw new OcrModelException("config.canvas must be a multiple of 32, at least 64, and equal to input.height.");
        }

        if (config.Canvas > limits.MaxOutlineCanvas)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxOutlineCanvas), limits.MaxOutlineCanvas, config.Canvas);
        }

        if (config.Margin < 0 || config.Margin >= config.Canvas / 4)
        {
            throw new OcrModelException("config.margin must be at least 0 and below a quarter of the canvas.");
        }

        DbNetModel.CheckWidth(config.Stem, limits);
        DbNetModel.CheckWidth(config.Fpn, limits);
        DbNetModel.CheckWidth(config.Head, limits);
        long blocks = 0;
        for (int i = 0; i < 4; i++)
        {
            DbNetModel.CheckWidth(config.Widths[i], limits);
            if (config.Depths[i] < 1 || config.Depths[i] > 8)
            {
                throw new OcrModelException("config.depths entries must be between 1 and 8.");
            }

            blocks += config.Depths[i];
        }

        if (blocks + 3 > limits.MaxConvBlocks)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxConvBlocks), limits.MaxConvBlocks, blocks + 3);
        }

        // The widest buffer is the first convolution's input matrix: (canvas / 2)^2 positions of 32 taps.
        long half = config.Canvas / 2;
        if (half * half * StemTaps > limits.MaxActivationElements || half * half * Math.Max(DetectKernels.Padded(config.Stem), DetectKernels.Padded(config.Widths[0])) > limits.MaxActivationElements)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxActivationElements), limits.MaxActivationElements, half * half * StemTaps);
        }

        OutlineThresholds post = OutlineThresholds.Default;
        if (config.Postprocess is { } pp)
        {
            post = new OutlineThresholds(
                Probability(pp.SegThreshold ?? post.Seg, "seg_threshold"), Probability(pp.CornerThreshold ?? post.Corner, "corner_threshold"),
                Probability(pp.PresentThreshold ?? post.Present, "present_threshold"), Probability(pp.MinArea ?? post.MinArea, "min_area"), Probability(pp.Gate ?? post.Gate, "gate"));
        }

        // First convolution: weights [stem][3][3][3] (out, in, ky, kx) become rows of 32 taps in (ky, kx, channel) order.
        int stem = config.Stem;
        float[] raw = DbNetModel.ReadChecked(container, "stem.weight", stem, 3, 3, 3);
        var stemWeights = new float[checked(stem * StemTaps)];
        for (int o = 0; o < stem; o++)
        {
            for (int ky = 0; ky < 3; ky++)
            {
                for (int kx = 0; kx < 3; kx++)
                {
                    for (int c = 0; c < 3; c++)
                    {
                        stemWeights[(o * StemTaps) + (((ky * 3) + kx) * 3) + c] = raw[(((((o * 3) + c) * 3) + ky) * 3) + kx];
                    }
                }
            }
        }

        var stages = new DwBlock[4][];
        int cin = stem;
        for (int i = 0; i < 4; i++)
        {
            stages[i] = new DwBlock[config.Depths[i]];
            for (int j = 0; j < stages[i].Length; j++)
            {
                stages[i][j] = DbNetModel.ReadBlock(container, $"stage{i}.{j}", cin, config.Widths[i]);
                cin = config.Widths[i];
            }
        }

        var lateral = new PointwiseConv[4];
        for (int i = 0; i < 4; i++)
        {
            lateral[i] = DbNetModel.ReadPointwise(container, $"lat{i}", config.Widths[i], config.Fpn);
        }

        // Every tensor of the graph has been read; a file with more is not this architecture.
        long expected = 2 + (4 * blocks) + (2 * 4) + (4 * 3) + (2 * 3) + 2;
        if (container.Tensors.Count != expected)
        {
            throw new OcrModelException($"The model has {container.Tensors.Count} tensors; the graph needs exactly {expected}.");
        }

        WordCalibration? curve = container.Calibration is { } cal && cal.HasCurve(CurveKey) ? cal : null;
        return new OutlineModel
        {
            Canvas = config.Canvas,
            Margin = config.Margin,
            Mean = container.Input.Mean,
            Std = container.Input.Std,
            StemChannels = stem,
            Stem = new PointwiseConv { In = StemTaps, Out = stem, Weights = stemWeights, Bias = DbNetModel.ReadChecked(container, "stem.bias", stem) },
            Stages = stages,
            Lateral = lateral,
            Smooth8 = DbNetModel.ReadBlock(container, "smooth8", config.Fpn, config.Fpn),
            Smooth4 = DbNetModel.ReadBlock(container, "smooth4", config.Fpn, config.Fpn),
            Trunk = DbNetModel.ReadBlock(container, "trunk", config.Fpn, config.Head),
            SegOut = DbNetModel.ReadPointwise(container, "seg_out", config.Head, 1),
            CornerOut = DbNetModel.ReadPointwise(container, "corner_out", config.Head, 1),
            OffsetOut = DbNetModel.ReadPointwise(container, "offset_out", config.Head, 2),
            PresentWeight = DbNetModel.ReadChecked(container, "present.weight", 1, config.Widths[3]),
            PresentBias = DbNetModel.ReadChecked(container, "present.bias", 1)[0],
            Thresholds = post,
            Calibration = curve,
        };
    }

    private static double Probability(double v, string name) =>
        v > 0 && v < 1 ? v : throw new OcrModelException($"config.postprocess.{name} must be strictly between 0 and 1.");
}
