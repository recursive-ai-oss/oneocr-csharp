using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Rectify;

namespace OneOcr.Fuzz;

/// <summary>
/// Model container bytes through the parser, then (when they parse) through the recognizer builder and one forward pass on a
/// small image, or, for the candidate verifier and ranker architectures, their builders and one forward pass on a synthetic crop, or, for the document outline architecture, its builder, one forward pass on a 64 pixel canvas and the corner extraction, or, for the page detector architecture, through its builder, one forward pass on a 32 by 64 tile and the decoding of
/// its maps, under tight limits so that every size an input can declare is checked rather than allocated.
/// Only the typed exceptions may come out; anything else is a finding.
/// </summary>
internal static class ContainerTarget
{
    private static readonly OcrLimits Limits = new()
    {
        MaxModelFileBytes = 1 << 20,
        MaxManifestBytes = 1 << 16,
        MaxTensorCount = 64,
        MaxTensorElements = 1 << 18,
        MaxCharsetEntries = 512,
        MaxConvBlocks = 8,
        MaxLstmLayers = 3,
        MaxLayerWidth = 64,
        MaxInputHeight = 32,
        MaxLineWidth = 64,
        MaxActivationElements = 1 << 18,
        MaxDetectorSide = 64,
        MaxOutlineCanvas = 64,
        MaxLinesPerPage = 64,
        MaxPageElements = 64,
    };

    /// <summary>Inputs that parsed as containers, and inputs that went on to build a recognizer (progress statistics for local runs).</summary>
    public static long Parsed, Built;

    public static void Run(ReadOnlySpan<byte> data)
    {
        try
        {
            ModelContainer container = ModelContainer.Parse(data, Limits);
            Parsed++;
            if (container.Architecture is "dbnet-lite-v0" or "dbnet-lite-v1")
            {
                RunDetector(container);
                return;
            }

            if (container.Architecture == ModelContainer.DocOutlineArchitecture)
            {
                RunOutline(container);
                return;
            }

            if (container.Architecture == ModelContainer.DocVerifyArchitecture)
            {
                RunVerifier(container);
                return;
            }

            if (container.Architecture == ModelContainer.DocRankArchitecture)
            {
                RunRanker(container);
                return;
            }

            LineRecognizer recognizer = LineRecognizer.FromContainer(container, Limits);
            Built++;
            int width = 24;
            var pixels = new byte[recognizer.InputHeight * width];
            for (int i = 0; i < pixels.Length; i++)
            {
                pixels[i] = (byte)(i * 37);
            }

            _ = recognizer.Recognize(pixels, width, 1);
            _ = recognizer.RecognizeWords(pixels, width, 1, System.Threading.CancellationToken.None);
        }
        catch (OcrModelException)
        {
        }
        catch (OcrLimitException)
        {
        }
    }

    private static void RunVerifier(ModelContainer container)
    {
        VerifierEngine engine = VerifierEngine.FromContainer(container, Limits);
        Built++;
        var crop = new byte[DocumentCrop.Size * DocumentCrop.Size];
        for (int i = 0; i < crop.Length; i++)
        {
            crop[i] = (byte)((i * 37) & 255);
        }

        _ = engine.Probability(crop, 1.5, 1, System.Threading.CancellationToken.None);
    }

    private static void RunRanker(ModelContainer container)
    {
        RankerEngine engine = RankerEngine.FromContainer(container, Limits);
        Built++;
        var crop = new byte[DocumentCrop.Size * DocumentCrop.Size];
        for (int i = 0; i < crop.Length; i++)
        {
            crop[i] = (byte)((i * 37) & 255);
        }

        var strips = new byte[4 * DocumentStrips.Rows * DocumentStrips.Length];
        for (int i = 0; i < strips.Length; i++)
        {
            strips[i] = (byte)((i * 11) & 255);
        }

        var features = new float[engine.Features];
        for (int i = 0; i < features.Length; i++)
        {
            features[i] = (i % 7) / 7f;
        }

        _ = engine.Probability(crop, crop, strips, features, 1, System.Threading.CancellationToken.None);
    }

    private static void RunOutline(ModelContainer container)
    {
        OutlineModel model = OutlineModel.FromContainer(container, Limits);
        Built++;
        var pixels = new float[model.Canvas * model.Canvas * 3];
        for (int i = 0; i < pixels.Length; i++)
        {
            pixels[i] = (((i * 37) & 255) / 127.5f) - 1f;
        }

        OutlineMaps maps = OutlineForward.Run(
            model, Dispatch.Best, 1, new BufferPool<float>(1 << 20, sizeof(float)), pixels, Limits, null, System.Threading.CancellationToken.None);
        _ = OutlineExtract.Run(maps, model.Canvas, new OutlineThresholds(0.2, 0.05, 0.01, 0.001, 0.5));
    }

    private static void RunDetector(ModelContainer container)
    {
        DbNetModel model = DbNetModel.FromContainer(container, Limits);
        Built++;
        const int height = 32, width = 64;
        var pixels = new float[height * width];
        for (int i = 0; i < pixels.Length; i++)
        {
            pixels[i] = (((i * 37) & 255) / 127.5f) - 1f;
        }

        DetectorMaps maps = DbNetForward.Run(
            model, Dispatch.Best, 1, new BufferPool<float>(1 << 20, sizeof(float)), pixels, height, width, Limits, null, System.Threading.CancellationToken.None);
        _ = DetectorPostprocess.Decode(maps, model, 1.0, width, height, Limits);
    }
}
