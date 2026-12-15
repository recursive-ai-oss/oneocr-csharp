using OneImage;

namespace OneOcr.Rectify;

/// <summary>How the trained outline model and the classical finder are combined.</summary>
internal enum OutlineStrategy
{
    /// <summary>The classical finder only.</summary>
    Classical,

    /// <summary>The model only.</summary>
    Learned,

    /// <summary>The model; the classical finder when the model sees no document.</summary>
    LearnedThenClassical,

    /// <summary>The model decides whether a document is there and gives a first outline; the classical search places it, with the model's outline as one more candidate.</summary>
    Guided,
}

/// <summary>Chooses between the trained model and the classical finder for one picture.</summary>
internal static partial class OutlineSelection
{
    /// <summary>Overrides the strategy and the refinement for measurements (the bench); null in normal use.</summary>
    internal static OutlineStrategy? StrategyOverride;

    /// <summary>Overrides the model's own gate for measurements (the bench); null in normal use.</summary>
    internal static double? GateOverride;

    public static FoundOutline? Find(Image image, int width, int height, OutlineEngine? engine, CancellationToken cancellationToken)
    {
        OutlineStrategy strategy = StrategyOverride ?? (engine is null ? OutlineStrategy.Classical : OutlineStrategy.Guided);
        if (engine is null || strategy == OutlineStrategy.Classical)
        {
            return DocumentOutlineFinder.Find(image, width, height, cancellationToken);
        }

        int degree = Math.Min(4, Environment.ProcessorCount);
        FoundOutline? learned = engine.Find(image, width, height, degree, out _, cancellationToken);
        if (strategy == OutlineStrategy.Guided)
        {
            // The model decides whether a document is there; a picture it gives no confident outline for has none.
            if (learned is not { } found || found.Confidence < (GateOverride ?? engine.Model.Thresholds.Gate))
            {
                return null;
            }

            WorkImage? work = WorkImage.Create(image, width, height, cancellationToken);
            if (work is null)
            {
                return learned;
            }

            OcrPoint[] prior = [found.Corners.P0, found.Corners.P1, found.Corners.P2, found.Corners.P3];
            return DocumentOutlineFinder.Find(work, prior, cancellationToken);
        }

        if (learned is not null || strategy == OutlineStrategy.Learned)
        {
            return learned;
        }

        return DocumentOutlineFinder.Find(image, width, height, cancellationToken);
    }

    /// <summary>How many of the classical search's best quadrilaterals are proposed to the ranker.</summary>
    internal const int RankedClassicalCandidates = 4;
}
