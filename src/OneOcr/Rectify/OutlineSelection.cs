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
internal static class OutlineSelection
{
    /// <summary>Overrides the strategy and the refinement for measurements (the bench); null in normal use.</summary>
    internal static OutlineStrategy? StrategyOverride;

    /// <summary>The model that ships in the models package, or null when this build of it carries none.</summary>
    internal static OutlineEngine? Bundled() => null;

    public static FoundOutline? Find(Image image, int width, int height, OutlineEngine? engine, CancellationToken cancellationToken)
    {
        OutlineStrategy strategy = StrategyOverride ?? (engine is null ? OutlineStrategy.Classical : OutlineStrategy.Guided);
        if (engine is null || strategy == OutlineStrategy.Classical)
        {
            return DocumentOutlineFinder.Find(image, width, height, cancellationToken);
        }

        int degree = Math.Min(4, Environment.ProcessorCount);
        FoundOutline? learned = engine.Find(image, width, height, degree, out double present, cancellationToken);
        if (strategy == OutlineStrategy.Guided)
        {
            bool usable = learned is { } l0 && l0.Confidence >= OutlineTuning.Gate;
            if (!usable && present < OutlineTuning.PresentGate)
            {
                return null;
            }

            WorkImage? work = WorkImage.Create(image, width, height, cancellationToken);
            if (work is null)
            {
                return usable ? learned : null;
            }

            OcrPoint[]? prior = usable ? [learned!.Value.Corners.P0, learned.Value.Corners.P1, learned.Value.Corners.P2, learned.Value.Corners.P3] : null;
            return DocumentOutlineFinder.Find(work, prior, cancellationToken);
        }

        if (learned is not null || strategy == OutlineStrategy.Learned)
        {
            return learned;
        }

        return DocumentOutlineFinder.Find(image, width, height, cancellationToken);
    }
}
