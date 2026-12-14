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

    /// <summary>How many of the classical search's best quadrilaterals are shown to the verifier.</summary>
    internal const int VerifiedClassicalCandidates = 4;

    /// <summary>One candidate outline with the verifier's probability for it; candidates without a usable crop are left out.</summary>
    internal readonly record struct VerifiedCandidate(string Source, FoundOutline Outline, float Probability);

    /// <summary>
    /// Proposes candidates (the classical search's best <see cref="VerifiedClassicalCandidates"/> and, when a model is given, its outline whatever its confidence),
    /// straightens each to the verifier's crop and scores it. Returns every scored candidate, in proposal order.
    /// </summary>
    internal static List<VerifiedCandidate> Score(Image image, int width, int height, OutlineEngine? engine, VerifierEngine verifier, CancellationToken cancellationToken) =>
        Score(image, width, height, engine is null ? [] : [engine], verifier, cancellationToken);

    /// <summary>
    /// As above with several outline models: each model's outline is proposed, and so is the classical search seeded with it (its sides moved to the nearest strong edges), so
    /// <c>n</c> models give up to <c>2n</c> candidates beside the classical four.
    /// </summary>
    internal static List<VerifiedCandidate> Score(Image image, int width, int height, IReadOnlyList<OutlineEngine> engines, VerifierEngine verifier, CancellationToken cancellationToken)
    {
        var proposals = new List<(string Source, FoundOutline Outline)>();
        WorkImage? work = WorkImage.Create(image, width, height, cancellationToken);
        if (work is not null)
        {
            foreach (OutlineCandidate c in DocumentOutlineFinder.Candidates(work, VerifiedClassicalCandidates, cancellationToken))
            {
                proposals.Add(("hough", c.Outline));
            }
        }

        foreach (OutlineEngine engine in engines)
        {
            if (engine.Find(image, width, height, Math.Min(4, Environment.ProcessorCount), out _, cancellationToken) is not { } learned)
            {
                continue;
            }

            proposals.Add(("model", learned));
            if (work is not null && engines.Count > 1)
            {
                OcrPoint[] prior = [learned.Corners.P0, learned.Corners.P1, learned.Corners.P2, learned.Corners.P3];
                if (DocumentOutlineFinder.Find(work, prior, cancellationToken) is { } seeded)
                {
                    proposals.Add(("seeded", seeded));
                }
            }
        }

        var scored = new List<VerifiedCandidate>(proposals.Count);
        if (proposals.Count == 0)
        {
            return scored;
        }

        // One copy of the picture serves every candidate's straightening.
        var pixels = new Rgb24[checked(width * height)];
        ImageGuard.Run(() => image.CopyPixelsTo<Rgb24>(pixels, new ImageRect(0, 0, width, height), useRegionCache: false, 0, cancellationToken));
        foreach ((string source, FoundOutline outline) in proposals)
        {
            byte[]? crop = DocumentCrop.Make(image, width, height, outline, pixels, cancellationToken, out double aspect);
            if (crop is null)
            {
                continue;
            }

            scored.Add(new VerifiedCandidate(source, outline, verifier.Probability(crop, aspect, 1, cancellationToken)));
        }

        return scored;
    }

    /// <summary>The candidate with the highest probability if that probability reaches <paramref name="threshold"/>, else null. A tie keeps the earlier candidate. The outline's confidence is the probability.</summary>
    public static FoundOutline? FindVerified(Image image, int width, int height, OutlineEngine? engine, VerifierEngine verifier, float threshold, CancellationToken cancellationToken) =>
        FindVerified(image, width, height, engine is null ? [] : [engine], verifier, threshold, cancellationToken);

    /// <summary>As above with several outline models.</summary>
    public static FoundOutline? FindVerified(Image image, int width, int height, IReadOnlyList<OutlineEngine> engines, VerifierEngine verifier, float threshold, CancellationToken cancellationToken)
    {
        VerifiedCandidate? best = null;
        foreach (VerifiedCandidate c in Score(image, width, height, engines, verifier, cancellationToken))
        {
            if (best is null || c.Probability > best.Value.Probability)
            {
                best = c;
            }
        }

        return best is { } b && b.Probability >= threshold ? new FoundOutline(b.Outline.Corners, b.Probability) : null;
    }
}
