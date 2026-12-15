using OneImage;

namespace OneOcr.Rectify;

internal static partial class OutlineSelection
{
    /// <summary>Restricts the candidate sources the ranker scores, by slot name, for measurements (the bench); null in normal use. A model whose two slots are both excluded is not run.</summary>
    internal static Func<string, bool>? RankSourceFilter;

    /// <summary>How many outlines each of the pale-sheet search's two passes may propose.</summary>
    internal const int PaleCandidatesPerPass = 4;

    /// <summary>One candidate outline with the ranker's probability for it.</summary>
    internal readonly record struct RankedCandidate(string Source, FoundOutline Outline, float Probability);

    /// <summary>
    /// Proposes candidates (the classical search's best <see cref="RankedClassicalCandidates"/> and, for each outline model, its outline and the classical search seeded with it),
    /// straightens each to the ranker's two crops and four edge strips, computes the candidate features and scores each candidate. The i-th model takes the ranker's i-th model slot.
    /// Candidates without a usable crop are left out; at most <see cref="RankerFeatures.MaxCandidates"/> are scored. Returns them in proposal order.
    /// </summary>
    internal static List<RankedCandidate> Rank(Image image, int width, int height, IReadOnlyList<OutlineEngine> engines, RankerEngine ranker, CancellationToken cancellationToken)
    {
        string[] modelSlots = [.. ranker.Sources.Where(s => s.StartsWith("model-", StringComparison.Ordinal))];
        if (engines.Count > modelSlots.Length)
        {
            throw new ArgumentException($"The ranker has {modelSlots.Length} model slots; {engines.Count} outline models were given.");
        }

        Func<string, bool> wanted = RankSourceFilter ?? (_ => true);
        int degree = Math.Min(4, Environment.ProcessorCount);
        WorkImage? work = WorkImage.Create(image, width, height, cancellationToken);

        // Proposals: each unit is independent (the picture and the work image are only read), so units may run side by side; the list is assembled in unit order.
        var units = new List<Func<List<(string Source, FoundOutline Outline, double Score, double Quality, int HoughRank)>>>();
        if (work is not null && wanted("hough"))
        {
            units.Add(() =>
            {
                var list = new List<(string, FoundOutline, double, double, int)>();
                int rank = 0;
                foreach (OutlineCandidate c in DocumentOutlineFinder.Candidates(work, RankedClassicalCandidates, cancellationToken))
                {
                    list.Add(("hough", c.Outline, c.Rank, c.Quality, rank++));
                }

                return list;
            });
        }

        for (int m = 0; m < engines.Count; m++)
        {
            string modelSlot = modelSlots[m];
            string guidedSlot = "guided-" + modelSlot["model-".Length..];
            bool wantModel = wanted(modelSlot), wantGuided = wanted(guidedSlot);
            if (!wantModel && !wantGuided)
            {
                continue;
            }

            OutlineEngine engine = engines[m];
            units.Add(() =>
            {
                var list = new List<(string, FoundOutline, double, double, int)>();
                if (engine.Find(image, width, height, 1, out _, cancellationToken) is not { } learned)
                {
                    return list;
                }

                if (wantModel)
                {
                    list.Add((modelSlot, learned, learned.Confidence, 0, -1));
                }

                if (wantGuided && work is not null)
                {
                    OcrPoint[] prior = [learned.Corners.P0, learned.Corners.P1, learned.Corners.P2, learned.Corners.P3];
                    if (DocumentOutlineFinder.Find(work, prior, cancellationToken) is { } snapped)
                    {
                        list.Add((guidedSlot, snapped, snapped.Confidence, 0, -1));
                    }
                }

                return list;
            });
        }

        // The pale-sheet search is the last unit, so its candidates follow all the others in the proposal list (the order the model was trained on).
        bool pale = work is not null && ranker.PaleKeep > 0 && wanted("pale");
        if (pale)
        {
            units.Add(() =>
            {
                var list = new List<(string, FoundOutline, double, double, int)>();
                foreach (OutlineCandidate c in DocumentOutlineFinder.PaleCandidates(work!, PaleCandidatesPerPass, cancellationToken))
                {
                    list.Add(("pale", c.Outline, c.Rank, c.Quality, -1));
                }

                return list;
            });
        }

        var parts = new List<(string Source, FoundOutline Outline, double Score, double Quality, int HoughRank)>[units.Count];
        RunUnits(units.Count, degree, i => parts[i] = units[i](), cancellationToken);
        var proposals = parts.SelectMany(p => p).ToList();
        if (proposals.Count == 0)
        {
            return [];
        }

        // One copy of the picture serves every candidate's straightening.
        var pixels = new Rgb24[checked(width * height)];
        ImageGuard.Run(() => image.CopyPixelsTo<Rgb24>(pixels, new ImageRect(0, 0, width, height), useRegionCache: false, 0, cancellationToken));
        var tight = new byte[proposals.Count][];
        var wide = new byte[proposals.Count][];
        var strips = new byte[proposals.Count][];
        var aspect = new double[proposals.Count];
        RunUnits(proposals.Count, degree, i =>
        {
            FoundOutline outline = proposals[i].Outline;
            byte[]? crop = DocumentCrop.Make(image, width, height, outline, pixels, cancellationToken, out double a);
            if (crop is null)
            {
                return;
            }

            tight[i] = crop;
            aspect[i] = a;
            // A candidate whose wide crop cannot be made (or a picture too small for a work image) has an all-zero plane there, as the training data does.
            wide[i] = DocumentCrop.Make(image, width, height, outline, pixels, RankerCropMargins.Wide, cancellationToken, out _) ?? new byte[crop.Length];
            strips[i] = work is null ? new byte[4 * DocumentStrips.Rows * DocumentStrips.Length] : DocumentStrips.Make(work, outline, width, height);
        }, cancellationToken);

        // The usable candidates: the first twelve that are not pale, then the pale ones the model keeps, up to its list length.
        var usable = new List<int>();
        int pales = 0;
        for (int i = 0; i < proposals.Count; i++)
        {
            if (tight[i] is null)
            {
                continue;
            }

            if (proposals[i].Source == "pale")
            {
                if (pales < ranker.PaleKeep && usable.Count < ranker.CandidateMax)
                {
                    usable.Add(i);
                    pales++;
                }
            }
            else if (usable.Count - pales < RankerFeatures.MaxCandidates && usable.Count < ranker.CandidateMax)
            {
                usable.Add(i);
            }
        }

        var candidates = new List<RankCandidate>(usable.Count);
        foreach (int i in usable)
        {
            (string source, FoundOutline outline, double score, double quality, int houghRank) = proposals[i];
            candidates.Add(new RankCandidate(source, outline, score, quality, houghRank, aspect[i]));
        }

        float[][] features = RankerFeatures.Compute(candidates, width, height, ranker.Sources, ranker.SourceFeature);
        var probability = new float[usable.Count];
        RunUnits(usable.Count, degree, k => probability[k] = ranker.Probability(tight[usable[k]], wide[usable[k]], strips[usable[k]], features[k], 1, cancellationToken), cancellationToken);
        var result = new List<RankedCandidate>(usable.Count);
        for (int k = 0; k < usable.Count; k++)
        {
            result.Add(new RankedCandidate(candidates[k].Source, candidates[k].Outline, probability[k]));
        }

        return result;
    }

    /// <summary>The candidate with the highest probability if that probability reaches <paramref name="threshold"/>, else null. A tie keeps the earlier candidate. The outline's confidence is the probability.</summary>
    public static FoundOutline? FindRanked(Image image, int width, int height, IReadOnlyList<OutlineEngine> engines, RankerEngine ranker, float threshold, CancellationToken cancellationToken)
    {
        RankedCandidate? best = null;
        foreach (RankedCandidate c in Rank(image, width, height, engines, ranker, cancellationToken))
        {
            if (best is null || c.Probability > best.Value.Probability)
            {
                best = c;
            }
        }

        return best is { } b && b.Probability >= threshold ? new FoundOutline(b.Outline.Corners, b.Probability) : null;
    }

    // Runs body(0..count-1), side by side when degree > 1. Every body writes only its own slot, so the result does not depend on the degree.
    private static void RunUnits(int count, int degree, Action<int> body, CancellationToken cancellationToken)
    {
        if (degree <= 1 || count <= 1)
        {
            for (int i = 0; i < count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                body(i);
            }

            return;
        }

        try
        {
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = degree, CancellationToken = cancellationToken }, body);
        }
        catch (AggregateException ex) when (ex.InnerExceptions.Count > 0)
        {
            // The caller sees the typed exception a body threw, not the wrapper.
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerExceptions[0]).Throw();
        }
    }
}

/// <summary>The margins of the ranker's two crops, as shares of the quad's width and height.</summary>
internal static class RankerCropMargins
{
    /// <summary>The wide crop's margin: the quad shows as the rectangle from 27.3% to 72.7% of the crop.</summary>
    public const double Wide = 0.6;
}
