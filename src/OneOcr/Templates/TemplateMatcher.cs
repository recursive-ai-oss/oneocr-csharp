using OneOcr.Regions;

namespace OneOcr.Templates;

/// <summary>How one template sits on a page: its score and the map from its frame to image pixels.</summary>
internal sealed record TemplateFit(OcrTemplate Template, int Index, double Score, int AnchorsFound, Affine FrameToPixels, double FrameWidth, bool Aligned);

/// <summary>The outcome of scoring every template of a set against a page.</summary>
internal sealed record TemplateMatch(IReadOnlyList<TemplateFit> Fits, bool Truncated);

/// <summary>
/// Scores templates against a page that has been read once. A template's frame is its page-relative square (0 to 1 down, 0 to the aspect
/// ratio across, so frame units are the same in both directions); anchors found on the page place the frame on the image with the
/// similarity (scale, turn, shift) that best fits their centres, and the fit's error counts against the score.
/// </summary>
internal static class TemplateMatcher
{
    // How close a printed label and what was read must be: 1 - edits / longer length, after dropping case, spaces and punctuation.
    private const double MinSimilarity = 0.75;
    // The longest text a run can spell, so that an anchor printed as a whole sentence is found whole. A run that stops short of the anchor's last
    // words has its centre off the anchor's, and a few such anchors on one side of a page tip the fitted frame by a degree or more.
    private const int MaxRunWords = 24;
    private const int MaxRunChars = 128;
    // Cells of edit-distance work across a whole match; a page that would exceed it has its remaining anchors counted as not found.
    private const long WorkBound = 200_000_000;
    // A turn smaller than this is read as none, so a page that sits straight is cropped, not resampled.
    private const double SnapRadians = 0.15 * Math.PI / 180;

    private sealed record Run(string Text, int Words, OcrBox Box);

    private sealed record Candidate(Run Run, double Similarity);

    public static TemplateMatch Match(OcrPage page, OcrTemplateSet set, double width, double height)
    {
        List<Run> runs = Runs(page);
        var cache = new Dictionary<string, List<Candidate>>(StringComparer.Ordinal);
        long work = 0;
        bool truncated = false;
        var fits = new List<TemplateFit>(set.Templates.Count);
        for (int i = 0; i < set.Templates.Count; i++)
        {
            OcrTemplate t = set.Templates[i];
            var found = new List<(OcrTemplateAnchor Anchor, List<Candidate> Candidates)>(t.Anchors.Count);
            foreach (OcrTemplateAnchor a in t.Anchors)
            {
                string key = TemplateText.Normalize(a.Text);
                if (!cache.TryGetValue(key, out List<Candidate>? list))
                {
                    list = Candidates(a, key, runs, ref work, ref truncated);
                    cache[key] = list;
                }

                found.Add((a, list));
            }

            fits.Add(Fit(t, i, found, width, height));
        }

        return new TemplateMatch(fits, truncated);
    }

    /// <summary>The runs of a page that an anchor text would match, found with the same search <see cref="Match"/> uses; the template builder asks it whether a printed text is unique.</summary>
    internal sealed class Finder(OcrPage page)
    {
        private readonly List<Run> _runs = Runs(page);
        private long _work;

        /// <summary>True when the search stopped at its work bound, so a list it gave may be missing runs.</summary>
        public bool Truncated { get; private set; }

        /// <summary>Every run of the page the text matches, as a box and a similarity.</summary>
        public List<(OcrBox Box, double Similarity)> Find(string anchorText)
        {
            string key = TemplateText.Normalize(anchorText);
            bool truncated = Truncated;
            List<Candidate> found = Candidates(new OcrTemplateAnchor(anchorText), key, _runs, ref _work, ref truncated);
            Truncated = truncated;
            return [.. found.Select(c => (c.Run.Box, c.Similarity))];
        }
    }

    private static List<Run> Runs(OcrPage page)
    {
        var runs = new List<Run>();
        foreach (OcrBlock block in page.Blocks)
        {
            foreach (OcrLine line in block.Lines)
            {
                var words = new List<(string Text, OcrBox Box)>(line.Words.Count);
                foreach (OcrWord w in line.Words)
                {
                    string n = TemplateText.Normalize(w.Text);
                    if (n.Length > 0)
                    {
                        words.Add((n, w.Box));
                    }
                }

                for (int i = 0; i < words.Count; i++)
                {
                    string text = "";
                    OcrBox box = words[i].Box;
                    for (int j = i; j < words.Count && j < i + MaxRunWords; j++)
                    {
                        text += words[j].Text;
                        if (text.Length > MaxRunChars)
                        {
                            break;
                        }

                        box = OcrBox.Union(box, words[j].Box);
                        runs.Add(new Run(text, j - i + 1, box));
                    }
                }
            }
        }

        return runs;
    }

    private static List<Candidate> Candidates(OcrTemplateAnchor anchor, string key, List<Run> runs, ref long work, ref bool truncated)
    {
        var result = new List<Candidate>();
        int words = Math.Max(1, anchor.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Count(w => TemplateText.Normalize(w).Length > 0));
        int length = key.Length;
        foreach (Run run in runs)
        {
            if (Math.Abs(run.Words - words) > 1 || run.Text.Length < 0.6 * length || run.Text.Length > 1.4 * length + 1)
            {
                continue;
            }

            long cells = (long)run.Text.Length * length;
            if (work + cells > WorkBound)
            {
                truncated = true;
                break;
            }

            work += cells;
            int longer = Math.Max(length, run.Text.Length);
            int edits = Levenshtein(key, run.Text);
            double sim = 1.0 - ((double)edits / longer);
            // A very short label has no room for a misread letter.
            if (sim >= MinSimilarity && (longer > 4 || edits == 0))
            {
                result.Add(new Candidate(run, sim));
            }
        }

        return result;
    }

    private static int Levenshtein(string a, string b)
    {
        int[] prev = new int[b.Length + 1], cur = new int[b.Length + 1];
        for (int j = 0; j <= b.Length; j++)
        {
            prev[j] = j;
        }

        for (int i = 1; i <= a.Length; i++)
        {
            cur[0] = i;
            for (int j = 1; j <= b.Length; j++)
            {
                int sub = prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
                cur[j] = Math.Min(sub, Math.Min(prev[j] + 1, cur[j - 1] + 1));
            }

            (prev, cur) = (cur, prev);
        }

        return prev[b.Length];
    }

    private sealed class Pick
    {
        public required OcrTemplateAnchor Anchor;
        public required Candidate Candidate;
        public required OcrPoint Frame;
        public required OcrPoint Pixel;
        public bool Used = true;
    }

    private static TemplateFit Fit(OcrTemplate t, int index, List<(OcrTemplateAnchor Anchor, List<Candidate> Candidates)> found, double width, double height)
    {
        double frameWidth = t.AspectRatio ?? (width / height);
        // Before any anchor says otherwise the frame fills the image as far as its shape allows, centred.
        double s0 = Math.Min(width / frameWidth, height);
        var start = new Affine(s0, 0, 0, s0, (width - (frameWidth * s0)) / 2, (height - s0) / 2);
        double diagonal = Math.Sqrt((width * width) + (height * height));

        // First choice: the best reading of each anchor, weighing where it was expected on the frame laid over the whole image.
        var picks = new List<Pick>();
        foreach ((OcrTemplateAnchor anchor, List<Candidate> cands) in found)
        {
            Pick? pick = Choose(anchor, cands, frameWidth, start, 0.5 * diagonal);
            if (pick is not null)
            {
                picks.Add(pick);
            }
        }

        Affine fit = start;
        bool aligned = false, repicked = false;
        for (int round = 0; round < 4; round++)
        {
            if (!Solve(picks, frameWidth, s0, out Affine solved))
            {
                break;
            }

            fit = solved;
            aligned = true;
            // Anchors far from the fit are misreads or repeated words: drop the worst, keeping two to fit.
            Pick[] used = [.. picks.Where(p => p.Anchor.Box is not null && p.Used)];
            if (used.Length >= 3)
            {
                Pick worst = used.MaxBy(p => Dist(fit.Apply(p.Frame), p.Pixel))!;
                if (Dist(fit.Apply(worst.Frame), worst.Pixel) > 0.06 * Scale(fit))
                {
                    worst.Used = false;
                    continue;
                }
            }

            if (repicked)
            {
                break;
            }

            // Now that the frame has a place, each anchor takes the reading nearest to where it should be.
            repicked = true;
            var again = new List<Pick>();
            foreach ((OcrTemplateAnchor anchor, List<Candidate> cands) in found)
            {
                Pick? pick = Choose(anchor, cands, frameWidth, fit, 0.2 * Scale(fit));
                if (pick is not null)
                {
                    again.Add(pick);
                }
            }

            picks = again;
        }

        // The picks may have changed since the last solve (an outlier dropped): the fit is the one of the picks that stay.
        if (aligned && Solve(picks, frameWidth, s0, out Affine last))
        {
            fit = last;
        }

        // The frame's place as far as the anchors give it: a fit from two or more boxed anchors, or one boxed anchor's shift and size, else the frame on the whole image.
        double rmsRel = 0;
        Pick[] fitted = [.. picks.Where(p => p.Anchor.Box is not null && p.Used)];
        if (fitted.Length >= 2 && aligned)
        {
            double sum = fitted.Sum(p => Math.Pow(Dist(fit.Apply(p.Frame), p.Pixel), 2));
            rmsRel = Math.Sqrt(sum / fitted.Length) / Scale(fit);
        }
        else if (fitted.Length == 1)
        {
            fit = Single(fitted[0], s0, frameWidth, fit);
            aligned = true;
        }

        double weightAll = t.Anchors.Sum(a => a.Weight);
        double weightFound = picks.Where(p => p.Used || p.Anchor.Box is null).Sum(p => p.Anchor.Weight * p.Candidate.Similarity);
        double anchorTerm = t.Anchors.Count == 0 ? 0.65 : weightFound / weightAll;
        double fitTerm = fitted.Length >= 2 ? 1 - (0.5 * Math.Min(1, rmsRel / 0.08)) : 1;
        double aspectTerm = 1;
        if (t.AspectRatio is { } ratio)
        {
            double e = Math.Abs(Math.Log((width / height) / ratio));
            double tolerance = Math.Log(1 + t.AspectTolerance);
            aspectTerm = e <= tolerance ? 1 : 1 - (0.2 * Math.Min(1, (e - tolerance) / tolerance));
        }

        double score = Math.Clamp(anchorTerm * fitTerm * aspectTerm, 0, 1);
        int count = picks.Count(p => p.Used || p.Anchor.Box is null);
        return new TemplateFit(t, index, score, count, fit, frameWidth, aligned);
    }

    private static double Scale(Affine a) => Math.Sqrt((a.A * a.A) + (a.B * a.B));

    private static double Dist(OcrPoint a, OcrPoint b) => Math.Sqrt(((a.X - b.X) * (a.X - b.X)) + ((a.Y - b.Y) * (a.Y - b.Y)));

    // The reading of an anchor that is most similar and nearest to where the frame puts it; with a radius, readings farther away than that are not considered.
    private static Pick? Choose(OcrTemplateAnchor anchor, List<Candidate> cands, double frameWidth, Affine place, double radius)
    {
        if (cands.Count == 0)
        {
            return null;
        }

        OcrPoint frame = anchor.Box is { } b ? new OcrPoint((b.Left + b.Right) / 2 * frameWidth, (b.Top + b.Bottom) / 2) : default;
        Candidate? best = null;
        double bestValue = double.NegativeInfinity;
        foreach (Candidate c in cands)
        {
            double value = c.Similarity;
            if (anchor.Box is not null)
            {
                double d = Dist(place.Apply(frame), Center(c.Run.Box));
                if (d > radius)
                {
                    continue;
                }

                value -= 0.5 * (d / radius);
            }

            if (value > bestValue)
            {
                bestValue = value;
                best = c;
            }
        }

        return best is null ? null : new Pick { Anchor = anchor, Candidate = best, Frame = frame, Pixel = Center(best.Run.Box) };
    }

    private static OcrPoint Center(OcrBox b) => new((b.Left + b.Right) / 2, (b.Top + b.Bottom) / 2);

    // The similarity (scale, turn, shift) of the least squared distance from the frame points of the boxed anchors to where they were read: with
    // frame points p and pixels q about their means, a = sum(conj(p) q) / sum(|p|^2) as complex numbers.
    private static bool Solve(List<Pick> picks, double frameWidth, double s0, out Affine fit)
    {
        fit = default;
        Pick[] used = [.. picks.Where(p => p.Anchor.Box is not null && p.Used)];
        if (used.Length < 2)
        {
            return false;
        }

        double pmx = used.Average(p => p.Frame.X), pmy = used.Average(p => p.Frame.Y), qmx = used.Average(p => p.Pixel.X), qmy = used.Average(p => p.Pixel.Y);
        double numR = 0, numI = 0, den = 0;
        foreach (Pick p in used)
        {
            double px = p.Frame.X - pmx, py = p.Frame.Y - pmy, qx = p.Pixel.X - qmx, qy = p.Pixel.Y - qmy;
            numR += (px * qx) + (py * qy);
            numI += (px * qy) - (py * qx);
            den += (px * px) + (py * py);
        }

        // Anchors on top of one another cannot say how the frame is scaled or turned.
        if (den < 0.0025 * frameWidth * frameWidth / 4)
        {
            return false;
        }

        double ar = numR / den, ai = numI / den;
        double scale = Math.Sqrt((ar * ar) + (ai * ai));
        if (!(scale > 0.1 * s0 && scale < 10 * s0))
        {
            return false;
        }

        if (Math.Abs(Math.Atan2(ai, ar)) < SnapRadians)
        {
            ar = scale;
            ai = 0;
        }

        double e = qmx - ((ar * pmx) - (ai * pmy)), f = qmy - ((ai * pmx) + (ar * pmy));
        fit = new Affine(ar, ai, -ai, ar, e, f);
        return true;
    }

    // One boxed anchor: shift the frame so the anchor lands where it was read; its size on the page, against its box's, gives the scale when they differ plausibly.
    private static Affine Single(Pick pick, double s0, double frameWidth, Affine start)
    {
        double scale = Scale(start);
        OcrBox box = pick.Anchor.Box!.Value;
        double expectedWidth = (box.Right - box.Left) * frameWidth;
        double readWidth = pick.Candidate.Run.Box.Right - pick.Candidate.Run.Box.Left;
        if (expectedWidth > 0 && readWidth > 0)
        {
            double ratio = readWidth / expectedWidth;
            if (ratio > 0.2 * s0 && ratio < 5 * s0)
            {
                scale = ratio;
            }
        }

        return new Affine(scale, 0, 0, scale, pick.Pixel.X - (scale * pick.Frame.X), pick.Pixel.Y - (scale * pick.Frame.Y));
    }
}
