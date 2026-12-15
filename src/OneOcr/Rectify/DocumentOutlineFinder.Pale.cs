namespace OneOcr.Rectify;

internal static partial class DocumentOutlineFinder
{
    /// <summary>The two re-expressions of the working picture the pale-sheet search runs on.</summary>
    private enum Tonal
    {
        /// <summary>Luma and two opponent channels, smoothed by a small box filter and then histogram-equalised.</summary>
        SmoothOpponentEqualise,

        /// <summary>The opponent channels, smoothed and then divided by their local contrast over a wide window.</summary>
        WideLocalNormalOpponent,
    }

    /// <summary>
    /// Candidates for a sheet whose paper is about as light as the surface under it: the classical search (<see cref="Candidates"/>) run again on two
    /// re-expressions of the working picture, at most <paramref name="perPass"/> outlines from each, distinct from each other.
    /// A pale sheet steps by a few levels across its border, below what the edge threshold and the side scoring expect, and the text inside it
    /// out-votes its silhouette. Three cues, all plain per-pixel or box-filter arithmetic, work against that:
    /// <list type="bullet">
    /// <item>Opponent channels (luma, red minus green, the mean of red and green minus blue; the colour-opponent coding of Hering 1920, in the form
    /// colour television and JPEG use) so that a colour step counts even when the brightness does not move.</item>
    /// <item>Histogram equalisation per channel (Gonzalez and Woods, "Digital Image Processing", histogram processing): tones the picture
    /// uses densely, the sheet and the table, are pushed apart, which multiplies the faint steps.</item>
    /// <item>A box smoothing before it (radius 2, twice) that fades print and texture but keeps the silhouette; or, in the second pass, local contrast
    /// normalisation (subtract the local mean, divide by the local deviation plus a floor, the local-statistics idea of the adaptive binarisation of
    /// Niblack, "An Introduction to Digital Image Processing", 1986, and Sauvola and Pietikäinen, "Adaptive document image binarization", Pattern
    /// Recognition 33, 2000), which makes a step between two flat regions the same size whatever its height.</item>
    /// </list>
    /// The outlines are in the same source pixels as those of <see cref="Candidates"/>; quality and rank refer to the re-expressed picture. Everything is
    /// float or double without fused multiply-add, box sums run in a fixed order, so the result is the same on every path and degree.
    /// </summary>
    public static List<OutlineCandidate> PaleCandidates(WorkImage work, int perPass, CancellationToken cancellationToken)
    {
        var result = new List<OutlineCandidate>();
        double distance = 0.03 * Math.Sqrt(((double)work.Width * work.Width) + ((double)work.Height * work.Height)) * work.Factor;
        foreach (Tonal tonal in new[] { Tonal.SmoothOpponentEqualise, Tonal.WideLocalNormalOpponent })
        {
            cancellationToken.ThrowIfCancellationRequested();
            foreach (OutlineCandidate c in Candidates(Remap(work, tonal), perPass, cancellationToken))
            {
                if (!result.Any(k => Near(k.Outline, c.Outline, distance)))
                {
                    result.Add(c);
                }
            }
        }

        return result;
    }

    private static WorkImage Remap(WorkImage work, Tonal tonal)
    {
        int w = work.Width, h = work.Height, n = w * h;
        var y = new float[n];
        var rg = new float[n];
        var by = new float[n];
        for (int i = 0; i < n; i++)
        {
            y[i] = (0.299f * work.R[i]) + (0.587f * work.G[i]) + (0.114f * work.B[i]);
            rg[i] = 128f + work.R[i] - work.G[i];
            by[i] = 128f + (0.5f * (work.R[i] + work.G[i])) - work.B[i];
        }

        y = BoxBlur(BoxBlur(y, w, h, SmoothRadius), w, h, SmoothRadius);
        rg = BoxBlur(BoxBlur(rg, w, h, SmoothRadius), w, h, SmoothRadius);
        by = BoxBlur(BoxBlur(by, w, h, SmoothRadius), w, h, SmoothRadius);

        return tonal == Tonal.WideLocalNormalOpponent
            ? new WorkImage(w, h, work.Factor, LocalNormalise(y, w, h), LocalNormalise(rg, w, h), LocalNormalise(by, w, h))
            : new WorkImage(w, h, work.Factor, Equalise(y), Equalise(rg), Equalise(by));
    }

    private const int SmoothRadius = 2, NormalRadius = 16;
    private const double NormalFloor = 3;

    // (x - local mean) / (local deviation + floor), scaled so one deviation is 64 levels, centred on 128 and clamped to 0..255.
    private static float[] LocalNormalise(float[] x, int w, int h)
    {
        float[] mean = BoxBlur(x, w, h, NormalRadius);
        var dev2 = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            float d = x[i] - mean[i];
            dev2[i] = d * d;
        }

        float[] variance = BoxBlur(dev2, w, h, NormalRadius);
        var result = new float[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            double v = 128 + (64 * (x[i] - mean[i]) / (Math.Sqrt(variance[i]) + NormalFloor));
            result[i] = (float)Math.Clamp(v, 0, 255);
        }

        return result;
    }

    // Separable box filter of half-width r with the border pixels repeated; running sums in double in a fixed order.
    private static float[] BoxBlur(float[] x, int w, int h, int r)
    {
        var tmp = new float[x.Length];
        var result = new float[x.Length];
        double norm = 1.0 / ((2 * r) + 1);
        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            double sum = 0;
            for (int k = -r; k <= r; k++)
            {
                sum += x[row + Math.Clamp(k, 0, w - 1)];
            }

            for (int c = 0; c < w; c++)
            {
                tmp[row + c] = (float)(sum * norm);
                sum += x[row + Math.Min(w - 1, c + r + 1)] - x[row + Math.Max(0, c - r)];
            }
        }

        for (int c = 0; c < w; c++)
        {
            double sum = 0;
            for (int k = -r; k <= r; k++)
            {
                sum += tmp[(Math.Clamp(k, 0, h - 1) * w) + c];
            }

            for (int y = 0; y < h; y++)
            {
                result[(y * w) + c] = (float)(sum * norm);
                sum += tmp[(Math.Min(h - 1, y + r + 1) * w) + c] - tmp[(Math.Max(0, y - r) * w) + c];
            }
        }

        return result;
    }

    // Histogram equalisation over 256 bins (values clamped to 0..255): the cumulative distribution scaled to 0..255 with the first occupied bin at 0,
    // interpolated between bins so the map stays monotone.
    private static float[] Equalise(float[] channel)
    {
        var hist = new int[256];
        foreach (float v in channel)
        {
            hist[Math.Clamp((int)v, 0, 255)]++;
        }

        int n = channel.Length, first = 0;
        while (first < 255 && hist[first] == 0)
        {
            first++;
        }

        var table = new float[256];
        long acc = 0, denominator = Math.Max(1, n - hist[first]);
        for (int i = 0; i < 256; i++)
        {
            acc += hist[i];
            table[i] = i < first ? 0f : 255f * (acc - hist[first]) / denominator;
        }

        var result = new float[n];
        for (int i = 0; i < n; i++)
        {
            float v = Math.Clamp(channel[i], 0f, 255f);
            int k = Math.Min(254, (int)v);
            result[i] = table[k] + ((table[k + 1] - table[k]) * (v - k));
        }

        return result;
    }
}
