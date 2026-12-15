using OneOcr.Detection;
using OneOcr.Kernels;
using OneOcr.Recognition;

namespace OneOcr.Rectify;

/// <summary>The outline network's output maps for one canvas: logits, one value per cell.</summary>
internal sealed class OutlineMaps
{
    /// <summary>Inside-the-document logits, <c>[Cells][Cells]</c>.</summary>
    public required float[] Seg { get; init; }

    /// <summary>Corner logits, <c>[Cells][Cells]</c>.</summary>
    public required float[] Corner { get; init; }

    /// <summary>Corner offsets in cells from the cell centre, <c>[2][Cells][Cells]</c> (x plane, then y plane).</summary>
    public required float[] Offset { get; init; }

    /// <summary>Presence logit of a document in the picture.</summary>
    public required float Present { get; init; }

    public required int Cells { get; init; }
}

/// <summary>
/// The <c>docoutline-v1</c> forward pass (docs/spec/document-outline-v1.md) on the detector's kernels: the first convolution is a
/// matrix product over its 27 taps padded to 32, so every output is one independent sum in the library's fixed order and parallel work
/// splits by output rows. The maps do not depend on the kernel path or the degree of parallelism.
/// </summary>
internal static class OutlineForward
{
    /// <summary>Runs the network on a normalized canvas, <c>[canvas][canvas][channels]</c> (rows, columns, channels in plane order).</summary>
    public static OutlineMaps Run(
        OutlineModel model, KernelPath path, int degree, BufferPool<float> pool, float[] input, OcrLimits limits,
        ForwardTrace? trace, CancellationToken cancellationToken, int canvas = 0)
    {
        // A canvas other than the model's own is for tests: the network is fully convolutional.
        int s = canvas > 0 ? canvas : model.Canvas, h2 = s / 2, w2 = s / 2;
        int channels = model.Channels, taps = model.Taps;
        if (input.Length < (long)s * s * channels)
        {
            throw new ArgumentException("The input is smaller than the canvas needs.", nameof(input));
        }

        DbNetForward.CheckElements(limits, (long)h2 * w2 * taps);
        var arena = new Arena(pool);
        try
        {
            int stemP = model.Stem.OutPadded;
            DbNetForward.CheckElements(limits, (long)h2 * w2 * stemP);
            float[] cols = arena.Take((long)h2 * w2 * taps, clear: true);
            int rowsPerTask = Math.Max(1, 4096 / w2);
            DbNetForward.Rows(h2, rowsPerTask, degree, (y0, y1) => Im2Col(input, s, channels, taps, y0, y1, cols), cancellationToken);
            float[] stem = arena.Take((long)h2 * w2 * stemP, clear: true);
            DbNetForward.PointwiseInto(model.Stem, path, degree, cols, h2 * w2, relu: true, stem, stemP, cancellationToken);
            arena.Give(cols);
            Trace(trace, "stem", stem, h2, w2, model.StemChannels, stemP);

            var lateral = new float[4][];
            float[] current = stem;
            int h = h2, w = w2;
            float[]? stage3 = null;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < model.Stages[i].Length; j++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    float[] next = DbNetForward.Block(model.Stages[i][j], path, degree, arena, current, h, w, j == 0 ? 2 : 1, limits, cancellationToken, out int nh, out int nw);
                    arena.Give(current);
                    current = next;
                    h = nh;
                    w = nw;
                }

                DwBlock last = model.Stages[i][^1];
                Trace(trace, $"stage{i}", current, h, w, last.Out, last.OutPadded);
                lateral[i] = DbNetForward.Pointwise(model.Lateral[i], path, degree, arena, current, h * w, relu: false, model.Lateral[i].OutPadded, cancellationToken);
                if (i == 3)
                {
                    stage3 = current;
                }
            }

            int h3 = h, w3 = w;
            float present = Present(model, path, stage3!, h3 * w3);
            trace?.Add("present", [present], 1);
            arena.Give(stage3);

            // Top-down: p16 = lat2 + up2(lat3); p8 = smooth8(lat1 + up2(p16)); p4 = smooth4(lat0 + up2(p8)). p16 is not smoothed.
            int fpnP = model.Lateral[0].OutPadded;
            DbNetForward.AddUp(lateral[2], h3 * 2, w3 * 2, fpnP, lateral[3], path, degree, cancellationToken);
            arena.Give(lateral[3]);
            DbNetForward.AddUp(lateral[1], h3 * 4, w3 * 4, fpnP, lateral[2], path, degree, cancellationToken);
            arena.Give(lateral[2]);
            float[] p8 = DbNetForward.Block(model.Smooth8, path, degree, arena, lateral[1], h3 * 4, w3 * 4, 1, limits, cancellationToken, out _, out _);
            arena.Give(lateral[1]);
            Trace(trace, "p8", p8, h3 * 4, w3 * 4, model.Smooth8.Out, model.Smooth8.OutPadded);
            int g = h3 * 8;
            DbNetForward.AddUp(lateral[0], g, g, fpnP, p8, path, degree, cancellationToken);
            arena.Give(p8);
            float[] p4 = DbNetForward.Block(model.Smooth4, path, degree, arena, lateral[0], g, g, 1, limits, cancellationToken, out _, out _);
            arena.Give(lateral[0]);
            Trace(trace, "p4", p4, g, g, model.Smooth4.Out, model.Smooth4.OutPadded);
            float[] trunk = DbNetForward.Block(model.Trunk, path, degree, arena, p4, g, g, 1, limits, cancellationToken, out _, out _);
            arena.Give(p4);
            Trace(trace, "trunk", trunk, g, g, model.Trunk.Out, model.Trunk.OutPadded);

            int cells = g * g;
            var seg = new float[cells];
            var corner = new float[cells];
            var offsetInterleaved = new float[cells * 2];
            DbNetForward.PointwiseInto(model.SegOut, path, degree, trunk, cells, relu: false, seg, 1, cancellationToken);
            DbNetForward.PointwiseInto(model.CornerOut, path, degree, trunk, cells, relu: false, corner, 1, cancellationToken);
            DbNetForward.PointwiseInto(model.OffsetOut, path, degree, trunk, cells, relu: false, offsetInterleaved, 2, cancellationToken);
            var offset = new float[cells * 2];
            for (int i = 0; i < cells; i++)
            {
                offset[i] = offsetInterleaved[2 * i];
                offset[cells + i] = offsetInterleaved[(2 * i) + 1];
            }

            trace?.Add("seg", seg, 1, g, g);
            trace?.Add("corner", corner, 1, g, g);
            trace?.Add("offset", offset, 2, g, g);
            return new OutlineMaps { Seg = seg, Corner = corner, Offset = offset, Present = present, Cells = g };
        }
        finally
        {
            arena.ReturnAll();
        }
    }

    // Output rows [y0, y1) of the first convolution's input matrix: 3 x 3 taps over the three colour channels, stride 2, zero padding 1.
    // Zero padding is a zero activation; a tap past the canvas edge stays 0 from the cleared buffer.
    private static void Im2Col(float[] input, int s, int channels, int taps, int y0, int y1, float[] cols)
    {
        int w2 = s / 2;
        for (int oy = y0; oy < y1; oy++)
        {
            for (int ox = 0; ox < w2; ox++)
            {
                int row = ((oy * w2) + ox) * taps;
                for (int ky = 0; ky < 3; ky++)
                {
                    int iy = (oy * 2) - 1 + ky;
                    if (iy < 0 || iy >= s)
                    {
                        continue;
                    }

                    for (int kx = 0; kx < 3; kx++)
                    {
                        int ix = (ox * 2) - 1 + kx;
                        if (ix < 0 || ix >= s)
                        {
                            continue;
                        }

                        int src = ((iy * s) + ix) * channels;
                        int dst = row + (((ky * 3) + kx) * channels);
                        for (int c = 0; c < channels; c++)
                        {
                            cols[dst + c] = input[src + c];
                        }
                    }
                }
            }
        }
    }

    // Global average of the stage-3 map per channel, then one linear layer to a single logit.
    private static float Present(OutlineModel model, KernelPath path, float[] stage3, int pixels)
    {
        int c = model.Stages[3][^1].Out;
        var means = new float[DetectKernels.Padded(c)];
        DetectKernels.ChannelMeans(path, stage3, pixels, DetectKernels.Padded(c), means);
        return Gemm.Dot(path, model.PresentWeight.AsSpan(0, c), means.AsSpan(0, c)) + model.PresentBias;
    }

    private static void Trace(ForwardTrace? trace, string name, float[] data, int h, int w, int channels, int stride)
    {
        if (trace is null)
        {
            return;
        }

        var nchw = new float[channels * h * w];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                for (int c = 0; c < channels; c++)
                {
                    nchw[(((c * h) + y) * w) + x] = data[(((y * w) + x) * stride) + c];
                }
            }
        }

        trace.Add(name, nchw, channels, h, w);
    }
}
