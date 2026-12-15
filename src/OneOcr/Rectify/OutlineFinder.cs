using OneImage;
using OneOcr.Kernels;

namespace OneOcr.Rectify;

/// <summary>An outline model and the scratch it runs in. Thread-safe.</summary>
internal sealed class OutlineEngine
{
    private readonly BufferPool<float> _pool = new(1L << 25, sizeof(float));

    public OutlineEngine(OutlineModel model, OcrLimits limits)
    {
        Model = model;
        Limits = limits;
        Path = Dispatch.Best;
    }

    public OutlineModel Model { get; }

    public OcrLimits Limits { get; }

    public KernelPath Path { get; }

    /// <summary>The canvas a picture is placed on: the picture's long side fills the canvas less two margins, centred, neutral grey around.</summary>
    internal readonly record struct Placement(int X0, int Y0, int ScaledWidth, int ScaledHeight, double ScaleX, double ScaleY);

    /// <summary>Where the picture lies on the canvas and the exact scale from canvas pixels to picture pixels along each axis.</summary>
    public static Placement Place(int width, int height, int canvas, int margin, int reducedWidth, int reducedHeight, int factor)
    {
        double s = (double)(canvas - (2 * margin)) / Math.Max(width, height);
        int sw = Math.Max(1, (int)Math.Round(width * s, MidpointRounding.ToEven));
        int sh = Math.Max(1, (int)Math.Round(height * s, MidpointRounding.ToEven));
        // The resampled picture covers the reduced picture, which covers the first reducedWidth * factor columns of the original.
        return new Placement((canvas - sw) / 2, (canvas - sh) / 2, sw, sh, sw / ((double)reducedWidth * factor), sh / ((double)reducedHeight * factor));
    }

    /// <summary>Reads a picture onto the canvas and returns the normalized input, <c>[canvas][canvas][3]</c>, and where the picture lies.</summary>
    public float[] Canvas(Image image, int width, int height, out Placement placement, CancellationToken cancellationToken) =>
        Canvas(image, new ImageRect(0, 0, width, height), out placement, cancellationToken);

    /// <summary>As <see cref="Canvas(Image, int, int, out Placement, CancellationToken)"/> for the part of the picture inside <paramref name="area"/>.</summary>
    public float[] Canvas(Image image, ImageRect area, out Placement placement, CancellationToken cancellationToken)
    {
        OutlineModel m = Model;
        int canvas = m.Canvas;
        Rgb24[] scaled = Scale(image, area, canvas, m.Margin, out placement, cancellationToken);
        if (m.Channels != 3)
        {
            return PlaneTensor(DocumentOutlineFinder.BuildPlanes(scaled, placement.ScaledWidth, placement.ScaledHeight, canvas, placement.X0, placement.Y0, m.PalePlanes, m.HoughPlane), m);
        }

        var input = new float[checked(canvas * canvas * 3)];
        float background = (0.5f - m.Mean) / m.Std;
        Array.Fill(input, background);
        for (int y = 0; y < placement.ScaledHeight; y++)
        {
            int row = (((placement.Y0 + y) * canvas) + placement.X0) * 3;
            for (int x = 0; x < placement.ScaledWidth; x++)
            {
                Rgb24 p = scaled[(y * placement.ScaledWidth) + x];
                input[row] = ((p.R / 255f) - m.Mean) / m.Std;
                input[row + 1] = ((p.G / 255f) - m.Mean) / m.Std;
                input[row + 2] = ((p.B / 255f) - m.Mean) / m.Std;
                row += 3;
            }
        }

        return input;
    }

    /// <summary>
    /// The picture inside <paramref name="area"/> scaled to its placed size on a canvas with the given margin (see <c>document-outline-v1.md</c>, pre-processing),
    /// row-major, with where it lies.
    /// </summary>
    public static Rgb24[] Scale(Image image, ImageRect area, int canvas, int margin, out Placement placement, CancellationToken cancellationToken)
    {
        int width = area.Width, height = area.Height;
        int side = canvas - (2 * margin);
        int factor = Math.Max(1, Math.Max(width, height) / (2 * side));
        int rw = Math.Max(1, width / factor), rh = Math.Max(1, height / factor);
        Rgb24[] reduced = Reduce(image, area, factor, rw, rh, cancellationToken);
        placement = Place(width, height, canvas, margin, rw, rh, factor);
        Rgb24[] scaled = reduced;
        if (placement.ScaledWidth != rw || placement.ScaledHeight != rh)
        {
            scaled = new Rgb24[checked(placement.ScaledWidth * placement.ScaledHeight)];
            var resizer = new PixelResizer(maxDegree: 1);
            // Gamma-space resampling with the automatic filter, as the detector's own resizes.
            resizer.Resize<Rgb24>(reduced, rw, rh, scaled, placement.ScaledWidth, placement.ScaledHeight, ResamplingFilter.Auto, linear: false, cancellationToken: cancellationToken);
        }

        return scaled;
    }

    /// <summary>
    /// The 8-bit input planes of a model that takes more than colour (see <c>document-outline-v1.md</c>, "Input planes"), <c>[plane][canvas][canvas]</c>.
    /// </summary>
    public static byte[] Planes(Image image, ImageRect area, int canvas, int margin, bool pale, bool hough, out Placement placement, CancellationToken cancellationToken)
    {
        Rgb24[] scaled = Scale(image, area, canvas, margin, out placement, cancellationToken);
        return DocumentOutlineFinder.BuildPlanes(scaled, placement.ScaledWidth, placement.ScaledHeight, canvas, placement.X0, placement.Y0, pale, hough);
    }

    /// <summary>
    /// The network input of a model with planes from its 8-bit planes: <c>[canvas][canvas][channels]</c>, colour and pale planes as
    /// <c>(q / 255 - mean) / std</c>, the line plane as <c>q / 255</c> (<c>document-outline-v1.md</c>, "Input planes").
    /// </summary>
    internal static float[] PlaneTensor(byte[] planes, OutlineModel m)
    {
        int area = m.Canvas * m.Canvas, channels = m.Channels;
        var input = new float[checked(area * channels)];
        int normalised = channels - (m.HoughPlane ? 1 : 0);
        for (int c = 0; c < channels; c++)
        {
            bool line = c >= normalised;
            for (int i = 0; i < area; i++)
            {
                float v = planes[(c * area) + i] / 255f;
                input[(i * channels) + c] = line ? v : (v - m.Mean) / m.Std;
            }
        }

        return input;
    }

    private static Rgb24[] Reduce(Image image, ImageRect area, int factor, int rw, int rh, CancellationToken cancellationToken)
    {
        var result = new Rgb24[checked(rw * rh)];
        const int stripRows = 8;
        int sourceWidth = rw * factor;
        var strip = new Rgb24[checked(sourceWidth * factor * stripRows)];
        int n = factor * factor;
        for (int y0 = 0; y0 < rh; y0 += stripRows)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int rows = Math.Min(stripRows, rh - y0);
            int sourceRows = rows * factor;
            ImageGuard.Run(() => image.CopyPixelsTo<Rgb24>(strip.AsSpan(0, sourceWidth * sourceRows), new ImageRect(area.X, area.Y + (y0 * factor), sourceWidth, sourceRows), useRegionCache: false, 0, cancellationToken));
            for (int wy = 0; wy < rows; wy++)
            {
                for (int wx = 0; wx < rw; wx++)
                {
                    if (factor == 1)
                    {
                        result[((y0 + wy) * rw) + wx] = strip[(wy * sourceWidth) + wx];
                        continue;
                    }

                    int sr = 0, sg = 0, sb = 0;
                    for (int fy = 0; fy < factor; fy++)
                    {
                        int row = (((wy * factor) + fy) * sourceWidth) + (wx * factor);
                        for (int fx = 0; fx < factor; fx++)
                        {
                            Rgb24 p = strip[row + fx];
                            sr += p.R;
                            sg += p.G;
                            sb += p.B;
                        }
                    }

                    result[((y0 + wy) * rw) + wx] = new Rgb24((byte)((sr + (n / 2)) / n), (byte)((sg + (n / 2)) / n), (byte)((sb + (n / 2)) / n));
                }
            }
        }

        return result;
    }

    /// <summary>Runs the network and extracts the outline; null when the network sees no document. Corners are in picture pixels, clockwise.</summary>
    /// <param name="image">The picture.</param>
    /// <param name="width">Its width.</param>
    /// <param name="height">Its height.</param>
    /// <param name="degree">Most threads to use.</param>
    /// <param name="present">The network's probability that the picture holds a document, whether or not an outline could be cut from its maps.</param>
    /// <param name="cancellationToken">Cancels between layers.</param>
    /// <returns>The outline, or null.</returns>
    public FoundOutline? Find(Image image, int width, int height, int degree, out double present, CancellationToken cancellationToken)
    {
        float[] input = Canvas(image, width, height, out Placement p, cancellationToken);
        OutlineMaps maps = OutlineForward.Run(Model, Path, degree, _pool, input, Limits, null, cancellationToken);
        present = FastMath.Sigmoid(maps.Present);
        return Extract(maps, p);
    }

    public FoundOutline? Extract(OutlineMaps maps, Placement p)
    {
        OutlineQuad? q = OutlineExtract.Run(maps, Model.Canvas, Model.Thresholds);
        if (q is not { } quad)
        {
            return null;
        }

        var points = new OcrPoint[4];
        for (int i = 0; i < 4; i++)
        {
            points[i] = new OcrPoint((quad.Corners[i].X - p.X0) / p.ScaleX, (quad.Corners[i].Y - p.Y0) / p.ScaleY);
        }

        double confidence = quad.Confidence;
        if (Model.Calibration is { } cal)
        {
            confidence = cal.Apply(OutlineModel.CurveKey, (float)confidence);
        }

        return DocumentOutlineFinder.Order(points, 1, confidence);
    }
}
