using OneImage;

namespace OneOcr.Regions;

/// <summary>
/// How one region is cut out of an image: the part of the image it covers, the size of the crop that is read, and the map from crop
/// pixels back to image pixels. Planning looks only at the region's corners and the image size, so every limit is checked before pixels move.
/// </summary>
internal sealed class RegionCut
{
    private readonly int _imageWidth, _imageHeight;
    private int _x0, _y0, _x1, _y1;
    private int _partWidth, _partHeight, _margin;
    private bool _rotated;
    private OcrQuad _quad;

    private RegionCut(int imageWidth, int imageHeight)
    {
        _imageWidth = imageWidth;
        _imageHeight = imageHeight;
    }

    public bool IsOutside { get; private set; }

    public bool IsClipped { get; private set; }

    public OcrBox? ReadBox { get; private set; }

    /// <summary>The map from pixels of the crop to pixels of the image.</summary>
    public Affine CropToImage { get; private set; }

    private int CropWidth => _partWidth + (2 * _margin);

    private int CropHeight => _partHeight + (2 * _margin);

    public static RegionCut Plan(OcrReadRegion region, int imageWidth, int imageHeight, OcrLimits limits)
    {
        var cut = new RegionCut(imageWidth, imageHeight);
        OcrBox b = region.Bounds;
        cut.IsClipped = b.Left < 0 || b.Top < 0 || b.Right > imageWidth || b.Bottom > imageHeight;
        // The covered part of the image, in whole pixels (every pixel the region touches).
        double fx0 = Math.Max(0, Math.Floor(b.Left)), fy0 = Math.Max(0, Math.Floor(b.Top));
        double fx1 = Math.Min(imageWidth, Math.Ceiling(b.Right)), fy1 = Math.Min(imageHeight, Math.Ceiling(b.Bottom));
        if (!(fx1 > fx0) || !(fy1 > fy0))
        {
            cut.IsOutside = true;
            cut.IsClipped = false;
            return cut;
        }

        cut._x0 = (int)fx0;
        cut._y0 = (int)fy0;
        cut._x1 = (int)fx1;
        cut._y1 = (int)fy1;
        cut.ReadBox = new OcrBox(cut._x0, cut._y0, cut._x1, cut._y1);
        cut._margin = (int)Math.Ceiling(region.Margin);
        cut._quad = region.Quad;
        Check((long)(cut._x1 - cut._x0) * (cut._y1 - cut._y0), limits);
        if (region.IsAxisAligned)
        {
            // The part is the pixels the box touches.
            cut._partWidth = cut._x1 - cut._x0;
            cut._partHeight = cut._y1 - cut._y0;
            cut.CropToImage = Affine.Translation(cut._x0 - cut._margin, cut._y0 - cut._margin);
            Check((long)cut.CropWidth * cut.CropHeight, limits);
            return cut;
        }

        // A parallelogram: resampled to an upright crop with one pixel per pixel along its sides.
        cut._rotated = true;
        OcrQuad q = region.Quad;
        double along = Math.Sqrt(Math.Pow(q.P1.X - q.P0.X, 2) + Math.Pow(q.P1.Y - q.P0.Y, 2));
        double down = Math.Sqrt(Math.Pow(q.P3.X - q.P0.X, 2) + Math.Pow(q.P3.Y - q.P0.Y, 2));
        double w = Math.Max(1, Math.Ceiling(along)), h = Math.Max(1, Math.Ceiling(down));
        double pixels = (w + (2 * cut._margin)) * (h + (2 * cut._margin));
        if (pixels > limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), limits.MaxImagePixels, (long)Math.Min(pixels, long.MaxValue / 2.0));
        }

        cut._partWidth = (int)w;
        cut._partHeight = (int)h;
        // Part pixel (u, v) lies at corner 0 plus u of the way along the top side and v of the way down the left side; the margin shifts the crop.
        double ax = (q.P1.X - q.P0.X) / w, ay = (q.P1.Y - q.P0.Y) / w, dx = (q.P3.X - q.P0.X) / h, dy = (q.P3.Y - q.P0.Y) / h;
        cut.CropToImage = new Affine(ax, ay, dx, dy, q.P0.X - (cut._margin * (ax + dx)), q.P0.Y - (cut._margin * (ay + dy)));
        return cut;
    }

    private static void Check(long pixels, OcrLimits limits)
    {
        if (pixels > limits.MaxImagePixels)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), limits.MaxImagePixels, pixels);
        }
    }

    public Image Crop(Image image, CancellationToken cancellationToken)
    {
        if (!_rotated && _margin == 0)
        {
            return ImageGuard.Run(() => image.Crop(_x0, _y0, _partWidth, _partHeight));
        }

        int windowWidth = _x1 - _x0, windowHeight = _y1 - _y0;
        var window = new Gray8[checked(windowWidth * windowHeight)];
        ImageGuard.Run(() => image.CopyPixelsTo<Gray8>(window, new ImageRect(_x0, _y0, windowWidth, windowHeight), useRegionCache: false, 0, cancellationToken));
        byte fill = Background(window, windowWidth, windowHeight);
        int cropWidth = CropWidth, cropHeight = CropHeight;
        var output = new Gray8[checked(cropWidth * cropHeight)];
        if (!_rotated)
        {
            // The part as it is, inside a margin of its own background.
            Array.Fill(output, new Gray8(fill));
            for (int y = 0; y < windowHeight; y++)
            {
                window.AsSpan(y * windowWidth, windowWidth).CopyTo(output.AsSpan(((y + _margin) * cropWidth) + _margin, windowWidth));
            }

            return Image.FromPixels<Gray8>(output, cropWidth, cropHeight);
        }

        OcrQuad q = _quad;
        double ax = (q.P1.X - q.P0.X) / _partWidth, ay = (q.P1.Y - q.P0.Y) / _partWidth, dx = (q.P3.X - q.P0.X) / _partHeight, dy = (q.P3.Y - q.P0.Y) / _partHeight;
        for (int j = 0; j < cropHeight; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int i = 0; i < cropWidth; i++)
            {
                // Bilinear sampling between pixel centres, in plain double arithmetic (no fused multiply-add) so that the result is the same everywhere.
                double u = i + 0.5 - _margin, v = j + 0.5 - _margin;
                byte value = fill;
                if (u >= 0 && u < _partWidth && v >= 0 && v < _partHeight)
                {
                    double x = q.P0.X + (ax * u) + (dx * v), y = q.P0.Y + (ay * u) + (dy * v);
                    if (x >= 0 && x < _imageWidth && y >= 0 && y < _imageHeight)
                    {
                        value = Sample(window, windowWidth, windowHeight, x - 0.5 - _x0, y - 0.5 - _y0);
                    }
                }

                output[(j * cropWidth) + i] = new Gray8(value);
            }
        }

        return Image.FromPixels<Gray8>(output, cropWidth, cropHeight);
    }

    private static byte Sample(Gray8[] window, int width, int height, double fx, double fy)
    {
        int ix = (int)Math.Floor(fx), iy = (int)Math.Floor(fy);
        double wx = fx - ix, wy = fy - iy;
        int x0 = Math.Clamp(ix, 0, width - 1), x1 = Math.Clamp(ix + 1, 0, width - 1), y0 = Math.Clamp(iy, 0, height - 1), y1 = Math.Clamp(iy + 1, 0, height - 1);
        double top = (window[(y0 * width) + x0].V * (1 - wx)) + (window[(y0 * width) + x1].V * wx);
        double bottom = (window[(y1 * width) + x0].V * (1 - wx)) + (window[(y1 * width) + x1].V * wx);
        double value = (top * (1 - wy)) + (bottom * wy);
        return (byte)Math.Clamp(Math.Round(value, MidpointRounding.ToEven), 0, 255);
    }

    // What lies beyond the edge of the image, or in a margin, is filled with the part's most common gray, so a light page stays light and a dark one dark.
    private static byte Background(Gray8[] window, int width, int height)
    {
        int[] histogram = new int[32];
        long[] sums = new long[32];
        int step = Math.Max(1, (int)Math.Sqrt((double)width * height / 65536));
        for (int y = 0; y < height; y += step)
        {
            for (int x = 0; x < width; x += step)
            {
                byte v = window[(y * width) + x].V;
                histogram[v >> 3]++;
                sums[v >> 3] += v;
            }
        }

        int best = 0;
        for (int i = 1; i < 32; i++)
        {
            if (histogram[i] > histogram[best])
            {
                best = i;
            }
        }

        return (byte)((sums[best] + (histogram[best] / 2)) / Math.Max(1, histogram[best]));
    }
}
