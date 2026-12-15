using OneImage;

namespace OneOcr.Rectify;

/// <summary>From four corners to the size of the upright document and the maps between it and the image.</summary>
internal static class DocumentGeometry
{
    public static OcrDocumentQuad? Create(OcrQuad corners, double confidence, int imageWidth, int imageHeight, double? aspect, OcrLimits limits, bool scaleToLimit, out string? why)
    {
        why = null;
        OcrPoint[] p = [corners.P0, corners.P1, corners.P2, corners.P3];
        foreach (OcrPoint q in p)
        {
            if (!double.IsFinite(q.X) || !double.IsFinite(q.Y) || Math.Abs(q.X) > 1e7 || Math.Abs(q.Y) > 1e7)
            {
                why = "A corner is not finite or lies absurdly far from the image.";
                return null;
            }
        }

        double minSide = 2;
        double area = 0;
        for (int i = 0; i < 4; i++)
        {
            OcrPoint a = p[i], b = p[(i + 1) & 3], c = p[(i + 2) & 3];
            double ux = b.X - a.X, uy = b.Y - a.Y, vx = c.X - b.X, vy = c.Y - b.Y;
            double lu = Math.Sqrt((ux * ux) + (uy * uy)), lv = Math.Sqrt((vx * vx) + (vy * vy));
            if (lu < minSide || lv < minSide)
            {
                why = "A side of the outline is shorter than 2 pixels.";
                return null;
            }

            // A clockwise turn (y down) with a sine of at least sin(20 degrees) between the sides.
            double cross = (ux * vy) - (uy * vx);
            if (!(cross >= 0.34 * lu * lv))
            {
                why = "The outline is not convex and clockwise, or has an angle outside 20 to 160 degrees.";
                return null;
            }

            area += (a.X * b.Y) - (b.X * a.Y);
        }

        if (!(area / 2 >= 16))
        {
            why = "The outline has an area under 16 pixels.";
            return null;
        }

        double top = Dist(p[0], p[1]), bottom = Dist(p[3], p[2]), left = Dist(p[0], p[3]), right = Dist(p[1], p[2]);
        double ratio = aspect ?? Estimate(p, imageWidth, imageHeight, ((top + bottom) / 2) / ((left + right) / 2));
        double height = Math.Max(Math.Max(left, right), Math.Max(top, bottom) / ratio);
        double width = ratio * height;
        if (!(width >= 1 && height >= 1) || !double.IsFinite(width) || !double.IsFinite(height))
        {
            why = "The outline has no usable size.";
            return null;
        }

        if (width * height > limits.MaxImagePixels)
        {
            if (!scaleToLimit)
            {
                throw new OcrLimitException(nameof(OcrLimits.MaxImagePixels), limits.MaxImagePixels, (long)Math.Min(width * height, long.MaxValue / 2.0));
            }

            double k = Math.Sqrt(limits.MaxImagePixels / (width * height));
            width *= k;
            height *= k;
        }

        int w = Math.Max(1, (int)Math.Floor(width + 0.5)), h = Math.Max(1, (int)Math.Floor(height + 0.5));
        Homography? unit = Homography.FromUnitSquare(corners);
        if (unit is not { } u)
        {
            why = "The outline is degenerate.";
            return null;
        }

        // The projective map is valid where its denominator stays positive over the whole document.
        if (!(u.Denominator(0, 0) > 0 && u.Denominator(1, 0) > 0 && u.Denominator(1, 1) > 0 && u.Denominator(0, 1) > 0))
        {
            why = "The outline is not a view of a flat rectangle.";
            return null;
        }

        Homography toImage = u.FromPixels(w, h);
        Homography? back = toImage.Inverse();
        if (back is not { } toDoc)
        {
            why = "The outline is degenerate.";
            return null;
        }

        return new OcrDocumentQuad(corners, confidence, w, h, toImage, toDoc);
    }

    private static double Dist(OcrPoint a, OcrPoint b) => Math.Sqrt(((a.X - b.X) * (a.X - b.X)) + ((a.Y - b.Y) * (a.Y - b.Y)));

    // The document's width over height as seen from the outline of a pinhole camera whose axis passes through the image centre and whose pixels are
    // square (Zhang and He, "Whiteboard scanning and image enhancement", Digital Signal Processing 17, 2007, sec. 3.1). Falls back to the mean side
    // lengths when the outline is nearly a parallelogram (no perspective to measure) or the estimate is implausible.
    private static double Estimate(OcrPoint[] p, int imageWidth, int imageHeight, double simple)
    {
        double u0 = imageWidth / 2.0, v0 = imageHeight / 2.0;
        // m1 top-left, m2 top-right, m3 bottom-left, m4 bottom-right, homogeneous with the centre as origin.
        double[] m1 = [p[0].X - u0, p[0].Y - v0, 1], m2 = [p[1].X - u0, p[1].Y - v0, 1], m3 = [p[3].X - u0, p[3].Y - v0, 1], m4 = [p[2].X - u0, p[2].Y - v0, 1];
        double[] c14 = Cross(m1, m4), c24 = Cross(m2, m4), c34 = Cross(m3, m4);
        double d2 = Dot(c24, m3), d3 = Dot(c34, m2);
        if (Math.Abs(d2) < 1e-12 || Math.Abs(d3) < 1e-12)
        {
            return simple;
        }

        double k2 = Dot(c14, m3) / d2, k3 = Dot(c14, m2) / d3;
        double[] n2 = [(k2 * m2[0]) - m1[0], (k2 * m2[1]) - m1[1], (k2 * m2[2]) - m1[2]];
        double[] n3 = [(k3 * m3[0]) - m1[0], (k3 * m3[1]) - m1[1], (k3 * m3[2]) - m1[2]];
        double scale = Math.Max(imageWidth, imageHeight);
        if (Math.Abs(n2[2] * n3[2]) < 1e-6 || !double.IsFinite(k2) || !double.IsFinite(k3))
        {
            return simple;
        }

        double f2 = -((n2[0] * n3[0]) + (n2[1] * n3[1])) / (n2[2] * n3[2]);
        // A focal length outside 0.25 to 8 image diagonals is not a camera.
        if (!(f2 > 0.0625 * scale * scale && f2 < 64 * scale * scale))
        {
            return simple;
        }

        double top = (((n2[0] * n2[0]) + (n2[1] * n2[1])) / f2) + (n2[2] * n2[2]);
        double bottom = (((n3[0] * n3[0]) + (n3[1] * n3[1])) / f2) + (n3[2] * n3[2]);
        if (!(top > 0 && bottom > 0))
        {
            return simple;
        }

        double r = Math.Sqrt(top / bottom);
        return double.IsFinite(r) && r > 0.6 * simple && r < 1.6 * simple ? r : simple;
    }

    private static double[] Cross(double[] a, double[] b) => [(a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0])];

    private static double Dot(double[] a, double[] b) => (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
}

/// <summary>Resamples the pixels inside an outline to an upright rectangle.</summary>
internal static class DocumentWarp
{
    public static Image Warp(Image image, int imageWidth, int imageHeight, OcrDocumentQuad quad, CancellationToken cancellationToken)
    {
        var source = new Rgb24[checked(imageWidth * imageHeight)];
        ImageGuard.Run(() => image.CopyPixelsTo<Rgb24>(source, new ImageRect(0, 0, imageWidth, imageHeight), useRegionCache: false, 0, cancellationToken));
        return Warp(source, imageWidth, imageHeight, quad, cancellationToken);
    }

    /// <summary>As <see cref="Warp(Image, int, int, OcrDocumentQuad, CancellationToken)"/> over pixels that are already copied out, so several outlines of one picture share one copy.</summary>
    public static Image Warp(Rgb24[] source, int imageWidth, int imageHeight, OcrDocumentQuad quad, CancellationToken cancellationToken)
    {
        int w = quad.Width, h = quad.Height;
        var output = new Rgb24[checked(w * h)];
        Homography m = quad.ToImageMap;
        for (int j = 0; j < h; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int i = 0; i < w; i++)
            {
                OcrPoint s = m.Apply(i + 0.5, j + 0.5);
                output[(j * w) + i] = Sample(source, imageWidth, imageHeight, s.X - 0.5, s.Y - 0.5);
            }
        }

        return Image.FromPixels<Rgb24>(output, w, h);
    }

    // Bilinear between pixel centres in plain double arithmetic; positions outside the image take the nearest edge pixel.
    private static Rgb24 Sample(Rgb24[] px, int width, int height, double fx, double fy)
    {
        if (!(fx > -1e6 && fx < 1e6 && fy > -1e6 && fy < 1e6))
        {
            fx = Math.Clamp(double.IsNaN(fx) ? 0 : fx, -1e6, 1e6);
            fy = Math.Clamp(double.IsNaN(fy) ? 0 : fy, -1e6, 1e6);
        }

        int ix = (int)Math.Floor(fx), iy = (int)Math.Floor(fy);
        double wx = fx - ix, wy = fy - iy;
        int x0 = Math.Clamp(ix, 0, width - 1), x1 = Math.Clamp(ix + 1, 0, width - 1), y0 = Math.Clamp(iy, 0, height - 1), y1 = Math.Clamp(iy + 1, 0, height - 1);
        Rgb24 a = px[(y0 * width) + x0], b = px[(y0 * width) + x1], c = px[(y1 * width) + x0], d = px[(y1 * width) + x1];
        return new Rgb24(Mix(a.R, b.R, c.R, d.R, wx, wy), Mix(a.G, b.G, c.G, d.G, wx, wy), Mix(a.B, b.B, c.B, d.B, wx, wy));
    }

    private static byte Mix(byte a, byte b, byte c, byte d, double wx, double wy)
    {
        double top = (a * (1 - wx)) + (b * wx), bottom = (c * (1 - wx)) + (d * wx);
        double v = (top * (1 - wy)) + (bottom * wy);
        return (byte)Math.Clamp(Math.Floor(v + 0.5), 0, 255);
    }
}
