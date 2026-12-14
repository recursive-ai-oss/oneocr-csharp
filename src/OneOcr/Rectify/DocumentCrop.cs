using OneImage;

namespace OneOcr.Rectify;

/// <summary>The fixed-size gray picture of one candidate outline that the candidate verifier reads.</summary>
internal static class DocumentCrop
{
    /// <summary>Side of the square crop in pixels.</summary>
    public const int Size = 96;

    /// <summary>Share of the quad's width and height added on each side before straightening, so the verifier sees what lies just outside the outline.</summary>
    public const double Margin = 0.15;

    // The straightened picture is made at no more than this many pixels (about 192 x 192) before it is resized to the crop: a camera photo does not need
    // a multi-megapixel warp to be shown at 96 x 96.
    private static readonly OcrLimits WarpLimits = new() { MaxImagePixels = 192 * 192 };

    /// <summary>
    /// The crop of one outline: the quad plus a 15% margin on every side in the straightened frame, straightened as <see cref="OcrDocuments.Rectify(Image, OcrDocumentQuad, CancellationToken)"/> does it
    /// (positions outside the picture take the nearest edge pixel), gray <c>(77 R + 150 G + 29 B + 128) &gt;&gt; 8</c>, resized to 96 x 96 with the automatic filter in gamma space.
    /// </summary>
    /// <returns>The 96 rows of 96 pixels and the aspect ratio (width / height) the rectifier estimates for the outline, or null when the corners are not a usable outline.</returns>
    public static byte[]? Make(Image image, int width, int height, FoundOutline outline, CancellationToken cancellationToken, out double aspect) =>
        Make(image, width, height, outline, null, cancellationToken, out aspect);

    /// <summary>As above; <paramref name="source"/> holds the picture's pixels when the caller has them already (several candidates of one picture share one copy), else null.</summary>
    public static byte[]? Make(Image image, int width, int height, FoundOutline outline, Rgb24[]? source, CancellationToken cancellationToken, out double aspect) =>
        Make(image, width, height, outline, source, Margin, cancellationToken, out aspect);

    /// <summary>As above with the margin given as a share of the quad's width and height (0.15 is the verifier's; a ranker also reads a wider one for context).</summary>
    public static byte[]? Make(Image image, int width, int height, FoundOutline outline, Rgb24[]? source, double margin, CancellationToken cancellationToken, out double aspect)
    {
        aspect = 0;
        OcrDocumentQuad? quad = DocumentGeometry.Create(outline.Corners, outline.Confidence, width, height, null, OcrLimits.Default, scaleToLimit: true, out _);
        if (quad is null)
        {
            return null;
        }

        aspect = quad.AspectRatio;
        double w = quad.Width, h = quad.Height;
        OcrPoint a = quad.ToImage(new OcrPoint(-margin * w, -margin * h)), b = quad.ToImage(new OcrPoint(w + (margin * w), -margin * h));
        OcrPoint c = quad.ToImage(new OcrPoint(w + (margin * w), h + (margin * h))), d = quad.ToImage(new OcrPoint(-margin * w, h + (margin * h)));
        OcrDocumentQuad? wide = DocumentGeometry.Create(new OcrQuad(a, b, c, d), 1, width, height, quad.AspectRatio, WarpLimits, scaleToLimit: true, out _);
        if (wide is null)
        {
            return null;
        }

        Image straightened = source is null ? DocumentWarp.Warp(image, width, height, wide, cancellationToken) : DocumentWarp.Warp(source, width, height, wide, cancellationToken);
        int rw = straightened.Width, rh = straightened.Height;
        var rgb = new Rgb24[checked(rw * rh)];
        ImageGuard.Run(() => straightened.CopyPixelsTo<Rgb24>(rgb, new ImageRect(0, 0, rw, rh), useRegionCache: false, 0, cancellationToken));
        var gray = new Gray8[rgb.Length];
        for (int i = 0; i < gray.Length; i++)
        {
            gray[i] = new Gray8((byte)(((77 * rgb[i].R) + (150 * rgb[i].G) + (29 * rgb[i].B) + 128) >> 8));
        }

        var small = new Gray8[Size * Size];
        new PixelResizer(maxDegree: 1).Resize<Gray8>(gray, rw, rh, small, Size, Size, ResamplingFilter.Auto, linear: false, cancellationToken: cancellationToken);
        var bytes = new byte[small.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            bytes[i] = small[i].V;
        }

        return bytes;
    }
}
