using OneOcr;

namespace OneOcr.Rectify;

/// <summary>
/// A plane projective map (x, y) -> ((a x + b y + c) / w, (d x + e y + f) / w) with w = g x + h y + 1, in plain double arithmetic with no fused
/// multiply-add, so every platform computes the same numbers.
/// </summary>
internal readonly record struct Homography(double A, double B, double C, double D, double E, double F, double G, double H)
{
    /// <summary>The map from the unit square (0,0), (1,0), (1,1), (0,1) onto a quadrilateral with these corners in order (Heckbert, "Fundamentals of Texture Mapping and Image Warping", 1989, sec. 2.2.1).</summary>
    public static Homography? FromUnitSquare(OcrQuad q)
    {
        double x0 = q.P0.X, y0 = q.P0.Y, x1 = q.P1.X, y1 = q.P1.Y, x2 = q.P2.X, y2 = q.P2.Y, x3 = q.P3.X, y3 = q.P3.Y;
        double dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3;
        double dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
        double scale = Math.Max(Math.Max(Math.Abs(x1 - x0) + Math.Abs(x3 - x0), Math.Abs(y1 - y0) + Math.Abs(y3 - y0)), 1);
        if (Math.Abs(dx3) <= 1e-9 * scale && Math.Abs(dy3) <= 1e-9 * scale)
        {
            return new Homography(x1 - x0, x3 - x0, x0, y1 - y0, y3 - y0, y0, 0, 0);
        }

        double det = (dx1 * dy2) - (dy1 * dx2);
        if (!(Math.Abs(det) > 1e-12 * scale * scale))
        {
            return null;
        }

        double g = ((dx3 * dy2) - (dy3 * dx2)) / det, h = ((dx1 * dy3) - (dy1 * dx3)) / det;
        var result = new Homography(x1 - x0 + (g * x1), x3 - x0 + (h * x3), x0, y1 - y0 + (g * y1), y3 - y0 + (h * y3), y0, g, h);
        return double.IsFinite(g) && double.IsFinite(h) ? result : null;
    }

    public OcrPoint Apply(double x, double y)
    {
        double w = (G * x) + (H * y) + 1;
        return new OcrPoint(((A * x) + (B * y) + C) / w, ((D * x) + (E * y) + F) / w);
    }

    public OcrPoint Apply(OcrPoint p) => Apply(p.X, p.Y);

    /// <summary>The denominator at a point; the map is valid where it is positive.</summary>
    public double Denominator(double x, double y) => (G * x) + (H * y) + 1;

    /// <summary>The inverse map (the adjugate of the 3 x 3 matrix, scaled so the last entry is 1), or null when the matrix is singular.</summary>
    public Homography? Inverse()
    {
        // Matrix [[A B C] [D E F] [G H 1]].
        double a = (E * 1) - (F * H), b = (C * H) - (B * 1), c = (B * F) - (C * E);
        double d = (F * G) - (D * 1), e = (A * 1) - (C * G), f = (C * D) - (A * F);
        double g = (D * H) - (E * G), h = (B * G) - (A * H), i = (A * E) - (B * D);
        if (!double.IsFinite(i) || Math.Abs(i) < 1e-300)
        {
            return null;
        }

        var r = new Homography(a / i, b / i, c / i, d / i, e / i, f / i, g / i, h / i);
        return double.IsFinite(r.A) && double.IsFinite(r.B) && double.IsFinite(r.C) && double.IsFinite(r.D) && double.IsFinite(r.E) && double.IsFinite(r.F) && double.IsFinite(r.G) && double.IsFinite(r.H) ? r : null;
    }

    /// <summary>This map after a scale of the unit square to a width and height: the map from pixels (0..width, 0..height) onto the quadrilateral.</summary>
    public Homography FromPixels(double width, double height) =>
        new(A / width, B / height, C, D / width, E / height, F, G / width, H / height);
}
