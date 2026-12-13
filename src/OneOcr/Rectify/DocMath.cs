namespace OneOcr.Rectify;

/// <summary>
/// Sine, cosine and arctangent from series with a fixed order of operations, so that the document finder takes the same decisions on every
/// platform (the platform's math library does not promise the last bit). Only the four basic operations and square root are used, which IEEE 754
/// rounds the same everywhere.
/// </summary>
internal static class DocMath
{
    public const double Pi = 3.14159265358979323846;

    private const double HalfPi = Pi / 2;

    /// <summary>Sine and cosine of an angle in degrees between -360 and 720, by the Maclaurin series after reduction to [-45, 45] degrees.</summary>
    public static (double Sin, double Cos) SinCosDegrees(double degrees)
    {
        double d = degrees - (360.0 * Math.Floor(degrees / 360.0));
        // Quarter turns are exact swaps; the series only sees the remainder.
        int quarter = (int)Math.Floor((d + 45.0) / 90.0);
        double r = (d - (90.0 * quarter)) * (Pi / 180.0);
        double r2 = r * r;
        double s = 0, c = 0;
        double termS = r, termC = 1;
        for (int k = 1; k <= 12; k++)
        {
            s += termS;
            c += termC;
            termS = -termS * r2 / ((2.0 * k) * ((2.0 * k) + 1));
            termC = -termC * r2 / (((2.0 * k) - 1) * (2.0 * k));
        }

        return (quarter & 3) switch
        {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };
    }

    /// <summary>The angle of the vector (x, y) in degrees, in (-180, 180]; 0 for the zero vector.</summary>
    public static double Atan2Degrees(double y, double x)
    {
        if (x == 0 && y == 0)
        {
            return 0;
        }

        double ax = Math.Abs(x), ay = Math.Abs(y);
        bool swap = ay > ax;
        double t = swap ? ax / ay : ay / ax;
        double a = AtanUnit(t);
        if (swap)
        {
            a = HalfPi - a;
        }

        if (x < 0)
        {
            a = Pi - a;
        }

        if (y < 0)
        {
            a = -a;
        }

        double degrees = a * (180.0 / Pi);
        return degrees <= -180.0 ? 180.0 : degrees;
    }

    // atan for 0 <= t <= 1: two half-angle reductions, then the Maclaurin series on |t| <= tan(pi/16).
    private static double AtanUnit(double t)
    {
        double u = t / (1 + Math.Sqrt(1 + (t * t)));
        u /= 1 + Math.Sqrt(1 + (u * u));
        double u2 = u * u, term = u, sum = 0;
        for (int k = 0; k < 10; k++)
        {
            sum += term / ((2 * k) + 1);
            term = -term * u2;
        }

        return 4 * sum;
    }
}
