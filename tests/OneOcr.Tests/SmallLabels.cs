using System.Numerics;
using OneImage;
using OneImage.Text;

namespace OneOcr.Tests;

/// <summary>
/// Small pictures of a few lines of printed text (a bank card, a badge, a shipping label, a ticket), drawn here with exact truth and turned by quarters.
/// The generator is shared by the orientation tests and by the bench command that picks the quarter-turn search's constants.
/// </summary>
internal static class SmallLabels
{
    private static readonly string[] Banks = ["SAMPLE BANK", "NORTHERN TRUST", "RIVER CREDIT", "UNION SAVINGS", "HARBOR BANK", "METRO FINANCIAL", "GRAND LAKE CU", "ORCHARD BANK"];
    private static readonly string[] Given = ["JANE", "ALEX", "MARIA", "OMAR", "LUCY", "DAVID", "NINA", "PETER", "ELENA", "TOMAS"];
    private static readonly string[] Family = ["SAMPLE", "MULLER", "HARRIS", "ROSSI", "KOWALSKI", "NGUYEN", "OLSEN", "BERGER", "COSTA", "LINDQVIST"];
    private static readonly string[] Roles = ["VISITOR", "CONTRACTOR", "STAFF", "SECURITY", "INTERN", "GUEST SPEAKER"];
    private static readonly string[] Cities = ["SPRINGFIELD", "RIVERTON", "LAKEWOOD", "FAIRVIEW", "MADISON", "OAKDALE"];

    /// <summary>The kinds of picture <see cref="Make"/> draws.</summary>
    internal const int Kinds = 4;

    /// <summary>Draws one picture of the given kind (0 card, 1 badge, 2 shipping label, 3 ticket) upright; <paramref name="truth"/> holds the words on it.</summary>
    internal static Image Make(string font, int kind, int seed, out string truth, int width = 675, int height = 425)
    {
        var rng = new Random(seed);
        string P(string[] a) => a[rng.Next(a.Length)];
        string Digits(int n) => string.Concat(Enumerable.Range(0, n).Select(_ => (char)('0' + rng.Next(10))));
        var px = new Rgba32[width * height];
        byte paper = (byte)rng.Next(236, 256);
        Array.Fill(px, new Rgba32(paper, paper, paper, 255));
        Image image = Image.FromPixels<Rgba32>(px, width, height);
        var fonts = new FontCollection().Add(font);
        var words = new List<string>();
        void Draw(string text, double x, double y, double size, byte gray = 20)
        {
            image = image.DrawText(text, new TextOptions(fonts.CreateFont((float)size)) { Origin = new Vector2((float)x, (float)y) }, new Rgba32(gray, gray, gray, 255));
            words.AddRange(text.Split(' ', StringSplitOptions.RemoveEmptyEntries));
        }

        double s = width / 675.0;
        switch (kind)
        {
            case 0:
                Draw(P(Banks), 36 * s, 30 * s, 34 * s, 60);
                Draw($"{Digits(4)} {Digits(4)} {Digits(4)} {Digits(4)}", 36 * s, 170 * s, 44 * s);
                Draw($"VALID THRU {rng.Next(1, 13):00}/{rng.Next(27, 34)}", 300 * s, 250 * s, 24 * s);
                Draw($"{P(Given)} {P(Family)}", 36 * s, 330 * s, 30 * s);
                break;
            case 1:
                Draw(P(Roles), 40 * s, 36 * s, 56 * s, 40);
                Draw($"{P(Given)} {P(Family)}", 40 * s, 170 * s, 46 * s);
                Draw($"BADGE {Digits(6)}", 40 * s, 290 * s, 32 * s);
                break;
            case 2:
                Draw($"SHIP TO {P(Given)} {P(Family)}", 30 * s, 30 * s, 34 * s);
                Draw($"{rng.Next(10, 999)} MAIN STREET", 30 * s, 120 * s, 34 * s);
                Draw($"{P(Cities)} {Digits(5)}", 30 * s, 210 * s, 34 * s);
                Draw($"ORDER {Digits(8)}", 30 * s, 320 * s, 30 * s);
                break;
            default:
                Draw($"ADMIT {rng.Next(1, 5)}", 40 * s, 40 * s, 50 * s, 40);
                Draw($"ROW {(char)('A' + rng.Next(20))} SEAT {rng.Next(1, 40)}", 40 * s, 150 * s, 40 * s);
                Draw($"{rng.Next(1, 29):00}/{rng.Next(1, 13):00}/2027 {rng.Next(10, 22)}:{rng.Next(0, 6)}0", 40 * s, 260 * s, 36 * s);
                Draw($"No {Digits(7)}", 40 * s, 340 * s, 28 * s);
                break;
        }

        truth = string.Join(' ', words);
        return image;
    }

    /// <summary>The picture turned clockwise by <paramref name="quarters"/> quarter turns.</summary>
    internal static Image Turn(Image image, int quarters)
    {
        quarters &= 3;
        if (quarters == 0)
        {
            return image;
        }

        int w = image.Width, h = image.Height;
        var src = new Gray8[w * h];
        image.CopyPixelsTo<Gray8>(src, new ImageRect(0, 0, w, h));
        int nw = quarters == 2 ? w : h, nh = quarters == 2 ? h : w;
        var dst = new Gray8[nw * nh];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                (int nx, int ny) = quarters switch
                {
                    1 => (h - 1 - y, x),
                    2 => (w - 1 - x, h - 1 - y),
                    _ => (y, w - 1 - x),
                };
                dst[(ny * nw) + nx] = src[(y * w) + x];
            }
        }

        return Image.FromPixels<Gray8>(dst, nw, nh);
    }

    /// <summary>The words of a text as a normalized set, for comparing a reading with the truth.</summary>
    internal static string[] Words(string text) => [.. text.ToUpperInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)];

    /// <summary>The share of the truth's words that the reading holds (each word counted once).</summary>
    internal static double Recall(string truth, string reading)
    {
        string[] t = Words(truth);
        var r = new List<string>(Words(reading));
        int hit = 0;
        foreach (string w in t)
        {
            if (r.Remove(w))
            {
                hit++;
            }
        }

        return t.Length == 0 ? 1 : (double)hit / t.Length;
    }
}
