using System.Numerics;
using OneImage;
using OneImage.Text;

namespace OneOcr.Tests;

/// <summary>
/// Synthetic scanned forms: printed labels, typed entries, ticked and empty checkboxes, a signature scribble, a stamp and dust, at 150 to 300 dpi with a little skew and
/// fading. Names, addresses and numbers are invented. The same seed always gives the same picture.
/// </summary>
internal static class RenderedForms
{
    private static readonly string[] Names = ["Marta Kowalski", "Jon Albrecht", "Priya Raman", "Tomas Ellery", "Grace Odum", "Lena Voss", "Hector Brandt", "Aiko Frost"];
    private static readonly string[] Streets = ["14 Mill Lane", "902 Harbor Road", "7 Orchard Court", "3350 Ridge Avenue", "58 North Quay", "211 Elm Street"];
    private static readonly string[] Titles = ["Owner", "Purchasing Manager", "Treasurer", "Office Administrator", "President"];
    private static readonly string[] Reasons = ["Resale of goods", "Manufacturing materials", "Agricultural use", "Government purchase", "Nonprofit organization"];
    private static readonly string[] States = ["Texas", "Ohio", "Oregon", "Vermont", "Kansas", "Maine"];

    /// <summary>Whether to give a picture a fade, dust, skew and so on; a clean page has none of them.</summary>
    internal readonly record struct Look(int Dpi, double SkewDegrees, double Fade, int Dust, bool Stamp, bool Noise, int Ticks = 0, bool Comb = false, int Glyphs = 0, bool Sparse = false, bool Boxes = false);

    internal static readonly Look[] Looks =
    [
        new(200, 0, 0, 0, false, false),
        new(150, 0.6, 0.25, 90, false, true),
        new(200, -0.9, 0.35, 160, true, true),
        new(300, 0.4, 0.45, 260, true, true),
        new(200, 1.4, 0.1, 400, false, true),
        new(200, 0.3, 0.3, 120, true, true, 60),
        new(150, -0.5, 0.5, 200, false, true, 120),
        new(200, 0.5, 0.2, 60, false, true, 0, true),
        new(200, -0.7, 0.4, 150, true, true, 40, true),
        new(200, 0.3, 0.2, 80, true, true, 30, false, 40),
        new(150, -0.4, 0.3, 120, false, true, 40, true, 70),
        new(200, 0.5, 0.6, 100, true, true, 20, false, 0, true),
        new(150, -0.8, 0.5, 200, false, true, 30, true, 0, true),
        new(200, 0.4, 0.2, 60, false, true, 0, false, 0, false, true),
        new(150, -0.6, 0.35, 150, true, true, 30, false, 0, false, true),
        // Faint and sparse scans: a few labels, light print, tick boxes, a stamp and a signature.
        new(150, 0.5, 0.75, 120, false, true, 0, false, 0, true),
        new(150, -0.5, 0.82, 200, true, true, 30, false, 0, true),
        new(200, 0.3, 0.85, 60, false, true),
        new(150, 0.8, 0.7, 300, true, true, 60, true, 40, true),
        new(200, 0, 0.6, 0, false, false, 0, false, 0, true),
        new(150, -1.0, 0.78, 250, true, true, 40, false, 60, false, true),
        // Pages with very many stray marks and a strong skew or faint stamp: the angle search and the line finder meet hundreds of one-character lines.
        new(200, 2.5, 0.2, 900, true, true, 200, true, 150),
        new(150, -4, 0.3, 700, true, true, 150, false, 120, false, true),
        new(200, 6, 0.4, 500, true, true, 120, true, 100),
        new(200, -3, 0.65, 400, true, true, 100, false, 80),
        new(300, 1.0, 0.2, 1200, true, true, 250, true, 200),
    ];

    /// <summary>One page of a form packet as a gray picture; <paramref name="packetPage"/> 0.. gives the pages of one packet different content.</summary>
    internal static Image Page(string font, int seed, int packetPage, Look look)
    {
        var rng = new Random(seed * 131 + packetPage);
        double s = look.Dpi / 200.0;
        int w = (int)Math.Round(1700 * s), h = (int)Math.Round(2200 * s);
        var px = new Rgba32[w * h];
        Array.Fill(px, new Rgba32(255, 255, 255, 255));

        void Rect(double x0, double y0, double x1, double y1, byte g, int thick)
        {
            int a = (int)(x0 * s), b = (int)(y0 * s), c = (int)(x1 * s), d = (int)(y1 * s), t = Math.Max(1, (int)Math.Round(thick * s));
            for (int y = b; y <= d; y++)
            {
                for (int x = a; x <= c; x++)
                {
                    if (x - a < t || c - x < t || y - b < t || d - y < t)
                    {
                        px[(y * w) + x] = new Rgba32(g, g, g, 255);
                    }
                }
            }
        }

        void Line(double x0, double y0, double x1, double y1, byte g, double thick)
        {
            int n = (int)(Math.Max(Math.Abs(x1 - x0), Math.Abs(y1 - y0)) * s * 2) + 1;
            int r = Math.Max(0, (int)Math.Round(thick * s / 2));
            for (int i = 0; i <= n; i++)
            {
                int x = (int)((x0 + ((x1 - x0) * i / n)) * s), y = (int)((y0 + ((y1 - y0) * i / n)) * s);
                for (int dy = -r; dy <= r; dy++)
                {
                    for (int dx = -r; dx <= r; dx++)
                    {
                        int xx = x + dx, yy = y + dy;
                        if (xx >= 0 && yy >= 0 && xx < w && yy < h)
                        {
                            px[(yy * w) + xx] = new Rgba32(g, g, g, 255);
                        }
                    }
                }
            }
        }

        var texts = new List<(string Text, double X, double Y, double Size, byte Gray)>();
        texts.Add(("SALES TAX EXEMPTION CERTIFICATE", 220, 110, 44, 0));
        texts.Add(($"State of {States[rng.Next(States.Length)]}   Form ST-{rng.Next(100, 999)}   Page {packetPage + 1} of 3", 220, 190, 26, 70));
        double y = 300;
        string[] labels = ["Purchaser name", "Street address", "Reason for exemption"];
        string[] values = [Names[rng.Next(Names.Length)], Streets[rng.Next(Streets.Length)] + ", Fairview " + rng.Next(10000, 99999), Reasons[rng.Next(Reasons.Length)]];
        for (int i = 0; i < (look.Sparse ? 1 : labels.Length); i++)
        {
            texts.Add((labels[i], 160, y, 24, 90));
            texts.Add((values[i], 460, y - 6, 32, 10));
            Line(450, y + 44, 1560, y + 44, 60, 2);
            y += 120;
        }

        // Business type: one box ticked, the others empty.
        if (look.Sparse)
        {
            y += 260;
        }

        texts.Add(("Business type", 160, y, 24, 90));
        string[] kinds = ["Retail", "Wholesale", "Manufacturer", "Other"];
        int ticked = rng.Next(kinds.Length);
        for (int i = 0; i < kinds.Length; i++)
        {
            double bx = 460 + (i * 270);
            Rect(bx, y, bx + 34, y + 34, 40, 3);
            if (i == ticked)
            {
                Line(bx + 6, y + 6, bx + 28, y + 28, 20, 4);
                Line(bx + 28, y + 6, bx + 6, y + 28, 20, 4);
            }

            texts.Add((kinds[i], bx + 48, y - 2, 26, 30));
        }

        y += 130;
        texts.Add(("Tax identification number", 160, y, 24, 90));
        texts.Add(($"{rng.Next(10, 99)}-{rng.Next(1000000, 9999999)}", 700, y - 6, 32, 10));
        y += 120;
        if (look.Comb)
        {
            // Comb fields: one box per character, as account and date entries are printed on many forms.
            string account = $"{rng.Next(100000, 999999)}{rng.Next(100000, 999999)}";
            texts.Add(("Account number", 160, y, 24, 90));
            for (int i = 0; i < account.Length; i++)
            {
                double bx = 460 + (i * 52);
                Rect(bx, y - 8, bx + 46, y + 46, 50, 2);
                texts.Add((account[i].ToString(), bx + 12, y - 4, 32, 10));
            }

            y += 100;
            string date = $"{rng.Next(1, 12):00}{rng.Next(1, 28):00}2026";
            texts.Add(("Date of birth", 160, y, 24, 90));
            for (int i = 0; i < date.Length; i++)
            {
                double bx = 460 + (i * 52) + (i >= 2 ? 30 : 0) + (i >= 4 ? 30 : 0);
                Rect(bx, y - 8, bx + 46, y + 46, 50, 2);
                texts.Add((date[i].ToString(), bx + 12, y - 4, 32, 10));
            }

            y += 100;
        }

        texts.Add(("Certify that the above is true.", 160, y, 26, 40));
        y += 150;
        // Signature scribble on a rule, with the typed name and title under it.
        Line(160, y + 70, 800, y + 70, 50, 2);
        double px0 = 190, py0 = y + 40;
        for (int i = 0; i < 40; i++)
        {
            double nx = px0 + 14 + (rng.NextDouble() * 6), ny = y + 20 + (rng.NextDouble() * 50);
            Line(px0, py0, nx, ny, 25, 3);
            px0 = nx;
            py0 = ny;
        }

        texts.Add(("Signature", 160, y + 80, 20, 100));
        texts.Add((values[0], 880, y + 20, 32, 10));
        Line(870, y + 70, 1560, y + 70, 50, 2);
        texts.Add(("Signer name", 880, y + 80, 20, 100));
        y += 190;
        texts.Add((Titles[rng.Next(Titles.Length)], 460, y, 32, 10));
        Line(450, y + 44, 1100, y + 44, 60, 2);
        texts.Add(("Title", 160, y + 6, 24, 90));
        texts.Add(($"{rng.Next(1, 12):00}/{rng.Next(1, 28):00}/2026", 1180, y, 32, 10));
        Line(1170, y + 44, 1560, y + 44, 60, 2);
        texts.Add(("Date", 1100, y + 6, 24, 90));

        if (look.Boxes)
        {
            // A grid of empty tick boxes, each with its label a hand's width away (a list of states or kinds of business): every box stands alone in its row.
            string[] places = ["Alabama", "Alaska", "Arizona", "Arkansas", "Colorado", "Delaware", "Georgia", "Hawaii", "Idaho", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maryland", "Michigan"];
            for (int i = 0; i < places.Length; i++)
            {
                double bx = 160 + ((i % 4) * 390), by = 1330 + ((i / 4) * 75);
                Rect(bx, by, bx + 30, by + 30, 50, 3);
                if (rng.Next(5) == 0)
                {
                    Line(bx + 5, by + 5, bx + 25, by + 25, 30, 3);
                }

                texts.Add((places[i], bx + 110, by - 4, 26, 30));
            }
        }

        if (look.Stamp)
        {
            int cx = (int)(1250 * s), cy = (int)(1750 * s), r = (int)(130 * s);
            for (int yy = -r; yy <= r; yy++)
            {
                for (int xx = -r; xx <= r; xx++)
                {
                    double d = Math.Sqrt((xx * xx) + (yy * yy));
                    if (d <= r && d >= r - (6 * s) && rng.NextDouble() < 0.85)
                    {
                        px[((cy + yy) * w) + cx + xx] = new Rgba32(90, 90, 160, 255);
                    }
                }
            }

            texts.Add(("RECEIVED", 1155, 1725, 34, 100));
        }

        // Glyphs: stray handwriting, check marks and punctuation beside the entries, small and light, each a mark of its own on the page.
        const string Marks = "xv/-~ocil|'.:;";
        for (int i = 0; i < look.Glyphs; i++)
        {
            texts.Add((Marks[rng.Next(Marks.Length)].ToString(), 120 + (rng.NextDouble() * 1500), 260 + (rng.NextDouble() * 1500), 18 + (rng.NextDouble() * 12), (byte)rng.Next(40, 130)));
        }

        Image image = Image.FromPixels<Rgba32>(px, w, h);
        FontFamily fonts = new FontCollection().Add(font);
        foreach ((string text, double x, double yy, double size, byte gray) in texts)
        {
            image = image.DrawText(text, new TextOptions(fonts.CreateFont((float)(size * s))) { Origin = new Vector2((float)(x * s), (float)(yy * s)) }, new Rgba32(gray, gray, gray, 255));
        }

        var drawn = new Gray8[w * h];
        image.CopyPixelsTo<Gray8>(drawn, new ImageRect(0, 0, w, h), useRegionCache: false, 1, CancellationToken.None);
        var gray8 = new byte[w * h];
        for (int i = 0; i < w * h; i++)
        {
            double v = drawn[i].V;
            gray8[i] = (byte)Math.Round(255 - ((255 - v) * (1 - look.Fade)));
        }

        // Dust: small dark blobs; noise: a little paper grain.
        for (int i = 0; i < look.Dust; i++)
        {
            int bx = rng.Next(w - 8), by = rng.Next(h - 8), size = 1 + rng.Next(Math.Max(2, (int)(3 * s)));
            byte g = (byte)rng.Next(30, 140);
            for (int dy = 0; dy < size; dy++)
            {
                for (int dx = 0; dx < size; dx++)
                {
                    gray8[((by + dy) * w) + bx + dx] = Math.Min(gray8[((by + dy) * w) + bx + dx], g);
                }
            }
        }

        // Ticks: short pen or hair strokes of two or three pixels' width, the stray marks of a worn copy.
        for (int i = 0; i < look.Ticks; i++)
        {
            double tx = 60 + (rng.NextDouble() * (w - 120)), ty = 60 + (rng.NextDouble() * (h - 120)), ang = rng.NextDouble() * Math.PI, len = (6 + (rng.NextDouble() * 10)) * s;
            byte g = (byte)rng.Next(40, 150);
            for (int k = 0; k <= 20; k++)
            {
                int px1 = (int)(tx + (Math.Cos(ang) * len * k / 20)), py1 = (int)(ty + (Math.Sin(ang) * len * k / 20));
                for (int t = 0; t < Math.Max(2, (int)(2.5 * s)); t++)
                {
                    gray8[((py1 + t) * w) + px1] = Math.Min(gray8[((py1 + t) * w) + px1], g);
                }
            }
        }

        if (look.Noise)
        {
            for (int i = 0; i < gray8.Length; i++)
            {
                gray8[i] = (byte)Math.Clamp(gray8[i] + rng.Next(-14, 15), 0, 255);
            }
        }

        if (look.SkewDegrees != 0)
        {
            double a = look.SkewDegrees * Math.PI / 180, cos = Math.Cos(a), sin = Math.Sin(a), cxx = w / 2.0, cyy = h / 2.0;
            var turned = new byte[w * h];
            for (int j = 0; j < h; j++)
            {
                for (int i = 0; i < w; i++)
                {
                    double dx = i + 0.5 - cxx, dy = j + 0.5 - cyy;
                    double sx = (dx * cos) + (dy * sin) + cxx - 0.5, sy = (-dx * sin) + (dy * cos) + cyy - 0.5;
                    int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                    if (x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= h)
                    {
                        turned[(j * w) + i] = 240;
                        continue;
                    }

                    double fx = sx - x0, fy = sy - y0;
                    double top = (gray8[(y0 * w) + x0] * (1 - fx)) + (gray8[(y0 * w) + x0 + 1] * fx), bot = (gray8[((y0 + 1) * w) + x0] * (1 - fx)) + (gray8[((y0 + 1) * w) + x0 + 1] * fx);
                    turned[(j * w) + i] = (byte)Math.Round((top * (1 - fy)) + (bot * fy));
                }
            }

            gray8 = turned;
        }

        var result = new Gray8[w * h];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = new Gray8(gray8[i]);
        }

        return Image.FromPixels<Gray8>(result, w, h);
    }
}
