using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;
using OneImage;
using OneImage.Text;
using OneOcr;
using OneOcr.Rectify;

// OneOcr.Bench rectify synth  --seed N [--cards N] [--receipts N] [--nodoc N] [--ocr 1] [--font FILE] [--dump DIR] [--maxtilt 45] [--degree N]
//   Renders fake identity cards and receipts (the layouts of the template tests) and background-only pictures, puts each on a table-like
//   background through a known plane projection (tilt up to --maxtilt degrees, roll, partial shadows, clutter, sensor noise) and reports
//   how the outline finder does: corner error, found rate, false outlines on pictures without a document; with --ocr 1 also the template
//   fields read exactly with rectification off and on.
// OneOcr.Bench rectify real   --dir DIR [--ocr 1]
//   <id>.jpg|png with <id>.json {"corners":[[x,y] x4 clockwise from top-left], "words":["truth","words"], "kind":"card|receipt|none"}: the same
//   numbers on real photos, plus the share of the truth words read exactly on the image as it is and on the straightened document.
// OneOcr.Bench rectify outline --dir DIR --out DIR [--min-conf 0.6] [--repeat K]
//   DIR holds index.json (the outline-real-eval layout: id, corners or null, kind, source). Writes <id>.json = {"quad": [[x,y] x4] | null, "confidence": c}
//   per picture for bench/oneocr_bench/outline_score.py, with the mean time per call in timing.json.
// OneOcr.Bench rectify scan   --dir DIR [--repeat K]
//   Runs the outline finder over every picture of a directory (nothing else) and prints how many have a confident outline, with timing.
internal static class RectifyEval
{
    private sealed class Rng
    {
        private ulong _s;

        public Rng(ulong seed) => _s = (seed * 0x9E3779B97F4A7C15UL) | 1;

        public ulong Next()
        {
            _s ^= _s >> 12;
            _s ^= _s << 25;
            _s ^= _s >> 27;
            return _s * 0x2545F4914F6CDD1DUL;
        }

        public double U() => (Next() >> 11) / (double)(1UL << 53);

        public double Range(double a, double b) => a + ((b - a) * U());

        public int Int(int n) => (int)(Next() % (ulong)n);
    }

    private sealed record Item(string Label, string Key, int X, int Y);

    private sealed record Layout(string Kind, string Name, string Face, string Title, int TitleX, int TitleSize, int W, int H, int FieldWidth, Item[] Items);

    private static readonly Layout[] Layouts =
    [
        new("card", "issuer-a", "front", "IDENTITY CARD", 300, 44, 1000, 630, 430, [new("SURNAME", "surname", 60, 150), new("GIVEN NAMES", "given", 60, 260), new("DATE OF BIRTH", "birth", 60, 370), new("DOCUMENT NO", "number", 560, 370)]),
        new("card", "issuer-a", "back", "CARD HOLDER DETAILS", 220, 44, 1000, 630, 430, [new("ADDRESS", "address", 60, 150), new("ISSUED BY", "authority", 60, 290), new("VALID UNTIL", "expires", 60, 430), new("CARD CLASS", "class", 560, 430)]),
        new("card", "issuer-b", "front", "NATIONAL PERSONAL ID", 70, 40, 1000, 630, 430, [new("FAMILY NAME", "surname", 500, 150), new("FIRST NAME", "given", 500, 260), new("BORN", "birth", 60, 480), new("ID NUMBER", "number", 500, 480)]),
        new("card", "issuer-b", "back", "ADDITIONAL INFORMATION", 90, 40, 1000, 630, 430, [new("RESIDENCE", "address", 500, 150), new("AUTHORITY", "authority", 500, 300), new("EXPIRES", "expires", 60, 480), new("CATEGORY", "class", 500, 480)]),
        new("receipt", "shop-a", "paper", "GREEN GROCER MARKET", 50, 36, 560, 1100, 450, [new("RECEIPT NO", "number", 50, 200), new("DATE", "birth", 50, 380), new("TOTAL", "given", 50, 560), new("PAYMENT", "class", 50, 740)]),
        new("receipt", "shop-b", "paper", "CORNER CAFE RECEIPT", 40, 34, 560, 1100, 450, [new("ORDER", "number", 50, 240), new("DATE", "birth", 50, 420), new("AMOUNT", "given", 50, 600), new("CARD", "class", 50, 780)]),
    ];

    private static readonly string[] Surnames = ["MUSTERFRAU", "BEISPIEL", "KOWALSKI", "LINDQVIST", "OKAFOR", "MARCHETTI", "TANAKA", "DUBOIS", "HERNANDEZ", "ABERNATHY", "NOVAK", "PETROV"];
    private static readonly string[] Givens = ["ANNA MARIA", "ERIKA LUISE", "JOHN PAUL", "SOFIA", "MATEUSZ", "LUCAS", "HIROKO", "ELENA", "CARLOS ANDRES", "THOMAS", "IVANA", "SAMUEL"];
    private static readonly string[] Streets = ["SAMPLE STREET", "TEST AVENUE", "MARKET ROAD", "HILL LANE", "RIVER WAY", "CHURCH SQUARE"];
    private static readonly string[] Authorities = ["CITY OFFICE NORTH", "REGION SERVICE EAST", "DISTRICT BUREAU", "MUNICIPAL OFFICE WEST"];

    private static string Value(Layout l, string key, Rng r)
    {
        string Date() => string.Create(CultureInfo.InvariantCulture, $"{1 + r.Int(28):00}.{1 + r.Int(12):00}.{(l.Kind == "card" ? 1960 + r.Int(45) : 2025 + r.Int(2))}");
        if (l.Kind == "receipt")
        {
            return key switch
            {
                "number" => string.Create(CultureInfo.InvariantCulture, $"R-{100000 + r.Int(899999)}"),
                "birth" => Date(),
                "given" => string.Create(CultureInfo.InvariantCulture, $"EUR {1 + r.Int(180)}.{r.Int(100):00}"),
                _ => string.Create(CultureInfo.InvariantCulture, $"VISA {1000 + r.Int(8999)}"),
            };
        }

        return key switch
        {
            "surname" => Surnames[r.Int(Surnames.Length)],
            "given" => Givens[r.Int(Givens.Length)],
            "birth" or "expires" => Date(),
            "number" => string.Create(CultureInfo.InvariantCulture, $"{(char)('A' + r.Int(26))}{(char)('A' + r.Int(26))} {1000000 + r.Int(8999999)}"),
            "address" => string.Create(CultureInfo.InvariantCulture, $"{1 + r.Int(120)} {Streets[r.Int(Streets.Length)]}"),
            "authority" => Authorities[r.Int(Authorities.Length)],
            _ => string.Create(CultureInfo.InvariantCulture, $"{(char)('A' + r.Int(4))}{1 + r.Int(4)}"),
        };
    }

    private static string Norm(string s) => string.Join(' ', s.ToUpperInvariant().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

    // The document as RGB bytes at the layout's own size, on a paper colour.
    private static Rgb24[] RenderDoc(string font, Layout l, Dictionary<string, string> values, Rgb24 paper)
    {
        var px = new Rgba32[l.W * l.H];
        Array.Fill(px, new Rgba32(paper.R, paper.G, paper.B, 255));
        Image image = Image.FromPixels<Rgba32>(px, l.W, l.H);
        var fonts = new FontCollection().Add(font);
        void Draw(string text, double x, double y, double size, byte gray) =>
            image = image.DrawText(text, new TextOptions(fonts.CreateFont((float)size)) { Origin = new Vector2((float)x, (float)y) }, new Rgba32(gray, gray, gray, 255));
        Draw(l.Title, l.TitleX, 40, l.TitleSize, 0);
        foreach (Item item in l.Items)
        {
            Draw(item.Label, item.X, item.Y, 22, 90);
            Draw(values[item.Key], item.X, item.Y + 36, 36, 0);
        }

        var rgb = new Rgb24[l.W * l.H];
        image.CopyPixelsTo<Rgb24>(rgb, new ImageRect(0, 0, l.W, l.H));
        return rgb;
    }

    private static OcrTemplate TemplateFor(OcrEngine engine, string font, Layout l)
    {
        var values = l.Items.ToDictionary(i => i.Key, i => i.Key.ToUpperInvariant());
        Rgb24[] doc = RenderDoc(font, l, values, new Rgb24(255, 255, 255));
        OcrPage reference = engine.Ocr(Image.FromPixels<Rgb24>(doc, l.W, l.H));
        OcrBox Found(string text)
        {
            string want = Plain(text);
            foreach (OcrLine line in reference.Blocks.SelectMany(b => b.Lines))
            {
                for (int i = 0; i < line.Words.Count; i++)
                {
                    string run = "";
                    OcrBox box = line.Words[i].Box;
                    for (int j = i; j < line.Words.Count; j++)
                    {
                        run += Plain(line.Words[j].Text);
                        box = OcrBox.Union(box, line.Words[j].Box);
                        if (run == want)
                        {
                            return new OcrBox(box.Left / l.W, box.Top / l.H, box.Right / l.W, box.Bottom / l.H);
                        }
                    }
                }
            }

            throw new InvalidOperationException($"The reference read of {l.Name} {l.Face} has no '{text}'.");
        }

        var anchors = new List<OcrTemplateAnchor> { new(l.Title, Found(l.Title)) { Weight = 3 } };
        anchors.AddRange(l.Items.Select(i => new OcrTemplateAnchor(i.Label, Found(i.Label))));
        var fields = l.Items.Select(i => new OcrTemplateField(i.Key, new OcrBox((i.X - 12.0) / l.W, (i.Y + 30.0) / l.H, Math.Min(0.97, (i.X + (double)l.FieldWidth) / l.W), (i.Y + 36 + (36 * 1.3) + 8) / l.H)) { SingleLine = true }).ToList();
        return new OcrTemplate(l.Kind, $"{l.Name}-{l.Face}", fields, anchors, aspectRatio: (double)l.W / l.H);
    }

    private static string Plain(string s) => new([.. s.Where(char.IsLetterOrDigit).Select(char.ToLowerInvariant)]);

    // ---- pictures ----

    private sealed class Case
    {
        public required string Id;
        public required string Kind; // card, receipt, none
        public required Image Image;
        public OcrQuad? Truth;
        public Layout? Layout;
        public Dictionary<string, string>? Values;
        public string? Note;
    }

    private static float Smooth(float t) => t * t * (3 - (2 * t));

    // Value noise on a lattice with hashed corner values, in [0, 1).
    private static float Lattice(uint seed, int x, int y)
    {
        uint h = (uint)x * 374761393u + (uint)y * 668265263u + seed * 2246822519u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        return (h & 0xFFFFFF) / (float)0x1000000;
    }

    private static float Noise(uint seed, float x, float y)
    {
        int x0 = (int)MathF.Floor(x), y0 = (int)MathF.Floor(y);
        float fx = Smooth(x - x0), fy = Smooth(y - y0);
        float a = Lattice(seed, x0, y0), b = Lattice(seed, x0 + 1, y0), c = Lattice(seed, x0, y0 + 1), d = Lattice(seed, x0 + 1, y0 + 1);
        return ((a + ((b - a) * fx)) * (1 - fy)) + ((c + ((d - c) * fx)) * fy);
    }

    private static float Fractal(uint seed, float x, float y, int octaves)
    {
        float sum = 0, amp = 0.5f, norm = 0;
        for (int o = 0; o < octaves; o++)
        {
            sum += amp * Noise(seed + (uint)o, x, y);
            norm += amp;
            x *= 2;
            y *= 2;
            amp *= 0.5f;
        }

        return sum / norm;
    }

    // A table-like background: wood grain, cloth, a smooth desk, floor tiles, a dark mat, or a pale table (little contrast with white paper).
    private static float[] Background(Rng r, int w, int h, out string kind)
    {
        var px = new float[3 * w * h];
        int k = r.Int(6);
        kind = k switch { 0 => "wood", 1 => "cloth", 2 => "desk", 3 => "tiles", 4 => "darkmat", _ => "pale" };
        uint seed = (uint)r.Next();
        float[] c0 = [(float)r.Range(60, 200), (float)r.Range(40, 150), (float)r.Range(20, 100)], c1 = [(float)r.Range(30, 230), (float)r.Range(30, 230), (float)r.Range(30, 230)];
        if (k == 0)
        {
            float f = (float)r.Range(0.01, 0.05);
            double woodAngle = r.Range(-0.4, 0.4);
            float sa = (float)Math.Sin(woodAngle), ca = (float)Math.Cos(woodAngle);
            c0 = [(float)r.Range(110, 190), (float)r.Range(70, 120), (float)r.Range(30, 70)];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float warp = Fractal(seed, x * 0.004f, y * 0.02f, 3) * 14;
                    float s = 0.82f + (0.18f * MathF.Sin(((x * ca) + (y * sa) + (warp * 8)) * f * 6.28f)) + ((Fractal(seed + 9, x * 0.2f, y * 0.01f, 2) - 0.5f) * 0.25f);
                    int o = 3 * ((y * w) + x);
                    px[o] = c0[0] * s;
                    px[o + 1] = c0[1] * s;
                    px[o + 2] = c0[2] * s;
                }
            }
        }
        else if (k == 1 || k == 5)
        {
            if (k == 5)
            {
                float p = (float)r.Range(205, 250);
                c0 = [p, p - (float)r.Range(0, 12), p - (float)r.Range(0, 25)];
            }

            float freq = (float)r.Range(0.01, 0.06);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float s = 0.8f + (0.4f * Fractal(seed, x * freq, y * freq, 4));
                    int o = 3 * ((y * w) + x);
                    px[o] = c0[0] * s;
                    px[o + 1] = c0[1] * s;
                    px[o + 2] = c0[2] * s;
                }
            }
        }
        else if (k == 2 || k == 4)
        {
            if (k == 4)
            {
                c0 = [(float)r.Range(10, 45), (float)r.Range(10, 45), (float)r.Range(10, 45)];
                c1 = [c0[0] + 25, c0[1] + 25, c0[2] + 25];
            }

            float ang = (float)r.Range(0, 6.28), ca = MathF.Cos(ang), sa = MathF.Sin(ang);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float t = Math.Clamp((((((x - (w / 2f)) * ca) + ((y - (h / 2f)) * sa)) / (w + h)) * 2) + 0.5f, 0, 1);
                    float n = 1 + ((Noise(seed, x * 0.05f, y * 0.05f) - 0.5f) * 0.08f);
                    int o = 3 * ((y * w) + x);
                    for (int c = 0; c < 3; c++)
                    {
                        px[o + c] = (c0[c] + ((c1[c] - c0[c]) * t)) * n;
                    }
                }
            }
        }
        else
        {
            float cell = (float)r.Range(60, 140), ang = (float)r.Range(0, 1.5), ca = MathF.Cos(ang), sa = MathF.Sin(ang);
            c0 = [(float)r.Range(90, 190), (float)r.Range(90, 190), (float)r.Range(90, 190)];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float u = ((x * ca) + (y * sa)) / cell, v = ((-x * sa) + (y * ca)) / cell;
                    float fu = u - MathF.Floor(u), fv = v - MathF.Floor(v);
                    float line = (fu < 0.03f || fv < 0.03f) ? 0.55f : 1f;
                    float tile = 0.9f + (0.2f * Lattice(seed, (int)MathF.Floor(u), (int)MathF.Floor(v)));
                    float s = line * tile * (1 + ((Noise(seed, x * 0.1f, y * 0.1f) - 0.5f) * 0.1f));
                    int o = 3 * ((y * w) + x);
                    px[o] = c0[0] * s;
                    px[o + 1] = c0[1] * s;
                    px[o + 2] = c0[2] * s;
                }
            }
        }

        return px;
    }

    private static void Clutter(Rng r, float[] px, int w, int h, int count, bool rectangles)
    {
        for (int n = 0; n < count; n++)
        {
            double cx = r.Range(0, w), cy = r.Range(0, h), a = r.Range(0, 6.28), hw = r.Range(20, 160), hh = r.Range(10, 90);
            float[] col = [(float)r.Range(20, 240), (float)r.Range(20, 240), (float)r.Range(20, 240)];
            bool ellipse = !rectangles || r.U() < 0.4;
            double ca = Math.Cos(a), sa = Math.Sin(a);
            int x0 = Math.Max(0, (int)(cx - hw - hh)), x1 = Math.Min(w - 1, (int)(cx + hw + hh)), y0 = Math.Max(0, (int)(cy - hw - hh)), y1 = Math.Min(h - 1, (int)(cy + hw + hh));
            for (int y = y0; y <= y1; y++)
            {
                for (int x = x0; x <= x1; x++)
                {
                    double dx = x - cx, dy = y - cy, u = (dx * ca) + (dy * sa), v = (-dx * sa) + (dy * ca);
                    bool inside = ellipse ? (((u * u) / (hw * hw)) + ((v * v) / (hh * hh))) <= 1 : Math.Abs(u) <= hw && Math.Abs(v) <= hh;
                    if (inside)
                    {
                        int o = 3 * ((y * w) + x);
                        float s = 0.9f + (0.1f * (float)Math.Sin((u + v) * 0.05));
                        px[o] = col[0] * s;
                        px[o + 1] = col[1] * s;
                        px[o + 2] = col[2] * s;
                    }
                }
            }
        }
    }

    private static OcrPoint[] Project(Rng r, Layout l, int cw, int ch, double maxTilt, double rollRange, out bool ok)
    {
        ok = false;
        for (int attempt = 0; attempt < 60; attempt++)
        {
            double tilt = r.U() < 0.3 ? 12 : maxTilt;
            double pitch = r.Range(-tilt, tilt) * Math.PI / 180, yaw = r.Range(-tilt, tilt) * Math.PI / 180, roll = r.Range(-rollRange, rollRange) * Math.PI / 180;
            if (r.U() < 0.1)
            {
                roll = r.Range(0, 360) * Math.PI / 180;
            }

            double f = 1.1 * Math.Max(cw, ch);
            (double x, double y)[] local = [(-l.W / 2.0, -l.H / 2.0), (l.W / 2.0, -l.H / 2.0), (l.W / 2.0, l.H / 2.0), (-l.W / 2.0, l.H / 2.0)];
            double cp = Math.Cos(pitch), sp = Math.Sin(pitch), cyw = Math.Cos(yaw), syw = Math.Sin(yaw), cr = Math.Cos(roll), sr = Math.Sin(roll);
            double z0 = 2.0 * Math.Max(l.W, l.H);
            var pts = new OcrPoint[4];
            double want = r.Range(0.35, 0.8);
            for (int round = 0; round < 4; round++)
            {
                for (int i = 0; i < 4; i++)
                {
                    double x = local[i].x, y = local[i].y, z = 0;
                    // Roll about the optical axis last: x-axis pitch, then y-axis yaw.
                    double y1 = (y * cp) - (z * sp), z1 = (y * sp) + (z * cp);
                    double x2 = (x * cyw) + (z1 * syw), z2 = (-x * syw) + (z1 * cyw);
                    double x3 = (x2 * cr) - (y1 * sr), y3 = (x2 * sr) + (y1 * cr);
                    pts[i] = new OcrPoint(f * x3 / (z2 + z0), f * y3 / (z2 + z0));
                }

                double bw = pts.Max(p => p.X) - pts.Min(p => p.X), bh = pts.Max(p => p.Y) - pts.Min(p => p.Y);
                double scale = Math.Max(bw / cw, bh / ch) / want;
                z0 *= scale;
            }

            double minX = pts.Min(p => p.X), maxX = pts.Max(p => p.X), minY = pts.Min(p => p.Y), maxY = pts.Max(p => p.Y);
            double spanX = cw - 24 - (maxX - minX), spanY = ch - 24 - (maxY - minY);
            if (spanX < 0 || spanY < 0)
            {
                continue;
            }

            double offX = 12 - minX + (r.U() * spanX), offY = 12 - minY + (r.U() * spanY);
            ok = true;
            return [.. pts.Select(p => new OcrPoint(p.X + offX, p.Y + offY))];
        }

        return [];
    }

    private static Case MakeCase(string font, Rng r, string id, Layout? layout, int cw, int ch, double maxTilt, bool clutterRects)
    {
        float[] bg = Background(r, cw, ch, out string bgKind);
        Clutter(r, bg, cw, ch, r.Int(5), clutterRects);
        Rgb24[]? doc = null;
        OcrPoint[]? quad = null;
        Dictionary<string, string>? values = null;
        Homography? toDoc = null;
        if (layout is not null)
        {
            quad = Project(r, layout, cw, ch, maxTilt, 25, out bool ok);
            if (!ok)
            {
                throw new InvalidOperationException("no placement");
            }

            values = layout.Items.ToDictionary(i => i.Key, i => Value(layout, i.Key, r));
            Rgb24 paper = r.U() < 0.7 ? new Rgb24(255, 255, 255) : new Rgb24((byte)r.Range(190, 255), (byte)r.Range(190, 255), (byte)r.Range(170, 255));
            doc = RenderDoc(font, layout, values, paper);
            var q = new OcrQuad(quad[0], quad[1], quad[2], quad[3]);
            Homography unit = Homography.FromUnitSquare(q) ?? throw new InvalidOperationException("degenerate");
            toDoc = unit.Inverse();
        }

        // Compose with 2 x 2 supersampling, a soft drop shadow, a partial shadow across the picture and sensor noise.
        var outPx = new float[3 * cw * ch];
        var alpha = new float[cw * ch];
        for (int y = 0; y < ch; y++)
        {
            for (int x = 0; x < cw; x++)
            {
                int o = 3 * ((y * cw) + x);
                float cover = 0, cr = 0, cg = 0, cb = 0;
                if (toDoc is { } inv)
                {
                    for (int sy = 0; sy < 2; sy++)
                    {
                        for (int sx = 0; sx < 2; sx++)
                        {
                            OcrPoint u = inv.Apply(x + 0.25 + (0.5 * sx), y + 0.25 + (0.5 * sy));
                            double dx = u.X * layout!.W, dy = u.Y * layout.H;
                            if (dx >= 0 && dy >= 0 && dx < layout.W && dy < layout.H && InRounded(dx, dy, layout.W, layout.H, layout.Kind == "card" ? 24 : 4))
                            {
                                Rgb24 s = Bilinear(doc!, layout.W, layout.H, dx - 0.5, dy - 0.5);
                                cover += 0.25f;
                                cr += s.R * 0.25f;
                                cg += s.G * 0.25f;
                                cb += s.B * 0.25f;
                            }
                        }
                    }
                }

                alpha[(y * cw) + x] = cover;
                outPx[o] = cr;
                outPx[o + 1] = cg;
                outPx[o + 2] = cb;
            }
        }

        float[] shadow = Blur(alpha, cw, ch, 7, 3);
        int shx = (int)r.Range(3, 10), shy = (int)r.Range(3, 12);
        float shadowStrength = (float)r.Range(0.15, 0.4);
        // Partial shadow: a soft half-plane that darkens one side of the picture, doc included.
        double ang = r.Range(0, 6.28), shCa = Math.Cos(ang), shSa = Math.Sin(ang), shOff = r.Range(-0.3, 0.3) * Math.Max(cw, ch);
        float shadowFactor = r.U() < 0.6 ? (float)r.Range(0.5, 0.85) : 1f;
        float gradA = (float)r.Range(-0.15, 0.15), gradB = (float)r.Range(-0.15, 0.15);
        float noise = (float)r.Range(1, 6);
        for (int y = 0; y < ch; y++)
        {
            for (int x = 0; x < cw; x++)
            {
                int i = (y * cw) + x, o = 3 * i;
                float a = alpha[i];
                int sxp = Math.Clamp(x - shx, 0, cw - 1), syp = Math.Clamp(y - shy, 0, ch - 1);
                float sh = 1 - (shadowStrength * shadow[(syp * cw) + sxp] * (1 - a));
                for (int c = 0; c < 3; c++)
                {
                    // The document's colour is already weighted by its coverage.
                    outPx[o + c] += (1 - a) * bg[o + c] * sh;
                }

                double t = ((x * shCa) + (y * shSa) - (cw / 2.0 * shCa) - (ch / 2.0 * shSa) - shOff) / 18.0;
                float side = shadowFactor + ((1 - shadowFactor) * (1f / (1f + (float)Math.Exp(t))));
                float light = (1 + (gradA * ((x / (float)cw) - 0.5f)) + (gradB * ((y / (float)ch) - 0.5f))) * side;
                for (int c = 0; c < 3; c++)
                {
                    outPx[o + c] *= light;
                }
            }
        }

        var rng2 = new Rng(r.Next());
        var final = new Rgb24[cw * ch];
        for (int i = 0; i < final.Length; i++)
        {
            final[i] = new Rgb24(To8(outPx[3 * i] + Gauss(rng2, noise)), To8(outPx[(3 * i) + 1] + Gauss(rng2, noise)), To8(outPx[(3 * i) + 2] + Gauss(rng2, noise)));
        }

        return new Case
        {
            Id = id,
            Kind = layout?.Kind ?? "none",
            Image = Image.FromPixels<Rgb24>(final, cw, ch),
            Truth = quad is null ? null : new OcrQuad(quad[0], quad[1], quad[2], quad[3]),
            Layout = layout,
            Values = values,
            Note = bgKind,
        };
    }

    private static byte To8(float v) => (byte)Math.Clamp((int)(v + 0.5f), 0, 255);

    private static float Gauss(Rng r, float sigma) => ((float)(r.U() + r.U() + r.U() + r.U() - 2)) * 1.732f * sigma;

    private static bool InRounded(double x, double y, int w, int h, double rad)
    {
        double cx = Math.Clamp(x, rad, w - rad), cy = Math.Clamp(y, rad, h - rad);
        double dx = x - cx, dy = y - cy;
        return (dx * dx) + (dy * dy) <= rad * rad;
    }

    private static Rgb24 Bilinear(Rgb24[] px, int w, int h, double fx, double fy)
    {
        int ix = (int)Math.Floor(fx), iy = (int)Math.Floor(fy);
        double wx = fx - ix, wy = fy - iy;
        int x0 = Math.Clamp(ix, 0, w - 1), x1 = Math.Clamp(ix + 1, 0, w - 1), y0 = Math.Clamp(iy, 0, h - 1), y1 = Math.Clamp(iy + 1, 0, h - 1);
        Rgb24 a = px[(y0 * w) + x0], b = px[(y0 * w) + x1], c = px[(y1 * w) + x0], d = px[(y1 * w) + x1];
        byte M(byte p, byte q, byte s, byte t) => (byte)Math.Round((((p * (1 - wx)) + (q * wx)) * (1 - wy)) + (((s * (1 - wx)) + (t * wx)) * wy));
        return new Rgb24(M(a.R, b.R, c.R, d.R), M(a.G, b.G, c.G, d.G), M(a.B, b.B, c.B, d.B));
    }

    private static float[] Blur(float[] src, int w, int h, int radius, int passes)
    {
        float[] a = (float[])src.Clone(), b = new float[a.Length];
        for (int p = 0; p < passes; p++)
        {
            for (int y = 0; y < h; y++)
            {
                float sum = 0;
                for (int x = -radius; x <= radius; x++)
                {
                    sum += a[(y * w) + Math.Clamp(x, 0, w - 1)];
                }

                for (int x = 0; x < w; x++)
                {
                    b[(y * w) + x] = sum / ((2 * radius) + 1);
                    sum += a[(y * w) + Math.Min(w - 1, x + radius + 1)] - a[(y * w) + Math.Max(0, x - radius)];
                }
            }

            for (int x = 0; x < w; x++)
            {
                float sum = 0;
                for (int y = -radius; y <= radius; y++)
                {
                    sum += b[(Math.Clamp(y, 0, h - 1) * w) + x];
                }

                for (int y = 0; y < h; y++)
                {
                    a[(y * w) + x] = sum / ((2 * radius) + 1);
                    sum += b[(Math.Min(h - 1, y + radius + 1) * w) + x] - b[(Math.Max(0, y - radius) * w) + x];
                }
            }
        }

        return a;
    }

    // ---- scoring ----

    private static double[] CornerErrors(OcrQuad truth, OcrQuad found)
    {
        OcrPoint[] t = [truth.P0, truth.P1, truth.P2, truth.P3], f = [found.P0, found.P1, found.P2, found.P3];
        double best = double.MaxValue;
        double[] errs = new double[4];
        for (int s = 0; s < 4; s++)
        {
            double[] e = new double[4];
            double sum = 0;
            for (int i = 0; i < 4; i++)
            {
                OcrPoint a = t[i], b = f[(i + s) & 3];
                e[i] = Math.Sqrt(((a.X - b.X) * (a.X - b.X)) + ((a.Y - b.Y) * (a.Y - b.Y)));
                sum += e[i];
            }

            if (sum < best)
            {
                best = sum;
                errs = e;
            }
        }

        return errs;
    }

    private static double Pct(List<double> v, double q)
    {
        if (v.Count == 0)
        {
            return double.NaN;
        }

        v.Sort();
        return v[Math.Min(v.Count - 1, (int)(q * v.Count))];
    }

    public static int Run(Dictionary<string, string> o, string[] args)
    {
        string mode = args.Length > 1 ? args[1] : "synth";
        OutlineSelection.StrategyOverride = o.GetValueOrDefault("strategy", "auto") switch
        {
            "classical" => OutlineStrategy.Classical,
            "learned" => OutlineStrategy.Learned,
            "learned+classical" => OutlineStrategy.LearnedThenClassical,
            "guided" => OutlineStrategy.Guided,
            _ => null,
        };
        OutlineSelection.GateOverride = o.TryGetValue("gate", out string? gateText) ? double.Parse(gateText, System.Globalization.CultureInfo.InvariantCulture) : null;
        return mode switch
        {
            "synth" => Synth(o),
            "real" => Real(o),
            "scan" => Scan(o),
            "outline" => OutlineRun(o),
            "tpl" => TemplateReal(o),
            "cands" => OutlineCandidates.Run(o),
            "planes" => OutlinePlanesDump.Run(o),
            _ => 2,
        };
    }

    private static string Need(Dictionary<string, string> o, string key) => o.TryGetValue(key, out string? v) ? v : throw new ArgumentException($"missing --{key}");

    private static int Synth(Dictionary<string, string> o)
    {
        ulong seed = ulong.Parse(o.GetValueOrDefault("seed", "1"), CultureInfo.InvariantCulture);
        int cards = int.Parse(o.GetValueOrDefault("cards", "40"), CultureInfo.InvariantCulture), receipts = int.Parse(o.GetValueOrDefault("receipts", "40"), CultureInfo.InvariantCulture), nodoc = int.Parse(o.GetValueOrDefault("nodoc", "40"), CultureInfo.InvariantCulture);
        double maxTilt = double.Parse(o.GetValueOrDefault("maxtilt", "45"), CultureInfo.InvariantCulture);
        bool ocr = o.ContainsKey("ocr");
        HashSet<string> traceIds = [.. o.GetValueOrDefault("trace", "").Split(',', StringSplitOptions.RemoveEmptyEntries)];
        OcrDocumentOutlineModel? outlineModel = o.TryGetValue("model", out string? modelFile) ? OcrDocumentOutlineModel.Load(modelFile) : null;
        OcrDocumentOutlineModel[]? synthExtra = o.TryGetValue("extra", out string? synthExtraText) ? [.. synthExtraText.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(f => OcrDocumentOutlineModel.Load(f))] : null;
        OcrDocumentRanker? synthRanker = o.TryGetValue("ranker", out string? synthRankerFile) ? OcrDocumentRanker.Load(synthRankerFile) : null;
        double? synthRankerThreshold = o.TryGetValue("rthreshold", out string? synthRt) ? double.Parse(synthRt, CultureInfo.InvariantCulture) : o.ContainsKey("rstrict") ? synthRanker?.StrictThreshold : null;
        string font = o.GetValueOrDefault("font", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf");
        string? dump = o.GetValueOrDefault("dump");
        if (dump is not null)
        {
            Directory.CreateDirectory(dump);
        }

        OcrEngine? engine = null;
        OcrTemplateSet? set = null;
        if (ocr)
        {
            engine = OcrEngine.LoadBundled();
            set = new OcrTemplateSet(Layouts.Select(l => TemplateFor(engine, font, l)));
        }

        var rng = new Rng(seed);
        var cases = new List<Case>();
        for (int i = 0; i < cards + receipts + nodoc; i++)
        {
            Layout? layout = i < cards ? Layouts[rng.Int(4)] : i < cards + receipts ? Layouts[4 + rng.Int(2)] : null;
            bool portrait = layout?.Kind == "receipt" ? rng.U() < 0.7 : rng.U() < 0.15;
            int cw = portrait ? 960 : 1280, ch = portrait ? 1280 : 960;
            string id = $"{(layout?.Kind ?? "none")}-{seed}-{i:000}";
            cases.Add(MakeCase(font, rng, id, layout, cw, ch, maxTilt, clutterRects: true));
        }

        int fullCount = int.Parse(o.GetValueOrDefault("full", "0"), CultureInfo.InvariantCulture);
        for (int i = 0; i < fullCount; i++)
        {
            // The document is the whole picture (a flat scan or a close-up): no outline should be found or used.
            Layout layout = Layouts[rng.Int(Layouts.Length)];
            var values = layout.Items.ToDictionary(it => it.Key, it => Value(layout, it.Key, rng));
            Rgb24 paper = rng.U() < 0.7 ? new Rgb24(255, 255, 255) : new Rgb24((byte)rng.Range(190, 255), (byte)rng.Range(190, 255), (byte)rng.Range(170, 255));
            Rgb24[] px = RenderDoc(font, layout, values, paper);
            var nrng = new Rng(rng.Next());
            float sigma = (float)rng.Range(1, 6);
            for (int k = 0; k < px.Length; k++)
            {
                px[k] = new Rgb24(To8(px[k].R + Gauss(nrng, sigma)), To8(px[k].G + Gauss(nrng, sigma)), To8(px[k].B + Gauss(nrng, sigma)));
            }

            cases.Add(new Case { Id = $"full-{seed}-{i:000}", Kind = "full", Image = Image.FromPixels<Rgb24>(px, layout.W, layout.H), Truth = null, Layout = layout, Values = values, Note = "full" });
        }

        var clock = new Stopwatch();
        double fullOffMs = 0, fullAutoMs = 0;
        int fullOutlines = 0, harmPick = 0, harmFields = 0, fullCases = 0;
        var cornerPx = new List<double>();
        var cornerPct = new List<double>();
        var findMs = new List<double>();
        int docs = 0, found2 = 0, found1 = 0, missed = 0, wrong = 0, falseQuads = 0, noDocs = 0;
        int fieldsOff = 0, fieldsAuto = 0, fieldsTotal = 0, pickOff = 0, pickAuto = 0, autoUsed = 0, templCases = 0, autoNoMatchFallback = 0;
        var report = new StringBuilder();
        var byBg = new SortedDictionary<string, int[]>(StringComparer.Ordinal);
        foreach (Case c in cases)
        {
            if (!byBg.TryGetValue(c.Note ?? "?", out int[]? tally))
            {
                byBg[c.Note ?? "?"] = tally = new int[4];
            }

            clock.Restart();
            OcrDocumentQuad? q = OcrDocuments.Find(c.Image, new OcrDocumentFindOptions { MinConfidence = 0.6, Model = outlineModel, ExtraModels = synthExtra, Ranker = synthRanker, RankerThreshold = synthRankerThreshold, Mode = o.GetValueOrDefault("rmode") == "permissive" ? OcrDocumentFindMode.Permissive : OcrDocumentFindMode.Strict });
            findMs.Add(clock.Elapsed.TotalMilliseconds);
            double diag = Math.Sqrt(((double)c.Image.Width * c.Image.Width) + ((double)c.Image.Height * c.Image.Height));
            if (traceIds.Contains(c.Id) && c.Truth is { } traceTruth && OneOcr.Rectify.BundledDocumentModels.Get() is { } traced)
            {
                // --trace id,id: every candidate the bundled ranker scored for these pictures, with its worst corner error as a share of the diagonal.
                foreach (OutlineSelection.RankedCandidate rc in OutlineSelection.Rank(c.Image, c.Image.Width, c.Image.Height, [.. traced.Outlines.Select(m => m.Engine)], traced.Ranker.Engine, System.Threading.CancellationToken.None))
                {
                    double err = CornerErrors(traceTruth, rc.Outline.Corners).Max() / diag;
                    report.AppendLine(string.Create(CultureInfo.InvariantCulture, $"TRACE {c.Id} {rc.Source} p {rc.Probability:0.000} worst {100 * err:0.00}%"));
                }
            }

            if (c.Kind == "full")
            {
                fullCases++;
                if (q is not null)
                {
                    fullOutlines++;
                }
            }
            else if (c.Truth is null)
            {
                noDocs++;
                tally[2]++;
                if (q is not null)
                {
                    falseQuads++;
                    tally[3]++;
                    report.AppendLine(string.Create(CultureInfo.InvariantCulture, $"FALSE {c.Id} bg {c.Note} conf {q.Confidence:0.00}"));
                }
            }
            else
            {
                docs++;
                tally[0]++;
                if (q is null)
                {
                    missed++;
                    report.AppendLine($"MISS {c.Id} bg {c.Note}");
                }
                else
                {
                    double[] e = CornerErrors(c.Truth.Value, q.Corners);
                    double worst = e.Max();
                    cornerPx.AddRange(e);
                    cornerPct.AddRange(e.Select(v => 100 * v / diag));
                    if (worst <= 0.01 * diag)
                    {
                        found1++;
                    }

                    if (worst <= 0.02 * diag)
                    {
                        found2++;
                        tally[1]++;
                    }
                    else
                    {
                        wrong++;
                        report.AppendLine(string.Create(CultureInfo.InvariantCulture, $"WRONG {c.Id} bg {c.Note} conf {q.Confidence:0.00} worst {worst:0} px"));
                    }
                }
            }

            if (dump is not null)
            {
                c.Image.Save(Path.Combine(dump, c.Id + ".png"));
                File.WriteAllText(Path.Combine(dump, c.Id + ".json"), JsonSerializer.Serialize(new { kind = c.Kind, bg = c.Note, corners = c.Truth is { } t ? new[] { new[] { t.P0.X, t.P0.Y }, new[] { t.P1.X, t.P1.Y }, new[] { t.P2.X, t.P2.Y }, new[] { t.P3.X, t.P3.Y } } : null, values = c.Values }));
            }

            if (ocr && c.Layout is not null && c.Values is not null)
            {
                templCases++;
                string want = $"{c.Layout.Name}-{c.Layout.Face}";
                clock.Restart();
                OcrTemplateResult off = engine!.ReadTemplate(c.Image, set!, new OcrOptions { Rectification = OcrDocumentRectification.Off, DocumentOutlineModel = outlineModel });
                double tOff = clock.Elapsed.TotalMilliseconds;
                clock.Restart();
                OcrTemplateResult auto = engine.ReadTemplate(c.Image, set!, new OcrOptions { DocumentOutlineModel = outlineModel });
                double tAuto = clock.Elapsed.TotalMilliseconds;
                if (c.Kind == "full")
                {
                    fullOffMs += tOff;
                    fullAutoMs += tAuto;
                }
                if (auto.Document is not null)
                {
                    autoUsed++;
                }
                else if (auto.Diagnostics.Any(d => d.Code == OcrDiagnosticCodes.DocumentNotUsed))
                {
                    autoNoMatchFallback++;
                }

                if (off.TemplateName == want)
                {
                    pickOff++;
                }

                if (auto.TemplateName == want)
                {
                    pickAuto++;
                }

                int caseOff = 0, caseAuto = 0;
                foreach (Item item in c.Layout.Items)
                {
                    fieldsTotal++;
                    string expect = Norm(c.Values[item.Key]);
                    if (off.TemplateName == want && Norm(off.Text(item.Key) ?? "") == expect)
                    {
                        fieldsOff++;
                        caseOff++;
                    }

                    if (auto.TemplateName == want && Norm(auto.Text(item.Key) ?? "") == expect)
                    {
                        fieldsAuto++;
                        caseAuto++;
                    }
                }

                if (off.TemplateName == want && auto.TemplateName != want)
                {
                    harmPick++;
                    report.AppendLine($"HARM-PICK {c.Id}");
                }

                if (caseAuto < caseOff)
                {
                    harmFields++;
                    report.AppendLine($"HARM-FIELDS {c.Id} off {caseOff} auto {caseAuto}");
                }
            }
        }

        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"seed {seed}: {docs} documents ({cards} cards, {receipts} receipts) and {noDocs} pictures without one; tilt up to {maxTilt:0} degrees");
        sb.AppendLine(CultureInfo.InvariantCulture, $"found within 1% / 2% of the diagonal: {found1} / {found2} of {docs} ({100.0 * found1 / Math.Max(1, docs):0.0}% / {100.0 * found2 / Math.Max(1, docs):0.0}%); missed {missed}; found but wrong {wrong}");
        sb.AppendLine(CultureInfo.InvariantCulture, $"false outlines on pictures without a document: {falseQuads} of {noDocs} ({100.0 * falseQuads / Math.Max(1, noDocs):0.0}%)");
        sb.AppendLine(CultureInfo.InvariantCulture, $"corner error (found outlines, all corners): median {Pct(cornerPx, 0.5):0.0} px = {Pct(cornerPct, 0.5):0.00}% of the diagonal; p90 {Pct(cornerPx, 0.9):0.0} px = {Pct(cornerPct, 0.9):0.00}%; max {Pct(cornerPx, 1):0.0} px");
        sb.AppendLine(CultureInfo.InvariantCulture, $"outline search: median {Pct(findMs, 0.5):0.0} ms, p90 {Pct(findMs, 0.9):0.0} ms per {cases[0].Image.Width}x{cases[0].Image.Height} picture");
        if (ocr)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"templates on {templCases} documents: right template off {pickOff} / auto {pickAuto}; fields exact off {fieldsOff}/{fieldsTotal} ({100.0 * fieldsOff / Math.Max(1, fieldsTotal):0.0}%) / auto {fieldsAuto}/{fieldsTotal} ({100.0 * fieldsAuto / Math.Max(1, fieldsTotal):0.0}%); auto read on the outline {autoUsed}, outline found but no template matched {autoNoMatchFallback}");
        }

        if (fullCases > 0)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"full-frame documents: {fullCases}; outlines found {fullOutlines}; ReadTemplate time per page off {fullOffMs / fullCases:0} ms, auto {fullAutoMs / fullCases:0} ms (indicative, one degree)");
        }

        if (ocr)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"auto worse than off: wrong template where off was right {harmPick}, fewer exact fields {harmFields} (of {templCases} documents)");
        }

        foreach ((string bg, int[] t) in byBg)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"  {bg,-8} documents found {t[1]}/{t[0]}, false outlines {t[3]}/{t[2]}");
        }

        Console.Write(sb.ToString());
        Console.Write(report.ToString());
        return 0;
    }

    private sealed record RealTruth(double[][]? Corners, string[]? Words, string? Kind, string? Source, string? Licence);

    private static int Real(Dictionary<string, string> o)
    {
        string dir = Need(o, "dir");
        bool ocr = o.ContainsKey("ocr");
        OcrEngine? engine = ocr ? OcrEngine.LoadBundled() : null;
        var cornerPx = new List<double>();
        var cornerPct = new List<double>();
        int docs = 0, found2 = 0, found1 = 0, found5 = 0, missed = 0, wrong = 0, falseQuads = 0, noDocs = 0;
        int wordsTotal = 0, wordsOff = 0, wordsOn = 0, wordsAuto = 0;
        var report = new StringBuilder();
        var foundDump = new SortedDictionary<string, double[][]?>(StringComparer.Ordinal);
        foreach (string json in Directory.GetFiles(dir, "*.json").OrderBy(f => f, StringComparer.Ordinal))
        {
            string stem = Path.ChangeExtension(json, null);
            string? imagePath = new[] { ".jpg", ".jpeg", ".png" }.Select(e => stem + e).FirstOrDefault(File.Exists);
            if (imagePath is null)
            {
                continue;
            }

            RealTruth t = JsonSerializer.Deserialize<RealTruth>(File.ReadAllText(json), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
            Image image = Image.Load(imagePath);
            double diag = Math.Sqrt(((double)image.Width * image.Width) + ((double)image.Height * image.Height));
            string name = Path.GetFileName(stem);
            OcrDocumentQuad? q = OcrDocuments.Find(image, new OcrDocumentFindOptions { MinConfidence = 0.6 });
            foundDump[name] = q is null ? null : new[] { new[] { q.Corners.P0.X, q.Corners.P0.Y }, new[] { q.Corners.P1.X, q.Corners.P1.Y }, new[] { q.Corners.P2.X, q.Corners.P2.Y }, new[] { q.Corners.P3.X, q.Corners.P3.Y } };
            if (t.Corners is null)
            {
                noDocs++;
                if (q is not null)
                {
                    falseQuads++;
                    report.AppendLine(string.Create(CultureInfo.InvariantCulture, $"FALSE {name} conf {q.Confidence:0.00}"));
                }
            }
            else
            {
                docs++;
                OcrQuad truth = new(new OcrPoint(t.Corners[0][0], t.Corners[0][1]), new OcrPoint(t.Corners[1][0], t.Corners[1][1]), new OcrPoint(t.Corners[2][0], t.Corners[2][1]), new OcrPoint(t.Corners[3][0], t.Corners[3][1]));
                if (q is null)
                {
                    missed++;
                    report.AppendLine($"MISS {name}");
                }
                else
                {
                    double[] e = CornerErrors(truth, q.Corners);
                    cornerPx.AddRange(e);
                    cornerPct.AddRange(e.Select(v => 100 * v / diag));
                    if (e.Max() <= 0.01 * diag)
                    {
                        found1++;
                    }

                    if (e.Max() <= 0.05 * diag)
                    {
                        found5++;
                    }

                    if (e.Max() <= 0.02 * diag)
                    {
                        found2++;
                    }
                    else
                    {
                        wrong++;
                        report.AppendLine(string.Create(CultureInfo.InvariantCulture, $"WRONG {name} conf {q.Confidence:0.00} worst {e.Max():0} px ({100 * e.Max() / diag:0.0}%)"));
                    }
                }

                if (ocr && t.Words is { Length: > 0 })
                {
                    // Words read exactly, on the image as it is and on the document straightened with the TRUTH corners (the upper bound of rectification) and with the found ones.
                    OcrPage off = engine!.Ocr(image);
                    HashSet<string> offWords = [.. off.Words.Select(w => Plain(w.Text))];
                    OcrDocumentQuad truthQuad = OcrDocuments.Quad(image, truth);
                    OcrDocumentResult onTruth = engine.OcrDocument(image, truthQuad);
                    HashSet<string> onWordsSet = [.. onTruth.Page.Words.Select(w => Plain(w.Text))];
                    // And what a caller gets by default: the outline is looked for, and the picture is read as it is when none is found.
                    HashSet<string> autoWords = [.. engine.OcrDocument(image).Page.Words.Select(w => Plain(w.Text))];
                    foreach (string w in t.Words)
                    {
                        wordsTotal++;
                        wordsOff += offWords.Contains(Plain(w)) ? 1 : 0;
                        wordsOn += onWordsSet.Contains(Plain(w)) ? 1 : 0;
                        wordsAuto += autoWords.Contains(Plain(w)) ? 1 : 0;
                    }
                }
            }
        }

        if (o.TryGetValue("found", out string? foundPath))
        {
            File.WriteAllText(foundPath, JsonSerializer.Serialize(foundDump));
        }

        var sb = new StringBuilder();
        sb.AppendLine(CultureInfo.InvariantCulture, $"real photos: {docs} with a document, {noDocs} without");
        sb.AppendLine(CultureInfo.InvariantCulture, $"found within 1% / 2% / 5% of the diagonal: {found1} / {found2} / {found5} of {docs}; missed {missed}; found but wrong (over 2%) {wrong}; outlines on pictures without a document {falseQuads} of {noDocs}");
        sb.AppendLine(CultureInfo.InvariantCulture, $"corner error: median {Pct(cornerPx, 0.5):0.0} px = {Pct(cornerPct, 0.5):0.00}% of the diagonal; p90 {Pct(cornerPx, 0.9):0.0} px = {Pct(cornerPct, 0.9):0.00}%");
        if (ocr)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"truth words read exactly: image as it is {wordsOff}/{wordsTotal} ({100.0 * wordsOff / Math.Max(1, wordsTotal):0.0}%), straightened with the marked outline {wordsOn}/{wordsTotal} ({100.0 * wordsOn / Math.Max(1, wordsTotal):0.0}%), by default (outline found by the library, else as it is) {wordsAuto}/{wordsTotal} ({100.0 * wordsAuto / Math.Max(1, wordsTotal):0.0}%)");
        }

        Console.Write(sb.ToString());
        Console.Write(report.ToString());
        return 0;
    }

    private sealed record RealIndexEntry(string Id, double[][]? Corners);

    // Template fields on real photographs of specimen cards: OneOcr.Bench rectify tpl --dir PHOTOS --templates FILE --truth FILE [--model F --strategy S]
    // PHOTOS holds index.json (id, corners) and <id>.jpg; the truth file maps a picture id to {field: value}. Each picture is read with no
    // rectification, with the outline the library finds (the default call), and straightened with the marked corners (the upper bound).
    private static int TemplateReal(Dictionary<string, string> o)
    {
        if (o.TryGetValue("words", out string? specimen))
        {
            // Prints the words of one picture with their boxes as shares of its size (to place anchors on a specimen).
            Image sp = Image.Load(specimen);
            foreach (OcrWord w in OcrEngine.LoadBundled().Ocr(sp).Words)
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{w.Text}\t{w.Box.Left / sp.Width:0.000} {w.Box.Top / sp.Height:0.000} {w.Box.Right / sp.Width:0.000} {w.Box.Bottom / sp.Height:0.000}"));
            }

            return 0;
        }

        string dir = Need(o, "dir");
        OcrTemplateSet set = OcrTemplateSet.Load(Need(o, "templates"));
        var truth = JsonSerializer.Deserialize<Dictionary<string, Dictionary<string, string>>>(File.ReadAllText(Need(o, "truth")))!;
        OcrDocumentOutlineModel? model = o.TryGetValue("model", out string? modelFile) ? OcrDocumentOutlineModel.Load(modelFile) : null;
        OcrEngine engine = OcrEngine.LoadBundled();
        RealIndexEntry[] entries = JsonSerializer.Deserialize<RealIndexEntry[]>(File.ReadAllText(Path.Combine(dir, "index.json")), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        string[] modes = ["off", "auto", "marked"];
        var fieldsRight = new int[3];
        var pickRight = new int[3];
        int pictures = 0, fields = 0;
        var byType = new SortedDictionary<string, int[]>(StringComparer.Ordinal);
        foreach (RealIndexEntry e in entries)
        {
            if (e.Corners is null || !truth.TryGetValue(e.Id, out Dictionary<string, string>? want))
            {
                continue;
            }

            string type = want["_type"];
            Image image = Image.Load(Path.Combine(dir, e.Id + ".jpg"));
            OcrQuad marked = new(new OcrPoint(e.Corners[0][0], e.Corners[0][1]), new OcrPoint(e.Corners[1][0], e.Corners[1][1]), new OcrPoint(e.Corners[2][0], e.Corners[2][1]), new OcrPoint(e.Corners[3][0], e.Corners[3][1]));
            OcrTemplateResult[] results =
            [
                engine.ReadTemplate(image, set, new OcrOptions { Rectification = OcrDocumentRectification.Off }),
                engine.ReadTemplate(image, set, new OcrOptions { DocumentOutlineModel = model }),
                engine.ReadTemplate(OcrDocuments.Rectify(image, OcrDocuments.Quad(image, marked)).Image, set, new OcrOptions { Rectification = OcrDocumentRectification.Off }),
            ];
            pictures++;
            if (o.ContainsKey("verbose") && results[2].IsMatch)
            {
                OcrTemplateResult r = results[2];
                Console.WriteLine($"{e.Id} marked: {r.TemplateName} score {r.Score:0.00} align {r.Alignment} first field box {r.Fields[0].Region.Bounds} words on page {r.Page.Words.Count} diag {string.Join(',', r.Diagnostics.Select(d => d.Code))}");
            }

            if (!byType.TryGetValue(type, out int[]? tally))
            {
                byType[type] = tally = new int[8];
            }

            tally[0]++;
            for (int m = 0; m < 3; m++)
            {
                bool pick = results[m].DocumentType == type;
                if (pick)
                {
                    pickRight[m]++;
                    tally[1 + m]++;
                }

                foreach ((string name, string value) in want.Where(kv => kv.Key != "_type"))
                {
                    if (m == 0)
                    {
                        fields++;
                        tally[7]++;
                    }

                    if (o.ContainsKey("verbose") && m == 2 && pick)
                    {
                        Console.WriteLine($"{e.Id} {name}: want '{value}' got '{results[m].Text(name)}'");
                    }

                    if (pick && Plain(results[m].Text(name) ?? "") == Plain(value))
                    {
                        fieldsRight[m]++;
                    }
                }
            }
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{pictures} photographs, {fields} fields (alphanumerics compared, case folded)"));
        for (int m = 0; m < 3; m++)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {modes[m],-7} right template {pickRight[m]}/{pictures}; fields exact {fieldsRight[m]}/{fields} ({100.0 * fieldsRight[m] / Math.Max(1, fields):0.0}%)"));
        }

        foreach ((string type, int[] t) in byType)
        {
            Console.WriteLine($"  {type}: pictures {t[0]}; right template off/auto/marked {t[1]}/{t[2]}/{t[3]}");
        }

        return 0;
    }

    private sealed record OutlineEntry(string Id);

    private static int OutlineRun(Dictionary<string, string> o)
    {
        string dir = Need(o, "dir"), outDir = Need(o, "out");
        double minConf = double.Parse(o.GetValueOrDefault("min-conf", "0.6"), CultureInfo.InvariantCulture);
        int repeat = int.Parse(o.GetValueOrDefault("repeat", "1"), CultureInfo.InvariantCulture);
        Directory.CreateDirectory(outDir);
        OutlineEntry[] entries = JsonSerializer.Deserialize<OutlineEntry[]>(File.ReadAllText(Path.Combine(dir, "index.json")), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        if (o.TryGetValue("ids", out string? idsFile))
        {
            // Only the pictures of an older, smaller set that lives inside this one (one id per line).
            var wanted = new HashSet<string>(File.ReadAllLines(idsFile).Select(l => l.Trim()).Where(l => l.Length > 0), StringComparer.Ordinal);
            entries = [.. entries.Where(e => wanted.Contains(e.Id))];
        }

        OcrDocumentOutlineModel? model = o.TryGetValue("model", out string? modelPath) ? OcrDocumentOutlineModel.Load(modelPath) : null;
        // --extra a.onm,b.onm: further outline models whose candidates join the ranker's.
        OcrDocumentOutlineModel[]? extraModels = o.TryGetValue("extra", out string? extraText) ? [.. extraText.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(f => OcrDocumentOutlineModel.Load(f))] : null;
        // --ranker FILE [--rthreshold P | --rstrict] [--rsources hough,model-f,...]: the candidate ranker; --rsources limits the candidate sources (measurement only).
        OcrDocumentRanker? ranker = o.TryGetValue("ranker", out string? rankerPath) ? OcrDocumentRanker.Load(rankerPath) : null;
        double? rthreshold = o.TryGetValue("rthreshold", out string? rt) ? double.Parse(rt, CultureInfo.InvariantCulture) : o.ContainsKey("rstrict") ? ranker?.StrictThreshold : null;
        if (o.TryGetValue("rsources", out string? rs))
        {
            var keep = new HashSet<string>(rs.Split(',', StringSplitOptions.RemoveEmptyEntries), StringComparer.Ordinal);
            OneOcr.Rectify.OutlineSelection.RankSourceFilter = keep.Contains;
        }

        // --probe FILE: also runs this model alone on every picture and writes its own outline, confidence and presence probability ("model_quad", "model_conf", "present").
        OcrDocumentOutlineModel? probe = o.TryGetValue("probe", out string? probePath) ? OcrDocumentOutlineModel.Load(probePath) : null;
        double totalMs = 0;
        foreach (OutlineEntry e in entries)
        {
            Image image = Image.Load(Path.Combine(dir, e.Id + ".jpg"));
            var options = new OcrDocumentFindOptions { MinConfidence = minConf, Model = model, ExtraModels = extraModels, Ranker = ranker, RankerThreshold = rthreshold, Mode = o.GetValueOrDefault("rmode") == "permissive" ? OcrDocumentFindMode.Permissive : OcrDocumentFindMode.Strict };
            OcrDocumentQuad? q = null;
            var sw = Stopwatch.StartNew();
            for (int k = 0; k < repeat; k++)
            {
                q = OcrDocuments.Find(image, options);
            }

            totalMs += sw.Elapsed.TotalMilliseconds / repeat;
            string json = q is null
                ? "{\"quad\":null,\"confidence\":0}"
                : string.Create(CultureInfo.InvariantCulture, $"{{\"quad\":[[{q.Corners.P0.X:0.###},{q.Corners.P0.Y:0.###}],[{q.Corners.P1.X:0.###},{q.Corners.P1.Y:0.###}],[{q.Corners.P2.X:0.###},{q.Corners.P2.Y:0.###}],[{q.Corners.P3.X:0.###},{q.Corners.P3.Y:0.###}]],\"confidence\":{q.Confidence:0.####}}}");
            if (probe is not null)
            {
                var found = probe.Engine.Find(image, image.Width, image.Height, 1, out double present, System.Threading.CancellationToken.None);
                string mq = found is not { } f
                    ? "null"
                    : string.Create(CultureInfo.InvariantCulture, $"[[{f.Corners.P0.X:0.###},{f.Corners.P0.Y:0.###}],[{f.Corners.P1.X:0.###},{f.Corners.P1.Y:0.###}],[{f.Corners.P2.X:0.###},{f.Corners.P2.Y:0.###}],[{f.Corners.P3.X:0.###},{f.Corners.P3.Y:0.###}]]");
                json = json.TrimEnd('}') + string.Create(CultureInfo.InvariantCulture, $",\"model_quad\":{mq},\"model_conf\":{found?.Confidence ?? 0:0.####},\"present\":{present:0.######}}}");
            }

            File.WriteAllText(Path.Combine(outDir, e.Id + ".json"), json);
        }

        File.WriteAllText(Path.Combine(outDir, "timing.json"), string.Create(CultureInfo.InvariantCulture, $"{{\"meanMsPerCall\":{totalMs / entries.Length:0.00},\"pictures\":{entries.Length}}}"));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{entries.Length} pictures, {totalMs / entries.Length:0.0} ms per call"));
        return 0;
    }

    private static int Scan(Dictionary<string, string> o)
    {
        string dir = Need(o, "dir");
        int repeat = int.Parse(o.GetValueOrDefault("repeat", "1"), CultureInfo.InvariantCulture);
        string[] files = [.. Directory.GetFiles(dir, "*", SearchOption.AllDirectories).Where(f => f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase)).OrderBy(f => f, StringComparer.Ordinal)];
        int confident = 0, usable = 0, total = 0;
        var ms = new List<double>();
        var sb = new StringBuilder();
        foreach (string f in files)
        {
            Image image;
            try
            {
                image = Image.Load(f);
            }
            catch (Exception)
            {
                continue;
            }

            if (image.FrameCount > 1)
            {
                continue;
            }

            total++;
            var clock = Stopwatch.StartNew();
            OcrDocumentQuad? q = null;
            for (int i = 0; i < repeat; i++)
            {
                q = OcrDocuments.Find(image, new OcrDocumentFindOptions { MinConfidence = 0.6 });
            }

            ms.Add(clock.Elapsed.TotalMilliseconds / repeat);
            if (q is not null)
            {
                confident++;
                bool smallEnough = q.AreaFraction(image.Width, image.Height) <= 0.9;
                usable += smallEnough ? 1 : 0;
                sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"{Path.GetRelativePath(dir, f)} conf {q.Confidence:0.00} area {q.AreaFraction(image.Width, image.Height):0.00}{(smallEnough ? " (would be used)" : "")}"));
            }
        }

        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{total} pictures: confident outline on {confident}, of which a template read would use {usable}; median {Pct(ms, 0.5):0.0} ms, p90 {Pct(ms, 0.9):0.0} ms per picture"));
        Console.Write(sb.ToString());
        return 0;
    }
}
