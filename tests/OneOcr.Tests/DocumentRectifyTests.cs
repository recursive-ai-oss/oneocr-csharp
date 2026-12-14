using OneImage;
using OneOcr.Rectify;

namespace OneOcr.Tests;

public class DocumentRectifyTests
{
    // A light quadrilateral with the given corners (clockwise from the top-left) on a darker textured background, as an RGB image.
    private static Image Picture(int width, int height, OcrQuad quad, byte paper = 235, byte table = 90, bool print = false)
    {
        var px = new Rgb24[width * height];
        Homography unit = Homography.FromUnitSquare(quad)!.Value;
        Homography inverse = unit.Inverse()!.Value;
        uint s = 12345;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                s = (s * 1664525) + 1013904223;
                int noise = (int)((s >> 24) % 9) - 4;
                OcrPoint u = inverse.Apply(x + 0.5, y + 0.5);
                bool inside = u.X >= 0 && u.X <= 1 && u.Y >= 0 && u.Y <= 1;
                int v = (inside ? paper : table) + noise + (inside ? 0 : (x / 40) % 2 * 6);
                if (print && inside && u.X > 0.1 && u.X < 0.9 && u.Y > 0.1 && u.Y < 0.9 && (int)(u.Y * 40) % 2 == 0 && (int)(u.X * 300) % 7 < 5)
                {
                    v -= 120;
                }

                px[(y * width) + x] = new Rgb24((byte)v, (byte)(v - 5), (byte)(v - 12));
            }
        }

        return Image.FromPixels<Rgb24>(px, width, height);
    }

    // The tests of the classical finder's geometry name it, so they hold whatever the models package carries.
    private static readonly OcrDocumentFindOptions Classical = new() { UseBundledModels = false };

    // The ranked search reads documents, which carry print; the classical search is exercised on the bare sheet, as before.
    private static bool Printed => BundledDocumentModels.Get() is not null;

    private static readonly OcrQuad Tilted = new(new OcrPoint(210, 150), new OcrPoint(560, 120), new OcrPoint(620, 360), new OcrPoint(180, 400));

    [Fact]
    public void TheOutlineOfALightSheetOnADarkTableIsFoundToAFewPixels()
    {
        Image image = Picture(800, 600, Tilted, print: Printed);
        // The default search: the ranked one when the models package carries the models, else the classical one.
        OcrDocumentQuad? found = OcrDocuments.Find(image);
        Assert.NotNull(found);
        OcrPoint[] want = [Tilted.P0, Tilted.P1, Tilted.P2, Tilted.P3], got = [found.Corners.P0, found.Corners.P1, found.Corners.P2, found.Corners.P3];
        for (int i = 0; i < 4; i++)
        {
            double d = Math.Sqrt(Math.Pow(want[i].X - got[i].X, 2) + Math.Pow(want[i].Y - got[i].Y, 2));
            Assert.True(d < 8, $"corner {i} is {d:0.0} pixels off: want {want[i]} got {got[i]}");
        }

        Assert.True(found.Confidence > 0.8);
    }

    // Without the shipped outline models (a build of the models package that carries none) the default search is the classical one, to the bit; with them it is the ranked one,
    // which answers with its probability. (A blank sheet with no print at all is outside what the ranker was trained on.)
    [Fact]
    public void TheDefaultSearchIsTheClassicalOneWhenNoModelsAreBundled()
    {
        Image image = Picture(800, 600, Tilted, print: Printed);
        OcrDocumentQuad? classical = OcrDocuments.Find(image, Classical);
        OcrDocumentQuad? byDefault = OcrDocuments.Find(image);
        Assert.NotNull(classical);
        if (BundledDocumentModels.Get() is null)
        {
            Assert.NotNull(byDefault);
            Assert.Equal(classical.Corners, byDefault.Corners);
            Assert.Equal(classical.Confidence, byDefault.Confidence);
        }
        else
        {
            // A printed light sheet on a dark table is the easy case: the ranked search finds it, within 2% of the diagonal of its true corners.
            Assert.NotNull(byDefault);
            Assert.True(byDefault.Confidence >= BundledDocumentModels.Get()!.Ranker.Threshold && byDefault.Confidence <= 1, $"confidence {byDefault.Confidence}");
            double diagonal = Math.Sqrt((800.0 * 800) + (600.0 * 600));
            OcrPoint[] want = [Tilted.P0, Tilted.P1, Tilted.P2, Tilted.P3], got = [byDefault.Corners.P0, byDefault.Corners.P1, byDefault.Corners.P2, byDefault.Corners.P3];
            for (int i = 0; i < 4; i++)
            {
                double apart = Math.Sqrt(Math.Pow(want[i].X - got[i].X, 2) + Math.Pow(want[i].Y - got[i].Y, 2));
                Assert.True(apart < 0.02 * diagonal, $"corner {i}: true ({want[i].X:0},{want[i].Y:0}) default ({got[i].X:0},{got[i].Y:0})");
            }
        }
    }

    [Fact]
    public void ANamedModelListTurnsTheBundledSetOff()
    {
        // With ExtraModels named (even empty) the bundled set is not consulted, so the answer is the plain classical one either way.
        Image image = Picture(800, 600, Tilted);
        OcrDocumentQuad? a = OcrDocuments.Find(image, Classical), b = OcrDocuments.Find(image, new OcrDocumentFindOptions { ExtraModels = [] });
        Assert.NotNull(a);
        Assert.NotNull(b);
        Assert.Equal(a.Corners, b.Corners);
        Assert.Equal(a.Confidence, b.Confidence);
    }

    [Fact]
    public void TheFinderIsDeterministic()
    {
        Image image = Picture(800, 600, Tilted, print: Printed);
        OcrDocumentQuad a = OcrDocuments.Find(image)!, b = OcrDocuments.Find(image)!;
        Assert.Equal(a.Corners, b.Corners);
        Assert.Equal(a.Confidence, b.Confidence);
    }

    [Fact]
    public void APictureWithoutAnOutlineGivesNull()
    {
        var flat = new Rgb24[400 * 300];
        Array.Fill(flat, new Rgb24(120, 120, 120));
        Assert.Null(OcrDocuments.Find(Image.FromPixels<Rgb24>(flat, 400, 300)));
        Assert.Null(OcrDocuments.Find(Image.FromPixels<Rgb24>(new Rgb24[20 * 20], 20, 20)));
    }

    [Fact]
    public void ADocumentThatFillsThePictureIsNotAnOutline()
    {
        Image image = Picture(600, 400, new OcrQuad(new OcrPoint(-20, -20), new OcrPoint(620, -20), new OcrPoint(620, 420), new OcrPoint(-20, 420)));
        Assert.Null(OcrDocuments.Find(image));
    }

    [Fact]
    public void RectifyingGivesAnUprightDocumentAndMapsPointsBothWays()
    {
        Image image = Picture(800, 600, Tilted);
        OcrDocumentQuad quad = OcrDocuments.Quad(image, Tilted, aspectRatio: 1.5);
        OcrRectifiedDocument doc = OcrDocuments.Rectify(image, quad);
        Assert.Equal(doc.Quad.Width, doc.Image.Width);
        Assert.Equal(doc.Quad.Height, doc.Image.Height);
        Assert.Equal(1.5, quad.AspectRatio, 2);
        // The document's corners land on the outline's, and the maps are inverse to each other.
        OcrPoint tl = quad.ToImage(new OcrPoint(0, 0)), br = quad.ToImage(new OcrPoint(quad.Width, quad.Height));
        Assert.True(Math.Abs(tl.X - Tilted.P0.X) < 1e-6 && Math.Abs(tl.Y - Tilted.P0.Y) < 1e-6);
        Assert.True(Math.Abs(br.X - Tilted.P2.X) < 1e-6 && Math.Abs(br.Y - Tilted.P2.Y) < 1e-6);
        OcrPoint p = quad.ToDocument(quad.ToImage(new OcrPoint(100, 60)));
        Assert.True(Math.Abs(p.X - 100) < 1e-6 && Math.Abs(p.Y - 60) < 1e-6);
        // Everything inside the straightened picture is the sheet: light everywhere (the table is dark).
        var gray = new Gray8[doc.Image.Width * doc.Image.Height];
        doc.Image.CopyPixelsTo<Gray8>(gray, new ImageRect(0, 0, doc.Image.Width, doc.Image.Height));
        int dark = 0;
        for (int y = 3; y < doc.Image.Height - 3; y++)
        {
            for (int x = 3; x < doc.Image.Width - 3; x++)
            {
                dark += gray[(y * doc.Image.Width) + x].V < 170 ? 1 : 0;
            }
        }

        Assert.Equal(0, dark);
    }

    [Fact]
    public void AspectRatioOfAViewedRectangleIsRecoveredFromItsOutline()
    {
        // A 1.586:1 card seen at 35 degrees of yaw and 20 degrees of pitch with a pinhole camera of focal length 1.1 widths; the outline alone gives its shape.
        double f = 1.1 * 1000, cx = 500, cy = 375, yaw = 35 * Math.PI / 180, pitch = 20 * Math.PI / 180;
        OcrPoint P(double x, double y)
        {
            double y1 = y * Math.Cos(pitch), z1 = y * Math.Sin(pitch);
            double x2 = (x * Math.Cos(yaw)) + (z1 * Math.Sin(yaw)), z2 = (-x * Math.Sin(yaw)) + (z1 * Math.Cos(yaw));
            return new OcrPoint((f * x2 / (z2 + 1500)) + cx, (f * y1 / (z2 + 1500)) + cy);
        }

        double w = 856 / 2.0, h = 540 / 2.0;
        var quad = new OcrQuad(P(-w, -h), P(w, -h), P(w, h), P(-w, h));
        Image image = Picture(1000, 750, quad);
        OcrDocumentQuad q = OcrDocuments.Quad(image, quad);
        Assert.InRange(q.AspectRatio, 1.586 * 0.97, 1.586 * 1.03);
    }

    [Fact]
    public void DegenerateOutlinesAreRejectedWithAnArgumentException()
    {
        Image image = Picture(200, 200, Tilted);
        OcrPoint a = new(10, 10), b = new(100, 10), c = new(100, 100), d = new(10, 100);
        Assert.Throws<ArgumentException>(() => OcrDocuments.Quad(image, new OcrQuad(a, b, c, c)));
        Assert.Throws<ArgumentException>(() => OcrDocuments.Quad(image, new OcrQuad(a, d, c, b)));
        Assert.Throws<ArgumentException>(() => OcrDocuments.Quad(image, new OcrQuad(a, b, new OcrPoint(double.NaN, 50), d)));
        Assert.Throws<ArgumentException>(() => OcrDocuments.Quad(image, new OcrQuad(a, new OcrPoint(100, 11), new OcrPoint(190, 12), new OcrPoint(300, 13))));
        // A bow tie.
        Assert.Throws<ArgumentException>(() => OcrDocuments.Quad(image, new OcrQuad(a, c, b, d)));
    }

    [Fact]
    public void AnOutlineFarOutsideTheImageIsLimitedBeforeAnythingIsAllocated()
    {
        Image image = Picture(100, 100, Tilted);
        var huge = new OcrQuad(new OcrPoint(0, 0), new OcrPoint(5_000_000, 0), new OcrPoint(5_000_000, 5_000_000), new OcrPoint(0, 5_000_000));
        Assert.Throws<OcrLimitException>(() => OcrDocuments.Quad(image, huge));
    }

    [Fact]
    public void TrigonometryAndHomographyMatchTheirDefinitions()
    {
        for (double deg = -359; deg < 719; deg += 7.3)
        {
            (double s, double c) = DocMath.SinCosDegrees(deg);
            Assert.True(Math.Abs(s - Math.Sin(deg * Math.PI / 180)) < 1e-12 && Math.Abs(c - Math.Cos(deg * Math.PI / 180)) < 1e-12, $"{deg}");
        }

        for (double deg = -179; deg <= 180; deg += 3.1)
        {
            double a = deg * Math.PI / 180;
            Assert.True(Math.Abs(DocMath.Atan2Degrees(Math.Sin(a) * 3, Math.Cos(a) * 3) - deg) < 1e-9, $"{deg}");
        }

        Homography h = Homography.FromUnitSquare(Tilted)!.Value;
        OcrPoint corner = h.Apply(1, 1);
        Assert.True(Math.Abs(corner.X - Tilted.P2.X) < 1e-9 && Math.Abs(corner.Y - Tilted.P2.Y) < 1e-9);
        OcrPoint round = h.Inverse()!.Value.Apply(h.Apply(0.3, 0.7));
        Assert.True(Math.Abs(round.X - 0.3) < 1e-9 && Math.Abs(round.Y - 0.7) < 1e-9);
    }

    [Fact]
    public void AProjectedPageKeepsTheShapeOfTiltedText()
    {
        var word = new OcrWord { Text = "x", Box = new OcrBox(10, 10, 50, 30), Confidence = 1, RawConfidence = 1, Source = OcrSource.Ocr, Chars = [] };
        var line = new OcrLine { Text = "x", Cells = [], Source = OcrSource.Ocr, Box = word.Box, Words = [word], Confidence = 1 };
        var page = new OcrPage { Index = 0, Width = 100, Height = 50, UnitsPerInch = 72, Blocks = [new OcrBlock { Role = OcrBlockRole.Body, IsTable = false, Confidence = 1, Box = word.Box, Lines = [line] }] };
        OcrDocumentQuad quad = OcrDocuments.Quad(Picture(800, 600, Tilted), Tilted, 1.5);
        OcrPage moved = PageProjection.Apply(page, quad.ToImage, 800, 600, []);
        OcrWord w = moved.Words[0];
        Assert.NotNull(w.Quad);
        Assert.Equal(800, moved.Width);
        OcrPoint expect = quad.ToImage(new OcrPoint(10, 10));
        Assert.True(Math.Abs(w.Quad!.Value.P0.X - expect.X) < 1e-9);
        Assert.True(w.Box.Right > w.Box.Left && w.Box.Bottom > w.Box.Top);
    }
}
