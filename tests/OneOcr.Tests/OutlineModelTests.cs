using System.Text.Json;
using OneImage;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Rectify;

namespace OneOcr.Tests;

/// <summary>The document outline network (docs/spec/document-outline-v1.md): loader limits, bit identity across paths and degrees, and PyTorch parity.</summary>
public class OutlineModelTests
{
    private const int Canvas = 64;

    private static readonly int[] Widths = [24, 48, 96, 192];
    private static readonly int[] Depths = [1, 2, 2, 2];

    private static string Config(int canvas = Canvas, int margin = 4, int stem = 16, int fpn = 64, int head = 48, string? post = null) =>
        $"{{\"canvas\":{canvas},\"margin\":{margin},\"stem\":{stem},\"widths\":[{string.Join(',', Widths)}],\"depths\":[{string.Join(',', Depths)}],\"fpn\":{fpn},\"head\":{head}{(post is null ? "" : ",\"postprocess\":" + post)}}}";

    private static List<TestTensor> Tensors(int seed, int stem = 16, int fpn = 64, int head = 48, int inChannels = 3, int trunkDepth = 1, int presHidden = 0)
    {
        var rng = new Random(seed);
        var list = new List<TestTensor>();
        void Add(string name, double scale, double offset, params int[] shape)
        {
            int n = shape.Aggregate(1, (a, b) => a * b);
            var v = new float[n];
            for (int i = 0; i < n; i++)
            {
                v[i] = (float)(offset + (((rng.NextDouble() * 2) - 1) * scale));
            }

            list.Add(new TestTensor { Name = name, Shape = shape, Values = v });
        }

        void Dw(string path, int cin, int cout)
        {
            Add($"{path}.dw.weight", Math.Sqrt(6.0 / 9), 0, cin, 1, 3, 3);
            Add($"{path}.dw.bias", 0.2, 0.05, cin);
            Add($"{path}.pw.weight", Math.Sqrt(6.0 / cin), 0, cout, cin, 1, 1);
            Add($"{path}.pw.bias", 0.2, 0.05, cout);
        }

        void Plain(string path, int cin, int cout)
        {
            Add($"{path}.weight", Math.Sqrt(3.0 / cin), 0, cout, cin, 1, 1);
            Add($"{path}.bias", 0.2, 0, cout);
        }

        Add("stem.weight", Math.Sqrt(6.0 / (9 * inChannels)), 0, stem, inChannels, 3, 3);
        Add("stem.bias", 0.2, 0.05, stem);
        int cin = stem;
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < Depths[i]; j++)
            {
                Dw($"stage{i}.{j}", cin, Widths[i]);
                cin = Widths[i];
            }
        }

        for (int i = 0; i < 4; i++)
        {
            Plain($"lat{i}", Widths[i], fpn);
        }

        Dw("smooth8", fpn, fpn);
        Dw("smooth4", fpn, fpn);
        Dw("trunk", fpn, head);
        for (int j = 1; j < trunkDepth; j++)
        {
            Dw($"trunk{j}", head, head);
        }
        Plain("seg_out", head, 1);
        Plain("corner_out", head, 1);
        Plain("offset_out", head, 2);
        if (presHidden > 0)
        {
            Add("present_hidden.weight", 0.05, 0, presHidden, Widths[2] + Widths[3] + head + 2);
            Add("present_hidden.bias", 0.1, 0.05, presHidden);
            Add("present.weight", 0.2, 0, 1, presHidden);
        }
        else
        {
            Add("present.weight", 0.1, 0, 1, Widths[3]);
        }

        Add("present.bias", 0.1, 0, 1);
        return list;
    }

    private static byte[] Container(int seed, string? config = null, IReadOnlyList<TestTensor>? tensors = null, int channels = 3, int height = Canvas, string[]? planes = null) =>
        TestContainerWriter.Write(
            ModelContainer.DocOutlineArchitecture, height, [], config ?? Config(), tensors ?? Tensors(seed, inChannels: channels), calibrationJson: "{\"raw\":\"word-mean-max-run\",\"scripts\":{}}", channels: channels, planes: planes);

    private static float[] Picture(int canvas, int seed)
    {
        var rng = new Random(seed);
        var px = new float[canvas * canvas * 3];
        for (int y = 0; y < canvas; y++)
        {
            for (int x = 0; x < canvas; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    px[((((y * canvas) + x) * 3)) + c] = (float)(Math.Sin((x * 0.2) + c) * Math.Cos(y * 0.13) + ((rng.NextDouble() * 0.4) - 0.2));
                }
            }
        }

        return px;
    }

    private static OutlineMaps Run(OutlineModel model, KernelPath path, int degree, float[] input, ForwardTrace? trace = null, int canvas = 0) =>
        OutlineForward.Run(model, path, degree, new BufferPool<float>(1 << 24, 4), input, OcrLimits.Default, trace, CancellationToken.None, canvas);

    private static void AssertBitEqual(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]))
            {
                Assert.Fail($"{what}: element {i} differs: {a[i]:R} vs {b[i]:R}");
            }
        }
    }

    [Fact]
    public void ADeeperTrunkAndAPresenceMlpGiveTheSameBitsOnEveryPathAndDegree()
    {
        string config = Config().TrimEnd('}') + ",\"trunk_depth\":3,\"presence\":\"mlp\",\"pres_hidden\":24}";
        byte[] file = Container(6, config, Tensors(6, trunkDepth: 3, presHidden: 24));
        var model = OutlineModel.FromContainer(ModelContainer.Parse(file), OcrLimits.Default);
        Assert.Equal(2, model.TrunkExtra.Length);
        Assert.Equal(24, model.PresentHidden);
        float[] input = Picture(Canvas, 9);
        OutlineMaps reference = Run(model, KernelPath.Scalar, 1, input);
        Assert.NotEqual(0f, reference.Present);
        foreach (KernelPath path in Dispatch.Available())
        {
            foreach (int degree in new[] { 1, 3 })
            {
                OutlineMaps m = Run(model, path, degree, input);
                AssertBitEqual(reference.Seg, m.Seg, $"seg {path} d{degree}");
                AssertBitEqual(reference.Corner, m.Corner, $"corner {path} d{degree}");
                AssertBitEqual(reference.Offset, m.Offset, $"offset {path} d{degree}");
                Assert.Equal(BitConverter.SingleToInt32Bits(reference.Present), BitConverter.SingleToInt32Bits(m.Present));
            }
        }

        // The tensor count is checked: a file that lacks the extra trunk blocks or the hidden layer is not this graph.
        byte[] missing = Container(6, config, Tensors(6, trunkDepth: 2, presHidden: 24));
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(missing), OcrLimits.Default));
        string badPresence = Config().TrimEnd('}') + ",\"presence\":\"cnn\"}";
        byte[] bad = Container(6, badPresence);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bad), OcrLimits.Default));
    }

    private static readonly string[] AllPlanes = ["rgb", "pale", "hough"];

    [Fact]
    public void AModelWithPlanesGivesTheSameBitsOnEveryPathAndDegree()
    {
        var model = OutlineModel.FromContainer(ModelContainer.Parse(Container(3, channels: 10, planes: AllPlanes)), OcrLimits.Default);
        Assert.Equal(10, model.Channels);
        Assert.Equal(96, model.Taps);
        Assert.True(model.PalePlanes && model.HoughPlane);
        var rng = new Random(5);
        var bytes = new byte[10 * Canvas * Canvas];
        rng.NextBytes(bytes);
        float[] input = OutlineEngine.PlaneTensor(bytes, model);
        OutlineMaps reference = Run(model, KernelPath.Scalar, 1, input);
        foreach (KernelPath path in Dispatch.Available())
        {
            foreach (int degree in new[] { 1, 3 })
            {
                OutlineMaps m = Run(model, path, degree, input);
                AssertBitEqual(reference.Seg, m.Seg, $"seg {path} d{degree}");
                AssertBitEqual(reference.Corner, m.Corner, $"corner {path} d{degree}");
                AssertBitEqual(reference.Offset, m.Offset, $"offset {path} d{degree}");
                Assert.Equal(BitConverter.SingleToInt32Bits(reference.Present), BitConverter.SingleToInt32Bits(m.Present));
            }
        }
    }

    [Fact]
    public void APlaneModelTakesPaleOrHoughAloneAndRejectsAnythingElse()
    {
        var pale = OutlineModel.FromContainer(ModelContainer.Parse(Container(4, channels: 9, planes: ["rgb", "pale"])), OcrLimits.Default);
        Assert.Equal(9, pale.Channels);
        Assert.Equal(96, pale.Taps);
        var hough = OutlineModel.FromContainer(ModelContainer.Parse(Container(4, channels: 4, planes: ["rgb", "hough"])), OcrLimits.Default);
        Assert.Equal(48, hough.Taps);
        Assert.True(hough.HoughPlane && !hough.PalePlanes);
        foreach ((string[] list, int channels) in new (string[], int)[] { (["pale"], 6), (["rgb", "hough", "pale"], 10), (["rgb", "pale", "pale"], 15), (["rgb", "pale"], 10), (["rgb"], 4) })
        {
            byte[] file = Container(4, channels: channels, planes: list);
            Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(file), OcrLimits.Default));
        }

        // Channels beyond colour without a planes list is not the plain model.
        byte[] bare = Container(4, channels: 10);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bare), OcrLimits.Default));
    }

    [Fact]
    public void EveryPathAndDegreeGivesTheSameBits()
    {
        var model = OutlineModel.FromContainer(ModelContainer.Parse(Container(1)), OcrLimits.Default);
        float[] input = Picture(Canvas, 7);
        OutlineMaps reference = Run(model, KernelPath.Scalar, 1, input);
        Assert.Equal(Canvas / 4, reference.Cells);
        foreach (KernelPath path in Dispatch.Available())
        {
            foreach (int degree in new[] { 1, 3 })
            {
                OutlineMaps m = Run(model, path, degree, input);
                AssertBitEqual(reference.Seg, m.Seg, $"seg {path} d{degree}");
                AssertBitEqual(reference.Corner, m.Corner, $"corner {path} d{degree}");
                AssertBitEqual(reference.Offset, m.Offset, $"offset {path} d{degree}");
                Assert.Equal(BitConverter.SingleToInt32Bits(reference.Present), BitConverter.SingleToInt32Bits(m.Present));
            }
        }
    }

    [Fact]
    public void ExtractionIsTheSameOnEveryPath()
    {
        var model = OutlineModel.FromContainer(ModelContainer.Parse(Container(2)), OcrLimits.Default);
        float[] input = Picture(Canvas, 9);
        OutlineMaps a = Run(model, KernelPath.Scalar, 1, input), b = Run(model, Dispatch.Best, 3, input);
        OutlineThresholds loose = new(0.2, 0.05, 0.001, 0.001, 0.5);
        OutlineQuad? qa = OutlineExtract.Run(a, Canvas, loose), qb = OutlineExtract.Run(b, Canvas, loose);
        Assert.Equal(qa is null, qb is null);
        if (qa is { } x && qb is { } y)
        {
            Assert.Equal(x.Confidence, y.Confidence);
            Assert.Equal(x.Corners, y.Corners);
        }
    }

    [Fact]
    public void ReadsAnEmptyCharsetAndAnEmptyCalibration()
    {
        ModelContainer c = ModelContainer.Parse(Container(3));
        Assert.Empty(c.Charset);
        var model = OcrDocumentOutlineModel.FromContainer(c);
        Assert.Equal("0.0.1", model.Version);
    }

    [Fact]
    public void GateComesFromTheManifestAndDefaultsToOneHalf()
    {
        var plain = OutlineModel.FromContainer(ModelContainer.Parse(Container(1)), OcrLimits.Default);
        Assert.Equal(0.5, plain.Thresholds.Gate);
        byte[] bytes = Container(1, Config(post: "{\"gate\":0.6391}"));
        var gated = OutlineModel.FromContainer(ModelContainer.Parse(bytes), OcrLimits.Default);
        Assert.Equal(0.6391, gated.Thresholds.Gate);
        byte[] bad = Container(1, Config(post: "{\"gate\":1.5}"));
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bad), OcrLimits.Default));
    }

    [Fact]
    public void RejectsAnotherArchitecture()
    {
        byte[] bytes = TestContainerWriter.Write("crnn-v0", 32, ["<blank>", "a"], "{}", Tensors(1), calibrationJson: "{\"raw\":\"word-mean-max-run\",\"scripts\":{}}", channels: 3);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bytes), OcrLimits.Default));
    }

    [Theory]
    [InlineData(100)]
    [InlineData(32)]
    [InlineData(0)]
    public void RejectsACanvasThatIsNotAMultipleOf32OrIsTooSmall(int canvas)
    {
        byte[] bytes = Container(1, Config(canvas: canvas), height: Math.Max(canvas, 1));
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bytes), OcrLimits.Default));
    }

    [Fact]
    public void RejectsACanvasAboveTheLimitBeforeReadingTensors()
    {
        // The manifest declares a 2048 canvas; the tensors are the small model's, so reading them would fail with a different error.
        byte[] bytes = Container(1, Config(canvas: 2048), height: 2048);
        Assert.Throws<OcrLimitException>(() => ModelContainer.Parse(bytes));
    }

    [Fact]
    public void RejectsAMarginThatEatsTheCanvas()
    {
        byte[] bytes = Container(1, Config(margin: Canvas / 4));
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bytes), OcrLimits.Default));
    }

    [Fact]
    public void RejectsAGrayscaleInput()
    {
        byte[] bytes = Container(1, channels: 1);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(bytes), OcrLimits.Default));
    }

    [Fact]
    public void RejectsAMissingExtraOrReshapedTensor()
    {
        List<TestTensor> t = Tensors(1);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(Container(1, tensors: t.Where(x => x.Name != "trunk.pw.bias").ToList())), OcrLimits.Default));
        t.Add(new TestTensor { Name = "extra.weight", Shape = [1], Values = [1f] });
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(Container(1, tensors: t)), OcrLimits.Default));
        List<TestTensor> r = Tensors(1, head: 40);
        Assert.Throws<OcrModelException>(() => OutlineModel.FromContainer(ModelContainer.Parse(Container(1, tensors: r)), OcrLimits.Default));
    }

    [Fact]
    public void RejectsAWidthAboveTheLimit()
    {
        var limits = new OcrLimits { MaxLayerWidth = 40 };
        Assert.Throws<OcrLimitException>(() => OutlineModel.FromContainer(ModelContainer.Parse(Container(1), limits), limits));
    }

    [Fact]
    public void RejectsAnActivationBufferAboveTheLimit()
    {
        var limits = new OcrLimits { MaxActivationElements = 1000 };
        Assert.Throws<OcrLimitException>(() => OutlineModel.FromContainer(ModelContainer.Parse(Container(1), limits), limits));
    }

    // A picture the canvas code places off-centre: 300 x 100 pixels on a 64 canvas with a 4 pixel margin, so it is scaled by 56 / 300.
    [Fact]
    public void ThePictureIsCentredOnANeutralCanvasAndTheScaleMapsBack()
    {
        var model = OutlineModel.FromContainer(ModelContainer.Parse(Container(1)), OcrLimits.Default);
        var engine = new OutlineEngine(model, OcrLimits.Default);
        var px = new Rgb24[300 * 100];
        Array.Fill(px, new Rgb24(255, 255, 255));
        float[] input = engine.Canvas(Image.FromPixels<Rgb24>(px, 300, 100), 300, 100, out OutlineEngine.Placement p, CancellationToken.None);
        Assert.Equal(56, p.ScaledWidth);
        Assert.Equal(19, p.ScaledHeight);
        Assert.Equal(4, p.X0);
        Assert.Equal((64 - 19) / 2, p.Y0);
        // Outside the picture the input is the neutral value 0.5, which the model's normalization turns into exactly 0; white is exactly 1.
        Assert.Equal(0f, input[0]);
        Assert.Equal(1f, input[(((p.Y0 + 3) * 64) + p.X0 + 3) * 3]);
        Assert.Equal(300.0, (p.X0 + p.ScaledWidth - p.X0) / p.ScaleX, 6);
    }

    [Fact]
    public void AModelOnAPictureGivesTheSameOutlineEveryTime()
    {
        var px = new Rgb24[400 * 300];
        for (int i = 0; i < px.Length; i++)
        {
            int v = ((i % 400) / 20 + (i / 400) / 20) % 2 == 0 ? 200 : 90;
            px[i] = new Rgb24((byte)v, (byte)(v - 5), (byte)(v - 12));
        }

        Image image = Image.FromPixels<Rgb24>(px, 400, 300);
        var model = OcrDocumentOutlineModel.FromContainer(ModelContainer.Parse(Container(5)));
        var options = new OcrDocumentFindOptions { Model = model, MinConfidence = 0 };
        OcrDocumentQuad? a = OcrDocuments.Find(image, options), b = OcrDocuments.Find(image, options);
        Assert.Equal(a is null, b is null);
        if (a is not null && b is not null)
        {
            Assert.Equal(a.Corners, b.Corners);
            Assert.Equal(a.Confidence, b.Confidence);
        }
    }

    // Writes the small model the fuzz corpus starts from (when asked to): ONEOCR_WRITE_OUTLINE_SEED names the file.
    [Fact]
    public void WritesTheWideFuzzSeeds()
    {
        if (Environment.GetEnvironmentVariable("ONEOCR_WRITE_OUTLINE_WIDE_SEEDS") is not { Length: > 0 } dir)
        {
            return;
        }

        string config = Config().TrimEnd('}') + ",\"trunk_depth\":2,\"presence\":\"mlp\",\"pres_hidden\":8}";
        File.WriteAllBytes(Path.Combine(dir, "outline-wide-mlp"), Container(3, config, Tensors(3, trunkDepth: 2, presHidden: 8)));
        File.WriteAllBytes(Path.Combine(dir, "outline-planes"), Container(3, null, null, channels: 10, planes: AllPlanes));
    }

    [Fact]
    public void WritesTheFuzzSeed()
    {
        if (Environment.GetEnvironmentVariable("ONEOCR_WRITE_OUTLINE_SEED") is not { Length: > 0 } file)
        {
            return;
        }

        string config = "{\"canvas\":64,\"margin\":4,\"stem\":16,\"widths\":[16,16,16,16],\"depths\":[1,1,1,1],\"fpn\":16,\"head\":16}";
        int[] w = [16, 16, 16, 16], d = [1, 1, 1, 1];
        var rng = new Random(11);
        var list = new List<TestTensor>();
        void Add(string name, params int[] shape)
        {
            int n = shape.Aggregate(1, (a, b) => a * b);
            var v = new float[n];
            for (int i = 0; i < n; i++)
            {
                v[i] = (float)((rng.NextDouble() * 2) - 1) * 0.5f;
            }

            list.Add(new TestTensor { Name = name, Shape = shape, Values = v });
        }

        void Dw(string path, int cin, int cout)
        {
            Add($"{path}.dw.weight", cin, 1, 3, 3);
            Add($"{path}.dw.bias", cin);
            Add($"{path}.pw.weight", cout, cin, 1, 1);
            Add($"{path}.pw.bias", cout);
        }

        Add("stem.weight", 16, 3, 3, 3);
        Add("stem.bias", 16);
        int cin = 16;
        for (int i = 0; i < 4; i++)
        {
            Dw($"stage{i}.0", cin, w[i]);
            cin = w[i];
        }

        for (int i = 0; i < 4; i++)
        {
            Add($"lat{i}.weight", 16, w[i], 1, 1);
            Add($"lat{i}.bias", 16);
        }

        Dw("smooth8", 16, 16);
        Dw("smooth4", 16, 16);
        Dw("trunk", 16, 16);
        Add("seg_out.weight", 1, 16, 1, 1);
        Add("seg_out.bias", 1);
        Add("corner_out.weight", 1, 16, 1, 1);
        Add("corner_out.bias", 1);
        Add("offset_out.weight", 2, 16, 1, 1);
        Add("offset_out.bias", 2);
        Add("present.weight", 1, 16);
        Add("present.bias", 1);
        File.WriteAllBytes(file, Container(0, config, list));
        _ = d;
    }

    // PyTorch parity on the exported model, when the file is at hand (weights are never committed): ONEOCR_OUTLINE_MODEL names it.
    private static string? ModelPath()
    {
        string? p = Environment.GetEnvironmentVariable("ONEOCR_OUTLINE_MODEL");
        return p is { Length: > 0 } && File.Exists(p) ? p : null;
    }

    private static string FixtureDir() => Path.Combine(AppContext.BaseDirectory, "testdata", "parity", "docoutline-v1");

    private static float[] ReadF32(string file)
    {
        byte[] b = File.ReadAllBytes(file);
        var r = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, r, 0, b.Length);
        return r;
    }

    [Fact]
    public void MatchesPyTorchLayerByLayer()
    {
        string? path = ModelPath();
        if (path is null)
        {
            Assert.Skip("ONEOCR_OUTLINE_MODEL does not name the exported outline model.");
            return;
        }

        string dir = FixtureDir();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        JsonElement root = doc.RootElement;
        var floors = new Dictionary<string, double>();
        foreach (JsonProperty f in root.GetProperty("fp32_vs_fp64_floor_max_abs").EnumerateObject())
        {
            floors[f.Name] = f.Value.GetDouble();
        }

        var container = ModelContainer.Load(path);
        // The fixtures were made from the small canvas for the layer table: the same weights on a 96 canvas.
        var model = OutlineModel.FromContainer(container, OcrLimits.Default);
        int small = root.GetProperty("small_canvas").GetInt32();
        float[] input = ReadF32(Path.Combine(dir, "data", "small.input.f32"));
        // The fixture input is channels-first; the kernels read channels-last.
        var hwc = new float[input.Length];
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < small * small; i++)
            {
                hwc[(i * 3) + c] = input[(c * small * small) + i];
            }
        }

        foreach (KernelPath p in Dispatch.Available())
        {
            var trace = new ForwardTrace();
            Run(model, p, 1, hwc, trace, small);
            foreach (JsonElement layer in root.GetProperty("layers").EnumerateArray())
            {
                string name = layer.GetProperty("name").GetString()!;
                if (name == "input")
                {
                    continue;
                }

                float[] reference = ReadF32(Path.Combine(dir, layer.GetProperty("file").GetString()!));
                float[] ours = trace.Layers[name].Data;
                Assert.Equal(reference.Length, ours.Length);
                double floor = floors[name];
                double worst = 0;
                for (int i = 0; i < ours.Length; i++)
                {
                    double err = Math.Abs(ours[i] - reference[i]);
                    double allowed = 8e-6 + (2 * floor) + (1e-5 * Math.Abs(reference[i]));
                    worst = Math.Max(worst, err);
                    Assert.True(err <= allowed, $"{p} {name}[{i}]: ours {ours[i]:R} reference {reference[i]:R} allowed {allowed:E2}");
                }

                Report($"outline parity {p} {name}: max abs error {worst:E2}, PyTorch fp32 floor {floor:E2}");
            }
        }
    }

    [Fact]
    public void ExtractionMatchesTheReferenceOnTheExportedMaps()
    {
        string? path = ModelPath();
        if (path is null)
        {
            Assert.Skip("ONEOCR_OUTLINE_MODEL does not name the exported outline model.");
            return;
        }

        string dir = FixtureDir();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        var model = OutlineModel.FromContainer(ModelContainer.Load(path), OcrLimits.Default);
        int checkedPictures = 0;
        foreach (JsonElement pic in doc.RootElement.GetProperty("pictures").EnumerateArray())
        {
            int id = pic.GetProperty("id").GetInt32();
            var maps = new OutlineMaps
            {
                Seg = ReadF32(Path.Combine(dir, $"data/pic{id}.seg.f32")),
                Corner = ReadF32(Path.Combine(dir, $"data/pic{id}.corner.f32")),
                Offset = ReadF32(Path.Combine(dir, $"data/pic{id}.offset.f32")),
                Present = ReadF32(Path.Combine(dir, $"data/pic{id}.present.f32"))[0],
                Cells = model.Cells,
            };
            OutlineQuad? q = OutlineExtract.Run(maps, model.Canvas, model.Thresholds);
            JsonElement expected = pic.GetProperty("extraction");
            if (expected.ValueKind == JsonValueKind.Null)
            {
                Assert.Null(q);
                continue;
            }

            Assert.NotNull(q);
            Assert.Equal(expected.GetProperty("supported").GetInt32(), q!.Value.Supported);
            Assert.Equal(expected.GetProperty("confidence").GetDouble(), q.Value.Confidence, 4);
            // The reference lists the vertices in its own order: every expected vertex must be one of ours.
            foreach (JsonElement e in expected.GetProperty("quad_canvas_px").EnumerateArray())
            {
                double ex = e[0].GetDouble(), ey = e[1].GetDouble();
                Assert.Contains(q.Value.Corners, c => Math.Abs(c.X - ex) < 0.05 && Math.Abs(c.Y - ey) < 0.05);
            }

            checkedPictures++;
        }

        Assert.True(checkedPictures > 0);
    }

    private static readonly object ReportLock = new();

    private static void Report(string line)
    {
        if (Environment.GetEnvironmentVariable("ONEOCR_PARITY_REPORT") is { Length: > 0 } file)
        {
            lock (ReportLock)
            {
                File.AppendAllText(file, line + "\n");
            }
        }
    }
}
