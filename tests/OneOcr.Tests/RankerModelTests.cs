using System.Text.Json;
using OneImage;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Rectify;

namespace OneOcr.Tests;

/// <summary>The candidate ranker network (architecture docrank-v1): loader limits, the feature vector, bit identity across paths and degrees, and PyTorch parity.</summary>
public class RankerModelTests
{
    private const string Config = TestRankerModels.Config;

    private static byte[] Container(int seed, string? config = null, int channels = 2, int height = 96, string architecture = ModelContainer.DocRankArchitecture, int features = 35) =>
        TestRankerModels.Container(seed, config, channels, height, architecture, features);

    private static readonly string[] Sources = ["hough", "model-f", "model-e", "model-g", "model-g384", "guided-f", "guided-e", "guided-g", "guided-g384"];

    private static byte[] Gray(int seed, int n)
    {
        var rng = new Random(seed);
        var c = new byte[n];
        for (int i = 0; i < n; i++)
        {
            c[i] = (byte)Math.Clamp(128 + (60 * Math.Sin(i * 0.013)) + (rng.NextDouble() * 30), 0, 255);
        }

        return c;
    }

    private static float[] Features(int seed)
    {
        var rng = new Random(seed);
        var f = new float[35];
        for (int i = 0; i < f.Length; i++)
        {
            f[i] = (float)rng.NextDouble();
        }

        return f;
    }

    private static void AssertBitEqual(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: element {i} differs: {a[i]:R} vs {b[i]:R}");
        }
    }

    [Fact]
    public void WritesTheFuzzSeedWhenAsked()
    {
        if (Environment.GetEnvironmentVariable("ONEOCR_WRITE_RANKER_SEED") is { Length: > 0 } file)
        {
            File.WriteAllBytes(file, Container(0));
        }

        if (Environment.GetEnvironmentVariable("ONEOCR_WRITE_RANKER_PALE_SEED") is { Length: > 0 } pale)
        {
            File.WriteAllBytes(pale, Container(0, config: TestRankerModels.PaleConfig, features: 36));
        }
    }

    [Fact]
    public void EveryPathAndDegreeGivesTheSameBits()
    {
        var engine = RankerEngine.FromContainer(ModelContainer.Parse(Container(3)), OcrLimits.Default);
        byte[] tight = Gray(5, 96 * 96), wide = Gray(6, 96 * 96), strips = Gray(7, 4 * 24 * 96);
        float[] f = Features(8);
        float[] reference = engine.Logits(tight, wide, strips, f, 1, null, CancellationToken.None, KernelPath.Scalar);
        Assert.True(reference.All(float.IsFinite));
        foreach (KernelPath p in Dispatch.Available())
        {
            foreach (int degree in new[] { 1, 4 })
            {
                AssertBitEqual(reference, engine.Logits(tight, wide, strips, f, degree, null, CancellationToken.None, p), $"{p} degree {degree}");
            }
        }
    }

    [Fact]
    public void EveryInputMatters()
    {
        var engine = RankerEngine.FromContainer(ModelContainer.Parse(Container(4)), OcrLimits.Default);
        byte[] tight = Gray(5, 96 * 96), wide = Gray(6, 96 * 96), strips = Gray(7, 4 * 24 * 96);
        float[] f = Features(8);
        float p = engine.Probability(tight, wide, strips, f, 1, CancellationToken.None);
        Assert.InRange(p, 0f, 1f);
        Assert.NotEqual(p, engine.Probability(Gray(9, 96 * 96), wide, strips, f, 1, CancellationToken.None));
        Assert.NotEqual(p, engine.Probability(tight, Gray(9, 96 * 96), strips, f, 1, CancellationToken.None));
        Assert.NotEqual(p, engine.Probability(tight, wide, Gray(9, 4 * 24 * 96), f, 1, CancellationToken.None));
        Assert.NotEqual(p, engine.Probability(tight, wide, strips, Features(9), 1, CancellationToken.None));
        Assert.Equal(0.25f, engine.Threshold);
        Assert.Equal(0.5f, engine.StrictThreshold);
        Assert.Throws<ArgumentException>(() => engine.Probability(tight, wide, strips, new float[34], 1, CancellationToken.None));
        Assert.Throws<ArgumentException>(() => engine.Probability(tight, wide, new byte[10], f, 1, CancellationToken.None));
    }

    [Fact]
    public void RejectsWhatIsNotARanker()
    {
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, architecture: "crnn-v0")), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, channels: 1)), OcrLimits.Default));
        Assert.ThrowsAny<OcrException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, height: 64)), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"threshold\":0.25", "\"threshold\":1.5", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"classes\":2", "\"classes\":3", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"n_features\":35", "\"n_features\":36", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"col_pool\":\"meanmax\"", "\"col_pool\":\"sum\"", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"hough\",", "\"hough\",\"hough\",", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"hidden\":8", "\"hidden\":0", StringComparison.Ordinal))), OcrLimits.Default));
        // A crop stack that leaves more than one column, and a strip stack that leaves more than one row.
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"padding\":[0,0],\"pool\":null}],\"strip_conv\"", "\"padding\":[1,1],\"pool\":null}],\"strip_conv\"", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"padding\":[0,0],\"pool\":null}],\"use_strips\"", "\"padding\":[1,1],\"pool\":null}],\"use_strips\"", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.ThrowsAny<OcrException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1)), new OcrLimits { MaxConvBlocks = 3 }));
        // A model without the strip tensors it declares.
        Assert.ThrowsAny<OcrException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"use_strips\":true", "\"use_strips\":true,\"strip_conv\":null", StringComparison.Ordinal))), OcrLimits.Default));
    }

    private static readonly string[] PaleSources = [.. Sources, "pale"];

    [Fact]
    public void ThePaleSourceHasItsOwnFeatureAndFamily()
    {
        const int w = 400, h = 300;
        FoundOutline Quad(double x0, double y0, double x1, double y1) => new(new OcrQuad(new OcrPoint(x0, y0), new OcrPoint(x1, y0), new OcrPoint(x1, y1), new OcrPoint(x0, y1)), 0.9);
        var candidates = new List<RankCandidate>
        {
            new("hough", Quad(100, 50, 300, 250), 0.7, 0.4, 0, 1.0),
            new("pale", Quad(102, 51, 302, 251), 0.3, 0.8, -1, 1.0),
        };
        int[] slots = [0, 1, 2, 3, 4, 5, 6, 7, 8, 35];
        float[][] f = RankerFeatures.Compute(candidates, w, h, PaleSources, slots);
        Assert.All(f, row => Assert.Equal(36, row.Length));
        Assert.Equal(1f, f[0][0]);
        Assert.Equal(0f, f[0][35]);
        Assert.Equal(1f, f[1][35]);
        Assert.Equal(0f, f[1][0]);
        // The pale candidate has no hough rank or quality; its feature 11 is its rank value; the two are neighbours of different families.
        Assert.Equal(0f, f[1][9]);
        Assert.Equal(0f, f[1][10]);
        Assert.Equal(0.3f, f[1][11]);
        Assert.Equal(2f / 12f, f[1][17]);
        Assert.Equal(1f / 3f, f[0][21], 5);
        // Without a source feature table the first nine slots are the one-hot positions, as before.
        float[][] legacy = RankerFeatures.Compute(candidates.Take(1).ToList(), w, h, Sources);
        Assert.Equal(RankerFeatures.Count, legacy[0].Length);
    }

    [Fact]
    public void ReadsTheCandidateListAndTheSourceFeaturesFromTheFile()
    {
        var legacy = RankerEngine.FromContainer(ModelContainer.Parse(Container(1)), OcrLimits.Default);
        Assert.Equal(12, legacy.CandidateMax);
        Assert.Equal(0, legacy.PaleKeep);
        Assert.Equal(35, legacy.Features);
        var pale = RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: TestRankerModels.PaleConfig, features: 36)), OcrLimits.Default);
        Assert.Equal(16, pale.CandidateMax);
        Assert.Equal(8, pale.PaleKeep);
        Assert.Equal(36, pale.Features);
        Assert.Equal(35, pale.SourceFeature[9]);
        // The pale source reads feature 35: a model that declares another count, puts the source elsewhere or lists the candidates oddly is not valid.
        string pc = TestRankerModels.PaleConfig;
        void Rejects(string from, string to) =>
            Assert.Throws<OcrModelException>(() => RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: pc.Replace(from, to, StringComparison.Ordinal), features: 36)), OcrLimits.Default));
        Rejects("\"n_features\":36", "\"n_features\":35");
        Rejects("8,35]", "8,20]");
        Rejects("8,35]", "8,8]");
        Rejects("\"max\":16", "\"max\":0");
        Rejects("\"pale_last\":true", "\"pale_last\":false");
        Rejects("\"pale_keep\":8", "\"pale_keep\":99");
        Rejects("\"source_feature\":[0,1,2,3,4,5,6,7,8,35],", "");
    }

    // A light sheet on a slightly darker table: the pale source adds candidates after the others; a file without it lists none.
    [Fact]
    public void PaleCandidatesFollowTheOthersAndAreBounded()
    {
        var pixels = new Rgb24[400 * 300];
        for (int y = 0; y < 300; y++)
        {
            for (int x = 0; x < 400; x++)
            {
                bool onSheet = x >= 80 && x < 330 && y >= 60 && y < 240;
                pixels[(y * 400) + x] = onSheet ? new Rgb24(214, 210, 204) : new Rgb24(196, 193, 188);
            }
        }

        Image image = Image.FromPixels<Rgb24>(pixels, 400, 300);
        var legacy = RankerEngine.FromContainer(ModelContainer.Parse(Container(1)), OcrLimits.Default);
        var pale = RankerEngine.FromContainer(ModelContainer.Parse(Container(1, config: TestRankerModels.PaleConfig, features: 36)), OcrLimits.Default);
        var without = OutlineSelection.Rank(image, 400, 300, [], legacy, CancellationToken.None);
        var with = OutlineSelection.Rank(image, 400, 300, [], pale, CancellationToken.None);
        Assert.DoesNotContain(without, c => c.Source == "pale");
        Assert.True(with.Count <= 16);
        Assert.True(with.Count(c => c.Source == "pale") <= 8);
        int firstPale = with.FindIndex(c => c.Source == "pale");
        Assert.True(firstPale >= 0, "a pale sheet on a pale table should draw pale candidates");
        Assert.DoesNotContain(with.Skip(firstPale), c => c.Source != "pale");
        Assert.All(with, c => Assert.InRange(c.Probability, 0f, 1f));
        // The same twice.
        var again = OutlineSelection.Rank(image, 400, 300, [], pale, CancellationToken.None);
        Assert.Equal(with.Count, again.Count);
        for (int i = 0; i < with.Count; i++)
        {
            Assert.Equal(with[i].Outline.Corners, again[i].Outline.Corners);
            Assert.Equal(with[i].Probability, again[i].Probability);
        }
    }

    [Fact]
    public void TheThresholdMustBeAProbabilityAndAFlatPictureHasNoDocument()
    {
        var ranker = OcrDocumentRanker.FromContainer(ModelContainer.Parse(Container(2)));
        Image image = Image.FromPixels<Rgb24>(new Rgb24[200 * 150], 200, 150);
        Assert.Throws<ArgumentOutOfRangeException>(() => OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, RankerThreshold = 1.5 }));
        Assert.Null(OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, RankerThreshold = 0.9999 }));
    }

    // A light sheet with printed lines on a dark table, enough for the classical search to propose candidates.
    private static Image SheetPicture()
    {
        var px = new Rgb24[400 * 300];
        for (int y = 0; y < 300; y++)
        {
            for (int x = 0; x < 400; x++)
            {
                bool onSheet = x >= 80 && x < 330 && y >= 60 && y < 240;
                bool printed = onSheet && x >= 100 && x < 310 && y >= 80 && y < 220 && (y / 4) % 2 == 0 && (x / 3) % 7 < 5;
                px[(y * 400) + x] = printed ? new Rgb24(95, 90, 84) : onSheet ? new Rgb24(235, 230, 222) : new Rgb24(70, 62, 55);
            }
        }

        return Image.FromPixels<Rgb24>(px, 400, 300);
    }

    // Strict is the default and uses the file's threshold; Permissive uses the lower fixed one (never above the file's); an explicit RankerThreshold wins over the mode.
    [Fact]
    public void PermissiveModeLowersTheThresholdAndStrictIsTheDefault()
    {
        var ranker = OcrDocumentRanker.FromContainer(ModelContainer.Parse(Container(1)));
        Image image = SheetPicture();
        Assert.Equal(OcrDocumentFindMode.Strict, new OcrDocumentFindOptions().Mode);
        Assert.Equal(OcrDocumentFindMode.Strict, new OcrOptions().DocumentFindMode);
        Assert.True(OcrDocumentFindOptions.PermissiveRankerThreshold > 0 && OcrDocumentFindOptions.PermissiveRankerThreshold < 0.1);

        // The best candidate's probability, read with a threshold that lets any candidate through.
        OcrDocumentQuad? any = OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, RankerThreshold = 1e-12 });
        Assert.NotNull(any);
        double p = any.Confidence;
        double permissive = Math.Min(ranker.Threshold, OcrDocumentFindOptions.PermissiveRankerThreshold);

        OcrDocumentQuad? strictFound = OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker });
        OcrDocumentQuad? defaultFound = OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, Mode = OcrDocumentFindMode.Strict });
        OcrDocumentQuad? permissiveFound = OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, Mode = OcrDocumentFindMode.Permissive });
        Assert.Equal(p >= ranker.Threshold, strictFound is not null);
        Assert.Equal(p >= permissive, permissiveFound is not null);
        Assert.Equal(strictFound?.Corners, defaultFound?.Corners);
        if (strictFound is not null)
        {
            // A lower threshold never changes which candidate is the best, only whether it is answered.
            Assert.Equal(strictFound.Corners, permissiveFound!.Corners);
            Assert.Equal(strictFound.Confidence, permissiveFound.Confidence);
        }

        // An explicit threshold wins over the mode.
        Assert.Null(OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, Mode = OcrDocumentFindMode.Permissive, RankerThreshold = 0.9999 }));
        Assert.NotNull(OcrDocuments.Find(image, new OcrDocumentFindOptions { Ranker = ranker, Mode = OcrDocumentFindMode.Strict, RankerThreshold = 1e-12 }));
    }

    [Fact]
    public void ModeIsIgnoredWithoutARankerAndMustBeDefined()
    {
        Image image = SheetPicture();
        OcrDocumentQuad? classical = OcrDocuments.Find(image, new OcrDocumentFindOptions { UseBundledModels = false });
        OcrDocumentQuad? classicalPermissive = OcrDocuments.Find(image, new OcrDocumentFindOptions { UseBundledModels = false, Mode = OcrDocumentFindMode.Permissive });
        Assert.Equal(classical?.Corners, classicalPermissive?.Corners);
        Assert.Equal(classical?.Confidence, classicalPermissive?.Confidence);
        Assert.Throws<ArgumentOutOfRangeException>(() => OcrDocuments.Find(image, new OcrDocumentFindOptions { UseBundledModels = false, Mode = (OcrDocumentFindMode)7 }));
    }

    // A square and a copy shifted by 1%: the geometry features are the ones of a square, and each sees the other as a neighbour.
    [Fact]
    public void FeaturesDescribeTheCandidateAndItsNeighbours()
    {
        const int w = 400, h = 300;
        FoundOutline Quad(double x0, double y0, double x1, double y1) => new(new OcrQuad(new OcrPoint(x0, y0), new OcrPoint(x1, y0), new OcrPoint(x1, y1), new OcrPoint(x0, y1)), 0.9);
        var candidates = new List<RankCandidate>
        {
            new("hough", Quad(100, 50, 300, 250), 0.7, 0.4, 0, 1.0),
            new("model-f", Quad(104, 52, 304, 252), 0.9, 0, -1, 1.0),
            new("guided-g", Quad(10, 10, 390, 290), 0.5, 0, -1, 1.3),
        };
        float[][] f = RankerFeatures.Compute(candidates, w, h, Sources);
        Assert.Equal(3, f.Length);
        Assert.All(f, row => Assert.Equal(RankerFeatures.Count, row.Length));
        Assert.Equal(1f, f[0][0]);
        Assert.Equal(1f, f[1][1]);
        Assert.Equal(1f, f[2][7]);
        Assert.Equal(0f, f[0][9]);
        Assert.Equal(0.4f, f[0][10]);
        Assert.Equal(0f, f[1][9]);
        Assert.Equal(0.7f, f[0][11]);
        Assert.Equal((200f * 200f) / (w * h), f[0][12], 4);
        Assert.Equal(3f / 12f, f[0][17]);
        // Candidates 0 and 1 are 5.66 px apart on a 500 px diagonal: neighbours within 2%; the third one is far from both.
        Assert.Equal(1f / 8f, f[0][18]);
        Assert.Equal(0f, f[2][18]);
        Assert.Equal(0f, f[0][22]);
        Assert.Equal(0f, f[1][23]);
        // Rectangles: equal sides, right angles, parallel sides.
        Assert.Equal(1f, f[0][24], 4);
        Assert.Equal(0f, f[0][25], 4);
        Assert.Equal(0f, f[0][26], 4);
        Assert.Equal(0.5f, f[0][28], 4);
        Assert.Equal(0f, f[0][30], 4);
        Assert.Equal(0f, f[0][13], 4);
        Assert.Equal((float)(Math.Log(1.3) / 2), f[2][13], 4);
        // A neighbour of the same size: the area share is 1 and the mean area ratio is 1.
        Assert.Equal(1f, f[0][31], 4);
        Assert.Equal(0f, f[0][32], 4);
        Assert.Equal(0f, f[2][31], 4);
    }

    // PyTorch parity on the exported model, when the file is at hand (weights are never committed): ONEOCR_RANKER_MODEL names it.
    private static string? ModelPath()
    {
        string? p = Environment.GetEnvironmentVariable("ONEOCR_RANKER_MODEL");
        return p is { Length: > 0 } && File.Exists(p) ? p : null;
    }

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
            Assert.Skip("ONEOCR_RANKER_MODEL does not name the exported ranker model.");
            return;
        }

        string dir = Path.Combine(AppContext.BaseDirectory, "testdata", "parity", "docrank-v1-pale");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        var floors = new Dictionary<string, double>();
        foreach (JsonProperty f in doc.RootElement.GetProperty("fp32_vs_fp64_floor_max_abs").EnumerateObject())
        {
            floors[f.Name] = f.Value.GetDouble();
        }

        RankerEngine engine = RankerEngine.FromContainer(ModelContainer.Load(path), OcrLimits.Default);
        int checkedCandidates = 0;
        foreach (JsonElement cand in doc.RootElement.GetProperty("candidates").EnumerateArray())
        {
            byte[] crops = File.ReadAllBytes(Path.Combine(dir, cand.GetProperty("crops").GetString()!));
            byte[] strips = File.ReadAllBytes(Path.Combine(dir, cand.GetProperty("strips").GetString()!));
            string id = cand.GetProperty("id").GetString()!;
            float[] features = ReadF32(Path.Combine(dir, "data", id + ".features.f32"));
            foreach (KernelPath p in Dispatch.Available())
            {
                var trace = new ForwardTrace();
                float[] logits = engine.Logits(crops.AsSpan(0, 96 * 96), crops.AsSpan(96 * 96, 96 * 96), strips, features, 1, trace, CancellationToken.None, p);
                foreach (JsonElement layer in cand.GetProperty("layers").EnumerateArray())
                {
                    string name = layer.GetProperty("name").GetString()!;
                    if (name == "features")
                    {
                        continue;
                    }

                    float[] expected = ReadF32(Path.Combine(dir, layer.GetProperty("file").GetString()!));
                    float[] got = trace.Layers[name].Data;
                    Assert.Equal(expected.Length, got.Length);
                    double floor = floors[name], worst = 0;
                    for (int i = 0; i < got.Length; i++)
                    {
                        double err = Math.Abs(got[i] - expected[i]);
                        worst = Math.Max(worst, err);
                        double allowed = 8e-6 + (2 * floor) + (1e-5 * Math.Abs(expected[i]));
                        Assert.True(err <= allowed, $"{p} {id} {name}[{i}]: ours {got[i]:R} reference {expected[i]:R} allowed {allowed:E2}");
                    }

                    Report($"ranker parity {p} {id} {name}: max abs error {worst:E2}, PyTorch fp32 floor {floor:E2}");
                }

                Assert.Equal(2, logits.Length);
            }

            checkedCandidates++;
        }

        Assert.True(checkedCandidates > 0);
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
