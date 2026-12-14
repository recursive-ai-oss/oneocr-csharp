using System.Text.Json;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Rectify;

namespace OneOcr.Tests;

/// <summary>The candidate verifier network (architecture docverify-v1): loader limits, bit identity across paths and degrees, and PyTorch parity.</summary>
public class VerifierModelTests
{
    private const string Config =
        "{\"conv\":[{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":16,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]}," +
        "{\"out\":16,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":24,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":24,\"kernel\":[3,3],\"padding\":[0,0],\"pool\":null}]," +
        "\"classes\":2,\"aspect_channel\":true,\"temperature\":1.0,\"postprocess\":{\"threshold\":0.25,\"thresholds\":{\"fp1\":0.5,\"fp2\":0.25}}}";

    private static readonly int[] Outs = [8, 8, 16, 16, 24, 24];

    private static List<TestTensor> Tensors(int seed)
    {
        var rng = new Random(seed);
        var list = new List<TestTensor>();
        void Add(string name, double scale, params int[] shape)
        {
            var v = new float[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < v.Length; i++)
            {
                v[i] = (float)(((rng.NextDouble() * 2) - 1) * scale);
            }

            list.Add(new TestTensor { Name = name, Shape = shape, Values = v });
        }

        int cin = 2;
        for (int i = 0; i < Outs.Length; i++)
        {
            Add($"conv.{i}.weight", Math.Sqrt(6.0 / (cin * 9)), Outs[i], cin, 3, 3);
            Add($"conv.{i}.bias", 0.1, Outs[i]);
            cin = Outs[i];
        }

        Add("fc.weight", 0.5, 2, cin);
        Add("fc.bias", 0.1, 2);
        return list;
    }

    private static byte[] Container(int seed, string? config = null, int channels = 2, int height = 96, string architecture = ModelContainer.DocVerifyArchitecture) =>
        TestContainerWriter.Write(architecture, height, ["<blank>", "not-document", "document"], config ?? Config, Tensors(seed), calibrationJson: "{\"raw\":\"word-mean-max-run\",\"scripts\":{}}", channels: channels);

    private static byte[] Crop(int seed)
    {
        var rng = new Random(seed);
        var c = new byte[96 * 96];
        for (int y = 0; y < 96; y++)
        {
            for (int x = 0; x < 96; x++)
            {
                c[(y * 96) + x] = (byte)Math.Clamp(128 + (60 * Math.Sin((x * 0.11) + (y * 0.07))) + (rng.NextDouble() * 30), 0, 255);
            }
        }

        return c;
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
        if (Environment.GetEnvironmentVariable("ONEOCR_WRITE_VERIFIER_SEED") is { Length: > 0 } file)
        {
            File.WriteAllBytes(file, Container(0));
        }
    }

    [Fact]
    public void EveryPathAndDegreeGivesTheSameBits()
    {
        var engine = VerifierEngine.FromContainer(ModelContainer.Parse(Container(3)), OcrLimits.Default);
        byte[] crop = Crop(5);
        float[] reference = engine.Logits(crop, 1.58, 1, null, CancellationToken.None, KernelPath.Scalar);
        Assert.True(reference.All(float.IsFinite));
        foreach (KernelPath p in Dispatch.Available())
        {
            foreach (int degree in new[] { 1, 4 })
            {
                AssertBitEqual(reference, engine.Logits(crop, 1.58, degree, null, CancellationToken.None, p), $"{p} degree {degree}");
            }
        }
    }

    [Fact]
    public void ProbabilityIsASoftmaxOfTheLogitsAndTheAspectMatters()
    {
        var engine = VerifierEngine.FromContainer(ModelContainer.Parse(Container(4)), OcrLimits.Default);
        byte[] crop = Crop(6);
        float[] l = engine.Logits(crop, 1.0, 1, null, CancellationToken.None);
        float p = engine.Probability(crop, 1.0, 1, CancellationToken.None);
        Assert.InRange(p, 0f, 1f);
        Assert.Equal(1 / (1 + Math.Exp(l[0] - l[1])), p, 4);
        Assert.NotEqual(engine.Probability(crop, 1.0, 1, CancellationToken.None), engine.Probability(crop, 3.0, 1, CancellationToken.None));
        Assert.Equal(0.25f, engine.Threshold);
        Assert.Equal(0.5f, engine.StrictThreshold);
    }

    [Fact]
    public void TinyProbabilitiesKeepTheirPrecision()
    {
        Assert.Equal(Math.Exp(-12), VerifierEngine.Softmax(6f, -6f, 1f) is var p ? p / (1 - p) : 0, 6);
        Assert.InRange(VerifierEngine.Softmax(-40f, 40f, 1f), 0.999f, 1f);
    }

    [Fact]
    public void RejectsWhatIsNotAVerifier()
    {
        Assert.Throws<OcrModelException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, architecture: "crnn-v0")), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, channels: 1)), OcrLimits.Default));
        Assert.ThrowsAny<OcrException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, height: 64)), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"threshold\":0.25", "\"threshold\":1.5", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.Throws<OcrModelException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"classes\":2", "\"classes\":3", StringComparison.Ordinal))), OcrLimits.Default));
        // A stack that leaves more than one column for a 96 x 96 crop.
        Assert.Throws<OcrModelException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1, config: Config.Replace("\"padding\":[0,0]", "\"padding\":[1,1]", StringComparison.Ordinal))), OcrLimits.Default));
        Assert.ThrowsAny<OcrException>(() => VerifierEngine.FromContainer(ModelContainer.Parse(Container(1)), new OcrLimits { MaxConvBlocks = 3 }));
    }

    // PyTorch parity on the exported model, when the file is at hand (weights are never committed): ONEOCR_VERIFIER_MODEL names it.
    private static string? ModelPath()
    {
        string? p = Environment.GetEnvironmentVariable("ONEOCR_VERIFIER_MODEL");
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
            Assert.Skip("ONEOCR_VERIFIER_MODEL does not name the exported verifier model.");
            return;
        }

        string dir = Path.Combine(AppContext.BaseDirectory, "testdata", "parity", "docverify-v1");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        var floors = new Dictionary<string, double>();
        foreach (JsonProperty f in doc.RootElement.GetProperty("fp32_vs_fp64_floor_max_abs").EnumerateObject())
        {
            floors[f.Name] = f.Value.GetDouble();
        }

        VerifierEngine engine = VerifierEngine.FromContainer(ModelContainer.Load(path), OcrLimits.Default);
        int checkedCandidates = 0;
        foreach (JsonElement cand in doc.RootElement.GetProperty("candidates").EnumerateArray())
        {
            byte[] crop = File.ReadAllBytes(Path.Combine(dir, cand.GetProperty("crop").GetString()!));
            double aspect = cand.GetProperty("aspect").GetDouble();
            // The input plane is the exported one; the aspect in the file is the 32-bit value the exporter used.
            float[] reference = ReadF32(Path.Combine(dir, "data", cand.GetProperty("id").GetString() + ".input.f32"));
            float[] ours = engine.BuildInput(crop, aspect);
            for (int i = 0; i < 96 * 96; i++)
            {
                Assert.Equal(reference[i], ours[2 * i]);
                Assert.True(Math.Abs(reference[(96 * 96) + i] - ours[(2 * i) + 1]) <= 1e-6, "aspect plane");
            }

            foreach (KernelPath p in Dispatch.Available())
            {
                var trace = new ForwardTrace();
                float[] logits = engine.Logits(crop, aspect, 1, trace, CancellationToken.None, p);
                trace.Layers["fc"] = (trace.Layers["fc"].Shape, logits);
                foreach (JsonElement layer in cand.GetProperty("layers").EnumerateArray())
                {
                    string name = layer.GetProperty("name").GetString()!;
                    if (name == "input")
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
                        Assert.True(err <= allowed, $"{p} {cand.GetProperty("id")} {name}[{i}]: ours {got[i]:R} reference {expected[i]:R} allowed {allowed:E2}");
                    }

                    Report($"verifier parity {p} {cand.GetProperty("id")} {name}: max abs error {worst:E2}, PyTorch fp32 floor {floor:E2}");
                }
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
