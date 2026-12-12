using System.Text;
using System.Threading.Tasks;
using OneOcr.Model;

namespace OneOcr.Tests;

/// <summary>The script identifier: a naive double-precision reading of the same network agrees, results do not depend on the line's neighbours, and bad files are refused.</summary>
public class ScriptIdentifierTests
{
    private static readonly (int Out, int KH, int KW, int PadH, int PadW, int PoolH, int PoolW)[] Blocks =
    [
        (8, 3, 3, 1, 1, 2, 2), (16, 3, 3, 1, 1, 2, 2), (16, 3, 3, 1, 1, 2, 1), (24, 3, 3, 1, 1, 2, 1), (32, 2, 3, 0, 1, 1, 1),
    ];

    /// <summary>Compares the identifier's class probabilities with PyTorch's, when ONEOCR_IDENTIFIER_PARITY_DIR names a directory with <c>model.onm</c>, <c>fixtures.json</c> and the line pictures.</summary>
    [Fact]
    public void MatchesPyTorchProbabilitiesWhenAvailable()
    {
        string? dir = Environment.GetEnvironmentVariable("ONEOCR_IDENTIFIER_PARITY_DIR");
        if (string.IsNullOrEmpty(dir))
        {
            Assert.Skip("ONEOCR_IDENTIFIER_PARITY_DIR is not set.");
        }

        LineScriptIdentifier identifier = LineScriptIdentifier.Load(Path.Combine(dir, "model.onm"));
        using System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        double worst = 0;
        foreach (System.Text.Json.JsonElement line in doc.RootElement.GetProperty("lines").EnumerateArray())
        {
            OneImage.Image image = OneImage.Image.Load(Path.Combine(dir, line.GetProperty("png").GetString()!));
            var px = new OneImage.Gray8[image.Width * image.Height];
            image.CopyPixelsTo<OneImage.Gray8>(px, new OneImage.ImageRect(0, 0, image.Width, image.Height));
            float[] p = identifier.Probabilities(px.Select(static v => v.V).ToArray(), image.Width, image.Height);
            System.Text.Json.JsonElement expected = line.GetProperty("probabilities");
            Assert.Equal(expected.GetArrayLength(), p.Length);
            for (int i = 0; i < p.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(p[i] - expected[i].GetDouble()));
            }
        }

        Assert.True(worst < 1e-4, $"largest probability difference {worst}");
    }

    private const int Classes = 5;

    private static byte[] Container(double temperature = 1.5, int labels = Classes, string arch = "script-id-v0")
    {
        var rng = new Random(11);
        var tensors = new List<TestTensor>();
        int cin = 1;
        var conv = new StringBuilder();
        for (int i = 0; i < Blocks.Length; i++)
        {
            var b = Blocks[i];
            var w = new float[b.Out * cin * b.KH * b.KW];
            for (int j = 0; j < w.Length; j++)
            {
                w[j] = (float)((rng.NextDouble() * 2 - 1) * Math.Sqrt(6.0 / (cin * b.KH * b.KW)));
            }

            var bias = new float[b.Out];
            for (int j = 0; j < bias.Length; j++)
            {
                bias[j] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
            }

            tensors.Add(new TestTensor { Name = $"conv.{i}.weight", Shape = [b.Out, cin, b.KH, b.KW], Values = w });
            tensors.Add(new TestTensor { Name = $"conv.{i}.bias", Shape = [b.Out], Values = bias });
            conv.Append(i > 0 ? "," : string.Empty).Append($"{{\"out\":{b.Out},\"kernel\":[{b.KH},{b.KW}],\"padding\":[{b.PadH},{b.PadW}],\"pool\":{(b.PoolH * b.PoolW == 1 ? "null" : $"[{b.PoolH},{b.PoolW}]")}}}");
            cin = b.Out;
        }

        var fw = new float[Classes * cin];
        for (int j = 0; j < fw.Length; j++)
        {
            fw[j] = (float)((rng.NextDouble() * 2 - 1) * 0.5);
        }

        tensors.Add(new TestTensor { Name = "fc.weight", Shape = [Classes, cin], Values = fw });
        tensors.Add(new TestTensor { Name = "fc.bias", Shape = [Classes], Values = [0.1f, -0.2f, 0f, 0.3f, -0.1f] });
        string[] scripts = ["Latn", "Hani", "Hani", "Arab", "Hebr"];
        string labelJson = string.Join(",", scripts.Take(labels).Select((s, i) => $"{{\"name\":\"c{i}\",\"script\":\"{s}\"}}"));
        string config = $"{{\"conv\":[{conv}],\"classes\":{Classes},\"labels\":[{labelJson}],\"temperature\":{temperature.ToString(System.Globalization.CultureInfo.InvariantCulture)}}}";
        string[] charset = ["<blank>", "c0", "c1", "c2", "c3", "c4"];
        return TestContainerWriter.Write(arch, 32, charset, config, tensors);
    }

    private static byte[] Line(int width, int seed)
    {
        var rng = new Random(seed);
        var px = new byte[32 * width];
        for (int i = 0; i < px.Length; i++)
        {
            px[i] = (byte)(rng.NextDouble() < 0.3 ? rng.Next(0, 90) : rng.Next(180, 256));
        }

        return px;
    }

    // Plain loops in double precision over the fp16-rounded weights the file holds.
    private static double[] Reference(ModelContainer c, byte[] gray, int width)
    {
        double[][][] x = [Enumerable.Range(0, 32).Select(y => Enumerable.Range(0, width).Select(xx => ((gray[(y * width) + xx] / 255.0) - 0.5) / 0.5).ToArray()).ToArray()];
        for (int i = 0; i < Blocks.Length; i++)
        {
            var b = Blocks[i];
            float[] w = c.ReadTensor($"conv.{i}.weight"), bias = c.ReadTensor($"conv.{i}.bias");
            int cin = x.Length, h = x[0].Length, wd = x[0][0].Length;
            int oh = h + (2 * b.PadH) - b.KH + 1, ow = wd + (2 * b.PadW) - b.KW + 1;
            var y = new double[b.Out][][];
            for (int o = 0; o < b.Out; o++)
            {
                y[o] = new double[oh][];
                for (int r = 0; r < oh; r++)
                {
                    y[o][r] = new double[ow];
                    for (int col = 0; col < ow; col++)
                    {
                        double sum = bias[o];
                        for (int ic = 0; ic < cin; ic++)
                        {
                            for (int ky = 0; ky < b.KH; ky++)
                            {
                                for (int kx = 0; kx < b.KW; kx++)
                                {
                                    int yy = r + ky - b.PadH, xx = col + kx - b.PadW;
                                    if (yy >= 0 && yy < h && xx >= 0 && xx < wd)
                                    {
                                        sum += w[((((o * cin) + ic) * b.KH) + ky) * b.KW + kx] * x[ic][yy][xx];
                                    }
                                }
                            }
                        }

                        y[o][r][col] = Math.Max(0, sum);
                    }
                }
            }

            int ph = oh / b.PoolH, pw = ow / b.PoolW;
            x = new double[b.Out][][];
            for (int o = 0; o < b.Out; o++)
            {
                x[o] = new double[ph][];
                for (int r = 0; r < ph; r++)
                {
                    x[o][r] = new double[pw];
                    for (int col = 0; col < pw; col++)
                    {
                        double m = double.MinValue;
                        for (int a = 0; a < b.PoolH; a++)
                        {
                            for (int d = 0; d < b.PoolW; d++)
                            {
                                m = Math.Max(m, y[o][(r * b.PoolH) + a][(col * b.PoolW) + d]);
                            }
                        }

                        x[o][r][col] = m;
                    }
                }
            }
        }

        int t = x[0][0].Length;
        float[] fw = c.ReadTensor("fc.weight"), fb = c.ReadTensor("fc.bias");
        var logits = new double[Classes];
        for (int k = 0; k < Classes; k++)
        {
            double sum = fb[k];
            for (int ch = 0; ch < x.Length; ch++)
            {
                sum += fw[(k * x.Length) + ch] * (x[ch][0].Sum() / t);
            }

            logits[k] = sum;
        }

        return logits;
    }

    [Theory]
    [InlineData(40)]
    [InlineData(97)]
    [InlineData(333)]
    public void MatchesTheReferenceNetwork(int width)
    {
        byte[] file = Container(temperature: 1.5);
        var c = ModelContainer.Parse(file);
        var id = LineScriptIdentifier.FromContainer(c);
        byte[] line = Line(width, width);
        double[] logits = Reference(c, line, width);
        double max = logits.Max();
        double[] e = logits.Select(l => Math.Exp((l - max) / 1.5)).ToArray();
        double[] expected = e.Select(v => v / e.Sum()).ToArray();
        float[] got = id.Probabilities(line, width, 32);
        Assert.Equal(Classes, got.Length);
        for (int k = 0; k < Classes; k++)
        {
            Assert.InRange(Math.Abs(got[k] - expected[k]), 0, 2e-5);
        }

        Assert.Equal(1.0, got.Sum(), 4);
        ScriptGuess guess = id.Identify(line, width, 32, false);
        Assert.Equal(new[] { "Latn", "Hani", "Hani", "Arab", "Hebr" }[Array.IndexOf(got, got.Max())], guess.Script);
        Assert.Equal(got.Max(), guess.Confidence);
    }

    [Fact]
    public void RepeatedAndConcurrentCallsAgree()
    {
        var id = LineScriptIdentifier.FromContainer(ModelContainer.Parse(Container()));
        byte[] line = Line(120, 5);
        float[] first = id.Probabilities(line, 120, 32);
        float[][] all = new float[16][];
        Parallel.For(0, all.Length, i => all[i] = id.Probabilities(line, 120, 32));
        foreach (float[] p in all)
        {
            Assert.Equal(first, p);
        }
    }

    [Fact]
    public void UnreadableLinesGiveNoAnswer()
    {
        var id = LineScriptIdentifier.FromContainer(ModelContainer.Parse(Container()));
        Assert.Null(id.Identify(new byte[48 * 10], 10, 48, false).Script);
        Assert.Null(id.Identify(new byte[32 * 2], 2, 32, false).Script);
        Assert.Null(id.Identify(ReadOnlySpan<byte>.Empty, 0, 32, false).Script);
    }

    [Fact]
    public void RefusesOtherArchitecturesAndInconsistentLabels()
    {
        Assert.Throws<OcrModelException>(() => LineScriptIdentifier.FromContainer(ModelContainer.Parse(Container(arch: "crnn-v0"))));
        Assert.Throws<OcrModelException>(() => LineScriptIdentifier.FromContainer(ModelContainer.Parse(Container(labels: 4))));
        Assert.Throws<OcrModelException>(() => LineScriptIdentifier.FromContainer(ModelContainer.Parse(Container(temperature: 0))));
        Assert.Throws<ArgumentNullException>(() => LineScriptIdentifier.FromContainer(null!));
    }
}
