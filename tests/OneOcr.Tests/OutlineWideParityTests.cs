using System.Text.Json;
using OneOcr.Kernels;
using OneOcr.Model;
using OneOcr.Recognition;
using OneOcr.Rectify;

namespace OneOcr.Tests;

/// <summary>
/// The wider outline networks (more stage blocks, a deeper trunk, a presence head with a hidden layer, input planes) against PyTorch: each layer of a small
/// canvas, and the maps of whole pictures. The model files are not committed; the tests skip unless the environment variable names the file the fixtures
/// were made from.
/// </summary>
public class OutlineWideParityTests
{
    public static TheoryData<string, string> Variants => new()
    {
        { "docoutline-wide-rgb", "ONEOCR_OUTLINE_WIDE_RGB" },
        { "docoutline-wide-pres", "ONEOCR_OUTLINE_WIDE_PRES" },
        { "docoutline-planes-all", "ONEOCR_OUTLINE_PLANES_ALL" },
    };

    private static float[] ReadF32(string file)
    {
        byte[] b = File.ReadAllBytes(file);
        var r = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, r, 0, b.Length);
        return r;
    }

    private static OutlineMaps Run(OutlineModel model, KernelPath path, float[] input, ForwardTrace? trace = null, int canvas = 0) =>
        OutlineForward.Run(model, path, 1, new BufferPool<float>(1 << 26, 4), input, OcrLimits.Default, trace, CancellationToken.None, canvas);

    private static float[] ToChannelsLast(float[] chw, int channels, int side)
    {
        var hwc = new float[chw.Length];
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < side * side; i++)
            {
                hwc[(i * channels) + c] = chw[(c * side * side) + i];
            }
        }

        return hwc;
    }

    [Theory]
    [MemberData(nameof(Variants))]
    public void MatchesPyTorchOnEveryPath(string fixture, string variable)
    {
        string? file = Environment.GetEnvironmentVariable(variable);
        if (file is not { Length: > 0 } || !File.Exists(file))
        {
            Assert.Skip($"{variable} does not name the model file.");
            return;
        }

        string dir = Path.Combine(AppContext.BaseDirectory, "testdata", "parity", fixture);
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, "fixtures.json")));
        JsonElement root = doc.RootElement;
        var container = ModelContainer.Load(file);
        var model = OutlineModel.FromContainer(container, OcrLimits.Default);
        var floors = new Dictionary<string, double>();
        foreach (JsonProperty f in root.GetProperty("fp32_vs_fp64_floor_max_abs").EnumerateObject())
        {
            floors[f.Name] = f.Value.GetDouble();
        }

        int small = root.GetProperty("small_canvas").GetInt32();
        float[] smallInput = ToChannelsLast(ReadF32(Path.Combine(dir, "data", "small.input.f32")), model.Channels, small);
        float[][] pictureInputs = [.. root.TryGetProperty("pictures", out JsonElement pictures) ? pictures.EnumerateArray().Select(p => PictureInput(dir, p, model)) : []];
        KernelPath[] paths = [.. Dispatch.Available()];
        foreach (KernelPath p in paths)
        {
            var trace = new ForwardTrace();
            Run(model, p, smallInput, trace, small);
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
                Check($"{fixture} {p} {name}", ours, reference, floors[name], 8e-6, 2);
            }

            int k = 0;
            if (root.TryGetProperty("pictures", out JsonElement pics))
            {
                foreach (JsonElement pic in pics.EnumerateArray())
                {
                    int id = pic.GetProperty("id").GetInt32();
                    OutlineMaps m = Run(model, p, pictureInputs[k++]);
                    // Whole pictures accumulate more rounding than the small canvas the floors were measured on: allow twice the floor and a larger absolute term.
                    Check($"{fixture} {p} pic{id} seg", m.Seg, ReadF32(Path.Combine(dir, $"data/pic{id}.seg.f32")), floors["seg"], 4e-5, 4);
                    Check($"{fixture} {p} pic{id} corner", m.Corner, ReadF32(Path.Combine(dir, $"data/pic{id}.corner.f32")), floors["corner"], 4e-5, 4);
                    Check($"{fixture} {p} pic{id} offset", m.Offset, ReadF32(Path.Combine(dir, $"data/pic{id}.offset.f32")), floors["offset"], 4e-5, 4);
                    Check($"{fixture} {p} pic{id} present", [m.Present], ReadF32(Path.Combine(dir, $"data/pic{id}.present.f32")), floors["present"], 4e-5, 4);
                }
            }
        }

        Assert.True(paths.Length > 0);
    }

    private static float[] PictureInput(string dir, JsonElement pic, OutlineModel model)
    {
        int c = model.Canvas;
        if (model.Channels > 3)
        {
            // Two files of the 10 planes, the first holding the first half of the bytes.
            byte[] bytes = [.. pic.GetProperty("planes_u8").EnumerateArray().SelectMany(f => File.ReadAllBytes(Path.Combine(dir, f.GetString()!)))];
            Assert.Equal(model.Channels * c * c, bytes.Length);
            return OutlineEngine.PlaneTensor(bytes, model);
        }

        byte[] canvas = File.ReadAllBytes(Path.Combine(dir, pic.GetProperty("canvas_u8").GetString()!));
        JsonElement place = pic.GetProperty("picture");
        int x0 = place.GetProperty("x0").GetInt32(), y0 = place.GetProperty("y0").GetInt32(), w = place.GetProperty("width").GetInt32(), h = place.GetProperty("height").GetInt32();
        var input = new float[c * c * 3];
        for (int y = y0; y < y0 + h; y++)
        {
            for (int x = x0; x < x0 + w; x++)
            {
                for (int ch = 0; ch < 3; ch++)
                {
                    // The reference zeroes everything outside the placed picture after normalising, so the surround is exactly 0.
                    input[((((y * c) + x) * 3)) + ch] = ((canvas[((((y * c) + x) * 3)) + ch] / 255f) - model.Mean) / model.Std;
                }
            }
        }

        return input;
    }

    private static void Check(string what, float[] ours, float[] reference, double floor, double absolute, double times)
    {
        Assert.Equal(reference.Length, ours.Length);
        double worst = 0;
        for (int i = 0; i < ours.Length; i++)
        {
            double err = Math.Abs(ours[i] - reference[i]);
            double allowed = absolute + (times * floor) + (1e-5 * Math.Abs(reference[i]));
            worst = Math.Max(worst, err);
            Assert.True(err <= allowed, $"{what}[{i}]: ours {ours[i]:R} reference {reference[i]:R} allowed {allowed:E2}");
        }

        Console.WriteLine($"outline parity {what}: max abs error {worst:E2}, PyTorch fp32 floor {floor:E2}");
    }
}
