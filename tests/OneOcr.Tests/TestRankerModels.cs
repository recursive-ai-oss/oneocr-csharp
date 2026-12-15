using System;
using System.Collections.Generic;
using System.Linq;
using OneOcr.Model;

namespace OneOcr.Tests;

/// <summary>A small random-weight candidate ranker as a container, for tests and the NativeAOT smoke.</summary>
internal static class TestRankerModels
{
    internal const string Config =
        "{\"conv\":[{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":16,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]}," +
        "{\"out\":16,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":24,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":24,\"kernel\":[3,3],\"padding\":[0,0],\"pool\":null}]," +
        "\"strip_conv\":[{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":8,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":16,\"kernel\":[3,3],\"padding\":[1,1],\"pool\":[2,2]},{\"out\":16,\"kernel\":[3,3],\"padding\":[0,0],\"pool\":null}]," +
        "\"use_strips\":true,\"use_crops\":true,\"col_pool\":\"meanmax\",\"side_pool\":\"meanmax\",\"hidden\":8,\"classes\":2,\"n_features\":35,\"temperature\":1.0," +
        "\"sources\":[\"hough\",\"model-f\",\"model-e\",\"model-g\",\"model-g384\",\"guided-f\",\"guided-e\",\"guided-g\",\"guided-g384\"]," +
        "\"postprocess\":{\"threshold\":0.25,\"thresholds\":{\"fp1\":0.5,\"fp2\":0.25}}}";

    /// <summary>The same small model with the pale-sheet source (ten sources, 36 features, a list of up to 16 candidates), as the shipped ranker is described.</summary>
    internal static readonly string PaleConfig = Config
        .Replace("\"n_features\":35", "\"n_features\":36,\"source_feature\":[0,1,2,3,4,5,6,7,8,35],\"candidates\":{\"max\":16,\"pale_keep\":8,\"pale_last\":true}", StringComparison.Ordinal)
        .Replace("\"guided-g384\"]", "\"guided-g384\",\"pale\"]", StringComparison.Ordinal);

    internal static List<TestTensor> Tensors(int seed, int features = 35)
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

        int[] outs = [8, 8, 16, 16, 24, 24];
        int cin = 2;
        for (int i = 0; i < outs.Length; i++)
        {
            Add($"conv.{i}.weight", Math.Sqrt(6.0 / (cin * 9)), outs[i], cin, 3, 3);
            Add($"conv.{i}.bias", 0.1, outs[i]);
            cin = outs[i];
        }

        int[] strip = [8, 8, 16, 16];
        int sin = 1;
        for (int i = 0; i < strip.Length; i++)
        {
            Add($"strip.{i}.weight", Math.Sqrt(6.0 / (sin * 9)), strip[i], sin, 3, 3);
            Add($"strip.{i}.bias", 0.1, strip[i]);
            sin = strip[i];
        }

        int width = (16 * 4) + 24 + features;
        Add("fc1.weight", 0.2, 8, width);
        Add("fc1.bias", 0.1, 8);
        Add("fc2.weight", 0.5, 2, 8);
        Add("fc2.bias", 0.1, 2);
        return list;
    }

    internal static byte[] Container(int seed, string? config = null, int channels = 2, int height = 96, string architecture = ModelContainer.DocRankArchitecture, int features = 35) =>
        TestContainerWriter.Write(architecture, height, ["<blank>", "not-document", "document"], config ?? Config, Tensors(seed, features), calibrationJson: "{\"raw\":\"word-mean-max-run\",\"scripts\":{}}", channels: channels);
}
