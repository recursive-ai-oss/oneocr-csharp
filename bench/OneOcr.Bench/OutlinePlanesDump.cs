using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using OneImage;
using OneOcr.Rectify;

/// <summary>
/// <c>rectify planes --set DIR [--folder] --out DIR [--canvas 320] [--margin 16] [--planes pale,hough] [--stride S] [--limit N] [--threads 4]</c>
/// Writes the input planes an outline model takes (<c>document-outline-v1.md</c>, "Input planes") for every picture of a set, so that training reads exactly the
/// planes the library computes: <c>planes.u8</c> holds picture n at byte offset n x C x canvas x canvas as C planes of canvas x canvas bytes, plane-major;
/// <c>index.jsonl</c> has one line per picture (position n, id, size, placement, truth corners in picture pixels when the set has them, SHA-256 of its block);
/// <c>planes.json</c> names the planes. A set is read as in <c>rectify cands</c>.
/// </summary>
internal static class OutlinePlanesDump
{
    public static int Run(Dictionary<string, string> o)
    {
        string outDir = o["out"];
        Directory.CreateDirectory(outDir);
        int canvas = int.Parse(o.GetValueOrDefault("canvas", "320"), CultureInfo.InvariantCulture);
        int margin = int.Parse(o.GetValueOrDefault("margin", "16"), CultureInfo.InvariantCulture);
        int stride = int.Parse(o.GetValueOrDefault("stride", "1"), CultureInfo.InvariantCulture);
        int limit = int.Parse(o.GetValueOrDefault("limit", int.MaxValue.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        int threads = int.Parse(o.GetValueOrDefault("threads", "4"), CultureInfo.InvariantCulture);
        string[] names = o.GetValueOrDefault("planes", "pale,hough").Split(',', StringSplitOptions.RemoveEmptyEntries);
        bool pale = names.Contains("pale"), hough = names.Contains("hough");
        int channels = DocumentOutlineFinder.PlaneCount(pale, hough);

        IEnumerable<OutlineCandidates.Pic> pics = o.ContainsKey("folder") ? OutlineCandidates.FolderPics(o["set"]) : OutlineCandidates.NpyPics(o["set"], stride, limit);
        using var blocks = new FileStream(Path.Combine(outDir, "planes.u8"), FileMode.Create, FileAccess.Write);
        using var index = new StreamWriter(Path.Combine(outDir, "index.jsonl"), false, new UTF8Encoding(false));
        int n = 0;
        foreach (OutlineCandidates.Pic[] batch in pics.Chunk(Math.Max(1, threads)))
        {
            var results = new (byte[] Planes, OutlineEngine.Placement P)[batch.Length];
            Parallel.For(0, batch.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
            {
                OutlineCandidates.Pic pic = batch[i];
                results[i].Planes = OutlineEngine.Planes(pic.Image, new ImageRect(0, 0, pic.Width, pic.Height), canvas, margin, pale, hough, out results[i].P, CancellationToken.None);
            });

            for (int i = 0; i < batch.Length; i++)
            {
                OutlineCandidates.Pic pic = batch[i];
                OutlineEngine.Placement p = results[i].P;
                blocks.Write(results[i].Planes);
                var line = new StringBuilder();
                line.Append(CultureInfo.InvariantCulture, $"{{\"n\":{n},\"id\":{JsonSerializer.Serialize(pic.Id)},\"width\":{pic.Width},\"height\":{pic.Height},");
                line.Append(CultureInfo.InvariantCulture, $"\"x0\":{p.X0},\"y0\":{p.Y0},\"scaled_width\":{p.ScaledWidth},\"scaled_height\":{p.ScaledHeight},");
                line.Append(CultureInfo.InvariantCulture, $"\"scale_x\":{p.ScaleX:R},\"scale_y\":{p.ScaleY:R},\"source\":{JsonSerializer.Serialize(pic.Source)},\"kind\":{JsonSerializer.Serialize(pic.Kind)},");
                line.Append("\"truth\":").Append(pic.Truth is null ? "null" : "[" + string.Join(",", pic.Truth.Select(v => v.ToString("R", CultureInfo.InvariantCulture))) + "]");
                line.Append(",\"sha256\":\"").Append(Convert.ToHexStringLower(SHA256.HashData(results[i].Planes))).Append("\"}");
                index.WriteLine(line.ToString());
                n++;
            }
        }

        File.WriteAllText(
            Path.Combine(outDir, "planes.json"),
            $"{{\"version\":1,\"count\":{n},\"canvas\":{canvas},\"margin\":{margin},\"channels\":{channels},\"planes\":[\"rgb\"{(pale ? ",\"pale\"" : string.Empty)}{(hough ? ",\"hough\"" : string.Empty)}],\"layout\":\"[n][plane][canvas][canvas] uint8\"}}\n");
        Console.WriteLine($"planes: {n} pictures, {channels} planes, canvas {canvas}, {(long)n * channels * canvas * canvas} bytes");
        return 0;
    }
}
