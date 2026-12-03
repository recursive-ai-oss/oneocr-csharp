using OneImage;
using OneOcr.Layout;


/// <summary>
/// --cropdump DIR: every crop the script identifier sees in the probing pass is written to DIR/&lt;page&gt;-&lt;n&gt;.png, with one JSONL line
/// (page, n, file, vertical, width, height) in DIR/crops.jsonl. It needs --families and --identifier, since only then is there a probing pass.
/// </summary>
internal static class CropDump
{
    private static string? _dir;
    private static int _count;

    /// <summary>The id of the page being read; set by the caller before each page.</summary>
    public static string Page = string.Empty;

    /// <summary>Whether crops are being written.</summary>
    public static bool On => _dir is not null;

    public static void Install(Dictionary<string, string> o)
    {
        if (!o.TryGetValue("cropdump", out string? dir))
        {
            return;
        }

        _dir = dir;
        Directory.CreateDirectory(dir);
        string index = Path.Combine(dir, "crops.jsonl");
        ScriptRouting.CropLog = (gray, w, h, vertical) =>
        {
            int n = System.Threading.Interlocked.Increment(ref _count);
            var px = new Gray8[w * h];
            for (int i = 0; i < px.Length; i++)
            {
                px[i] = new Gray8(gray[i]);
            }

            string name = $"{Page}-{n:D5}";
            Image.FromPixels<Gray8>(px, w, h).Save(Path.Combine(dir, name + ".png"));
            lock (index)
            {
                File.AppendAllText(index, FormattableString.Invariant($"{{\"page\":\"{Page}\",\"n\":{n},\"file\":\"{name}.png\",\"vertical\":{(vertical ? "true" : "false")},\"width\":{w},\"height\":{h}}}\n"));
            }
        };
    }
}
