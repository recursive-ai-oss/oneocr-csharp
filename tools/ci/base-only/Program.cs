// Reads every picture of the given directories with OcrEngine.LoadBundled() and default options and writes, per picture, the
// text (.txt), the page JSON (.json) and the diagnostics (.diag) under <output>/d<i>-<directory name>/. A picture that makes the
// reader throw is written as the exception's type and message, so two versions can be compared file by file.
//
//   BaseOnly <output directory> <picture directory>...   (a directory with a pages folder is read from that folder)
using System.Globalization;
using System.Text;
using OneOcr;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
string output = args[0];
var extensions = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp" };
var engine = OcrEngine.LoadBundled();
int count = 0;
for (int i = 1; i < args.Length; i++)
{
    string dir = Path.GetFullPath(args[i]);
    string target = Path.Combine(output, $"d{i - 1}-{Path.GetFileName(dir.TrimEnd(Path.DirectorySeparatorChar))}");
    Directory.CreateDirectory(target);
    // A dev set keeps its pictures in a pages folder.
    string source = Directory.Exists(Path.Combine(dir, "pages")) ? Path.Combine(dir, "pages") : dir;
    var files = Directory.EnumerateFiles(source).Where(f => extensions.Contains(Path.GetExtension(f))).OrderBy(f => f, StringComparer.Ordinal);
    foreach (string file in files)
    {
        string stem = Path.Combine(target, Path.GetFileNameWithoutExtension(file));
        string text, json, diag;
        try
        {
            var pages = engine.OcrPages(file);
            text = string.Join("\n\f\n", pages.Select(p => p.ToText()));
            json = OcrPageJson.ToJson(pages);
            diag = string.Join("\n", pages.SelectMany(p => p.Diagnostics).Select(d => $"{d.Code} {d.Severity} {d.Message}"));
        }
        catch (Exception e)
        {
            text = json = diag = $"EXCEPTION {e.GetType().Name}: {e.Message}";
        }
        var utf8 = new UTF8Encoding(false);
        File.WriteAllText(stem + ".txt", text, utf8);
        File.WriteAllText(stem + ".json", json, utf8);
        File.WriteAllText(stem + ".diag", diag, utf8);
        count++;
    }
}
Console.WriteLine($"{count} pictures");
