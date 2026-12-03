// Reads one page per script family with the installed family packages, checks the text against the truth (character error rate, and with order ignored),
// writes a searchable PDF and checks that OnePdf's extraction of the layer holds the page's characters.
using OneImage;
using OneOcr;
using OneOcr.Pdf;
using OnePdf;
using OnePdf.Text;

OcrEngine.ConfigureDefault();
string dir = Path.Combine(AppContext.BaseDirectory, "pages");
bool all = true;
foreach (string png in Directory.GetFiles(dir, "*.png").OrderBy(f => f, StringComparer.Ordinal))
{
    string name = Path.GetFileNameWithoutExtension(png);
    string truth = string.Join("\n", File.ReadAllLines(Path.ChangeExtension(png, ".txt")));
    Image image = Image.Load(png);
    OcrPage page = image.Ocr();
    string text = page.Text;
    double cer = Cer(Norm(text), Norm(truth));
    double bag = BagError(Norm(text), Norm(truth));
    using var pdf = new MemoryStream();
    SearchablePdfResult made = image.ToSearchablePdf(pdf);
    using PdfDocument doc = PdfDocument.Open(pdf.ToArray());
    string pdfText = doc.Pages.Count == 1 ? doc.Pages[0].ExtractText().Text : "";
    // The layer must hold the characters of the page text; their order in the extraction is the extractor's own.
    double pdfBag = BagError(Norm(pdfText), Norm(text));
    bool ok = bag < 0.1 && pdfBag < 0.05 && made.Pages.Count == 1;
    all &= ok;
    Console.WriteLine($"{name}: words {page.Words.Count()} cer {cer:F3} character-bag error {bag:F3} pdf layer error {pdfBag:F3} diagnostics {page.Diagnostics.Count} {(ok ? "ok" : "FAILED")}");
}

Console.WriteLine(all ? "families smoke ok" : "families smoke FAILED");
return all ? 0 : 1;

static string Norm(string s) => string.Concat(s.Where(c => !char.IsWhiteSpace(c)));

// Share of characters of `b` that `a` does not hold, order ignored (a vertical page reads its columns in an order the truth need not share).
static double BagError(string a, string b)
{
    var counts = new Dictionary<int, int>();
    foreach (System.Text.Rune r in b.EnumerateRunes())
    {
        counts[r.Value] = counts.GetValueOrDefault(r.Value) + 1;
    }

    int missing = 0;
    foreach (System.Text.Rune r in a.EnumerateRunes())
    {
        if (counts.TryGetValue(r.Value, out int n) && n > 0)
        {
            counts[r.Value] = n - 1;
        }
    }

    foreach (int n in counts.Values)
    {
        missing += n;
    }

    int expected = b.EnumerateRunes().Count();
    return expected == 0 ? 0 : (double)missing / expected;
}

static double Cer(string a, string b)
{
    if (b.Length == 0)
    {
        return a.Length == 0 ? 0 : 1;
    }

    var prev = new int[b.Length + 1];
    var cur = new int[b.Length + 1];
    for (int j = 0; j <= b.Length; j++)
    {
        prev[j] = j;
    }

    for (int i = 1; i <= a.Length; i++)
    {
        cur[0] = i;
        for (int j = 1; j <= b.Length; j++)
        {
            cur[j] = Math.Min(Math.Min(prev[j] + 1, cur[j - 1] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
        }

        (prev, cur) = (cur, prev);
    }

    return (double)prev[b.Length] / b.Length;
}
