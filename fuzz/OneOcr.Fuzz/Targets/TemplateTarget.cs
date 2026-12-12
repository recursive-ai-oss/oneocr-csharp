using System.Text;
using OneOcr;

namespace OneOcr.Fuzz;

/// <summary>
/// <c>oneocr.template</c> JSON bytes through the reader. Only the typed exceptions may come out; whatever parses must write to JSON that
/// reads back and writes again to the same bytes.
/// </summary>
internal static class TemplateTarget
{
    private static readonly OcrLimits Limits = new()
    {
        MaxTemplateJsonBytes = 1 << 20, MaxJsonDepth = 16, MaxTemplatesPerSet = 32, MaxTemplateFields = 64, MaxTemplateAnchors = 16, MaxTemplateTextLength = 64,
    };

    public static void Run(ReadOnlySpan<byte> data)
    {
        OcrTemplateSet set;
        try
        {
            set = OcrTemplateSet.Parse(data, Limits);
        }
        catch (OcrFormatException)
        {
            return;
        }
        catch (OcrLimitException)
        {
            return;
        }

        string first = set.ToJson(false);
        string second = OcrTemplateSet.Parse(Encoding.UTF8.GetBytes(first), Limits).ToJson(false);
        if (first != second)
        {
            throw new InvalidOperationException("template JSON does not write back to the same bytes");
        }
    }

    public static void WriteSeeds(string dir)
    {
        File.WriteAllText(Path.Combine(dir, "full.seed"), OcrTemplateSet.Parse(Sample).ToJson(true));
        File.WriteAllText(Path.Combine(dir, "compact.seed"), OcrTemplateSet.Parse(Sample).ToJson(false));
        File.WriteAllText(Path.Combine(dir, "minimal.seed"), "{\"format\":\"oneocr.template\",\"version\":1,\"templates\":[{\"type\":\"t\",\"name\":\"n\",\"fields\":[{\"name\":\"a\",\"box\":[0,0,1,1]}]}]}");
        File.WriteAllText(Path.Combine(dir, "empty.seed"), "{\"format\":\"oneocr.template\",\"version\":1,\"templates\":[]}");
    }

    // Two layouts of one type, anchors with and without boxes, every optional member.
    private const string Sample = """
        {"format":"oneocr.template","version":1,"minScore":0.7,"templates":[
          {"type":"id-card","name":"front-a","aspectRatio":1.586,"aspectTolerance":0.08,
           "anchors":[{"text":"IDENTITY CARD","box":[0.3,0.05,0.7,0.12],"weight":2},{"text":"Surname"}],
           "fields":[{"name":"surname","box":[0.1,0.2,0.6,0.3],"singleLine":true,"margin":0.25},
                     {"name":"number","box":[0.1,0.5,0.5,0.6],"readDisplays":false,"languages":["en","de"]}]},
          {"type":"id-card","name":"back-a","fields":[{"name":"address","box":[0,0,1,0.5]}]}]}
        """;
}
