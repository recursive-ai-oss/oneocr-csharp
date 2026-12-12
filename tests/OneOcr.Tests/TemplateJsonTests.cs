using System.Text;

namespace OneOcr.Tests;

/// <summary>The <c>oneocr.template</c> reader: valid documents round-trip, invalid ones fail with the typed exceptions, and limits come first.</summary>
public class TemplateJsonTests
{
    internal const string Sample = """
        {
          "format": "oneocr.template", "version": 1, "minScore": 0.7,
          "templates": [
            {
              "type": "id-card", "name": "front-a", "aspectRatio": 1.586, "aspectTolerance": 0.08,
              "anchors": [ { "text": "IDENTITY CARD", "box": [0.3, 0.05, 0.7, 0.12], "weight": 2 }, { "text": "Surname" } ],
              "fields": [
                { "name": "surname", "box": [0.1, 0.2, 0.6, 0.3], "singleLine": true },
                { "name": "number", "box": [0.1, 0.5, 0.5, 0.6], "readDisplays": false, "languages": ["en", "de"] }
              ]
            },
            { "type": "id-card", "name": "back-a", "fields": [ { "name": "address", "box": [0, 0, 1, 0.5] } ] }
          ]
        }
        """;

    [Fact]
    public void ADocumentReadsAndWritesBackToTheSameSet()
    {
        OcrTemplateSet set = OcrTemplateSet.Parse(Sample);
        Assert.Equal(0.7, set.MinScore);
        Assert.Equal(2, set.Templates.Count);
        OcrTemplate front = set.Templates[0];
        Assert.Equal(("id-card", "front-a", 1.586, 0.08), (front.DocumentType, front.Name, front.AspectRatio, front.AspectTolerance));
        Assert.Equal(2, front.Anchors[0].Weight);
        Assert.Null(front.Anchors[1].Box);
        Assert.True(front.Fields[0].SingleLine);
        Assert.Equal(["en", "de"], front.Fields[1].Languages);
        Assert.Equal(2, set.OfType("id-card").Count);

        string again = set.ToJson();
        Assert.Equal(again, OcrTemplateSet.Parse(again).ToJson());
        Assert.Equal(set.ToJson(false), OcrTemplateSet.Parse(Encoding.UTF8.GetBytes(set.ToJson(false))).ToJson(false));
    }

    [Theory]
    [InlineData("""{"format":"other","version":1,"templates":[]}""")]
    [InlineData("""{"format":"oneocr.template","version":2,"templates":[]}""")]
    [InlineData("""{"format":"oneocr.template","version":1}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":{}}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"minScore":0,"templates":[]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1.5,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0.5,0,0.2,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1,1]},{"name":"a","box":[0,0,1,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","anchors":[{"text":"..."}],"fields":[{"name":"a","box":[0,0,1,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","aspectRatio":-1,"fields":[{"name":"a","box":[0,0,1,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1,1],"languages":["not a tag"]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1,1]}]},{"type":"t","name":"n","fields":[{"name":"a","box":[0,0,1,1]}]}]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"version":1,"templates":[]}""")]
    [InlineData("""{"format":"oneocr.template","version":1,"templates":[],}""")]
    [InlineData("{\"format\":\"oneocr.template\",\"version\":1,\"templates\":[{\"type\":\"\\ud800\",\"name\":\"n\",\"fields\":[]}]}")]
    [InlineData("")]
    [InlineData("[]")]
    public void InvalidDocumentsAreFormatErrors(string json) => Assert.Throws<OcrFormatException>(() => OcrTemplateSet.Parse(json));

    [Fact]
    public void BytesThatAreNotUtf8OrStartWithAByteOrderMarkAreFormatErrors()
    {
        Assert.Throws<OcrFormatException>(() => OcrTemplateSet.Parse([0xFF, 0xFE, 0x7B]));
        Assert.Throws<OcrFormatException>(() => OcrTemplateSet.Parse([.. "\uFEFF"u8, .. Encoding.UTF8.GetBytes(Sample)]));
    }

    [Fact]
    public void LimitsAreCheckedBeforeAnythingIsBuilt()
    {
        var tight = new OcrLimits { MaxTemplateJsonBytes = 100 };
        Assert.Equal(nameof(OcrLimits.MaxTemplateJsonBytes), Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(Sample, tight)).LimitName);
        Assert.Equal(nameof(OcrLimits.MaxTemplatesPerSet), Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(Sample, new OcrLimits { MaxTemplatesPerSet = 1 })).LimitName);
        Assert.Equal(nameof(OcrLimits.MaxTemplateFields), Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(Sample, new OcrLimits { MaxTemplateFields = 1 })).LimitName);
        Assert.Equal(nameof(OcrLimits.MaxTemplateAnchors), Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(Sample, new OcrLimits { MaxTemplateAnchors = 1 })).LimitName);
        Assert.Equal(nameof(OcrLimits.MaxTemplateTextLength), Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(Sample, new OcrLimits { MaxTemplateTextLength = 5 })).LimitName);
        // Deep nesting is refused by the parser's depth bound, not by recursion in the reader.
        string deep = string.Concat(Enumerable.Repeat("[", 5000)) + string.Concat(Enumerable.Repeat("]", 5000));
        Assert.Throws<OcrFormatException>(() => OcrTemplateSet.Parse(deep));
        // A count that would allocate a great deal is a limit error even when the array is huge but the limit small.
        string many = "{\"format\":\"oneocr.template\",\"version\":1,\"templates\":[" + string.Join(',', Enumerable.Repeat("{}", 300)) + "]}";
        Assert.Throws<OcrLimitException>(() => OcrTemplateSet.Parse(many));
    }

    private const string Junk = "{}[]\",:0123456789-.";

    [Fact]
    public void DamagedCopiesOfAValidDocumentOnlyEverFailWithTheTypedExceptions()
    {
        byte[] good = Encoding.UTF8.GetBytes(Sample);
        var rng = new Random(11);
        for (int i = 0; i < 2000; i++)
        {
            byte[] bad = [.. good];
            switch (i % 3)
            {
                case 0:
                    bad = bad[..rng.Next(bad.Length)];
                    break;
                case 1:
                    bad[rng.Next(bad.Length)] = (byte)rng.Next(256);
                    break;
                default:
                    bad[rng.Next(bad.Length)] ^= (byte)(1 << rng.Next(8));
                    bad[rng.Next(bad.Length)] = (byte)Junk[rng.Next(Junk.Length)];
                    break;
            }

            try
            {
                OcrTemplateSet.Parse(bad);
            }
            catch (OcrFormatException)
            {
            }
            catch (OcrLimitException)
            {
            }
        }
    }

    [Fact]
    public void ATemplateSetChecksItsOwnShape()
    {
        var field = new OcrTemplateField("a", new OcrBox(0, 0, 1, 1));
        var one = new OcrTemplate("t", "n", [field]);
        Assert.Throws<ArgumentException>(() => new OcrTemplateSet([one, new OcrTemplate("t", "n", [field])]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new OcrTemplateSet([one], 0));
        Assert.Throws<ArgumentException>(() => new OcrTemplate("t", "n", []));
        Assert.Throws<ArgumentException>(() => new OcrTemplateField("", new OcrBox(0, 0, 1, 1)));
        Assert.Throws<ArgumentException>(() => new OcrTemplateAnchor("   "));
    }
}
