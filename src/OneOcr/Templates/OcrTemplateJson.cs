using System.Text;
using System.Text.Json;

namespace OneOcr;

/// <summary>
/// Reads and writes <c>oneocr.template</c> version 1 documents (<c>docs/spec/template-v1.md</c>). The reader treats its input as untrusted:
/// size, depth and counts are checked against <see cref="OcrLimits"/> before anything is built, and every failure is an
/// <see cref="OcrFormatException"/> or <see cref="OcrLimitException"/>.
/// </summary>
internal static class OcrTemplateJson
{
    public const string Format = "oneocr.template";
    public const int Version = 1;

    public static OcrTemplateSet Read(ReadOnlySpan<byte> json, OcrLimits limits)
    {
        if (json.Length > limits.MaxTemplateJsonBytes)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxTemplateJsonBytes), limits.MaxTemplateJsonBytes, json.Length);
        }

        if (json.StartsWith("\uFEFF"u8))
        {
            throw new OcrFormatException("The document starts with a byte order mark.");
        }

        // JsonDocument leaves the bytes of a string unchecked until it is read, and then fails with a plain InvalidOperationException.
        if (!System.Text.Unicode.Utf8.IsValid(json))
        {
            throw new OcrFormatException("The document is not valid UTF-8.");
        }

        JsonEscapes.RejectLoneSurrogates(json, "The document");
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(
                json.ToArray(),
                new JsonDocumentOptions { MaxDepth = Math.Min(limits.MaxJsonDepth, 8), AllowTrailingCommas = false, CommentHandling = JsonCommentHandling.Disallow, AllowDuplicateProperties = false });
        }
        catch (JsonException ex)
        {
            throw new OcrFormatException("The document is not valid JSON: " + ex.Message, ex);
        }

        using (doc)
        {
            try
            {
                return ReadRoot(doc.RootElement, limits);
            }
            catch (ArgumentException ex)
            {
                // The model types validate their own members; their complaint is a format error here, with the offending value in the message.
                throw new OcrFormatException("The template document is not valid: " + ex.Message, ex);
            }
        }
    }

    private static OcrTemplateSet ReadRoot(JsonElement root, OcrLimits limits)
    {
        Object(root, "$");
        if (Str(Req(root, "format", "$"), "$.format", limits) != Format)
        {
            throw new OcrFormatException($"$.format must be \"{Format}\".");
        }

        if (Req(root, "version", "$") is not { ValueKind: JsonValueKind.Number } v || !v.TryGetInt32(out int version) || version != Version)
        {
            throw new OcrFormatException($"$.version must be {Version}.");
        }

        double minScore = OcrTemplateSet.DefaultMinScore;
        if (root.TryGetProperty("minScore", out JsonElement ms))
        {
            minScore = Num(ms, "$.minScore");
            if (!(minScore > 0 && minScore <= 1))
            {
                throw new OcrFormatException("$.minScore must be above 0 and at most 1.");
            }
        }

        JsonElement list = Req(root, "templates", "$");
        Array(list, "$.templates");
        Count(list.GetArrayLength(), limits.MaxTemplatesPerSet, nameof(OcrLimits.MaxTemplatesPerSet));
        var templates = new List<OcrTemplate>(list.GetArrayLength());
        int i = 0;
        foreach (JsonElement t in list.EnumerateArray())
        {
            templates.Add(ReadTemplate(t, $"$.templates[{i++}]", limits));
        }

        return new OcrTemplateSet(templates, minScore);
    }

    private static OcrTemplate ReadTemplate(JsonElement e, string path, OcrLimits limits)
    {
        Object(e, path);
        string type = Str(Req(e, "type", path), path + ".type", limits);
        string name = Str(Req(e, "name", path), path + ".name", limits);
        double? aspect = null;
        if (e.TryGetProperty("aspectRatio", out JsonElement ar))
        {
            aspect = Num(ar, path + ".aspectRatio");
        }

        double tolerance = 0.1;
        if (e.TryGetProperty("aspectTolerance", out JsonElement at))
        {
            tolerance = Num(at, path + ".aspectTolerance");
        }

        var anchors = new List<OcrTemplateAnchor>();
        if (e.TryGetProperty("anchors", out JsonElement al))
        {
            Array(al, path + ".anchors");
            Count(al.GetArrayLength(), limits.MaxTemplateAnchors, nameof(OcrLimits.MaxTemplateAnchors));
            int i = 0;
            foreach (JsonElement a in al.EnumerateArray())
            {
                anchors.Add(ReadAnchor(a, $"{path}.anchors[{i++}]", limits));
            }
        }

        JsonElement fl = Req(e, "fields", path);
        Array(fl, path + ".fields");
        Count(fl.GetArrayLength(), limits.MaxTemplateFields, nameof(OcrLimits.MaxTemplateFields));
        var fields = new List<OcrTemplateField>(fl.GetArrayLength());
        int k = 0;
        foreach (JsonElement f in fl.EnumerateArray())
        {
            fields.Add(ReadField(f, $"{path}.fields[{k++}]", limits));
        }

        return new OcrTemplate(type, name, fields, anchors, aspect, tolerance);
    }

    private static OcrTemplateAnchor ReadAnchor(JsonElement e, string path, OcrLimits limits)
    {
        Object(e, path);
        string text = Str(Req(e, "text", path), path + ".text", limits);
        OcrBox? box = e.TryGetProperty("box", out JsonElement b) ? Box(b, path + ".box") : null;
        double weight = e.TryGetProperty("weight", out JsonElement w) ? Num(w, path + ".weight") : 1;
        if (!(weight > 0))
        {
            throw new OcrFormatException(path + ".weight must be positive.");
        }

        return new OcrTemplateAnchor(text, box) { Weight = weight };
    }

    private static OcrTemplateField ReadField(JsonElement e, string path, OcrLimits limits)
    {
        Object(e, path);
        string name = Str(Req(e, "name", path), path + ".name", limits);
        OcrBox box = Box(Req(e, "box", path), path + ".box");
        bool single = false;
        if (e.TryGetProperty("singleLine", out JsonElement s))
        {
            single = s.ValueKind is JsonValueKind.True or JsonValueKind.False ? s.GetBoolean() : throw new OcrFormatException(path + ".singleLine must be true or false.");
        }

        bool? displays = null;
        if (e.TryGetProperty("readDisplays", out JsonElement d))
        {
            displays = d.ValueKind is JsonValueKind.True or JsonValueKind.False ? d.GetBoolean() : throw new OcrFormatException(path + ".readDisplays must be true or false.");
        }

        double margin = 0.5;
        if (e.TryGetProperty("margin", out JsonElement m))
        {
            margin = Num(m, path + ".margin");
            if (!(margin >= 0 && margin <= 4))
            {
                throw new OcrFormatException(path + ".margin must be between 0 and 4.");
            }
        }

        List<string>? languages = null;
        if (e.TryGetProperty("languages", out JsonElement l))
        {
            Array(l, path + ".languages");
            Count(l.GetArrayLength(), 64, "languages");
            languages = [];
            int i = 0;
            foreach (JsonElement tag in l.EnumerateArray())
            {
                string text = Str(tag, $"{path}.languages[{i++}]", limits);
                if (ScriptsOf(text) is false)
                {
                    throw new OcrFormatException($"{path}.languages[{i - 1}] is not a well-formed language tag.");
                }

                languages.Add(text);
            }
        }

        return new OcrTemplateField(name, box) { SingleLine = single, ReadDisplays = displays, Languages = languages, Margin = margin };
    }

    private static bool ScriptsOf(string tag) => OneOcr.Scripts.ScriptCodes.ForLanguage(tag) is not null;

    private static OcrBox Box(JsonElement e, string path)
    {
        Array(e, path);
        if (e.GetArrayLength() != 4)
        {
            throw new OcrFormatException(path + " must be [left, top, right, bottom].");
        }

        double[] v = new double[4];
        int i = 0;
        foreach (JsonElement n in e.EnumerateArray())
        {
            v[i] = Num(n, $"{path}[{i}]");
            i++;
        }

        return new OcrBox(v[0], v[1], v[2], v[3]);
    }

    private static void Count(long actual, long limit, string name)
    {
        if (actual > limit)
        {
            throw new OcrLimitException(name, limit, actual);
        }
    }

    private static JsonElement Req(JsonElement e, string name, string path) =>
        e.TryGetProperty(name, out JsonElement v) ? v : throw new OcrFormatException($"{path}.{name} is missing.");

    private static void Object(JsonElement e, string path)
    {
        if (e.ValueKind != JsonValueKind.Object)
        {
            throw new OcrFormatException(path + " must be an object.");
        }
    }

    private static void Array(JsonElement e, string path)
    {
        if (e.ValueKind != JsonValueKind.Array)
        {
            throw new OcrFormatException(path + " must be an array.");
        }
    }

    private static string Str(JsonElement e, string path, OcrLimits limits)
    {
        if (e.ValueKind != JsonValueKind.String)
        {
            throw new OcrFormatException(path + " must be a string.");
        }

        string s = e.GetString()!;
        Count(s.Length, limits.MaxTemplateTextLength, nameof(OcrLimits.MaxTemplateTextLength));
        return s;
    }

    private static double Num(JsonElement e, string path)
    {
        if (e.ValueKind != JsonValueKind.Number || !e.TryGetDouble(out double v) || !double.IsFinite(v))
        {
            throw new OcrFormatException(path + " must be a finite number.");
        }

        return v;
    }

    // ---- writing ------------------------------------------------------------------------------------------------------------

    public static string Write(OcrTemplateSet set, bool indented)
    {
        using var stream = new MemoryStream();
        using (var w = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = indented, SkipValidation = false }))
        {
            w.WriteStartObject();
            w.WriteString("format", Format);
            w.WriteNumber("version", Version);
            w.WriteNumber("minScore", set.MinScore);
            w.WriteStartArray("templates");
            foreach (OcrTemplate t in set.Templates)
            {
                w.WriteStartObject();
                w.WriteString("type", t.DocumentType);
                w.WriteString("name", t.Name);
                if (t.AspectRatio is { } ar)
                {
                    w.WriteNumber("aspectRatio", ar);
                }

                w.WriteNumber("aspectTolerance", t.AspectTolerance);
                if (t.Anchors.Count > 0)
                {
                    w.WriteStartArray("anchors");
                    foreach (OcrTemplateAnchor a in t.Anchors)
                    {
                        w.WriteStartObject();
                        w.WriteString("text", a.Text);
                        if (a.Box is { } b)
                        {
                            WriteBox(w, "box", b);
                        }

                        if (a.Weight != 1)
                        {
                            w.WriteNumber("weight", a.Weight);
                        }

                        w.WriteEndObject();
                    }

                    w.WriteEndArray();
                }

                w.WriteStartArray("fields");
                foreach (OcrTemplateField f in t.Fields)
                {
                    w.WriteStartObject();
                    w.WriteString("name", f.Name);
                    WriteBox(w, "box", f.Box);
                    if (f.SingleLine)
                    {
                        w.WriteBoolean("singleLine", true);
                    }

                    if (f.Margin != 0.5)
                    {
                        w.WriteNumber("margin", f.Margin);
                    }

                    if (f.ReadDisplays is { } rd)
                    {
                        w.WriteBoolean("readDisplays", rd);
                    }

                    if (f.Languages is { } langs)
                    {
                        w.WriteStartArray("languages");
                        foreach (string l in langs)
                        {
                            w.WriteStringValue(l);
                        }

                        w.WriteEndArray();
                    }

                    w.WriteEndObject();
                }

                w.WriteEndArray();
                w.WriteEndObject();
            }

            w.WriteEndArray();
            w.WriteEndObject();
        }

        return Encoding.UTF8.GetString(stream.ToArray());
    }

    private static void WriteBox(Utf8JsonWriter w, string name, OcrBox b)
    {
        w.WriteStartArray(name);
        w.WriteNumberValue(b.Left);
        w.WriteNumberValue(b.Top);
        w.WriteNumberValue(b.Right);
        w.WriteNumberValue(b.Bottom);
        w.WriteEndArray();
    }
}
