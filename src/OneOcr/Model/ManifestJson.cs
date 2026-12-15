using System.Text.Json;
using System.Text.Json.Serialization;

namespace OneOcr.Model;

// Wire shapes of the container manifest (docs/spec/model-container-v1.md). Members the spec does not name are skipped,
// including the free-form "provenance" record.

internal sealed class ManifestDto
{
    public required string Architecture { get; init; }
    public required string Name { get; init; }
    public required string Version { get; init; }
    public required string License { get; init; }
    public required InputDto Input { get; init; }
    public required List<string> Charset { get; init; }
    public required JsonElement Config { get; init; }
    public required List<TensorDto> Tensors { get; init; }

    // Optional: the ISO 15924 codes of the scripts the recognizer reads; absent means Latn, Grek and Cyrl.
    public List<string>? Scripts { get; init; }

    // Read only from version 1 files; held raw so that a version 0 file never trips over it.
    public JsonElement? Calibration { get; init; }

    // Optional, version 1 only: the curve for the confidence a page reports, when it differs from the one the pipeline decides with.
    [JsonPropertyName("report_calibration")]
    public JsonElement? ReportCalibration { get; init; }
}

// The image members are required for every architecture that reads pixels and absent for the word-based extraction model, whose
// input block names its featurization limits instead (kind, max_words, max_chars, bins, features). The container checks which
// set applies to the architecture.
internal sealed class InputDto
{
    public int? Height { get; init; }
    public int? Channels { get; init; }
    public float? Mean { get; init; }
    public float? Std { get; init; }
    public bool? Invert { get; init; }

    /// <summary>The input planes of an outline model ("rgb", then optionally "pale" and "hough").</summary>
    public List<string>? Planes { get; init; }

    /// <summary>Version of the input-plane contract.</summary>
    public int? Contract { get; init; }

    public string? Kind { get; init; }

    [JsonPropertyName("max_words")]
    public int? MaxWords { get; init; }

    [JsonPropertyName("max_chars")]
    public int? MaxChars { get; init; }

    public int? Bins { get; init; }
    public int? Features { get; init; }
}

internal sealed class TensorDto
{
    public required string Name { get; init; }
    public required string Dtype { get; init; }
    public required List<long> Shape { get; init; }
    public required long Offset { get; init; }
    public required long Length { get; init; }
}

internal sealed class CrnnConfigDto
{
    public required List<ConvDto> Conv { get; init; }
    public required LstmDto Lstm { get; init; }
    public required int Classes { get; init; }
}

internal sealed class ScriptIdConfigDto
{
    public required List<ConvDto> Conv { get; init; }
    public required int Classes { get; init; }
    public required List<ScriptLabelDto> Labels { get; init; }
    public double Temperature { get; init; } = 1.0;
}

internal sealed class ScriptLabelDto
{
    public required string Name { get; init; }
    public required string Script { get; init; }
}

internal sealed class ConvDto
{
    public required int Out { get; init; }
    public required List<int> Kernel { get; init; }
    public required List<int> Padding { get; init; }
    public List<int>? Pool { get; init; }
}

internal sealed class LstmDto
{
    public required int Hidden { get; init; }
    public required int Layers { get; init; }
}

internal sealed class DbNetConfigDto
{
    public required string Arch { get; init; }
    public required int Stem { get; init; }
    public required List<int> Widths { get; init; }
    public required List<int> Depths { get; init; }
    public required int Fpn { get; init; }
    public required int Text { get; init; }
    public required int Layout { get; init; }

    [JsonPropertyName("layout_blocks")]
    public required int LayoutBlocks { get; init; }

    public required int Classes { get; init; }

    /// <summary>Blocks of the stride-16 layout context branch (<c>dbnet-lite-v1</c>); absent or 0 means none.</summary>
    [JsonPropertyName("layout16_blocks")]
    public int? Layout16Blocks { get; init; }

    /// <summary>Width of the stride-16 branch; required when <c>layout16_blocks</c> is above 0.</summary>
    public int? Layout16 { get; init; }

    /// <summary>Whether the orientation head reads the channel means of stages 2 and 3 (<c>dbnet-lite-v1</c>); absent means false.</summary>
    public bool? Orient16 { get; init; }

    [JsonPropertyName("layout_classes")]
    public required List<string> LayoutClasses { get; init; }

    /// <summary>Names of the layout classes the model was trained on; absent means every class except form_field and checkbox.</summary>
    [JsonPropertyName("layout_trained")]
    public List<string>? LayoutTrained { get; init; }

    /// <summary>Post-processing thresholds and expansions; absent members keep the defaults.</summary>
    public PostprocessDto? Postprocess { get; init; }
}

internal sealed class OutlineConfigDto
{
    public required int Canvas { get; init; }
    public required int Margin { get; init; }
    public required int Stem { get; init; }
    public required List<int> Widths { get; init; }
    public required List<int> Depths { get; init; }
    public required int Fpn { get; init; }
    public required int Head { get; init; }
    public OutlinePostprocessDto? Postprocess { get; init; }

    /// <summary>Blocks of the trunk (1 when absent): the first maps the FPN width to the head width, the others keep it.</summary>
    [JsonPropertyName("trunk_depth")]
    public int? TrunkDepth { get; init; }

    /// <summary>"linear" (absent): one linear layer on the stage-3 mean; "mlp": a hidden layer on pooled features.</summary>
    public string? Presence { get; init; }

    [JsonPropertyName("pres_hidden")]
    public int? PresHidden { get; init; }
}

internal sealed class VerifyConfigDto
{
    public required List<ConvDto> Conv { get; init; }
    public required int Classes { get; init; }

    [JsonPropertyName("aspect_channel")]
    public bool AspectChannel { get; init; }

    public double Temperature { get; init; } = 1.0;
    public VerifyPostprocessDto? Postprocess { get; init; }
}

internal sealed class RankConfigDto
{
    public required List<ConvDto> Conv { get; init; }

    [JsonPropertyName("strip_conv")]
    public List<ConvDto>? StripConv { get; init; }

    [JsonPropertyName("use_strips")]
    public bool UseStrips { get; init; }

    [JsonPropertyName("use_crops")]
    public bool UseCrops { get; init; } = true;

    [JsonPropertyName("col_pool")]
    public string? ColPool { get; init; }

    [JsonPropertyName("side_pool")]
    public string? SidePool { get; init; }

    public required int Hidden { get; init; }
    public required int Classes { get; init; }

    [JsonPropertyName("n_features")]
    public required int NFeatures { get; init; }

    public double Temperature { get; init; } = 1.0;
    public List<string>? Sources { get; init; }

    [JsonPropertyName("source_feature")]
    public List<int>? SourceFeature { get; init; }

    public RankCandidatesDto? Candidates { get; init; }
    public VerifyPostprocessDto? Postprocess { get; init; }
}

internal sealed class RankCandidatesDto
{
    public int Max { get; init; }

    [JsonPropertyName("pale_keep")]
    public int PaleKeep { get; init; }

    [JsonPropertyName("pale_last")]
    public bool PaleLast { get; init; }
}

internal sealed class VerifyPostprocessDto
{
    public double? Threshold { get; init; }
    public Dictionary<string, double>? Thresholds { get; init; }
}

internal sealed class OutlinePostprocessDto
{
    [JsonPropertyName("seg_threshold")]
    public double? SegThreshold { get; init; }

    [JsonPropertyName("corner_threshold")]
    public double? CornerThreshold { get; init; }

    [JsonPropertyName("present_threshold")]
    public double? PresentThreshold { get; init; }

    [JsonPropertyName("min_area")]
    public double? MinArea { get; init; }

    [JsonPropertyName("gate")]
    public double? Gate { get; init; }
}

internal sealed class PostprocessDto
{
    [JsonPropertyName("text_threshold")]
    public double? TextThreshold { get; init; }

    [JsonPropertyName("text_expand")]
    public double? TextExpand { get; init; }

    [JsonPropertyName("layout_threshold")]
    public double? LayoutThreshold { get; init; }

    [JsonPropertyName("layout_expand")]
    public double? LayoutExpand { get; init; }

    /// <summary>Page noise above which the page-conditional text threshold may apply; the rule needs all three <c>rule_*</c> members.</summary>
    [JsonPropertyName("rule_sigma_min")]
    public double? RuleSigmaMin { get; init; }

    /// <summary>Speck density per megapixel below which the page-conditional text threshold applies.</summary>
    [JsonPropertyName("rule_junk_max")]
    public double? RuleJunkMax { get; init; }

    /// <summary>Text threshold used on pages the rule selects.</summary>
    [JsonPropertyName("rule_text_threshold")]
    public double? RuleTextThreshold { get; init; }

    /// <summary>Probability above which a cell is on in the faint-text second pass; the recovery needs all five <c>faint_*</c> members.</summary>
    [JsonPropertyName("faint_text_threshold")]
    public double? FaintTextThreshold { get; init; }

    /// <summary>Largest median gray value (0 to 255) of a candidate's box that still counts as a dark background.</summary>
    [JsonPropertyName("faint_bg_max")]
    public int? FaintBackgroundMax { get; init; }

    /// <summary>Fewest text-map cells of a recovered line.</summary>
    [JsonPropertyName("faint_min_cells")]
    public int? FaintMinCells { get; init; }

    /// <summary>Smallest width over height of a recovered line's cell box.</summary>
    [JsonPropertyName("faint_min_aspect")]
    public double? FaintMinAspect { get; init; }

    /// <summary>Smallest word confidence kept from a recovered line.</summary>
    [JsonPropertyName("faint_min_confidence")]
    public double? FaintMinConfidence { get; init; }
}

internal sealed class DocExtractConfigDto
{
    public required int D { get; init; }
    public required int Layers { get; init; }
    public required int Heads { get; init; }
    public required int Ffn { get; init; }

    [JsonPropertyName("char_dim")]
    public required int CharDim { get; init; }

    [JsonPropertyName("char_conv")]
    public required int CharConv { get; init; }

    [JsonPropertyName("pair_hidden")]
    public required int PairHidden { get; init; }

    [JsonPropertyName("rel_dim")]
    public required int RelDim { get; init; }

    [JsonPropertyName("max_words")]
    public required int MaxWords { get; init; }

    public required int Classes { get; init; }
    public required int Tags { get; init; }
    public required int Roles { get; init; }

    [JsonPropertyName("doc_types")]
    public required int DocTypes { get; init; }

    [JsonPropertyName("classes_list")]
    public required List<string> ClassesList { get; init; }

    [JsonPropertyName("roles_list")]
    public required List<string> RolesList { get; init; }

    [JsonPropertyName("doc_types_list")]
    public required List<string> DocTypesList { get; init; }

    [JsonPropertyName("unk_char")]
    public required int UnkChar { get; init; }
}

[JsonSerializable(typeof(DocExtractConfigDto))]
[JsonSerializable(typeof(DbNetConfigDto))]
[JsonSerializable(typeof(PostprocessDto))]
[JsonSerializable(typeof(OutlineConfigDto))]
[JsonSerializable(typeof(VerifyConfigDto))]
[JsonSerializable(typeof(RankConfigDto))]
[JsonSerializable(typeof(RankCandidatesDto))]
[JsonSerializable(typeof(ManifestDto))]
[JsonSerializable(typeof(CrnnConfigDto))]
[JsonSerializable(typeof(ScriptIdConfigDto))]
[JsonSerializable(typeof(CalibrationDto))]
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, PropertyNameCaseInsensitive = false)]
internal sealed partial class ManifestJsonContext : JsonSerializerContext
{
}
