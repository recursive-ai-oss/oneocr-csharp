using OneOcr.Model;
using OneOcr.Models;

namespace OneOcr.Scripts;

/// <summary>The script identifier that ships in the models package, read once and shared (an identifier is immutable and thread-safe).</summary>
internal static class BundledIdentifier
{
    private static readonly Lazy<LineScriptIdentifier?> s_identifier = new(Read);

    /// <summary>An identifier a test puts in the bundled one's place for the calling thread; null in normal use.</summary>
    [ThreadStatic]
    internal static IScriptIdentifier? Substitute;

    private static readonly Lazy<LineScriptIdentifier?> s_display = new(ReadDisplay);

    /// <summary>
    /// The identifier of the display look, or null when this build carries none. It is a separate model from <see cref="Get"/>: the one that routes ordinary
    /// pages is never replaced by it, so a page that takes no display look is read as without displays.
    /// </summary>
    public static IScriptIdentifier? GetDisplay() => DisplaySubstitute ?? s_display.Value;

    /// <summary>A display identifier a test puts in place for the calling thread; null in normal use.</summary>
    [ThreadStatic]
    internal static IScriptIdentifier? DisplaySubstitute;

    private static LineScriptIdentifier? ReadDisplay()
    {
        if (!BundledModels.HasDisplayIdentifier)
        {
            return null;
        }

        if (!BundledModels.TryReadDisplayIdentifier(out byte[] data, out string? problem))
        {
            throw new OcrModelException(problem!);
        }

        return LineScriptIdentifier.FromContainer(ModelContainer.Parse(data));
    }

    /// <summary>The bundled identifier, or null when this build of the models package carries none.</summary>
    public static IScriptIdentifier? Get() => Substitute ?? s_identifier.Value;

    private static LineScriptIdentifier? Read()
    {
        if (!BundledModels.HasScriptIdentifier)
        {
            return null;
        }

        if (!BundledModels.TryReadScriptIdentifier(out byte[] data, out string? problem))
        {
            throw new OcrModelException(problem!);
        }

        return LineScriptIdentifier.FromContainer(ModelContainer.Parse(data));
    }
}
