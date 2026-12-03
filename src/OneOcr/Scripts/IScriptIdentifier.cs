namespace OneOcr;

/// <summary>The script an <see cref="IScriptIdentifier"/> found in a line, and how sure it is.</summary>
/// <param name="Script">The ISO 15924 code of the script (<c>Latn</c>, <c>Arab</c>, <c>Hebr</c>, <c>Hani</c>, <c>Hira</c>, <c>Kana</c>, <c>Hang</c>, <c>Deva</c>, ...); null or empty when it cannot tell.</param>
/// <param name="Confidence">Probability in 0..1 that the answer is right. Answers under 0.5 are ignored.</param>
public readonly record struct ScriptGuess(string? Script, float Confidence);

/// <summary>
/// Tells which script a line image is in, so that the line goes to the recognizer that reads it. The engine asks once per line, before
/// it reads it. Without an identifier the engine reads a line with every installed recognizer the options allow and keeps the reading
/// the recognizers are most sure of (see <see cref="OcrEngine.WithScriptIdentifier"/>).
/// </summary>
/// <remarks>
/// Implementations must be thread-safe (lines are identified in parallel) and deterministic: the same pixels must give the same answer,
/// or the page's text will depend on the degree of parallelism.
/// </remarks>
public interface IScriptIdentifier
{
    /// <summary>Identifies the script of one line.</summary>
    /// <param name="gray">The line as 8-bit grayscale, row-major, <paramref name="height"/> rows of <paramref name="width"/> pixels, dark text on a light ground scaled to the Latin recognizer's input height. A vertical line is given turned a quarter turn counter-clockwise, so that its text runs left to right.</param>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="vertical">Whether the line was set vertically on the page.</param>
    /// <returns>The script, or a guess with no script when unknown.</returns>
    ScriptGuess Identify(ReadOnlySpan<byte> gray, int width, int height, bool vertical);
}
