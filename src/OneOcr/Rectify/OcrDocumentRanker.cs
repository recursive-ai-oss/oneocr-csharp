using OneOcr.Model;
using OneOcr.Rectify;

namespace OneOcr;

/// <summary>
/// A trained model that ranks the candidate outlines of a picture (architecture <c>docrank-v1</c>, docs/spec/document-ranker-v1.md): for each candidate the finder proposes it reads two straightened
/// gray crops, four strips of the picture along the candidate's sides and a few numbers about the candidate and how far the picture's other candidates agree with it, and says how likely
/// the candidate is the document. Load one from a model file and pass it in <see cref="OcrDocumentFindOptions.Ranker"/>; it is an alternative to <see cref="OcrDocumentVerifier"/>.
/// Immutable; one instance can be shared by any number of threads, and it gives the same probability on every kernel path and at every degree of parallelism.
/// </summary>
public sealed class OcrDocumentRanker
{
    private OcrDocumentRanker(RankerEngine engine, string name, string version)
    {
        Engine = engine;
        Name = name;
        Version = version;
    }

    internal RankerEngine Engine { get; }

    /// <summary>The model's name as the file gives it.</summary>
    public string Name { get; }

    /// <summary>The model's version as the file gives it.</summary>
    public string Version { get; }

    /// <summary>The probability at or above which the best candidate counts as the document, as the file sets it (about 2% of pictures without a document are answered on the data it was picked on).</summary>
    public double Threshold => Engine.Threshold;

    /// <summary>The stricter operating point the file offers (about 1% of such pictures answered), or null when it has none.</summary>
    public double? StrictThreshold => Engine.StrictThreshold;

    /// <summary>Loads a model file.</summary>
    /// <param name="path">The model container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null.</exception>
    /// <exception cref="OcrModelException">The file is malformed or is not a candidate ranker.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentRanker Load(string path, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(path);
        return FromContainer(ModelContainer.Load(path, limits), limits);
    }

    /// <summary>Loads a model from a stream.</summary>
    /// <param name="model">A stream positioned at the start of the container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> is null.</exception>
    /// <exception cref="OcrModelException">The data is malformed or is not a candidate ranker.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentRanker Load(Stream model, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        return FromContainer(ModelContainer.Load(model, limits), limits);
    }

    /// <summary>Builds the model from a parsed container.</summary>
    /// <param name="container">The container; its architecture must be <c>docrank-v1</c>.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="container"/> is null.</exception>
    /// <exception cref="OcrModelException">The container is not a valid candidate ranker.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentRanker FromContainer(ModelContainer container, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(container);
        limits ??= OcrLimits.Default;
        return new OcrDocumentRanker(RankerEngine.FromContainer(container, limits), container.Name, container.Version);
    }
}
