using OneOcr.Model;
using OneOcr.Rectify;

namespace OneOcr;

/// <summary>
/// A trained model that finds the outline of a card, receipt or sheet in a photo (architecture <c>docoutline-v1</c>, see docs/spec/document-outline-v1.md).
/// Load one from a model file and pass it in <see cref="OcrDocumentFindOptions.Model"/>. Immutable; one instance can be shared by any number of threads, and it
/// gives the same outline on every kernel path and at every degree of parallelism.
/// </summary>
public sealed class OcrDocumentOutlineModel
{
    private OcrDocumentOutlineModel(OutlineEngine engine, string name, string version)
    {
        Engine = engine;
        Name = name;
        Version = version;
    }

    internal OutlineEngine Engine { get; }

    /// <summary>The model's name as the file gives it.</summary>
    public string Name { get; }

    /// <summary>The model's version as the file gives it.</summary>
    public string Version { get; }

    /// <summary>Loads a model file.</summary>
    /// <param name="path">The model container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null.</exception>
    /// <exception cref="OcrModelException">The file is malformed or is not an outline model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentOutlineModel Load(string path, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(path);
        return FromContainer(ModelContainer.Load(path, limits), limits);
    }

    /// <summary>Loads a model from a stream.</summary>
    /// <param name="model">A stream positioned at the start of the container.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> is null.</exception>
    /// <exception cref="OcrModelException">The data is malformed or is not an outline model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentOutlineModel Load(Stream model, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        return FromContainer(ModelContainer.Load(model, limits), limits);
    }

    /// <summary>Builds the model from a parsed container.</summary>
    /// <param name="container">The container; its architecture must be <c>docoutline-v1</c>.</param>
    /// <param name="limits">Bounds to enforce; <see cref="OcrLimits.Default"/> when null.</param>
    /// <returns>The model.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="container"/> is null.</exception>
    /// <exception cref="OcrModelException">The container is not a valid outline model.</exception>
    /// <exception cref="OcrLimitException">The model exceeds the limits.</exception>
    public static OcrDocumentOutlineModel FromContainer(ModelContainer container, OcrLimits? limits = null)
    {
        ArgumentNullException.ThrowIfNull(container);
        limits ??= OcrLimits.Default;
        var engine = new OutlineEngine(OutlineModel.FromContainer(container, limits), limits);
        return new OcrDocumentOutlineModel(engine, container.Name, container.Version);
    }
}
