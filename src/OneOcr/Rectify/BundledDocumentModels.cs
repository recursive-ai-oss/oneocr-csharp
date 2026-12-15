using OneOcr.Model;
using OneOcr.Models;

namespace OneOcr.Rectify;

/// <summary>
/// The outline models and the candidate ranker that ship in the models package. They are optional: a build of the package that carries none (or not the whole set, since the
/// ranker's model slots go with the models it was trained with) leaves the document search as the classical one. A file that does not match its pin is an error.
/// </summary>
internal static class BundledDocumentModels
{
    internal sealed record Set(OcrDocumentRanker Ranker, IReadOnlyList<OcrDocumentOutlineModel> Outlines);

    private static readonly Lazy<Set?> s_set = new(Load);

    /// <summary>The bundled set, loaded on first use and shared afterwards; null when the package carries none.</summary>
    /// <exception cref="OcrModelException">An embedded file does not match its pin or is not a valid model.</exception>
    internal static Set? Get() => s_set.Value;

    private static Set? Load()
    {
        BundledModel? rankerPin = BundledModels.DocumentRanker;
        IReadOnlyList<BundledModel> outlinePins = BundledModels.DocumentOutlineModels;
        if (rankerPin is null || outlinePins.Count == 0 || !BundledModels.IsEmbedded(rankerPin) || outlinePins.Any(p => !BundledModels.IsEmbedded(p)))
        {
            return null;
        }

        var outlines = new List<OcrDocumentOutlineModel>(outlinePins.Count);
        foreach (BundledModel pin in outlinePins)
        {
            outlines.Add(OcrDocumentOutlineModel.FromContainer(ModelContainer.Parse(Read(pin), null)));
        }

        return new Set(OcrDocumentRanker.FromContainer(ModelContainer.Parse(Read(rankerPin), null)), outlines);
    }

    private static byte[] Read(BundledModel pin) =>
        BundledModels.TryReadModel(pin, out byte[] data, out string? problem) ? data : throw new OcrModelException(problem!);
}
