using System.Security.Cryptography;
using OneOcr.Model;

namespace OneOcr.Scripts;

/// <summary>
/// Finds the recognizers of scripts beyond Latin, Greek and Cyrillic that model packages installed next to the application. A family
/// package puts its files in <c>oneocr-models/</c> beside the program (a <c>.onm</c> container and a <c>.sha256</c> file holding its
/// hash); nothing is loaded by name or by reflection, so a trimmed or NativeAOT program finds them the same way as any other.
/// </summary>
internal static class InstalledFamilies
{
    /// <summary>The directory, below the application's base directory, the family packages install into.</summary>
    internal const string DirectoryName = "oneocr-models";

    /// <summary>Largest hash file read; a hash is 64 hex digits.</summary>
    private const int MaxHashFileBytes = 256;

    /// <summary>The recognizers found in <paramref name="directory"/>, by file name; none when it does not exist.</summary>
    /// <exception cref="OcrModelException">A file does not match its hash file, has none, or is not a valid recognizer.</exception>
    /// <exception cref="OcrLimitException">A file exceeds <paramref name="limits"/>.</exception>
    public static List<ModelContainer> Read(string? directory, OcrLimits limits)
    {
        var found = new List<ModelContainer>();
        foreach ((ModelContainer container, _) in ReadLazy(directory, limits))
        {
            found.Add(container);
        }

        return found;
    }

    /// <summary>
    /// Like <see cref="Read"/>, with a function per file that reads the file again and checks it against the same hash: a model whose weights are
    /// only needed when a page uses it is validated now and read again then.
    /// </summary>
    public static List<(ModelContainer Container, Func<ModelContainer> Reload)> ReadLazy(string? directory, OcrLimits limits)
    {
        var found = new List<(ModelContainer, Func<ModelContainer>)>();
        directory ??= Path.Combine(AppContext.BaseDirectory, DirectoryName);
        if (!Directory.Exists(directory))
        {
            return found;
        }

        string[] files = Directory.GetFiles(directory, "*.onm");
        Array.Sort(files, StringComparer.Ordinal);
        foreach (string file in files)
        {
            string hashFile = file + ".sha256";
            if (!File.Exists(hashFile))
            {
                throw new OcrModelException($"The installed model '{Path.GetFileName(file)}' has no '{Path.GetFileName(hashFile)}' file next to it.");
            }

            if (new FileInfo(hashFile).Length > MaxHashFileBytes)
            {
                throw new OcrModelException($"'{Path.GetFileName(hashFile)}' is not a SHA-256 hash file.");
            }

            string expected = File.ReadAllText(hashFile).Trim().ToLowerInvariant();
            if (expected.Length != 64 || !expected.All(static c => c is (>= '0' and <= '9') or (>= 'a' and <= 'f')))
            {
                throw new OcrModelException($"'{Path.GetFileName(hashFile)}' is not a SHA-256 hash file.");
            }

            byte[] data = ReadLimited(file, limits);
            string actual = Convert.ToHexStringLower(SHA256.HashData(data));
            if (actual != expected)
            {
                throw new OcrModelException($"The installed model '{Path.GetFileName(file)}' hashes to {actual}, not the {expected} its package recorded.");
            }

            string path = file, name = Path.GetFileName(file);
            found.Add((ModelContainer.Parse(data, limits), () =>
            {
                byte[] again = ReadLimited(path, limits);
                string now = Convert.ToHexStringLower(SHA256.HashData(again));
                if (now != expected)
                {
                    throw new OcrModelException($"The installed model '{name}' changed after it was added: it hashes to {now}, not the {expected} its package recorded.");
                }

                return ModelContainer.Parse(again, limits);
            }));
        }

        return found;
    }

    private static byte[] ReadLimited(string file, OcrLimits limits)
    {
        long length = new FileInfo(file).Length;
        if (length > limits.MaxModelFileBytes)
        {
            throw new OcrLimitException(nameof(OcrLimits.MaxModelFileBytes), limits.MaxModelFileBytes, length);
        }

        return File.ReadAllBytes(file);
    }
}
