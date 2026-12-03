using System.Text;
using OneOcr.Unicode;

namespace OneOcr.Scripts;

/// <summary>
/// Turns text as it is printed (left to right on the page) into logical order and back, with the Unicode Bidirectional Algorithm
/// (UAX #9). A recognizer reads the page left to right, so a right-to-left line comes out in visual order, with its numbers and Latin
/// words reading the usual way; the page model keeps logical order.
/// </summary>
/// <remarks>
/// Reordering a string that is already in visual order, with the same levels the algorithm would give the logical string, gives the
/// logical string back: the reversals of rule L2 undo themselves when the runs they act on are the same. The levels are worked out from
/// the characters' classes, which do not depend on their order, except for a few weak-type rules that look at neighbours; those give the
/// same levels for the numbers, separators and brackets that appear in running text (digit groups, <c>1,234</c>, <c>(…)</c>), which is
/// what the tests hold the conversion to. Rule L4 mirrors paired brackets in right-to-left runs: a printed <c>)</c> in such a run is a
/// logical <c>(</c>.
/// </remarks>
internal static class BidiText
{
    /// <summary>
    /// Reorders <paramref name="text"/> by rules L1–L4 of UAX #9 for one line: code points in, code points out, with the index in the
    /// input of each output character. Used both ways, because the reordering of a reordered line is the original line.
    /// </summary>
    /// <param name="text">The characters, as code points.</param>
    /// <param name="rightToLeft">The paragraph direction.</param>
    /// <param name="source">For each output position, the input position it came from; resized to the number of characters kept.</param>
    /// <returns>The reordered code points, with mirrored brackets in right-to-left runs.</returns>
    public static int[] Reorder(ReadOnlySpan<int> text, bool rightToLeft, out int[] source)
    {
        int n = text.Length;
        byte[] levels = new byte[n];
        Bidi.ResolveLevels(text, rightToLeft ? 1 : 0, levels);
        Bidi.KeepRemoved(levels, rightToLeft ? 1 : 0);
        int[] order = new int[n];
        int m = Bidi.VisualOrder(levels, order);
        var result = new int[m];
        source = new int[m];
        for (int k = 0; k < m; k++)
        {
            int i = order[k];
            source[k] = i;
            result[k] = (levels[i] & 1) == 1 ? Mirror(text[i]) : text[i];
        }

        return result;
    }

    /// <summary>Text as printed, left to right, to logical order.</summary>
    /// <param name="visual">The line as the recognizer read it.</param>
    /// <param name="rightToLeft">The paragraph direction.</param>
    /// <returns>The logical text.</returns>
    public static string ToLogical(string visual, bool rightToLeft) => FromCodePoints(Reorder(ToCodePoints(visual), rightToLeft, out _));

    /// <summary>Logical text to the order it is printed in, left to right.</summary>
    /// <param name="logical">The text in logical order.</param>
    /// <param name="rightToLeft">The paragraph direction.</param>
    /// <returns>The text as a line would print it.</returns>
    public static string ToVisual(string logical, bool rightToLeft) => ToLogical(logical, rightToLeft);

    public static int[] ToCodePoints(string text)
    {
        var list = new List<int>(text.Length);
        foreach (Rune r in text.EnumerateRunes())
        {
            list.Add(r.Value);
        }

        return [.. list];
    }

    public static string FromCodePoints(ReadOnlySpan<int> cps)
    {
        var sb = new StringBuilder(cps.Length);
        foreach (int cp in cps)
        {
            sb.Append(char.ConvertFromUtf32(cp));
        }

        return sb.ToString();
    }

    /// <summary>Whether <paramref name="text"/> has a strong right-to-left letter.</summary>
    public static bool HasRightToLeft(string text)
    {
        foreach (Rune r in text.EnumerateRunes())
        {
            if (Bidi.IsRtl(Bidi.GetClass(r.Value)))
            {
                return true;
            }
        }

        return false;
    }

    // L4: the glyph that a mirrored character is shown with in a right-to-left run. Paired brackets come from the character data; the
    // angle brackets and guillemets are mirrored characters that are not brackets for rule N0.
    private static int Mirror(int cp)
    {
        int type = Bidi.BracketType(cp, out int paired);
        if (type != 0)
        {
            return paired;
        }

        return cp switch
        {
            '<' => '>',
            '>' => '<',
            0xAB => 0xBB,
            0xBB => 0xAB,
            0x2039 => 0x203A,
            0x203A => 0x2039,
            _ => cp,
        };
    }
}
