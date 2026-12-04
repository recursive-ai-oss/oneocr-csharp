using OneOcr.Recognition;

namespace OneOcr.Tests;

/// <summary>Annotation marks read as stray symbols between ideographs: lines full of them lose them, other lines are untouched.</summary>
public class StrayMarksTests
{
    // Classes: 0 blank, 1-4 ideographs, 5 "!", 6 ":" (stray candidates), 7 "A" (a lone Latin letter, also a candidate), 8 a digit, 9 a space.
    private static readonly bool[] Glyph = [false, true, true, true, true, false, false, false, false, false];
    private static readonly bool[] Stray = [false, false, false, false, false, true, true, true, false, false];

    private static List<CharRun> Line(params int[] classes) => [.. classes.Select((c, i) => new CharRun(c, i * 4, (i * 4) + 3, 0.9f))];

    [Fact]
    public void ALineWithAMarkAfterManyGlyphsLosesThem()
    {
        List<CharRun> runs = Line(1, 5, 2, 6, 3, 7, 4, 5, 1, 6, 2);

        Assert.True(StrayMarks.Drop(runs, Stray, Glyph));
        Assert.Equal([1, 2, 3, 4, 1, 2], runs.Select(r => r.Class));
    }

    [Fact]
    public void FewStraysOrLongStretchesStay()
    {
        List<CharRun> few = Line(1, 5, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3);
        Assert.False(StrayMarks.Drop(few, Stray, Glyph));

        // A Latin word is a long stretch of candidates between glyphs; a symbol touching a digit or a space is not a mark.
        List<CharRun> word = Line(1, 7, 6, 5, 2, 8, 5, 9, 6, 3);
        Assert.False(StrayMarks.Drop(word, Stray, Glyph));
        Assert.Equal(10, word.Count);
    }

    [Fact]
    public void EntriesThatCjkTextUsesAreNotStrayCandidates()
    {
        Assert.True(StrayMarks.IsStrayEntry("!"));
        Assert.True(StrayMarks.IsStrayEntry("\u00a2"));
        Assert.True(StrayMarks.IsStrayEntry("\uff90"));
        Assert.False(StrayMarks.IsStrayEntry("\u3002"));
        Assert.False(StrayMarks.IsStrayEntry("\uff1a"));
        Assert.False(StrayMarks.IsStrayEntry("5"));
        Assert.False(StrayMarks.IsStrayEntry("("));
        Assert.False(StrayMarks.IsStrayEntry("T"));
        Assert.False(StrayMarks.IsStrayEntry("\u4e2d"));
        Assert.False(StrayMarks.IsStrayEntry("ab"));
    }
}
