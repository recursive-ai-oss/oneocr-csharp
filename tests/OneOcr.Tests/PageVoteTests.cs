using OneOcr.Layout;
using OneOcr.Recognition;
using Xunit;

namespace OneOcr.Tests;

public class PageVoteTests
{
    [Fact]
    public void A_page_with_a_few_light_lines_in_another_script_is_latin()
    {
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 20; i++)
        {
            vote.Add(false, false, 900);
        }

        vote.Add(true, false, 300);
        Assert.False(vote.NonLatin);
    }

    [Fact]
    public void A_page_where_other_scripts_hold_under_the_page_share_is_latin()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 800);
        vote.Add(true, false, 200);
        Assert.False(vote.NonLatin);
    }

    [Fact]
    public void A_page_where_other_scripts_hold_over_the_page_share_is_not()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 650);
        vote.Add(true, false, 350);
        Assert.True(vote.NonLatin);
    }

    [Fact]
    public void Decisive_lines_alone_do_not_turn_a_latin_page()
    {
        // A Latin page with a few confidently mis-identified lines must stay on the Latin path.
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 10; i++)
        {
            vote.Add(false, false, 1000);
        }

        for (int i = 0; i < 3; i++)
        {
            vote.Add(true, true, 600);
        }

        Assert.False(vote.NonLatin);
    }

    [Fact]
    public void A_line_confirmed_by_its_recognizer_turns_a_page_the_share_calls_latin()
    {
        // A page of English with a Chinese table: the other-script lines hold under the share, but a reading confirmed them.
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 10; i++)
        {
            vote.Add(false, false, 1000);
        }

        for (int i = 0; i < 3; i++)
        {
            vote.Add(true, true, 300);
        }

        Assert.False(vote.NonLatin);
        vote.AddVerified(ScriptRouting.MixedLines);
        Assert.True(vote.NonLatin);
    }

    [Fact]
    public void Confirmed_lines_below_the_mixed_line_count_do_not_turn_a_page()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 1000);
        vote.AddVerified(ScriptRouting.MixedLines - 1);
        Assert.False(vote.NonLatin);
    }

    private static LineWords Line(string text) =>
        new(text, 1f, [new RecognizedWord(text, 0, 10, 0.95f, 0.95f, OneOcr.Model.OcrScript.Latin, text.Length, [])]);

    [Fact]
    public void A_reading_of_several_letters_of_the_family_confirms_a_line()
    {
        Assert.True(ScriptRouting.IsConfirmedReading(Line("科学精神"), ["Hani"]));
        Assert.True(ScriptRouting.IsConfirmedReading(Line("第一次 2020 abc"), ["Hani"]));
    }

    [Fact]
    public void A_lone_mark_or_a_latin_reading_does_not_confirm_a_line()
    {
        Assert.False(ScriptRouting.IsConfirmedReading(Line("،"), ["Arab"]));
        Assert.False(ScriptRouting.IsConfirmedReading(Line("科学"), ["Hani"]));
        Assert.False(ScriptRouting.IsConfirmedReading(Line("科学精 the quick brown fox"), ["Hani"]));
        Assert.False(ScriptRouting.IsConfirmedReading(Line("1234 5678"), ["Hani"]));
    }

    [Fact]
    public void An_empty_vote_is_latin()
    {
        Assert.False(new ScriptRouting.ProbeResult().NonLatin);
    }

    [Fact]
    public void Lines_the_identifier_is_half_sure_of_do_not_make_a_page_of_a_missing_script()
    {
        // A poorly read Latin picture: every line named Arabic or Hebrew, none with confidence over 0.9.
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 12; i++)
        {
            vote.Add(true, false, 600);
        }

        vote.Add(false, false, 200);
        Assert.True(vote.NonLatin);
        Assert.False(vote.ConfidentlyNonLatin);
    }

    [Fact]
    public void Confident_lines_in_another_script_make_a_page_of_a_missing_script()
    {
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 8; i++)
        {
            vote.Add(true, true, 500);
        }

        vote.Add(false, false, 300);
        Assert.True(vote.ConfidentlyNonLatin);
    }

    [Fact]
    public void An_empty_vote_is_not_a_page_of_a_missing_script()
    {
        Assert.False(new ScriptRouting.ProbeResult().ConfidentlyNonLatin);
    }

    [Fact]
    public void A_middling_share_of_confident_lines_is_doubtful_not_certain()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(true, true, 300);
        vote.Add(true, false, 400);
        vote.Add(false, false, 300);
        Assert.False(vote.ConfidentlyNonLatin);
        Assert.True(vote.PossiblyNonLatin);

        var latin = new ScriptRouting.ProbeResult();
        latin.Add(true, true, 50);
        latin.Add(false, false, 950);
        Assert.False(latin.PossiblyNonLatin);
    }
}
