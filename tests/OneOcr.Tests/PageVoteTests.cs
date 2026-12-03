using OneOcr.Layout;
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
    public void An_empty_vote_is_latin()
    {
        Assert.False(new ScriptRouting.ProbeResult().NonLatin);
    }
}
