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
    public void A_page_where_other_scripts_hold_a_fifth_of_the_weight_is_not()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 800);
        vote.Add(true, false, 200);
        Assert.True(vote.NonLatin);
    }

    [Fact]
    public void Three_decisive_lines_with_a_twentieth_of_the_weight_turn_the_page()
    {
        var vote = new ScriptRouting.ProbeResult();
        for (int i = 0; i < 10; i++)
        {
            vote.Add(false, false, 1000);
        }

        for (int i = 0; i < 3; i++)
        {
            vote.Add(true, true, 200);
        }

        Assert.True(vote.NonLatin);
    }

    [Fact]
    public void An_empty_vote_is_latin()
    {
        Assert.False(new ScriptRouting.ProbeResult().NonLatin);
    }
}
