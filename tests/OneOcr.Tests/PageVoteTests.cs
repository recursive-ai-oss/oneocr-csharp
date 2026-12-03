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
    public void A_page_where_other_scripts_hold_under_three_tenths_of_the_weight_is_latin()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 750);
        vote.Add(true, false, 250);
        Assert.False(vote.NonLatin);
    }

    [Fact]
    public void A_page_where_other_scripts_hold_three_tenths_of_the_weight_is_not()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(false, false, 700);
        vote.Add(true, false, 300);
        Assert.True(vote.NonLatin);
    }

    [Fact]
    public void A_few_decisive_lines_with_a_twentieth_of_the_weight_do_not_turn_the_page()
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

        Assert.False(vote.NonLatin);
    }

    [Fact]
    public void The_weight_of_each_named_script_is_kept_for_the_recognizers_that_compete()
    {
        var vote = new ScriptRouting.ProbeResult();
        vote.Add(true, true, 300, "Jpan");
        vote.Add(true, false, 100, "Jpan");
        vote.Add(true, false, 50, "Arab");
        Dictionary<string, double> by = vote.WeightByScript();
        Assert.Equal(400, by["Jpan"]);
        Assert.Equal(50, by["Arab"]);
    }

    [Fact]
    public void An_empty_vote_is_latin()
    {
        Assert.False(new ScriptRouting.ProbeResult().NonLatin);
    }
}
