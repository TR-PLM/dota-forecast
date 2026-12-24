title: Is closing out games a skill?
author: Teshan Rezel
summary: A little. About a quarter of the difference between teams is real, and the rest is luck.
study: closing

Some teams have a reputation for never letting a lead slip. Others are known for throwing. To see how much of that is real, this study took every professional match with a recorded timeline from {since} to {until}, and found each time a team first reached an 80% chance of winning after the ten-minute mark, leaving out teams that were already there by then. That happened {chances} times, and the team ahead won {won} of them.

The win chance already counts the gold lead, barracks, the Aegis and how strong both teams were before the match. So a team that wins more often than its win chances said is either better at closing, or lucky.

## Most of the gap is luck

Teams were compared over {spells} four-month spells, each with at least 15 of these leads. Their closing records differed by about {seen} points from what was expected. Luck alone would produce differences of about {luck} points, even if every team were equally good at closing. Taking that away leaves a real difference of about {real} points between a typical team and the average, which is {share} of the variation you can see.

If closing were mostly skill, teams that did it well in one spell would do it well in the next. They do, but only slightly. The correlation is {r}, where 1 would be perfect and 0 would be none, and its likely range is {r_low} to {r_high}.

[chart]

## What a great record is worth

{team} reached an 80% chance {team_n} times in the last 180 days of the study and won {team_won} of them, or {team_rate}. A typical team in the same positions would have won about {team_usual}. Once luck is allowed for, the best estimate of {team}'s true rate is about {team_true}. That is good, though much closer to ordinary than the record looks.

## Why the forecast marks good closers down

Late wins also push up a team's rating, and the likely problem is that some of those wins were lucky. In {tested} matches forecast in advance, the fifth of teams with the best results after 20 minutes went on to win {edge} points {edge_way} often than their ratings said (margin {edge_margin}). That gap alone could be chance. But letting the model use this record made its forecasts clearly more accurate overall, cutting log loss, a measure of forecast error, by {gain} (likely range {gain_low} to {gain_high}).

So the forecasts on this site treat a run of late wins as a small reason for caution. You can see it as "Luck in late wins" when you open the reasons for a forecast.

## Limits

The win chance does not see buybacks, cooldowns or how well each line-up scales into the late game, so some of the real difference may come from drafting. Rosters also change, which weakens the link between one spell and the next. The choice to use this record in the forecast was made on part of the same data, so the gain may be a little flattering.
