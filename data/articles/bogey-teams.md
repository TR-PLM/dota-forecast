title: Do bogey teams exist?
author: Teshan Rezel
summary: There is no sign of them. Lopsided records between two teams turn up about as often as luck predicts.
study: bogey

Every fan knows a team that cannot seem to beat one particular opponent. {winner} against {loser} is a good example: {winner} won {ex_won} of {ex_n} matches between {since} and {until}, when the forecasts expected about {ex_due}.

The question is whether records like that mean anything. This study took {matches} professional matches, each forecast using only what was known beforehand. The forecasts were made without looking at past meetings between the two teams, so that a real bogey effect would show up as a gap between forecasts and results.

## Lopsided pairs are as common as luck predicts

There were {pairs} pairs of teams with at least {least} matches against each other. With that many pairs, some will look lopsided by chance. Luck alone should push about {expected} of them outside the usual margin of error. The real number was {outside}.

[chart]

## Past dominance does not carry over

A real bogey team should keep winning. So for {series} series between teams that had already met in at least {before} matches, the study compared the record so far with what happened next. The correlation was {r}, which is close to none.

The strongest cases say the same. In {big} series, one team had been beating its forecasts against that opponent by 15 points or more, and by {past} points on average. In the series that followed, the same team did {next} points against its forecast, with a margin of {next_margin}. The advantage all but vanished.

## What this means for forecasts

The model on this site does take past meetings as one of its inputs, but gives them little weight. Adding them cut log loss, a measure of forecast error, by only {gain}, with a likely range of {gain_low} to {gain_high}, so there is no clear benefit.

If a team keeps losing to the same opponent, the usual explanation is that the opponent is better, and the ratings already know that.

## Limits

The study can rule out a large, common effect. A few real bogey teams could still be hidden among the lucky ones, and a small edge of two or three points would be hard to see with this many matches. Organisations also change players, so two meetings a year apart may involve quite different teams.
