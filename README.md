# Dota 2 Forecast

Rates every active professional Dota 2 team and player, forecasts upcoming series, publishes a site and keeps a public, append-only record of how the forecasts did.

## Put it live

1. Create a **public** GitHub repository from this folder. In Settings > Pages, set the source to **GitHub Actions**.
2. In Settings > Secrets and variables > Actions, add `PANDASCORE_TOKEN` (free account, supplies fixtures). `OPENDOTA_API_KEY` is optional and billed by OpenDota.
3. Open the Actions tab and run **Update and publish**. The first run pulls about two and a half years of matches. If it hits OpenDota's daily limit it stops cleanly; run it again the next day and it continues.
4. After that it runs by itself at 05:17 and 13:17 UTC.

## Run it on your own machine

```
pip install -r requirements.txt
python -m dotacast demo        # the whole site from invented data, no network
python -m dotacast ingest      # real matches; safe to interrupt and repeat
python -m dotacast status      # check which leagues made it in
python -m dotacast tune        # choose rating speeds using only older data
python -m dotacast backtest    # does the model beat plain Elo?
python -m dotacast run         # forecast, grade, build public/
```

To view `public/`, run `python -m http.server -d public`.

## Before you announce it

1. Read the league list from `status`. OpenDota tags some show matches as professional. `exclude_leagues` in `config.toml` drops them.
2. Run `tune`, then `backtest`, and commit `data/params.json` and `reports/backtest.json`. Tuning never touches the backtest year. Do not adjust settings repeatedly to improve the backtest, or it stops being an honest test.
3. If the interval printed by `backtest` includes zero, the model has not shown it beats plain Elo. Say so, or hold off.
4. Check the skipped fixtures in the first `run`. Add unmatched names to `data/aliases.csv` as `name,team_id`; the id is in the team's OpenDota URL.

## How it works

| Step | File | What it does |
|---|---|---|
| Fetch | `opendota.py`, `ingest.py` | Bulk SQL in 14-day windows, halved on timeout, resumable. Falls back to the ordinary endpoints for recent matches |
| Rate | `ratings.py` | A team Elo plus an Elo for each player. Lineup strength is the mean of five players, so it follows transfers |
| Describe | `details.py` | KDA, laning, vision and fight markers, item timings, build orders. Set windows and thresholds under `[publish]` in `config.toml` |
| Signal | `signals.py` | Opponent-adjusted leads at 10 and 20 minutes, results beyond the 20-minute position, hero pools and draft pairings |
| Tournaments | `events.py`, `data/events.csv` | The Internationals since 2012, Valve's Majors and recent top events: heroes, bans, players, teams, fights and records. Add a league id to the CSV to include another event |
| Draft | `drafts.py` | Hero priority, first pick, team draft habits, targeted bans, and odds for an unfinished draft |
| Habits | `habits.py` | Player form, stand-ins, consistency, upsets and playing styles |
| Predict | `model.py` | Logistic regression on ratings plus those signals. A second version uses the draft. Boosted trees run beside it as a challenger |
| Explore | `scenarios.py` | In-game odds by minute, gold breakpoints, team playbooks and hero familiarity |
| Conditions | `conditions.py` | What a team's chance becomes when hero familiarity, item timings, gold and match length go its way, and the easiest route to 80%, 90% or 95% |
| Replay | `swings.py` | Win chance through every match, deserved wins, closing and comebacks |
| Explain | `forecast.py` | `reasons()` splits each forecast into points for ratings, form, past meetings and so on |
| Research | `research.py` | The studies behind the articles. Run by hand, not by the daily job |
| Test | `backtest.py` | Retrains every 30 days, scores the next 30, compares with a coin flip and plain Elo |
| Record | `forecast.py` | Appends to `predictions/log.csv`, never edits. Each run commits it before the site is deployed |
| Publish | `publish.py`, `site.html` | Static site and CSV files. Refuses to publish stale or implausible data |

Features are fixed before a series starts, and a result counts only once its match has finished. The tests scramble future results and check that no earlier feature moves.

## Known limits

- **Rosters:** a forecast uses each team's most recent five. A stand-in or transfer announced since then is not seen.
- **Player ratings:** five players who always play together get identical rating changes. Impact, which compares a player with peers at the same farm rank, patch and result, is the better way to separate them.
- **Farm rank** is net worth order inside the team, not the announced position.
- **Series odds** treat matches as independent, except in a best of two. There, teams share a level on the day (`DAY_SPREAD` in `model.py`), because 1-1 draws were forecast 45% of the time and happened 33%. The change moves the forecast to about 41%, so draws may still be a little overstated. Updating the odds after match 1 of a longer series was tested and gave no clear gain.
- **Visits:** counted by GoatCounter on the published site only. If you copy this project, change the address in `visits()` in `site.html`.
- **Replay data:** timings, wards, stacks and 10-minute numbers exist only for matches whose replay OpenDota has parsed. Unparsed matches are left out of those averages, not counted as zero.
- **Item timings** are the first shop purchase. An Aghanim's Shard gained another way has no purchase time.
- **Item win rates are descriptive.** Teams that are ahead buy faster. The fast versus slow comparison allows for the gold lead at 10 minutes, which reduces that bias but does not remove it.
- **What feeds the forecast:** laning and 20-minute leads, closing ability and hero-pool depth, listed in `SIGNALS` in `model.py`. Teamfight win rate, picking first, targeted bans, stand-ins, player form, volatility, playing pace and style, Roshan, first-tower, early-kill and smoke habits, patch experience and rest were tested on matches from before the backtest year and did not help, so they only appear in the playbooks. Test any new signal the same way.
- **Drafts** change the odds in the Scenarios and Draft tabs only. Published forecasts are issued before the draft.
- **In-game odds** describe typical professional matches at that minute. They do not see heroes' strength over time, cooldowns or buybacks. The Matches tab applies them to every minute, with straight lines between the fitted ones.
- **Match length** is known only afterwards. Those tables describe habits and are not forecasts.
- **Teamfights** follow OpenDota's definition: at least three deaths close together. The side with fewer deaths wins; equal deaths go to the gold swing.
- **The live draft tool** guesses who plays each hero from past matches, right about three times in four. It knows results, experience and pairings, not lanes or roles. Empty slots count as a typical pick for that player.
- **Announced tournaments** come from PandaScore twice a day, plus `data/calendar.csv` for events it does not list yet. That file is kept by hand: edit it when an organiser changes something. Once PandaScore lists the same event, its dates win. Dates, prize pools and teams are as complete as the feed. A team shows a rating only when its name matches one with recent matches; add others to `data/aliases.csv`.
- **The simulator** runs in the browser on current ratings: neutral sides, best of three, best-of-five final, no change of form during the event. Brackets with other rules will differ.
- **Styles** compare the strongest teams with each other. The labels describe kills and objective timing, not quality.
- **Tournament history** never feeds the ratings, which only use the last `history_days`. OpenDota keeps only a team's latest name, so `data/team_names.csv` restores the names old teams played under. Replays before mid-2016 have no fight or objective timings.
- **Main stages** are found by date: the last block of play with no gap longer than a week, before the `until` date in `data/events.csv` if one is set. The champion is whoever won the last match.
- **Smoke timing** is when smokes were bought, not when they were used.
- **Closed regions:** teams that rarely meet outside opponents are harder to place against the rest.

## Data terms

Check OpenDota's and PandaScore's current terms before earning money from this, and especially before anything related to betting.

## Articles

Each article is a text file in `data/articles`. Every number in it is a `{name}` filled in from `reports/research.json`, which
`python -m dotacast research` writes. The daily job does not rerun the studies. If you rerun them, read the articles again
before publishing, because the words do not change with the numbers.
