"""Form, stand-ins, consistency and playing style. Descriptive: each was tested as a forecast signal and did not help."""
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from .drafts import share
from .ratings import add_series

DAY = 86400


# ---- players ---------------------------------------------------------------------

def add_impact(pm):
    """How a player did against others at the same farm rank, patch and result, so it is not a copy of the win rate."""
    peers = pm.groupby(["patch", "farm", "won"])
    z = [sign * ((pm[k] - peers[k].transform("mean")) / peers[k].transform("std").replace(0, np.nan)).clip(-3, 3)
         for k, sign in (("part_min", 1), ("die_min", -1), ("dmg_min", 1), ("gold_per_min", 1))]
    return pm.assign(impact=pd.concat(z, axis=1).mean(axis=1).fillna(0))


def player_form(g, recent=20, before=20):
    """[change in impact over the last maps, 95% margin, recent maps, earlier maps] or None."""
    v = g.sort_values("start_time").impact.to_numpy()
    a, b = v[-recent:], v[:-recent]
    if len(a) < recent or len(b) < before:
        return None
    return [round(float(a.mean() - b.mean()), 2), round(1.96 * float((a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** .5), 2), len(a), len(b)]


# ---- line-ups --------------------------------------------------------------------

def stand_ins(maps, lineups, prior, now, days=180):
    """(all teams, {team: record}): results with the regular five and with changes, against expectation.

    The regular five at any moment are the players used most over the team's previous 15 maps.
    """
    recent = defaultdict(lambda: deque(maxlen=15))
    everyone, teams = defaultdict(list), defaultdict(lambda: defaultdict(list))
    start = maps.start_time.min() + 90 * DAY
    for g in maps.itertuples(index=False):
        both = lineups.get(g.match_id)
        if not both:
            continue
        p, changed = prior.get(g.match_id), []
        for team, five in ((int(g.radiant_team_id), both[0]), (int(g.dire_team_id), both[1])):
            q = recent[team]
            core = {x for x, _ in Counter(y for l in q for y in l).most_common(5)}
            changed.append(5 - len(core & set(five)) if len(q) >= 8 else None)
        if p is not None and g.start_time > start:
            for team, n, other, won, e in ((g.radiant_team_id, changed[0], changed[1], g.radiant_win, p),
                                           (g.dire_team_id, changed[1], changed[0], 1 - g.radiant_win, 1 - p)):
                if n is None:
                    continue
                k = min(n, 2)
                if other == 0 or k == 0:              # a changed team against a regular one
                    everyone[k].append((won - e, g.series_id or g.match_id))
                if g.start_time > now - days * DAY:
                    teams[int(team)][k].append((won, e))
        for team, five in ((int(g.radiant_team_id), both[0]), (int(g.dire_team_id), both[1])):
            recent[team].append(five)
    league = {k: share([x for x, _ in v], [s for _, s in v]) for k, v in everyone.items() if len(v) >= 200}
    core = {t: [x for x, _ in Counter(y for l in q for y in l).most_common(5)] for t, q in recent.items() if len(q) >= 8}
    return {str(k): v for k, v in league.items()}, core, {t: {str(k): [int(sum(w for w, _ in v)), len(v), round(100 * float(np.mean([e for _, e in v])))]
                                                              for k, v in r.items()} for t, r in teams.items()}


# ---- consistency and upsets ------------------------------------------------------

def consistency(maps, seen, prior, now, days=180):
    """{team: results as favourite and underdog, and how much the 20-minute gold lead swings from map to map}."""
    rows = defaultdict(list)
    for g in maps[maps.start_time > now - days * DAY].itertuples(index=False):
        p, f = prior.get(g.match_id), seen.get(g.match_id) or {}
        if p is None:
            continue
        lead = f.get("lead20")
        rows[int(g.radiant_team_id)].append((g.radiant_win, p, lead))
        rows[int(g.dire_team_id)].append((1 - g.radiant_win, 1 - p, None if lead is None else -lead))
    out = {}
    for t, v in rows.items():
        if len(v) < 20:
            continue
        fav, dog = [x for x in v if x[1] >= .6], [x for x in v if x[1] <= .4]
        leads = [x[2] for x in v if x[2] is not None]
        out[t] = {"fav": [int(sum(x[0] for x in fav)), len(fav), round(100 * float(np.mean([x[1] for x in fav]))) if fav else None],
                  "dog": [int(sum(x[0] for x in dog)), len(dog), round(100 * float(np.mean([x[1] for x in dog]))) if dog else None],
                  "swing": round(float(np.std(leads)), 1) if len(leads) >= 15 else None}
    order = sorted((v["swing"], t) for t, v in out.items() if v["swing"] is not None)
    for i, (_, t) in enumerate(order):
        out[t]["swing_rank"] = round(100 * i / len(order))
    return out


def upsets(maps, prior, names, now, days=30, top=10, known=()):
    """Series recently won by the side the ratings liked least."""
    out = []
    for _, g in add_series(maps[maps.start_time > now - days * DAY]).groupby("series"):
        f = g.iloc[0]
        a, b, p = int(f.radiant_team_id), int(f.dire_team_id), prior.get(f.match_id)
        if p is None or (known and not {a, b} <= set(known)):
            continue
        wins = sum((x.radiant_win == 1) == (x.radiant_team_id == a) for x in g.itertuples())
        if len(g) >= 2 and wins * 2 != len(g):
            up = wins * 2 > len(g)
            out.append({"when": int(f.start_time), "event": f.league, "winner": names.get(a if up else b, "?"), "loser": names.get(b if up else a, "?"),
                        "score": f"{max(wins, len(g) - wins)}-{min(wins, len(g) - wins)}", "p": round(float(p if up else 1 - p), 3)})
    return sorted(out, key=lambda x: x["p"])[:top]


# ---- playing style ---------------------------------------------------------------

TRAITS = [("fight", "Kills per minute"), ("length", "Match length"), ("smoke", "Smokes bought"), ("roshan", "Early Roshan"),
          ("tower", "Early first tower"), ("carry", "Gold on the richest player")]
STYLES = {(1, 1): "Brawlers", (1, 0): "Skirmishers", (0, 1): "Map controllers", (0, 0): "Slow builders"}


def trait_rows(team_rows, maps, pm):
    """One row per team per map with the raw numbers behind each trait."""
    t = team_rows.merge(maps[["match_id", "start_time"]], on="match_id")
    out = pd.DataFrame({"match_id": t.match_id, "team": t.team, "when": t.start_time,
                        "fight": [(sum(a) + sum(b)) / m for a, b, m in zip(t.kills, t.against, t.minutes)], "length": t.minutes,
                        "smoke": [40 * sum(s) / m for s, m in zip(t.smokes, t.minutes)], "roshan": -t.rosh_t, "tower": -t.tower_t})
    if not len(pm):
        return out.assign(carry=np.nan)
    rich = pm.assign(carry=100 * pm.net_worth / pm.groupby(["match_id", "radiant"]).net_worth.transform("sum"))
    return out.merge(rich.loc[rich.farm == 1, ["match_id", "team", "carry"]], on=["match_id", "team"], how="left")


def profile(rows, teams, stop, days=180, least=20):
    """Traits of the given teams over a window, as distances from the group average in standard deviations."""
    w = rows[(rows.when < stop) & (rows.when >= stop - days * DAY) & rows.team.isin(teams)]
    keys = [k for k, _ in TRAITS]
    g = w.groupby("team")[keys].mean()[w.groupby("team").size() >= least]
    if len(g) < 12:
        return None
    z = ((g - g.mean()) / g.std().replace(0, np.nan)).fillna(0)
    early = z.roshan + z.tower
    # close to the middle on both counts is no style at all
    z["style"] = ["Balanced" if abs(a) < .5 and abs(b) < .5 else STYLES[int(a > 0), int(b > 0)] for a, b in zip(z.fight, early / 2)]
    return z


def strongest(history, at, n=60, active=90):
    """The best-rated teams on a past date. history: {team: [(time, elo), ...]}."""
    best = []
    for t, h in history.items():
        i = np.searchsorted([x[0] for x in h], at) - 1
        if i >= 0 and h[i][0] > at - active * DAY:
            best.append((h[i][1], t))
    return [t for _, t in sorted(best, reverse=True)[:n]]


def styles(rows, maps, history, prior, ids, now):
    """Current profile per team, its closest matches, and how each style fared against the others."""
    z = profile(rows, ids, now + 1)
    if z is None:
        return None
    keys = [k for k, _ in TRAITS]
    x = z[keys].to_numpy()
    teams = {}
    for i, t in enumerate(z.index):
        d = ((x - x[i]) ** 2).sum(1) ** .5
        teams[int(t)] = {"style": z["style"].iloc[i], "traits": [round(float(v), 1) for v in x[i]],
                         "like": [int(z.index[j]) for j in np.argsort(d)[1:4]]}
    # each past quarter uses styles measured only on the half year before it
    first, met = int(maps.start_time.min()) + 270 * DAY, defaultdict(list)
    for at in range(first, now, 91 * DAY):
        past = profile(rows, strongest(history, at), at)
        if past is None:
            continue
        s = past["style"]
        q = maps[(maps.start_time >= at) & (maps.start_time < at + 91 * DAY) & maps.radiant_team_id.isin(s.index) & maps.dire_team_id.isin(s.index)]
        for g in q.itertuples(index=False):
            a, b, p = s[g.radiant_team_id], s[g.dire_team_id], prior.get(g.match_id)
            if a != b and p is not None and "Balanced" not in (a, b):
                gap, series = g.radiant_win - p, g.series_id or g.match_id
                met[min(a, b), max(a, b)].append((gap if a < b else -gap, series))
    table = []
    for (a, b), v in met.items():
        s = share([e for e, _ in v], [k for _, k in v])
        if len(v) >= 100:
            table.append([a, b, *s] if s[1] >= 0 else [b, a, s[0], -s[1], s[2]])
    return {"names": [n for _, n in TRAITS], "teams": teams, "met": sorted(table, key=lambda r: -r[3]),
            "styles": {n: int((z["style"] == n).sum()) for n in (*STYLES.values(), "Balanced")}}
