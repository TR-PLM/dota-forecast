"""How win chances move with the state of the game, and how each team tends to play.

live_model   win chance at minute 10, 15 ... from gold lead and its recent swing, barracks, Aegis and pre-match odds
playbooks    per team: results by match length, kill and smoke windows, Roshan and tower timings
familiarity  results by how often a player had used the hero before
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .backtest import scores
from .model import COLS

DAY = 86400
MINUTES = list(range(10, 51, 5))
# Tower and Roshan counts were tried and left out: the gold lead already contains them.
STATE = ["lead", "swing", "rax", "aegis", "prior"]
WINDOWS = 8                                     # five-minute windows shown, up to 40 minutes
LENGTHS = [(0, 30), (30, 40), (40, 50), (50, 999)]


def load_scenes(store, maps, prior):
    """Parsed maps with JSON unpacked. prior: {match_id: Radiant's pre-match win chance}."""
    if maps.empty:
        return pd.DataFrame()
    s = store.frame("SELECT * FROM scenes WHERE match_id BETWEEN ? AND ?", (int(maps.match_id.min()), int(maps.match_id.max())))
    cols = ["match_id", "start_time", "duration", "radiant_win", "radiant_team_id", "dire_team_id", "patch"]
    s = s.merge(maps[cols], on="match_id")
    for c in ("gold", "events", "kills_r", "kills_d", "smokes_r", "smokes_d"):
        s[c] = s[c].map(json.loads)
    s["prior"] = s.match_id.map(prior)
    return s.dropna(subset=["prior"]).sort_values("start_time").reset_index(drop=True)


def snapshot(s, minute):
    """The state of every map still being played at `minute`, from Radiant's side."""
    rows = []
    for g in s.itertuples(index=False):
        if g.duration <= minute * 60 or len(g.gold) <= minute:
            continue
        rax, aegis = 0, 0
        for t, code in g.events:
            if t > minute * 60:
                break
            sign = 1 if code[-1] == "r" else -1
            if code[0] == "R":
                aegis = sign if minute * 60 - t < 300 else 0      # the Aegis lasts five minutes
            elif code[:-1] in ("melee", "range"):
                rax += sign
        p = min(.98, max(.02, g.prior))
        rows.append((g.start_time, g.gold[minute] / 1000, (g.gold[minute] - g.gold[minute - 5]) / 1000, rax, aegis, np.log(p / (1 - p)), int(g.radiant_win)))
    return pd.DataFrame(rows, columns=["start_time", *STATE, "won"])


def live_model(s, holdout_days=150):
    """One small model per minute. Coefficients are exported so the site can compute any state."""
    cut, out, tested = s.start_time.max() - holdout_days * DAY, [], []
    for minute in MINUTES:
        d = snapshot(s, minute)
        train, test = d[d.start_time < cut], d[d.start_time >= cut]
        if len(train) < 400 or len(test) < 100:
            continue

        def fit(frame, cols):
            return LogisticRegression(C=1.0, max_iter=1000).fit(frame[cols].to_numpy(float), frame.won)
        full, lead = fit(train, STATE), fit(train, ["lead"])
        tested.append({"minute": minute, "n": len(test),
                       "state": scores(test.won, full.predict_proba(test[STATE].to_numpy(float))[:, 1]),
                       "lead_only": scores(test.won, lead.predict_proba(test[["lead"]].to_numpy(float))[:, 1])})
        final, only = fit(d, STATE), fit(d, ["lead"])
        k = float(only.coef_[0][0])
        behind = d[(d.lead.abs() >= 5)]
        out.append({"minute": minute, "n": len(d), "b": round(float(final.intercept_[0]), 4),
                    "w": [round(float(x), 4) for x in final.coef_[0]],
                    # lead that wins 60%, 75% and 90% of the time, all else unknown
                    "breaks": [round(float(np.log(p / (1 - p)) / k), 1) for p in (.6, .75, .9)],
                    "comeback": [int(((behind.lead > 0) != (behind.won == 1)).sum()), len(behind)],
                    "spread": round(float(d.lead.abs().quantile(.95)), 1)})
    return {"state": STATE, "minutes": out, "tested": tested}


def team_rows(s):
    """Two rows per map, one from each side."""
    out = []
    for g in s.itertuples(index=False):
        rosh = [(t, c[-1]) for t, c in g.events if c[0] == "R"]
        tower = next(((t, c[-1]) for t, c in g.events if c.startswith("tower")), None)
        torm = [(t, c[-1]) for t, c in g.events if c[0] == "T"]
        for side, team, other in (("r", g.radiant_team_id, "d"), ("d", g.dire_team_id, "r")):
            sign = 1 if side == "r" else -1
            lead20 = sign * g.gold[20] if len(g.gold) > 20 else np.nan
            won = int(g.radiant_win == (side == "r"))
            peak, low = max(sign * x for x in g.gold), min(sign * x for x in g.gold)
            out.append({"match_id": g.match_id, "team": int(team), "won": won, "minutes": g.duration / 60,
                        "expected": g.prior if side == "r" else 1 - g.prior,
                        "kills": getattr(g, "kills_" + side), "against": getattr(g, "kills_" + other),
                        "smokes": getattr(g, "smokes_" + side), "lead20": lead20, "peak": peak, "low": low,
                        "rosh_t": rosh[0][0] if rosh else np.nan, "rosh_first": float(rosh[0][1] == side) if rosh else np.nan,
                        "rosh_n": sum(x == side for _, x in rosh),
                        "tower_t": tower[0] if tower else np.nan, "tower_first": float(tower[1] == side) if tower else np.nan,
                        "torm_first": float(torm[0][1] == side) if torm else np.nan, "torm_t": torm[0][0] if torm else np.nan})
    return pd.DataFrame(out)


def load_fights(store, match_ids):
    """{match_id: fights}. Every parsed map has an entry, empty when it had no teamfight."""
    wanted = set(match_ids)
    out = {m: json.loads(f) for m, f in store.db.execute("SELECT match_id, fights FROM fights") if m in wanted}
    if out:
        low = min(out)
        for (m,) in store.db.execute("SELECT match_id FROM scenes WHERE match_id >= ?", (low,)):
            if m in wanted:
                out.setdefault(m, [])
    return out


def fight_rows(fights, m, events=None):
    """Two rows per teamfight, one from each side. Fewer deaths wins; equal deaths go to the gold swing."""
    out = []
    for g in m.itertuples(index=False):
        took = (events or {}).get(g.match_id, [])
        rosh = [t for t, c in took if c[0] == "R"]
        for n, (start, end, dr, dd, gold, nr, nd, buy) in enumerate(fights.get(g.match_id, [])):
            edge = (dd - dr) or (gold > 0) - (gold < 0)
            for side, team, sign in (("r", g.radiant_team_id, 1), ("d", g.dire_team_id, -1)):
                out.append({"match_id": g.match_id, "team": int(team), "start": start, "n": n, "gold": sign * gold,
                            "won_fight": np.nan if edge == 0 else float(sign * edge > 0), "heroes": nr if sign > 0 else nd,
                            "won_map": int(g.radiant_win == (sign > 0)),
                            "took": any(start <= t <= end + 90 and c[-1] == side and c[0] != "T" for t, c in took),
                            "near_rosh": any(start - 60 <= t <= end + 60 for t in rosh)})
    return pd.DataFrame(out)


def fight_windows(f, lengths):
    """Teamfights per map in each five-minute window. f: one row per fight; lengths: minutes by match."""
    out = []
    for w in range(WINDOWS):
        ids = lengths[lengths >= (w + 1) * 5].index
        x = f[(f.start >= w * 300) & (f.start < (w + 1) * 300) & f.match_id.isin(ids)]
        out.append(round(len(x) / len(ids), 2) if len(ids) >= 5 else None)
    return out


PHASES = [(0, 20), (20, 35), (35, 999)]


def fight_habits(f, lengths):
    """One team's teamfights (or everyone's)."""
    def share(x, col="won_fight"):
        x = x[col].dropna()
        return [int(x.sum()), len(x)]
    first, won = f[f.n == 0], f[f.won_fight == 1]
    w = fight_windows(f, lengths)
    return {"per_map": round(len(f) / len(lengths), 1), "windows": w, "won": share(f),
            "first": number(first.start.median()), "first_won": share(first),
            "map_after_first": share(first[first.won_fight == 1], "won_map"), "map_after_loss": share(first[first.won_fight == 0], "won_map"),
            "phases": [share(f[(f.start >= a * 60) & (f.start < b * 60)]) for a, b in PHASES],
            "converted": share(won, "took"), "at_rosh": share(f[f.near_rosh]), "swing": number(won.gold.median())}


def fight_books(fights, m, events):
    """(everyone, {team: habits}) from recent maps that have teamfight records."""
    m = m[m.match_id.isin(fights)]
    if len(m) < 30:
        return None, {}
    f, minutes = fight_rows(fights, m, events), m.set_index("match_id").duration / 60
    both = f[f.index % 2 == 0]                        # one row per fight for counts
    league = fight_habits(f, minutes)
    league["per_map"], league["windows"] = round(len(both) / len(m), 1), fight_windows(both, minutes)
    league["by_window"] = []
    for w in range(1, WINDOWS + 2):
        x = f[(f.start >= w * 300) & (f.start < (w + 1) * 300 if w <= WINDOWS else True) & (f.won_fight == 1)]
        league["by_window"].append([w * 5, len(x), number(x.gold.median()), int(x.won_map.sum())])
    books = {}
    for t, x in f.groupby("team"):
        ids = m[(m.radiant_team_id == t) | (m.dire_team_id == t)].match_id
        if len(ids) >= 10:
            books[int(t)] = fight_habits(x, minutes[ids])
    return league, books


def by_window(lists, minutes):
    """Average count per five-minute window, using only maps that lasted through the window."""
    out = []
    for w in range(WINDOWS):
        x = [(l[w] if len(l) > w else 0) for l, m in zip(lists, minutes) if m >= (w + 1) * 5]
        out.append(round(float(np.mean(x)), 2) if len(x) >= 5 else None)
    return out


def number(v, digits=0):
    return None if v is None or pd.isna(v) else round(float(v), digits)


def by_length(g):
    out = []
    for lo, hi in LENGTHS:
        x = g[(g.minutes >= lo) & (g.minutes < hi)]
        out.append([len(x), int(x.won.sum()), number(100 * (x.won - x.expected).mean()) if len(x) >= 8 else None])
    return out


def playbook(g, league):
    """One team's habits, next to the average of everyone."""
    first, second = g[g.rosh_first == 1], g[g.rosh_first == 0]
    ahead, behind = g[g.lead20 > 3000], g[g.lead20 < -3000]
    kills = by_window(g.kills, g.minutes)
    usual = league["kills"]
    gaps = [(round(k - u, 2), i) for i, (k, u) in enumerate(zip(kills, usual)) if k is not None and u is not None]
    return {"maps": len(g), "length": by_length(g), "kills": kills, "against": by_window(g.against, g.minutes),
            "smokes": by_window(g.smokes, g.minutes), "busiest": max(gaps) if gaps else None,
            "roshan": [number(x) for x in g.rosh_t.quantile([.25, .5, .75])] if g.rosh_t.notna().sum() >= 8 else None,
            "rosh_first": number(100 * g.rosh_first.mean()), "rosh_n": number(g.rosh_n.mean(), 2),
            "won_after_rosh": [int(first.won.sum()), len(first)], "won_without_rosh": [int(second.won.sum()), len(second)],
            "tower_t": number(g.tower_t.median()), "tower_first": number(100 * g.tower_first.mean()),
            "torm_t": number(g.torm_t.median()), "torm_first": number(100 * g.torm_first.mean()),
            "closed": [int(ahead.won.sum()), len(ahead)], "rescued": [int(behind.won.sum()), len(behind)]}


def playbooks(s, now, days):
    """(league averages, {team: playbook}) over the recent window."""
    recent = s[s.start_time > now - days * DAY]
    if len(recent) < 30:
        return None, {}
    t = team_rows(recent)
    league = {"kills": by_window(t.kills, t.minutes), "smokes": by_window(t.smokes, t.minutes)}
    league = {**playbook(t, league), "kills": league["kills"], "smokes": league["smokes"]}
    fav = t[t.expected >= .6]
    league["favourites"] = [[len(x), int(x.won.sum()), number(100 * x.expected.mean())]
                            for lo, hi in LENGTHS for x in [fav[(fav.minutes >= lo) & (fav.minutes < hi)]]]
    return league, {int(k): playbook(g, league) for k, g in t.groupby("team") if len(g) >= 10}


def familiarity(maps, seen, prior):
    """Results against expectation by the player's earlier maps on that hero, with 95% margins."""
    used, career, bins = {}, {}, [(0, 0), (1, 4), (5, 14), (15, 39), (40, 10 ** 6)]
    total = {b: [] for b in bins}
    start = maps.start_time.min() + 240 * DAY      # let the counts build up before measuring
    for g in maps.itertuples(index=False):
        f, p = seen.get(g.match_id), prior.get(g.match_id)
        if not f or p is None:
            continue
        for h, won, e in ((f["r"], g.radiant_win, p), (f["d"], 1 - g.radiant_win, 1 - p)):
            for who, hero in h.items():
                n = used.get((who, hero), 0)
                career[who] = career.get(who, 0) + 1
                # only established players, so "never used it" does not just mean "new to the scene"
                if g.start_time > start and career[who] > 100:
                    total[next(b for b in bins if b[0] <= n <= b[1])].append(won - e)
                used[who, hero] = n + 1
    # five players share one result, so the effective sample is taken as a fifth of the rows
    return [{"from": lo, "to": hi if hi < 10 ** 6 else None, "n": len(v), "edge": round(100 * float(np.mean(v)), 1),
             "margin": round(196 * float(np.std(v)) / (len(v) / 5) ** .5, 1)} for (lo, hi), v in total.items() if len(v) >= 200]


def swap_data(fc, ids):
    """What a changed player moves in the odds: ratings, shared maps and hero pool, with the weights of both models."""
    r, sig, use = fc.ratings, fc.signals, ("d_lineup", "d_lineup_new", "d_together", "s_pool")

    def weights(model, cols):
        w = model[-1].coef_[0] / model[0].scale_
        return {k: round(float(w[cols.index(k)]), 4) for k in use}
    if fc.kind != "logistic":
        return None
    w = fc.model[-1].coef_[0] / fc.model[0].scale_
    z = (fc.inputs([(a, b) for a in ids for b in ids], fc.cols) @ w).reshape(len(ids), len(ids))
    pool = lambda p: round(float(np.log1p(sum(n >= 5 for n in sig.heroes[p].values()))), 3)
    last = {t: r.teams[t].last for t in ids}
    known = {p for p, v in r.players.items() if v.n >= 20 and v.last > max(last.values()) - 120 * DAY}
    known |= {p for t in ids for p in r.teams[t].lineup}
    return {"w": weights(fc.model, fc.cols), "wd": weights(fc.draft_model, COLS["draft"]) if fc.draft_model is not None else None,
            "b": round(float(fc.model[-1].intercept_[0]), 4), "z": np.round(z, 3).tolist(), "start": r.start,
            "players": {p: [round(r.players[p].elo, 1), r.players[p].n, pool(p)] for p in known if p in r.players},
            "together": [r.together.get(r.teams[t].lineup, 0) for t in ids]}


def comfort(lineup, signals, heroes, people, top=8):
    """The lineup's best-known heroes: who, how often, and results beyond expectation."""
    out = []
    for p in lineup:
        for h, n in signals.heroes[p].items():
            if n >= 8:
                w, k = signals.skill.v.get((p, h), (0.0, 0))
                out.append([heroes.get(h, f"Hero {h}"), people.get(p, str(p)), n, round(100 * w / (k + signals.skill.shrink))])
    return sorted(out, key=lambda x: -x[2])[:top]
