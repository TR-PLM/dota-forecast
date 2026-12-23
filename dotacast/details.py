"""Gameplay markers, item timings and hero builds, from per-player match rows."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .store import PLAYER

DAY = 86400
BOOTS = {"power_treads", "phase_boots", "arcane_boots", "travel_boots", "travel_boots_2", "guardian_greaves", "boots_of_bearing"}

# key, label, decimals, True when lower is better, True when it needs a parsed replay
MARKERS = [
    ("kills", "Kills", 1, False, False), ("deaths", "Deaths", 1, True, False), ("assists", "Assists", 1, False, False),
    ("kda", "KDA", 2, False, False), ("kp", "Kill participation %", 0, False, False),
    ("gold_per_min", "Gold per minute", 0, False, False), ("xp_per_min", "XP per minute", 0, False, False),
    ("lh_min", "Last hits per minute", 1, False, False), ("lh10", "Last hits at 10 min", 0, False, True),
    ("dn10", "Denies at 10 min", 1, False, True), ("gold10", "Gold earned at 10 min", 0, False, True),
    ("xp10", "XP at 10 min", 0, False, True), ("dmg_min", "Hero damage per minute", 0, False, False),
    ("tower_damage", "Tower damage", 0, False, False), ("hero_healing", "Hero healing", 0, False, False),
    ("stuns", "Stun seconds", 0, False, True), ("tf", "Teamfight participation %", 0, False, True),
    ("obs_placed", "Observer wards placed", 1, False, True), ("sen_placed", "Sentry wards placed", 1, False, True),
    ("camps_stacked", "Camps stacked", 1, False, True), ("rune_pickups", "Runes taken", 1, False, True),
    ("buybacks", "Buybacks", 2, None, True),
]


def rows(store, maps, now, days):
    """One row per player per map in the window, with result, farm rank and derived rates."""
    window = maps[maps.start_time > now - days * DAY]
    pm = derive(store, window)
    return pm if pm.empty else pm.dropna(subset=["farm"])


def derive(store, window):
    """Player rows with derived rates for any set of maps."""
    if window.empty:
        return pd.DataFrame()
    pm = store.frame("SELECT * FROM player_matches WHERE match_id BETWEEN ? AND ?",
                     (int(window.match_id.min()), int(window.match_id.max())))
    pm = pm.merge(window[["match_id", "start_time", "duration", "radiant_win", "patch", "radiant_team_id", "dire_team_id"]], on="match_id")
    if pm.empty:
        return pm
    nums = [c for c in PLAYER if c not in ("match_id", "player_slot", "account_id", "hero_id")]
    pm[nums] = pm[nums].apply(pd.to_numeric, errors="coerce")
    pm["radiant"] = pm.player_slot < 128
    pm["team"] = np.where(pm.radiant, pm.radiant_team_id, pm.dire_team_id)
    pm["won"] = (pm.radiant == (pm.radiant_win == 1)).astype(int)
    mins = pm.duration / 60
    side = pm.groupby(["match_id", "radiant"])
    # farm rank inside the team, 1 = richest: a stand-in for position 1 to 5
    pm["farm"] = side.net_worth.rank(ascending=False, method="first")
    pm["kp"] = 100 * (pm.kills + pm.assists) / side.kills.transform("sum").replace(0, np.nan)
    pm["tf"] = 100 * pm.teamfight_participation
    pm["lh_min"], pm["dmg_min"] = pm.last_hits / mins, pm.hero_damage / mins
    pm["part_min"], pm["die_min"] = (pm.kills + pm.assists) / mins, pm.deaths / mins
    team10 = side.gold10.transform(lambda s: s.sum(min_count=5))
    both = pm.groupby("match_id").gold10.transform(lambda s: s.sum(min_count=10))
    pm["lead10"] = 2 * team10 - both
    return pm


def averages(g):
    out = {k: g[k].mean() for k, *_ in MARKERS if k != "kda"}
    out["kda"] = (g.kills.sum() + g.assists.sum()) / max(1, g.deaths.sum())
    return out


def player_markers(pm, min_maps):
    """{account: [[value, percentile] ...]} in MARKERS order; percentile is among players at the same farm rank."""
    pm = pm[pm.account_id > 0]
    size = pm.groupby("account_id").size()
    pm = pm[pm.account_id.isin(size[size >= min_maps].index)]
    if pm.empty:
        return {}
    keys = [m[0] for m in MARKERS]
    table = pm.groupby("account_id")[[k for k in keys if k != "kda"]].mean()
    s = pm.groupby("account_id")[["kills", "deaths", "assists"]].sum()
    table["kda"] = (s.kills + s.assists) / s.deaths.clip(lower=1)
    role = pm.groupby("account_id").farm.agg(lambda f: f.mode().iloc[0])
    rank = table.groupby(role).rank(pct=True, method="average")
    peers = role.map(role.value_counts())
    out = {}
    for acc in table.index:
        cells = []
        for key, _, digits, low, _ in MARKERS:
            v, r = table.at[acc, key], rank.at[acc, key]
            if pd.isna(v):
                cells.append(None)
            else:                                    # buybacks are neither good nor bad, so no percentile
                pct = None if low is None or peers[acc] < 8 else round(100 * (1 - r + 1 / peers[acc] if low else r))
                cells.append([round(float(v), digits), pct])
        out[int(acc)] = cells
    return out


def team_markers(pm):
    """Per-team averages. Gold lead at 10 minutes uses parsed maps only."""
    side = pm.groupby(["match_id", "radiant"]).agg(
        team=("team", "first"), won=("won", "first"), duration=("duration", "first"), kills=("kills", "sum"),
        deaths=("deaths", "sum"), assists=("assists", "sum"), lead10=("lead10", "first"),
        first_blood=("firstblood_claimed", lambda s: s.max(skipna=True)), wards=("obs_placed", lambda s: s.sum(min_count=5)),
        stacks=("camps_stacked", lambda s: s.sum(min_count=5)), roshans=("roshans_killed", lambda s: s.sum(min_count=5)),
        towers=("tower_damage", "sum")).reset_index()

    def r(v, d=0):
        return None if pd.isna(v) else round(float(v), d)
    out = {}
    for tid, g in side.groupby("team"):
        ahead, behind, w, l = g[g.lead10 > 0], g[g.lead10 < 0], g[g.won == 1], g[g.won == 0]
        rad, dire = g[g.radiant], g[~g.radiant]
        out[int(tid)] = [
            ["Matches in this window", len(g), ""],
            ["Won on Radiant", r(100 * rad.won.mean()), "%"], ["Won on Dire", r(100 * dire.won.mean()), "%"],
            ["Kills per match", r(g.kills.mean(), 1), ""], ["Deaths per match", r(g.deaths.mean(), 1), ""],
            ["Team KDA", r((g.kills.sum() + g.assists.sum()) / max(1, g.deaths.sum()), 2), ""],
            ["Gold lead at 10 min", r(g.lead10.mean()), ""],
            ["Won when ahead at 10 min", r(100 * ahead.won.mean()) if len(ahead) >= 5 else None, "%"],
            ["Won when behind at 10 min", r(100 * behind.won.mean()) if len(behind) >= 5 else None, "%"],
            ["First blood", r(100 * g.first_blood.mean()), "%"], ["Roshans per match", r(g.roshans.mean(), 2), ""],
            ["Observer wards per match", r(g.wards.mean(), 1), ""], ["Camps stacked per match", r(g.stacks.mean(), 1), ""],
            ["Average win length", r(w.duration.mean() / 60, 1) if len(w) else None, " min"],
            ["Average loss length", r(l.duration.mean() / 60, 1) if len(l) else None, " min"]]
    return out


def bought(store, pm):
    """Item purchases joined to who bought them. Only parsed maps are here."""
    if pm.empty:
        return pd.DataFrame()
    b = store.frame("SELECT * FROM purchases WHERE match_id >= ? AND t > 0", (int(pm.match_id.min()),))
    return b.merge(pm[["match_id", "player_slot", "account_id", "hero_id", "won", "lead10", "farm", "patch"]], on=["match_id", "player_slot"])


def expected_win(pm):
    """P(win) given only the team's gold lead at 10 minutes. Used to judge item timings fairly."""
    d = pm.dropna(subset=["lead10"]).drop_duplicates(["match_id", "radiant"])
    if len(d) < 200 or d.won.nunique() < 2:
        return None
    m = LogisticRegression().fit(d[["lead10"]].to_numpy() / 1000, d.won)
    return lambda lead: m.predict_proba(np.asarray(lead, float).reshape(-1, 1) / 1000)[:, 1]


def player_items(b, names, min_n=5, top=10):
    """Typical timing per item, compared with everyone buying the same item on the same hero."""
    if b.empty:
        return {}
    b = b[b.account_id > 0].copy()
    grp = b.groupby(["hero_id", "item"]).t
    b["late"] = np.where(grp.transform("size") >= 10, b.t - grp.transform("median"), np.nan)
    g = b.groupby(["account_id", "item"]).agg(n=("t", "size"), t=("t", "median"), late=("late", "median"),
                                              k=("late", "count"), won=("won", "sum")).reset_index()
    out = {}
    for acc, x in g[g.n >= min_n].sort_values("n", ascending=False).groupby("account_id"):
        out[int(acc)] = [[names.get(r.item, r.item), int(r.n), round(r.t), round(r.late) if r.k >= min_n else None, int(r.won)]
                         for r in x.head(top).itertuples()]
    return out


def hero_builds(pm, b, names, costs, major, min_maps):
    """Per hero: results, item timings with fast-versus-slow comparison, and common build orders."""
    if pm.empty or b.empty:
        return []
    heroes, chance = [], expected_win(pm)
    parsed = set(b.match_id)
    b = b.copy()
    b["extra"] = np.nan
    if chance is not None:
        ok = b.lead10.notna()
        b.loc[ok, "extra"] = b.won[ok] - chance(b.lead10[ok])
    total = pm.match_id.nunique()
    groups = dict(tuple(b.groupby("hero_id")))
    for hid, g in pm.groupby("hero_id"):
        if len(g) < min_maps or hid not in groups:
            continue
        h, seen = groups[hid], g[g.match_id.isin(parsed)]
        items = []
        for item, x in h.groupby("item"):
            if len(x) < max(5, .05 * len(seen)):
                continue
            mid = x.t.median()
            fast, slow = x[x.t <= mid], x[x.t > mid]
            gap = None
            if len(fast) >= 15 and len(slow) >= 15 and fast.extra.notna().any() and slow.extra.notna().any():
                # difference in results between fast and slow halves, beyond the 10-minute lead, with its 95% margin
                f, s = fast.extra.dropna(), slow.extra.dropna()
                if len(f) >= 15 and len(s) >= 15:
                    gap = [round(100 * (f.mean() - s.mean())), round(196 * np.sqrt(f.var() / len(f) + s.var() / len(s)))]
            q = x.t.quantile([.25, .5, .75])
            items.append([names.get(item, item), len(x), round(100 * len(x) / len(seen)), *[round(v) for v in q], int(x.won.sum()), gap,
                          *[round(v.t.median()) if len(v) >= 8 else None for v in (x[x.lead10 > 0], x[x.lead10 < 0])]])
        items.sort(key=lambda i: -i[1])
        steps = h[(h.item.map(costs).fillna(0) >= major) & ~h.item.isin(BOOTS)].sort_values("t")
        orders = {}
        for _, x in steps.groupby(["match_id", "player_slot"]):
            if len(x) >= 2:
                key = tuple(names.get(i, i) for i in x.item.head(3))
                orders.setdefault(key, []).append((x.won.iloc[0], x.t.iloc[:3].iloc[-1]))
        builds = sorted(orders.items(), key=lambda kv: -len(kv[1]))[:6]
        a = averages(g)
        heroes.append({"id": int(hid), "maps": len(g), "won": int(g.won.sum()), "parsed": len(seen), "pick": round(100 * len(g) / total, 1),
                       "farm": int(g.farm.mode().iloc[0]), "kda": round(float(a["kda"]), 2), "gpm": round(float(a["gold_per_min"])),
                       "lh10": None if pd.isna(a["lh10"]) else round(float(a["lh10"])), "items": items[:16],
                       "builds": [[list(k), len(v), int(sum(w for w, _ in v)), round(float(np.median([t for _, t in v])))]
                                  for k, v in builds if len(v) >= 3]})
    return sorted(heroes, key=lambda h: -h["maps"])
