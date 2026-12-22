"""The Internationals, the Majors and today's biggest events: collection and per-event statistics.

data/events.csv lists The Internationals and Valve's Majors by OpenDota league id.
Recent big events are found by name. Older entries also hold their qualifiers, so
only the main stage is kept: the last block of play with no gap longer than a week.
"""
import csv
import json
import re

import numpy as np
import pandas as pd

from . import scenarios
from .opendota import QueryTimeout
from .store import MATCH, PLAYER_SQL

DAY = 86400
RECENT = re.compile(r"(?i)^(DreamLeague Season \d+|ESL One|PGL Wallachia|BLAST SLAM|FISSURE PLAYGROUND|"
                    r"Esports World Cup|Riyadh Masters|BetBoom Dacha)")
NOT_MAIN = re.compile(r"(?i)qualif|division|closed|open|road to")


def catalogue(store, cfg):
    """Every event: [{leagueid, kind, name}]. Listed events first, then recent ones found by name."""
    with (cfg["home"] / "data" / "events.csv").open(encoding="utf-8") as f:
        out = [{**r, "leagueid": int(r["leagueid"])} for r in csv.DictReader(f)]
    known = {e["leagueid"] for e in out}
    for lid, name, n in store.db.execute("""SELECT leagueid, l.name, COUNT(*) FROM matches JOIN leagues l USING(leagueid)
                                            GROUP BY 1 HAVING COUNT(*) >= 40"""):
        if lid not in known and RECENT.search(name or "") and not NOT_MAIN.search(name):
            out.append({"leagueid": lid, "kind": "Other top events", "name": re.sub(r"(?i)\s*powered by intel", "", name).strip()})
    return out


def main_stage(times, gap=7 * DAY):
    """Start of the last block of play. A short stray block at the end is not allowed to win."""
    t = sorted(times)
    blocks = [[t[0]]]
    for x in t[1:]:
        if x - blocks[-1][-1] > gap:
            blocks.append([])
        blocks[-1].append(x)
    big = [b for b in blocks if len(b) >= 25] or [max(blocks, key=len)]
    return big[-1][0], big[-1][-1]


def where(conds):
    return "match_id in (select match_id from matches where " + " or ".join(
        f"(leagueid={l} and start_time between {a} and {b})" for l, a, b, _ in conds) + ")"


def spread(run, conds):
    """Call run(where clause), splitting by event and then by date whenever the query is too heavy."""
    try:
        run(where(conds))
    except QueryTimeout:
        if len(conds) > 1:
            parts = [conds[:1], conds[1:]]
        else:
            (l, a, b, full), = conds
            if b - a < DAY // 2:
                raise
            mid = (a + b) // 2
            parts = [[(l, a, mid, full)], [(l, mid + 1, b, full)]]
        for p in parts:
            spread(run, p)


def pull(api, store, cfg, now, scenes_for, log=print):
    """Collect listed events once each, and bans for recent ones until two weeks after they end."""
    done = {r[0] for r in store.db.execute("SELECT leagueid FROM event_done")}
    todo = [e for e in catalogue(store, cfg) if e["leagueid"] not in done]
    listed = [e for e in todo if e["kind"] != "Other top events"]
    if listed:
        ids = ",".join(str(e["leagueid"]) for e in listed)
        rows = api.sql(f"select {','.join(MATCH)} from matches where leagueid in ({ids}) and radiant_win is not null "
                       "and radiant_team_id > 0 and dire_team_id > 0")
        found = {}
        for r in rows:
            found.setdefault(r["leagueid"], []).append(r)
    for i in range(0, len(todo), 3):
        batch, conds, keep = todo[i:i + 3], [], []
        for e in batch:
            lid = e["leagueid"]
            if e["kind"] == "Other top events":
                times = [r[0] for r in store.db.execute("SELECT start_time FROM matches WHERE leagueid=?", (lid,))]
                conds.append((lid, min(times), max(times), False))
            elif found.get(lid):
                start, stop = main_stage([r["start_time"] for r in found[lid]])
                keep += [r for r in found[lid] if start <= r["start_time"] <= stop]
                conds.append((lid, start, stop, True))
        if not conds:
            continue
        full = [c for c in conds if c[3]]
        if full:
            cols = ",".join(c if c == e else f"{e} {c}" for c, e in PLAYER_SQL.items())
            spread(lambda w: store.upsert("player_matches", api.sql(f"select {cols} from player_matches where {w}")), full)
            spread(lambda w: scenes_for(api, store, w), full)
            store.upsert("matches", keep)
        spread(lambda w: pull_bans(api, store, w), conds)
        store.upsert("event_done", [{"leagueid": l, "start": a, "stop": b} for l, a, b, _ in conds if now - b > 14 * DAY])
        log(f"[events {i // 3 + 1}/{-(-len(todo) // 3)}] {', '.join(e['name'] for e in batch)}")


def pull_bans(api, store, within):
    bans = {}
    for b in api.sql(f"select match_id,hero_id,team from picks_bans where is_pick is false and {within}"):
        bans.setdefault(b["match_id"], []).append([b["hero_id"], b["team"]])
    store.upsert("bans", [{"match_id": m, "bans": json.dumps(b, separators=(",", ":"))} for m, b in bans.items()])


# ---- statistics ------------------------------------------------------------------

def champion(m):
    """(winner id, runner-up id): the last series that was played to its end."""
    m = m.assign(key=np.where(m.series_id.fillna(0) > 0, m.series_id, -m.match_id))
    for _, g in reversed(list(m.sort_values("start_time").groupby("key", sort=False))):
        need = {0: 1, 1: 2, 2: 3}.get(g.series_type.iloc[0])
        wins = pd.Series(np.where(g.radiant_win == 1, g.radiant_team_id, g.dire_team_id)).value_counts()
        if need and wins.iloc[0] >= need and need > 1:
            top = int(wins.index[0])
            pair = {int(g.radiant_team_id.iloc[0]), int(g.dire_team_id.iloc[0])}
            return top, next(iter(pair - {top}))
    return None, None


def leaders(pm, people, team_names, min_maps):
    """Per-player averages for everyone with enough maps at the event."""
    g = pm[pm.account_id > 0].groupby("account_id")
    n = g.size()
    n = n[n >= min_maps]
    if n.empty:
        return []
    s, team = g[["kills", "deaths", "assists"]].sum(), g.team.agg(lambda x: x.mode().iloc[0])
    a = g[["kills", "assists", "gold_per_min", "xp_per_min", "dmg_min", "kp", "last_hits"]].mean()
    won, best = g.won.sum(), g.kills.max()
    return [{"id": int(p), "name": people.get(p, str(p)), "team": team_names.get(int(team[p]), ""), "maps": int(k), "won": int(won[p]),
             "kda": round(float((s.kills[p] + s.assists[p]) / max(1, s.deaths[p])), 2), "kills": round(float(a.kills[p]), 1),
             "assists": round(float(a.assists[p]), 1), "gpm": round(float(a.gold_per_min[p])), "xpm": round(float(a.xp_per_min[p])),
             "dmg": round(float(a.dmg_min[p])), "kp": None if pd.isna(a.kp[p]) else round(float(a.kp[p])), "best": int(best[p])}
            for p, k in n.items()]


def describe(e, m, pm, scenes, fights, bans, names, people, heroes):
    """All statistics for one event. m: its maps; pm: details.derive() rows for those maps."""
    total = len(m)
    champ, second = champion(m)
    kills = pm.groupby("match_id").kills.sum()
    picks = pm.groupby("hero_id").agg(n=("won", "size"), won=("won", "sum"))
    banned = pd.Series([h for x in bans for h, _ in x]).value_counts() if bans else pd.Series(dtype=int)
    table = [{"id": int(h), "name": heroes.get(h, f"Hero {h}"), "picks": int(picks.n.get(h, 0)), "won": int(picks.won.get(h, 0)),
              "bans": int(banned.get(h, 0)) if len(bans) else None} for h in set(picks.index) | set(banned.index) if h]
    for h in table:
        h["contested"] = round(100 * (h["picks"] + (h["bans"] or 0)) / total)
    table.sort(key=lambda h: (-h["contested"], -h["picks"]))
    sides = pd.concat([m[["radiant_team_id", "radiant_win"]].set_axis(["team", "won"], axis=1),
                       m.assign(w=1 - m.radiant_win)[["dire_team_id", "w"]].set_axis(["team", "won"], axis=1)])
    record = sides.groupby("team").won.agg(["size", "sum"])
    f = scenarios.fight_rows(fights, m) if len(fights) else pd.DataFrame()
    by_team = f.groupby("team").won_fight.agg(["size", "sum"]) if len(f) else pd.DataFrame(columns=["size", "sum"])
    out = {"id": e["leagueid"], "kind": e["kind"], "name": e["name"], "start": int(m.start_time.min()), "stop": int(m.start_time.max()),
           "maps": total, "champion": names.get(champ) or (f"Team {champ}" if champ else None),
           "second": names.get(second) or (f"Team {second}" if second else None),
           "minutes": round(float(m.duration.mean() / 60), 1), "radiant": round(100 * float(m.radiant_win.mean()), 1),
           "kills": round(float(kills.mean()), 1), "heroes": table, "picked": int((picks.n > 0).sum()),
           "teams": [{"id": int(t), "name": names.get(int(t), f"Team {int(t)}"), "maps": int(r["size"]), "won": int(r["sum"]),
                      "fights": int(by_team["size"].get(t, 0)), "fights_won": int(by_team["sum"].get(t, 0))}
                     for t, r in record.iterrows()],
           "players": sorted(leaders(pm, people, names, max(5, total // 20)), key=lambda p: -p["kda"])}
    if len(scenes):
        rows = scenarios.team_rows(scenes.assign(prior=.5))
        one = rows.drop_duplicates("match_id")
        out["roshan"] = scenarios.number(one.rosh_t.median())
        out["tower"] = scenarios.number(one.tower_t.median())
    if len(f):
        one = f.drop_duplicates(["match_id", "start"])
        lengths = m.set_index("match_id").duration.div(60).reindex(sorted(fights)).dropna()
        out["fights"] = scenarios.fight_windows(one, lengths)
        out["fights_map"] = round(len(one) / len(lengths), 1)
        out["first_fight"] = scenarios.number(one.groupby("match_id").start.min().median())
    out["records"] = records(m, pm, scenes, kills, names, people, heroes)
    return out


def records(m, pm, scenes, kills, names, people, heroes):
    vs = {r.match_id: f"{names.get(int(r.radiant_team_id), '?')} v {names.get(int(r.dire_team_id), '?')}" for r in m.itertuples()}
    t = m.set_index("match_id").duration
    out = [["Longest map", "clock", int(t.max()), vs[t.idxmax()], int(t.idxmax())],
           ["Shortest map", "clock", int(t.min()), vs[t.idxmin()], int(t.idxmin())]]
    if len(kills):
        out.append(["Most kills in a map", "count", int(kills.max()), vs[kills.idxmax()], int(kills.idxmax())])
    for col, label in (("kills", "Most kills by a player"), ("gold_per_min", "Highest gold per minute")):
        k = pm[pm[col].notna() & (pm.account_id > 0)]
        if len(k):
            b = k.loc[k[col].idxmax()]
            out.append([label, "count", int(b[col]), f"{people.get(b.account_id, int(b.account_id))} on {heroes.get(b.hero_id, 'unknown')}", int(b.match_id)])
    back = [(max(0, -min(g.gold) if g.radiant_win else max(g.gold)), g.match_id) for g in scenes.itertuples()] if len(scenes) else []
    if back and max(back)[0] > 0:
        gold, mid = max(back)
        out.append(["Biggest comeback", "gold", int(gold), vs[mid], int(mid)])
    return out
