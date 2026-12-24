"""Turn ratings, stats, forecasts and grades into a static site plus CSV downloads."""
import csv
import json
import re
import time
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import conditions, details, drafts, events, habits, scenarios, swings
from .backtest import calibration
from .model import COLS

DAY = 86400


def sample(history, now, days=180, points=26):
    """Rating history as evenly spaced [time, rating] points for a small chart."""
    if not history:
        return []
    t = np.array([h[0] for h in history])
    grid = np.linspace(max(now - days * DAY, t[0]), now, points)
    at = np.searchsorted(t, grid, side="right") - 1
    return [[int(g), round(history[i][1])] for g, i in zip(grid, at) if i >= 0]


def change(history, now, days=30):
    old = [h[1] for h in history if h[0] <= now - days * DAY]
    return round(history[-1][1] - old[-1], 1) if old else None


def team_table(fc, pm, maps, names, players, cfg, now):
    c = cfg["publish"]
    active = [t for t, v in fc.ratings.teams.items()
              if v.n >= c["team_min_maps"] and v.last > now - c["active_days"] * DAY and fc.ready(t)]
    if len(active) < 2:
        return []
    active.sort(key=lambda t: -fc.ratings.teams[t].elo)
    p = fc.matrix(active)
    ref = min(20, len(active))                     # strength = average map win chance against the 20 best teams
    top = np.argsort(-p.mean(axis=1))[:ref]
    recent = maps[maps.start_time > now - 90 * DAY]
    markers = details.team_markers(pm) if len(pm) else {}
    out = []
    for i, tid in enumerate(active):
        t = fc.ratings.teams[tid]
        r, d = recent[recent.radiant_team_id == tid], recent[recent.dire_team_id == tid]
        won = int(r.radiant_win.sum() + (1 - d.radiant_win).sum())
        out.append({"id": tid, "name": names.get(tid, f"Team {tid}"),
                    "strength": round(float(np.mean([p[i, j] for j in top if j != i])), 4),
                    "elo": round(t.elo), "lineup_elo": round(fc.ratings.lineup_elo(t.lineup)),
                    "change": change(t.history, now), "maps": len(r) + len(d), "won": won, "total": t.n,
                    "together": fc.ratings.together.get(t.lineup, 0), "last": t.last,
                    "lineup": [players.get(a, str(a)) for a in t.lineup], "markers": markers.get(tid, []), "history": sample(t.history, now)})
    out.sort(key=lambda t: -t["strength"])
    return out


def player_table(store, fc, pm, names, players, cfg, now):
    c = cfg["publish"]
    if pm.empty:
        return []
    # Impact compares a player only with others at the same farm rank, patch and result, so
    # it is not just a second copy of the win rate.
    pm = habits.add_impact(pm[pm.account_id > 0].copy())
    heroes = dict(store.db.execute("SELECT id, localized_name FROM heroes"))
    markers = details.player_markers(pm, c["player_min_maps"])
    items = dict(store.db.execute("SELECT item, name FROM items"))
    timings = details.player_items(details.bought(store, pm), items)
    out = []
    for acc, g in pm.groupby("account_id"):
        pl = fc.ratings.players.get(acc)
        if pl is None or pl.last < now - c["active_days"] * DAY:
            continue
        n, h = len(g), g.groupby("hero_id").won.agg(["size", "sum"]).sort_values("size", ascending=False).head(5)
        a = details.averages(g)
        out.append({"id": int(acc), "name": players.get(acc, str(acc)), "team": names.get(pl.team, ""), "team_id": pl.team,
                    "elo": round(pl.elo), "change": change(pl.history, now), "maps": n, "won": int(g.won.sum()),
                    "farm": int(g.farm.mode().iloc[0]), "impact": round(float(g.impact.sum() / (n + 20)), 3), "form": habits.player_form(g),
                    **{k: None if pd.isna(a[k]) else round(float(a[k]), d) for k, _, d, _, _ in details.MARKERS},
                    "last": pl.last,
                    "heroes": [[heroes.get(i, f"Hero {i}"), int(r["size"]), int(r["sum"])] for i, r in h.iterrows()],
                    "markers": markers.get(int(acc), []), "items": timings.get(int(acc), []),
                    "history": sample(pl.history, now)})
    out.sort(key=lambda p: -p["elo"])
    return out


def hero_tables(store, maps, cfg, now):
    """Hero builds for the current patch and for the longer window."""
    c = cfg["publish"]
    names = dict(store.db.execute("SELECT item, name FROM items"))
    costs = dict(store.db.execute("SELECT item, cost FROM items"))
    heroes = dict(store.db.execute("SELECT id, localized_name FROM heroes"))
    pm = details.rows(store, maps, now, c["item_days"])
    if pm.empty:
        return []
    b, patch, out = details.bought(store, pm), str(maps.patch.iloc[-1]), []
    if b.empty:
        return []
    for label, p, x in ((f"Patch {patch}", pm[pm.patch == patch], b[b.patch == patch]), (f"Last {c['item_days']} days", pm, b)):
        table = details.hero_builds(p, x, names, costs, c["major_item_cost"], c["hero_min_maps"])
        for h in table:
            h["name"] = heroes.get(h["id"], f"Hero {h['id']}")
        if table:
            out.append({"label": label, "maps": int(p.match_id.nunique()), "parsed": int(x.match_id.nunique()), "heroes": table})
    return out


def scenario_data(store, fc, maps, seen, ids, people, cfg, now):
    """Everything the Scenarios tab computes with, plus one playbook per team."""
    heroes = dict(store.db.execute("SELECT id, localized_name FROM heroes"))
    s = scenarios.load_scenes(store, maps, fc.prior)
    out = {"live": scenarios.live_model(s) if len(s) else None, "league": None, "draft": None,
           "familiarity": scenarios.familiarity(maps, seen, fc.prior), "conditions": conditions.build(store, maps, seen, s)}
    out["league"], books = scenarios.playbooks(s, now, cfg["publish"]["player_window_days"])
    recent = maps[maps.start_time > now - cfg["publish"]["player_window_days"] * DAY]
    took = dict(zip(s.match_id, s.events)) if len(s) else {}
    out["fights"], fight_books = scenarios.fight_books(scenarios.load_fights(store, recent.match_id), recent, took)
    for t, book in books.items():
        book["fights"] = fight_books.get(t)
    if fc.draft_model is not None and len(ids) > 1:
        scale, line = fc.draft_model[0].scale_, fc.draft_model[1]
        w, cols = line.coef_[0] / scale, COLS["draft"]
        n = len(COLS["logistic"])
        z = (fc.inputs([(a, b) for a in ids for b in ids], cols[:n]) @ w[:n]).reshape(len(ids), len(ids))
        sig = fc.signals

        def pairs(tally):
            return {f"{i}_{j}": round(tally((i, j)), 3) for (i, j), (_, k) in tally.v.items() if k >= 5 and abs(tally((i, j))) >= .005}
        out["draft"] = {
            "b": round(float(line.intercept_[0]), 4), "w": {c: round(float(v), 4) for c, v in zip(cols[n:], w[n:])},
            "z": np.round(z, 3).tolist(), "heroes": heroes, "meta": {h: round(sig.meta((h, fc.patch)), 3) for h in heroes},
            "versus": pairs(sig.versus), "with": pairs(sig.together),
            "lineups": [[[p, people.get(p, str(p)), {h: [k, round(sig.skill((p, h)), 3)] for h, k in sig.heroes[p].items()},
                          round(drafts.typical(sig.heroes[p]), 3)]
                         for p in fc.ratings.teams[t].lineup] for t in ids]}
    for t, book in books.items():
        if fc.ready(t):
            book["comfort"] = scenarios.comfort(fc.ratings.teams[t].lineup, sig if out["draft"] else fc.signals, heroes, people)
    return out, books


def draft_data(store, fc, maps, heroes, people, cfg, now):
    """The Draft tab, plus one set of draft habits per team."""
    c, sig = cfg["publish"], fc.signals
    d = drafts.load(store, maps.match_id)
    order = drafts.usual_order(d, maps[maps.match_id.isin(d)])
    d = drafts.standard(d, order)
    if len(d) < 100:
        return None, {}
    patch, recent = str(maps.patch.iloc[-1]), maps[maps.start_time > now - c["item_days"] * DAY]
    windows = [{"label": label, **drafts.priority(m, d, fc.prior, heroes)}
               for label, m in ((f"Patch {patch}", maps[maps.patch == patch]), (f"Last {c['item_days']} days", recent))]
    books = drafts.team_books(maps[maps.start_time > now - c["player_window_days"] * DAY], d, fc.prior, heroes, people,
                              {t: v.lineup for t, v in fc.ratings.teams.items()}, sig.heroes)
    return {"order": order, "windows": [w for w in windows if w["maps"] >= 30], "maps": len(d),
            "first": drafts.first_pick(maps, d, fc.prior)}, books


def team_habits(store, fc, maps, lineups, seen, names, people, ids, cfg, now):
    """Line-up changes, consistency, upsets and playing styles."""
    days, prior = cfg["publish"]["player_window_days"], fc.prior
    changes, core, by_team = habits.stand_ins(maps, lineups, prior, now, days)
    steady = habits.consistency(maps, seen, prior, now, days)
    s = scenarios.load_scenes(store, maps, prior)
    style = None
    if len(s):
        rows = habits.trait_rows(scenarios.team_rows(s), maps, details.derive(store, maps))
        style = habits.styles(rows, maps, {t: v.history for t, v in fc.ratings.teams.items()}, prior, ids, now)
    per = {}
    for t in fc.ratings.teams:
        five, usual = fc.ratings.teams[t].lineup or (), core.get(t, ())
        per[t] = {"changes": by_team.get(t), "steady": steady.get(t), "style": style and style["teams"].get(t),
                  "new": [people.get(p, str(p)) for p in five if usual and p not in usual],
                  "out": [people.get(p, str(p)) for p in usual if p not in five]}
    if style:
        style = {k: v for k, v in style.items() if k != "teams"}
    return {"changes": changes, "styles": style, "upsets": habits.upsets(maps, prior, names, now, known=ids)}, per


def calendar(coming, resolve, cfg, now):
    """Announced events with their teams matched to ratings where the name is recognised. None when the feed failed."""
    if coming is None:
        return None
    skip = re.compile(cfg["data"]["exclude_leagues"])
    return [{**e, "teams": [{"name": t, "id": resolve(t) if resolve else None} for t in e["teams"]]}
            for e in coming if not skip.search(e["name"]) and (e["stop"] is None or e["stop"] > now - DAY / 2)]


def swing_data(store, fc, maps, live, history, names, cfg, now):
    """Win chance through every match: team tables, and one set of graphs for recent matches and for each tournament."""
    played = {e["id"]: e.pop("matches") for e in history}
    if not live or len(live["minutes"]) < 2:
        return None, {}, {}
    s = scenarios.load_scenes(store, maps, fc.prior)
    chances = swings.curves(live, s)
    league, teams = swings.team_table(s, chances, now, cfg["publish"]["player_window_days"])
    label, sets, files = dict(zip(maps.match_id, maps.league.fillna(""))), [], {}

    def add(key, name, year, scenes, chance, who):
        if len(scenes):
            files[key] = swings.replays(scenes, chance, scenarios.load_fights(store, scenes.match_id), who, label if key == "recent" else {})
            sets.append({"id": key, "name": name, "year": year})
    days = cfg["publish"]["replay_days"]
    add("recent", f"Last {days} days", None, s[s.start_time > now - days * DAY], chances, names)
    for e in history:
        m = played[e["id"]]
        # ratings do not reach back to older tournaments, so those start level
        x = scenarios.load_scenes(store, m, {i: fc.prior.get(i, .5) for i in m.match_id})
        if len(x):
            add(str(e["id"]), e["name"], time.gmtime(e["stop"]).tm_year, x, swings.curves(live, x), events.names_then(cfg, names, e["stop"]))
    return {"league": league, "sets": sets, "rated_from": int(maps.start_time.min()), "carry": swings.persistence(s, chances)}, teams, files


def articles(cfg):
    """data/articles/*.md with every {number} filled in from reports/research.json, in the order the studies ran."""
    source = cfg["root"] / "reports" / "research.json"
    if not source.exists():
        return []
    study, out = json.loads(source.read_text(encoding="utf-8")), []
    for path in sorted((cfg["home"] / "data" / "articles").glob("*.md")):
        head, body = path.read_text(encoding="utf-8").split("\n\n", 1)
        head = dict(line.split(": ", 1) for line in head.splitlines())
        facts = study[head["study"]]
        out.append({"order": list(study).index(head["study"]), "id": path.stem, "title": head["title"], "author": head["author"], "summary": head["summary"].format_map(facts), "made": study["made"],
                    "body": [p.replace("\n", " ") for p in body.strip().format_map(facts).split("\n\n")], "chart": facts["chart"]})
    return sorted(out, key=lambda a: a["order"])


def still_on(log, now, listed=None):
    """The latest forecast of every series still to come. One that is no longer listed was cancelled, moved or given
    other teams, so it is hidden; it stays in the log. With no list (the feed was down or empty) nothing is hidden."""
    latest = {r["fixture_id"]: r for r in log}
    return sorted((r for r in latest.values() if r["start"] > now and (listed is None or r["fixture_id"] in listed)),
                  key=lambda r: r["start"])


def reasons(fc, r):
    """Why a published forecast came out as it did. None if the team data has moved on since it was issued."""
    if not (fc.ready(r["team_a"]) and fc.ready(r["team_b"])):
        return None
    why = fc.reasons(r["team_a"], r["team_b"])
    return why if why and abs(50 + sum(why["points"].values()) - 100 * r["p_map"]) < .6 else None


def track_record(graded):
    if not graded:
        return {"n": 0, "rows": [], "calibration": []}
    probs = np.array([[g["p_a"], g["p_draw"], g["p_b"]] for g in graded])
    truth = np.array([[g["result"] == k for k in ("a", "draw", "b")] for g in graded], float)
    # the coin baseline knows the format: 50/50, or 25/50/25 in a best of two
    coin = np.array([[.25, .5, .25] if g["best_of"] == 2 else [.5, 0, .5] for g in graded])
    two = [g for g in graded if g["best_of"] != 2]
    return {"n": len(graded), "called": sum(g["called"] for g in graded),
            "brier": round(float(((probs - truth) ** 2).sum(1).mean() / 2), 4),
            "brier_coin": round(float(((coin - truth) ** 2).sum(1).mean() / 2), 4),
            "calibration": calibration([g["result"] == "a" for g in two], [g["p_a"] for g in two]) if two else [],
            "rows": sorted(graded, key=lambda g: -g["began"])[:300]}


def write_csv(path, rows, drop=("history", "heroes", "lineup", "markers", "items", "playbook", "draft", "habits", "form", "ids", "swing")):
    if rows:
        cols = [k for k in rows[0] if k not in drop]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writerow({c: "matches" if c == "maps" else c for c in cols})      # the site's word for a single game
            w.writerows(rows)


def build(store, cfg, fc, maps, lineups, seen, log, graded, skipped, now, out, inline=False, coming=None, resolve=None, listed=None):
    c, out = cfg["publish"], Path(out)
    names = dict(store.db.execute("SELECT team_id, name FROM teams WHERE name IS NOT NULL AND name != ''"))
    people = dict(store.db.execute("SELECT account_id, name FROM players WHERE name IS NOT NULL AND name != ''"))
    pm = details.rows(store, maps, now, c["player_window_days"])
    teams = team_table(fc, pm, maps, names, people, cfg, now)
    everyone = player_table(store, fc, pm, names, people, cfg, now)
    upcoming = still_on(log, now, listed)
    ids = [t["id"] for t in teams[:c["matchup_teams"]]]
    extra, books = scenario_data(store, fc, maps, seen, ids, people, cfg, now)
    heroes = dict(store.db.execute("SELECT id, localized_name FROM heroes"))
    drafting, draft_books = draft_data(store, fc, maps, heroes, people, cfg, now)
    other, per_team = team_habits(store, fc, maps, lineups, seen, names, people, ids, cfg, now)
    extra["swap"] = scenarios.swap_data(fc, ids) if len(ids) > 1 else None
    for t in teams:
        t["playbook"], t["draft"], t["habits"] = books.get(t["id"]), draft_books.get(t["id"]), per_team.get(t["id"])
    history = events.build(store, cfg, names, people, heroes)
    swing, per_swing, replays = swing_data(store, fc, maps, extra["live"], history, names, cfg, now)
    for t in teams:
        t["swing"] = per_swing.get(t["id"])
    report = cfg["root"] / "reports" / "backtest.json"
    data = {"title": c["title"], "demo": bool(store.meta("demo")), "generated": now, "data_through": fc.data_through,
            "model": fc.version, "maps_rated": len(maps), "teams": teams,
            "players": [p for p in everyone if p["maps"] >= c["player_min_maps"]], "player_days": c["player_window_days"],
            "marker_names": [[m[1], m[2]] for m in details.MARKERS], "scenarios": extra, "drafting": drafting, "habits": other, "swings": swing, "heroes": hero_tables(store, maps, cfg, now),
            "upcoming": [{**r, "why": reasons(fc, r)} for r in upcoming], "articles": articles(cfg), "skipped": skipped, "calendar": calendar(coming, resolve, cfg, now), "track": track_record(graded),
            "matchup": {"ids": ids, "p": np.round(fc.matrix(ids), 3).tolist() if len(ids) > 1 else []},
            "backtest": json.loads(report.read_text()) if report.exists() else None}
    if drafting:
        drafting["tested"] = (data["backtest"] or {}).get("stages")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    page = (Path(__file__).parent / "site.html").read_text(encoding="utf-8")
    if inline:
        data["events"], data["replays"] = history, replays
    text = json.dumps(data, separators=(",", ":"), default=int)
    if inline:
        page = page.replace('id="data">null<', 'id="data">' + text.replace("<", "\\u003c") + "<")
    else:
        (out / "data.json").write_text(text, encoding="utf-8")
        (out / "events.json").write_text(json.dumps(history, separators=(",", ":"), default=int), encoding="utf-8")
        (out / "replays").mkdir()
        for key, v in replays.items():
            (out / "replays" / f"{key}.json").write_text(json.dumps(v, separators=(",", ":"), default=int), encoding="utf-8")
        write_csv(out / "tournament_heroes.csv", [{"year": time.gmtime(e["stop"]).tm_year, "event": e["name"], **h} for e in history for h in e["heroes"]])
        write_csv(out / "tournament_players.csv", [{"year": time.gmtime(e["stop"]).tm_year, "event": e["name"], **p} for e in history for p in e["players"]])
        if drafting:
            write_csv(out / "draft_priority.csv", [{"window": w["label"], "maps": w["maps"], **h} for w in drafting["windows"] for h in w["heroes"]])
        write_csv(out / "teams.csv", teams)
        write_csv(out / "players.csv", everyone)   # everyone active, including small samples
        write_csv(out / "forecasts.csv", log)
        write_csv(out / "item_timings.csv", [
            {"window": w["label"], "hero": h["name"], "item": i[0], "bought_in_maps": i[1], "share_of_maps_pct": i[2],
             "fast_quarter_s": i[3], "median_s": i[4], "slow_quarter_s": i[5], "wins": i[6]}
            for w in data["heroes"] for h in w["heroes"] for i in h["items"]])
    (out / "index.html").write_text(page, encoding="utf-8")
    return data


def problems(data, maps, now):
    """Reasons not to publish. An empty list means the numbers look sane."""
    out, recent = [], maps[maps.start_time > now - 90 * DAY]
    if now - data["data_through"] > 5 * DAY:
        out.append(f"newest match is {(now - data['data_through']) / DAY:.0f} days old")
    if len(recent) >= 300 and not .42 < recent.radiant_win.mean() < .62:
        out.append(f"Radiant wins {recent.radiant_win.mean():.0%} of recent matches, which suggests bad data")
    if len(data["teams"]) < 10:
        out.append(f"only {len(data['teams'])} active teams")
    if not data["players"]:
        out.append("no player statistics")
    return out
