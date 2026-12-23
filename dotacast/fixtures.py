"""Upcoming series, from PandaScore's fixtures endpoint and/or data/fixtures.csv."""
import csv
import datetime as dt
import os
import re
import unicodedata

import requests

TIERS = ["s", "a", "b", "c", "d"]


def norm(name):
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(team|esports?|gaming|club)\b", " ", s)
    return re.sub(r"[^a-z0-9]", "", s) or re.sub(r"\W", "", str(name or "").lower())


def stamp(text):
    d = dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return int((d if d.tzinfo else d.replace(tzinfo=dt.UTC)).timestamp())


def from_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [{"fixture_id": r["fixture_id"], "start": stamp(r["start_utc"]), "a": r["team_a"].strip(),
                 "b": r["team_b"].strip(), "best_of": int(r["best_of"]), "event": r["event"]}
                for r in csv.DictReader(f) if r.get("fixture_id")]


def pages(path, token, http):
    for page in range(1, 6):
        r = http.get(f"https://api.pandascore.co/dota2/{path}", timeout=30,
                     params={"per_page": 100, "page": page}, headers={"Authorization": f"Bearer {token}"})
        if r.status_code != 200:
            raise RuntimeError(f"PandaScore returned HTTP {r.status_code}")
        body = r.json()
        yield from body
        if len(body) < 100:
            break


def event_name(league, serie):
    return " ".join(" ".join(x for x in ((league or {}).get("name"), (serie or {}).get("full_name")) if x).split())


def from_pandascore(token=None, http=requests):
    token = token or os.environ.get("PANDASCORE_TOKEN", "")
    if not token:
        return []
    out = []
    for m in pages("matches/upcoming", token, http):
        teams = [o["opponent"]["name"] for o in m.get("opponents") or [] if o.get("type") == "Team"]
        when = m.get("begin_at") or m.get("scheduled_at")
        if len(teams) == 2 and when and m.get("status") == "not_started" and m.get("number_of_games") in (1, 2, 3, 5):
            out.append({"fixture_id": f"ps-{m['id']}", "start": stamp(when), "a": teams[0], "b": teams[1],
                        "best_of": m["number_of_games"], "event": event_name(m.get("league"), m.get("serie"))})
    return out


def tournaments(token=None, http=requests):
    """Events under way or announced. PandaScore calls an event a serie and its stages tournaments."""
    token = token or os.environ.get("PANDASCORE_TOKEN", "")
    if not token:
        return None
    out = {}

    def event(serie, league):
        return out.setdefault(serie["id"], {
            "id": serie["id"], "name": event_name(league, serie), "start": serie.get("begin_at") and stamp(serie["begin_at"]),
            "stop": serie.get("end_at") and stamp(serie["end_at"]), "tier": None, "prize": None, "stages": {}, "teams": []})

    def stage(e, t):
        s = e["stages"].setdefault(t["id"], {"name": t.get("name") or "", "start": None, "stop": None})
        for k, v in (("start", t.get("begin_at")), ("stop", t.get("end_at"))):
            s[k] = stamp(v) if v else s[k]
        tier = t.get("tier")
        if tier in TIERS and (e["tier"] is None or TIERS.index(tier) < TIERS.index(e["tier"])):
            e["tier"] = tier
        e["prize"] = e["prize"] or t.get("prizepool")
    for when in ("running", "upcoming"):
        for s in pages(f"series/{when}", token, http):
            e = event(s, s.get("league"))
            for t in s.get("tournaments") or []:
                stage(e, t)
        for t in pages(f"tournaments/{when}", token, http):       # these carry the teams
            if t.get("serie"):
                e = event(t["serie"], t.get("league"))
                stage(e, t)
                e["teams"] += [x["name"] for x in t.get("teams") or [] if x.get("name") and x["name"] not in e["teams"]]
    for e in out.values():
        e["stages"] = sorted(e["stages"].values(), key=lambda s: (s["start"] is None, s["start"] or 0))
        starts, stops = ([s[k] for s in e["stages"] if s[k]] for k in ("start", "stop"))
        e["start"], e["stop"] = e["start"] or min(starts, default=None), max([*stops, e["stop"] or 0]) or None
    return sorted(out.values(), key=lambda e: (e["start"] is None, e["start"] or 0))


def announced(path):
    """Events entered by hand in data/calendar.csv, for what the feed does not list yet."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [{"id": -i, "name": r["name"], "start": r["start"] and stamp(r["start"] + "T12:00:00Z"), "stop": r["stop"] and stamp(r["stop"] + "T12:00:00Z"),
                 "tier": r["tier"] or None, "prize": r["prize"] or None, "stages": [], "teams": [t for t in r["teams"].split(";") if t],
                 "where": r["where"], "slots": int(r["slots"]) if r["slots"] else None, "note": r["note"], "source": r["source"]}
                for i, r in enumerate(csv.DictReader(f), 1)]


def merge(feed, listed):
    """The feed wins on dates and stages; the list fills gaps and adds events the feed does not have."""
    def key(name):
        return [w for w in re.findall(r"[a-z0-9]+", name.lower()) if not re.fullmatch(r"20\d\d", w)]
    out = [dict(e) for e in feed or []]
    for e in listed:
        same = next((x for x in out if key(x["name"]) == key(e["name"])), None)
        if same is None:
            out.append(e)
            continue
        for k, v in e.items():
            if k == "teams":
                have = {norm(t) for t in same["teams"]}
                same["teams"] = same["teams"] + [t for t in v if norm(t) not in have]
            elif not same.get(k):
                same[k] = v
    return sorted(out, key=lambda e: (not e["start"], e["start"] or 0))


class Resolver:
    """Match a fixture's team name to an OpenDota team id. Never guesses: no match means no forecast."""

    def __init__(self, store, aliases, maps, now, days=180):
        self.alias = {}
        if aliases.exists():
            with aliases.open(encoding="utf-8") as f:
                self.alias = {norm(r["name"]): int(r["team_id"]) for r in csv.DictReader(f) if r.get("team_id")}
        recent = maps[maps.start_time > now - days * 86400]
        games = recent.radiant_team_id.value_counts().add(recent.dire_team_id.value_counts(), fill_value=0)
        self.names = {}
        for tid, name, tag in store.db.execute("SELECT team_id, name, tag FROM teams"):
            if games.get(tid, 0) >= 5:
                self.names.setdefault(norm(name), []).append((games[tid], tid))

    def __call__(self, name):
        key = norm(name)
        if key in self.alias:
            return self.alias[key]
        found = sorted(self.names.get(key, []), reverse=True)
        if len(found) > 1 and found[0][0] < 3 * found[1][0]:
            return None                            # two active teams share this name: needs an alias
        return int(found[0][1]) if found else None
