"""Upcoming series, from PandaScore's fixtures endpoint and/or data/fixtures.csv."""
import csv
import datetime as dt
import os
import re
import unicodedata

import requests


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


def from_pandascore(token=None, http=requests):
    token = token or os.environ.get("QquiqMy4WFnZOVbq-iSoVio4Js9BfsxGdjFJwVYNbMrJ3Wxp5UY", "")
    if not token:
        return []
    out = []
    for page in range(1, 6):
        r = http.get("https://api.pandascore.co/dota2/matches/upcoming", timeout=30,
                     params={"per_page": 100, "page": page}, headers={"Authorization": f"Bearer {token}"})
        if r.status_code != 200:
            raise RuntimeError(f"PandaScore returned HTTP {r.status_code}")
        body = r.json()
        for m in body:
            teams = [o["opponent"]["name"] for o in m.get("opponents") or [] if o.get("type") == "Team"]
            when = m.get("begin_at") or m.get("scheduled_at")
            if len(teams) == 2 and when and m.get("status") == "not_started" and m.get("number_of_games") in (1, 2, 3, 5):
                event = " ".join(x for x in ((m.get("league") or {}).get("name"), (m.get("serie") or {}).get("full_name")) if x)
                out.append({"fixture_id": f"ps-{m['id']}", "start": stamp(when), "a": teams[0], "b": teams[1],
                            "best_of": m["number_of_games"], "event": event})
        if len(body) < 100:
            break
    return out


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
