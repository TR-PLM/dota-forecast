"""SQLite storage. Every write is an upsert, so re-running a pull is always safe."""
import sqlite3
from pathlib import Path

import pandas as pd

MATCH = ["match_id", "start_time", "duration", "radiant_win", "radiant_team_id", "dire_team_id",
         "series_id", "series_type", "leagueid", "radiant_score", "dire_score"]
# column -> how OpenDota's SQL produces it. Element 11 of a per-minute array is minute 10.
# Everything from lane_role down exists only once OpenDota has parsed the replay.
PLAYER_SQL = {c: c for c in (
    "match_id", "player_slot", "account_id", "hero_id", "kills", "deaths", "assists", "gold_per_min",
    "xp_per_min", "last_hits", "denies", "hero_damage", "tower_damage", "hero_healing", "net_worth",
    "lane_role", "obs_placed", "sen_placed", "camps_stacked", "rune_pickups", "stuns",
    "firstblood_claimed", "towers_killed", "roshans_killed", "teamfight_participation")} | {
    "lh10": "lh_t[11]", "dn10": "dn_t[11]", "gold10": "gold_t[11]", "xp10": "xp_t[11]", "gold20": "gold_t[21]",
    # an empty log and an unparsed match both give NULL length, so tell them apart
    "buybacks": "case when lh_t is null then null else coalesce(array_length(buyback_log,1),0) end"}
PLAYER = list(PLAYER_SQL)
TABLES = {
    "matches": (MATCH, "match_id"),
    "player_matches": (PLAYER, "match_id, player_slot"),
    "purchases": (["match_id", "player_slot", "item", "t"], "match_id, player_slot, item"),
    "items": (["item", "name", "cost"], "item"),
    # One row per parsed map. gold: Radiant's lead at each minute. events: [second, code] where the code is
    # R/T (Roshan, Tormentor) or a building, then r or d for the side that took it. The four count
    # columns hold totals per five-minute window. All are JSON text.
    "scenes": (["match_id", "gold", "events", "kills_r", "kills_d", "smokes_r", "smokes_d"], "match_id"),
    # fights: [start, last death, Radiant deaths, Dire deaths, Radiant's gold swing, Radiant and Dire heroes involved, buybacks]
    "fights": (["match_id", "fights"], "match_id"),
    "fight_windows": (["start", "stop"], "start, stop"),
    # draft: "b0:14,p1:8,..." in the order played. b or p, then 0 for Radiant or 1 for Dire, then the hero.
    "drafts": (["match_id", "draft"], "match_id"),
    "draft_windows": (["start", "stop"], "start, stop"),
    "bans": (["match_id", "bans"], "match_id"),
    "event_done": (["leagueid", "start", "stop"], "leagueid"),
    "scene_windows": (["start", "stop"], "start, stop"),
    "leagues": (["leagueid", "tier", "name"], "leagueid"),
    "teams": (["team_id", "name", "tag"], "team_id"),
    "players": (["account_id", "name", "country_code"], "account_id"),
    "heroes": (["id", "localized_name"], "id"),
    "patches": (["patch", "start_time"], "patch"),
    "windows": (["start", "stop"], "start, stop"),
    "meta": (["key", "value"], "key"),
}


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        for name, (cols, key) in TABLES.items():
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {name} ({', '.join(cols)}, PRIMARY KEY ({key}))")
        self.db.execute("CREATE INDEX IF NOT EXISTS matches_time ON matches(start_time)")

    def upsert(self, table, rows):
        cols = TABLES[table][0]
        marks = ",".join("?" * len(cols))
        data = [tuple(int(v) if isinstance(v, bool) else v for v in (r.get(c) for c in cols)) for r in rows]
        with self.db:
            self.db.executemany(f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({marks})", data)
        return len(data)

    def frame(self, sql, params=()):
        return pd.read_sql_query(sql, self.db, params=params)

    def one(self, sql, params=()):
        row = self.db.execute(sql, params).fetchone()
        return row[0] if row else None

    def meta(self, key, value=None):
        if value is not None:
            self.upsert("meta", [{"key": key, "value": str(value)}])
        return self.one("SELECT value FROM meta WHERE key=?", (key,))


def load_maps(store, cfg, every=False):
    """Finished maps between two known teams in the configured tiers, oldest first.

    every=True keeps all leagues. Only grading uses it: a published forecast is scored
    whatever the event, even one too small to feed the ratings.
    """
    df = store.frame("""SELECT m.*, l.tier, l.name AS league FROM matches m
                        LEFT JOIN leagues l USING(leagueid)
                        WHERE m.radiant_win IS NOT NULL AND m.radiant_team_id > 0 AND m.dire_team_id > 0
                          AND m.radiant_team_id != m.dire_team_id AND m.duration > 0
                        ORDER BY m.start_time, m.match_id""")
    if every:
        return df.reset_index(drop=True)
    # older maps are kept only for tournament history and must not feed the ratings
    df = df[df.start_time > df.start_time.max() - (cfg["data"]["history_days"] + 15) * 86400]
    df = df[df.tier.isin(cfg["data"]["tiers"])]
    df = df[~df.league.fillna("").str.contains(cfg["data"]["exclude_leagues"], regex=True)]
    patches = store.frame("SELECT patch, start_time AS patch_start FROM patches ORDER BY start_time")
    if len(patches) and len(df):
        df = pd.merge_asof(df, patches, left_on="start_time", right_on="patch_start", direction="backward")
    else:
        df["patch"] = "unknown"
    df["patch"] = df["patch"].fillna("unknown")
    return df.reset_index(drop=True)


def load_lineups(store, match_ids):
    """{match_id: (radiant accounts, dire accounts)}; incomplete or anonymous lineups are left out."""
    wanted, sides = set(match_ids), {}
    for mid, slot, acc in store.db.execute("SELECT match_id, player_slot, account_id FROM player_matches"):
        if mid in wanted and acc:
            sides.setdefault(mid, ([], []))[0 if slot < 128 else 1].append(acc)
    return {m: (tuple(sorted(r)), tuple(sorted(d))) for m, (r, d) in sides.items()
            if len(set(r)) == 5 and len(set(d)) == 5}
