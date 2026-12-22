"""Pull pro matches into the local store.

History comes through SQL in time windows. A window that times out is halved and
retried. Finished windows are recorded, so an interrupted backfill resumes where
it stopped. If SQL is unavailable, recent matches come from the ordinary endpoints.
"""
import datetime as dt
import json
import re
import time

from .opendota import QueryTimeout, QuotaExhausted
from .store import MATCH, PLAYER_SQL

DAY = 86400
MIN_WINDOW = DAY // 4
EXTRA_ITEMS = {"blink", "aghanims_shard"}         # worth timing, but not assembled from parts


def pull_items(api, store):
    """The items worth timing: anything assembled from parts at 1,400 gold or more, plus a few others."""
    store.upsert("items", [{"item": k, "name": v["dname"], "cost": v["cost"]} for k, v in api.items().items()
                           if re.fullmatch(r"[a-z0-9_]+", k) and v.get("dname") and v.get("cost")
                           and (k in EXTRA_ITEMS or (v["cost"] >= 1400 and v.get("components")))])


def rest_row(match_id, p):
    """The same columns as PLAYER_SQL, from an ordinary /matches/{id} reply."""
    def at(key, minute):
        log = p.get(key) or []
        return log[minute] if len(log) > minute else None
    row = {c: p.get(c) for c in PLAYER_SQL}
    return {**row, "match_id": match_id, "lh10": at("lh_t", 10), "dn10": at("dn_t", 10), "gold10": at("gold_t", 10),
            "xp10": at("xp_t", 10), "gold20": at("gold_t", 20),
            "buybacks": len(p.get("buyback_log") or []) if p.get("lh_t") else None}


def rest_purchases(match_id, p, wanted):
    first = {}
    for e in p.get("purchase_log") or []:
        if e["key"] in wanted:
            first[e["key"]] = min(e["time"], first.get(e["key"], e["time"]))
    return [{"match_id": match_id, "player_slot": p["player_slot"], "item": k, "t": t} for k, t in first.items()]


def pull_window(api, store, start, stop, items_from=0):
    try:
        matches = api.sql(f"select {','.join(MATCH)} from matches "
                          f"where start_time>={start} and start_time<{stop}")
        within = f"match_id in (select match_id from matches where start_time>={start} and start_time<{stop})"
        cols = ",".join(c if c == e else f"{e} {c}" for c, e in PLAYER_SQL.items())
        players = api.sql(f"select {cols} from player_matches where {within}")
        bought = []
        if stop > items_from:
            keys = ",".join(f"'{r[0]}'" for r in store.db.execute("SELECT item FROM items ORDER BY item"))
            bought = api.sql("select match_id,player_slot,p->>'key' item,min((p->>'time')::int) t "
                             f"from player_matches,unnest(purchase_log) p where {within} "
                             f"and p->>'key' in ({keys}) group by 1,2,3") if keys else []
    except QueryTimeout:
        if stop - start <= MIN_WINDOW:
            raise
        mid = (start + stop) // 2
        return pull_window(api, store, start, mid, items_from) + pull_window(api, store, mid, stop, items_from)
    store.upsert("purchases", bought)
    store.upsert("player_matches", players)      # players first: a match row means the pull is complete
    return store.upsert("matches", matches)


def event_code(row):
    """'Rr' = Roshan to Radiant, 'tower1d' = a tier-one tower taken by Dire, and so on; None if not needed."""
    kind, key = row["type"], row["key"] or ""
    if kind != "building_kill":
        side = {2: "r", 3: "d"}.get(row["team"])
        return side and ("R" if "ROSHAN" in kind else "T") + side
    what = re.search(r"(goodguys|badguys)_(tower\d|melee_rax|range_rax|fort)", key)
    return what and what[2].replace("_rax", "") + ("d" if what[1] == "goodguys" else "r")


def build_scenes(gold, events, counts):
    out = {r["match_id"]: {"match_id": r["match_id"], "gold": r["gold"], "events": [],
                           "kills_r": [], "kills_d": [], "smokes_r": [], "smokes_d": []} for r in gold if r["gold"]}
    for e in sorted(events, key=lambda e: e["t"]):
        code = event_code(e)
        if code and e["match_id"] in out:
            out[e["match_id"]]["events"].append([e["t"], code])
    for c in counts:
        if c["match_id"] in out:
            row = out[c["match_id"]][("smokes_" if c["smoke"] else "kills_") + ("r" if c["radiant"] else "d")]
            row.extend([0] * (int(c["win"]) + 1 - len(row)))
            row[int(c["win"])] += int(c["n"])
    return [{k: v if k == "match_id" else json.dumps(v, separators=(",", ":")) for k, v in s.items()} for s in out.values()]


def pull_scenes(api, store, start, stop):
    within = ("match_id in (select match_id from matches join leagues using(leagueid) where "
              f"start_time>={start} and start_time<{stop} and tier in ('premium','professional'))")
    counts = ("select match_id,player_slot<128 radiant,{smoke} smoke,greatest(0,(k->>'time')::int)/300 win,count(*) n "
              f"from player_matches,unnest({{log}}) k where {within} {{extra}} group by 1,2,3,4")
    try:
        gold = api.sql(f"select match_id,radiant_gold_adv gold from matches where {within} and radiant_gold_adv is not null")
        events = api.sql("select match_id,(o->>'time')::int t,o->>'type' as type,o->>'key' as key,(o->>'team')::int team "
                         f"from matches,unnest(objectives) o where {within} and o->>'type' in "
                         "('CHAT_MESSAGE_ROSHAN_KILL','CHAT_MESSAGE_MINIBOSS_KILL','building_kill')")
        n = api.sql(counts.format(smoke="false", log="kills_log", extra="") + " union all " +
                    counts.format(smoke="true", log="purchase_log", extra="and k->>'key'='smoke_of_deceit'"))
    except QueryTimeout:
        if stop - start <= MIN_WINDOW:
            raise
        mid = (start + stop) // 2
        return pull_scenes(api, store, start, mid) + pull_scenes(api, store, mid, stop)
    return store.upsert("scenes", build_scenes(gold, events, n))


def missing_windows(store, first, now, size, overlap, table="windows"):
    """Fixed windows from `first` to `now` not yet pulled, newest first."""
    first -= first % size                         # align, so the grid is the same on every run
    done = {tuple(r) for r in store.db.execute(f"SELECT start, stop FROM {table}")}
    todo, start = [], first
    while start < now:
        stop = start + size
        if (start, stop) not in done:
            todo.append((start, min(stop, now), stop <= now - overlap))
        start = stop
    return todo[::-1]


def pull_recent_rest(api, store, since, log=print):
    before, n = None, 0
    wanted = {r[0] for r in store.db.execute("SELECT item FROM items")}
    while True:
        page = api.pro_matches(before)
        if not page:
            break
        fresh = [m for m in page if m["start_time"] >= since]
        for m in fresh:
            if store.one("SELECT COUNT(*) FROM player_matches WHERE match_id=?", (m["match_id"],)) < 10:
                detail = api.match(m["match_id"])
                for p in detail.get("players", []):
                    store.upsert("player_matches", [rest_row(m["match_id"], p)])
                    store.upsert("purchases", rest_purchases(m["match_id"], p, wanted))
        n += store.upsert("matches", fresh)
        if len(fresh) < len(page):
            break
        before = page[-1]["match_id"]
    log(f"  {n} maps through the ordinary endpoints")
    return n


def pull_reference(api, store, log=print):
    store.upsert("leagues", api.leagues())
    store.upsert("heroes", api.heroes())
    store.upsert("players", api.pro_players())
    store.upsert("patches", [{"patch": p["name"], "start_time": int(dt.datetime.fromisoformat(
        p["date"].replace("Z", "+00:00")).timestamp())} for p in api.patches()])
    # OpenDota's list of professionals has gaps. Regulars it lacks get their Steam display name.
    for (acc,) in store.db.execute(
            """SELECT p.account_id FROM player_matches p JOIN matches m USING(match_id) JOIN leagues l USING(leagueid)
               WHERE p.account_id > 0 AND m.start_time > ? AND l.tier != 'excluded'
                 AND p.account_id NOT IN (SELECT account_id FROM players WHERE name IS NOT NULL AND name != '')
               GROUP BY 1 HAVING COUNT(*) >= 20 ORDER BY COUNT(*) DESC LIMIT 100""", (int(time.time()) - 180 * DAY,)).fetchall():
        try:
            name = (api.player(acc).get("profile") or {}).get("personaname")
        except QuotaExhausted:
            raise
        except RuntimeError:
            continue                              # a missing name must not stop the run
        if name:
            store.upsert("players", [{"account_id": acc, "name": name}])
    unnamed = {r[0] for r in store.db.execute(
        """SELECT DISTINCT t FROM (SELECT radiant_team_id t, start_time s FROM matches
           UNION ALL SELECT dire_team_id, start_time FROM matches)
           WHERE t > 0 AND s > ? AND t NOT IN (SELECT team_id FROM teams)""", (int(time.time()) - 400 * DAY,))}
    recent = {r[0] for r in store.db.execute(
        """SELECT radiant_team_id FROM matches WHERE start_time > ?1 AND radiant_team_id > 0
           UNION SELECT dire_team_id FROM matches WHERE start_time > ?1 AND dire_team_id > 0""",
        (int(time.time()) - 7 * DAY,))}           # teams rename often, so refresh the active ones
    ids = sorted(unnamed | recent)
    for i in range(0, len(ids), 200):
        batch = ",".join(map(str, ids[i:i + 200]))
        try:
            store.upsert("teams", api.sql(f"select team_id,name,tag from teams where team_id in ({batch})"))
        except (RuntimeError, QueryTimeout) as e:
            if isinstance(e, QuotaExhausted):
                raise
            for page in range(3):                 # best-rated 3,000 teams cover every active side
                store.upsert("teams", api.team_page(page))
            break
    log(f"  names refreshed for {len(ids)} teams")


def run(api, store, cfg, now=None, log=print):
    """Returns True when the whole requested history is in place."""
    now = int(now or time.time())
    c = cfg["data"]
    if store.meta("demo"):
        raise SystemExit("This database holds demo data. Delete it before pulling real matches.")
    todo = missing_windows(store, now - c["history_days"] * DAY, now, c["window_days"] * DAY, c["overlap_days"] * DAY)
    complete = True
    try:
        pull_items(api, store)
        for i, (start, stop, final) in enumerate(todo, 1):
            label = dt.datetime.fromtimestamp(start, dt.UTC).date()
            try:
                n = pull_window(api, store, start, stop, now - c["item_history_days"] * DAY)
            except QuotaExhausted:
                raise
            except (RuntimeError, QueryTimeout) as e:
                complete = False
                log(f"[{i}/{len(todo)}] {label}: bulk pull failed ({e})")
                if i == 1:
                    last = store.one("SELECT MAX(start_time) FROM matches") or 0
                    pull_recent_rest(api, store, max(last - c["overlap_days"] * DAY, now - 10 * DAY), log)
                continue
            if final:
                store.upsert("windows", [{"start": start, "stop": stop}])
            log(f"[{i}/{len(todo)}] {label}: {n} maps")
        pull_reference(api, store, log)
        todo = missing_windows(store, now - c["history_days"] * DAY, now, c["window_days"] * DAY,
                               c["overlap_days"] * DAY, "scene_windows")
        for i, (start, stop, final) in enumerate(todo, 1):
            try:
                n = pull_scenes(api, store, start, stop)
            except QuotaExhausted:
                raise
            except (RuntimeError, QueryTimeout) as e:
                complete = False
                log(f"[timelines {i}/{len(todo)}] failed ({e})")
                continue
            if final:
                store.upsert("scene_windows", [{"start": start, "stop": stop}])
            log(f"[timelines {i}/{len(todo)}] {dt.datetime.fromtimestamp(start, dt.UTC).date()}: {n} maps")
    except QuotaExhausted as e:
        log(f"{e}. Progress is saved; the next run continues from here.")
        return False
    store.meta("last_ingest", now)
    return complete
