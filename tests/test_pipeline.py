import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dotacast import backtest, conditions, config, demo, details, drafts, events, fixtures, forecast, habits, ingest, publish, scenarios, signals, swings
from dotacast.model import fit, predict_map, series, usable
from dotacast.opendota import OpenDota, QueryTimeout, QuotaExhausted
from dotacast.ratings import FEATURES, Ratings, replay
from dotacast.store import Store, load_lineups, load_maps

ROOT = Path(__file__).parent.parent
END = 1_797_000_000
DAY = 86400


@pytest.fixture(scope="module")
def cfg():
    return config.load(ROOT / "config.toml")


@pytest.fixture(scope="module")
def league(tmp_path_factory, cfg):
    st, truth, roster = demo.world(tmp_path_factory.mktemp("w") / "d.sqlite", days=700, teams=24, per_day=6)
    maps = load_maps(st, cfg)
    return st, maps, load_lineups(st, maps.match_id), truth, signals.facts(st, maps.match_id)


# ---- the maths -----------------------------------------------------------------

def test_series_probabilities():
    assert series(.6, 1)[0] == pytest.approx(.6)
    assert series(.6, 3)[0] == pytest.approx(.648)
    assert series(.6, 5)[0] == pytest.approx(.68256)
    a, draw, b = series(.6, 2)                          # fewer draws than independent maps, but the same chance per map
    assert .38 < draw < .47 and a + draw / 2 == pytest.approx(.6, abs=1e-4) and series(.4, 2)[2] == pytest.approx(a)
    assert sum(series(.37, 5)) == pytest.approx(1)


def test_forecast_does_not_depend_on_team_order(league, cfg):
    _, maps, lineups, _, seen = league
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    a, b = [t for t in fc.ratings.teams if fc.ready(t)][:2]
    assert fc.map_p(a, b) + fc.map_p(b, a) == pytest.approx(1)


def test_beating_someone_raises_rating():
    r = Ratings()
    x, y = (1, 2, 3, 4, 5), (6, 7, 8, 9, 10)
    r.update(0, 1, 2, 1, x, y)
    assert r.teams[1].elo > 1500 > r.teams[2].elo
    assert r.players[1].elo > 1500 > r.players[6].elo


def test_rating_follows_players_to_a_new_team():
    r = Ratings()
    stars, others = (1, 2, 3, 4, 5), (6, 7, 8, 9, 10)
    for i in range(40):
        r.update(i, 1, 2, 1, stars, others)
    assert r.team(99, stars).elo > 1600


# ---- no look-ahead ---------------------------------------------------------------

def test_features_ignore_the_future(league, cfg):
    """Scramble every result after a cut-off: features up to it must not move."""
    _, maps, lineups, _, seen = league
    cut = int(maps.start_time.quantile(.6))
    changed = maps.copy()
    late = changed.start_time > cut
    changed.loc[late, "radiant_win"] = 1 - changed.loc[late, "radiant_win"]
    late_ids, altered = set(changed.match_id[late]), {}
    for m, f in seen.items():                       # scramble what happened inside those maps too
        altered[m] = {**f, "lead10": 5.0, "lead20": -9.0, "roshan": 1} if m in late_ids else f
    _, _, x = signals.replay_all(maps, lineups, cfg["ratings"], seen)
    _, _, y = signals.replay_all(changed, lineups, cfg["ratings"], altered)
    before, cols = x.series_start <= cut, FEATURES + signals.PRE + signals.DRAFT
    assert np.allclose(x.loc[before, cols], y.loc[before, cols], equal_nan=True)
    assert not np.allclose(x.loc[~before, cols], y.loc[~before, cols], equal_nan=True)


def test_later_maps_of_a_series_do_not_see_earlier_ones(league, cfg):
    _, maps, lineups, _, seen = league
    _, rows = replay(maps, lineups, cfg["ratings"])
    for _, g in list(rows[rows.best_of == 5].groupby("series"))[:50]:
        sign = np.where(g.radiant == g.radiant.iloc[0], 1, -1)
        assert np.ptp(g.d_team * sign) < 1e-9


# ---- does it work when the truth is known? ---------------------------------------

def test_model_recovers_known_strengths(league, cfg):
    _, maps, lineups, truth, seen = league
    c = {**cfg, "model": {**cfg["model"], "backtest_days": 240}}
    report, pred = backtest.run(maps, lineups, c, seen)
    m = report["maps"]
    oracle = backtest.scores(pred.won, pred.match_id.map(truth))["log_loss"]
    assert oracle < m["logistic"]["log_loss"] < m["coin"]["log_loss"]
    assert np.corrcoef(pred.logistic, pred.match_id.map(truth))[0, 1] > .75


# ---- fetching --------------------------------------------------------------------

class Reply:
    def __init__(self, code, body):
        self.status_code, self.body, self.text = code, body, json.dumps(body)

    def json(self):
        return self.body


class Http:
    def __init__(self, *replies):
        self.replies, self.headers, self.calls = list(replies), {}, []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return self.replies.pop(0)


def client(*replies):
    return OpenDota(key="", session=Http(*replies), sleep=lambda s: None)


def test_client_errors():
    assert client(Reply(503, {"error": "explorer is busy"}), Reply(200, {"rows": [1], "err": None})).sql("select 1") == [1]
    with pytest.raises(QueryTimeout):
        client(Reply(400, {"err": "error: canceling statement due to statement timeout"})).sql("x")
    with pytest.raises(QuotaExhausted):
        client(Reply(429, {"error": "daily api limit exceeded"})).sql("x")


def test_key_never_appears_in_errors():
    api = OpenDota(key="SECRET", session=Http(Reply(403, {"error": "no"})), sleep=lambda s: None)
    with pytest.raises(RuntimeError) as e:
        api.sql("select 1")
    assert "SECRET" not in str(e.value)


class FakeApi:
    """Behaves like the real service over a small set of matches."""
    def __init__(self, now, limit_days=None, quota=10 ** 9):
        self.rows = [dict(match_id=i, start_time=now - i * DAY, duration=2000, radiant_win=True, radiant_team_id=1,
                          dire_team_id=2, series_id=0, series_type=0, leagueid=1, radiant_score=1, dire_score=0)
                     for i in range(1, 100)]
        self.limit, self.quota, self.windows, self.event_queries = limit_days, quota, 0, []

    def sql(self, q):
        import re
        self.quota -= 1
        if self.quota < 0:
            raise QuotaExhausted("limit")
        if "from teams" in q:
            return [{"team_id": 1, "name": "One", "tag": "1"}, {"team_id": 2, "name": "Two", "tag": "2"}]
        if ("picks_bans" in q and "string_agg" not in q) or "leagueid in (" in q or "between" in q:
            a, b = 0, 0
        else:
            a, b = (int(re.search(p, q)[1]) for p in (r"start_time>=(\d+)", r"start_time<(\d+)"))
        if self.limit and b - a > self.limit * DAY:
            raise QueryTimeout("statement timeout")
        self.windows += 1
        got = [m for m in self.rows if a <= m["start_time"] < b]
        if "leagueid in (65001" in q:
            return [dict(match_id=5000 + i, start_time=(1345000000 if i < 40 else 1300000000) + i * 3600, duration=2000, radiant_win=True,
                         radiant_team_id=11, dire_team_id=12, series_id=9, series_type=2, leagueid=65001, radiant_score=1, dire_score=0) for i in range(70)]
        if "between" in q:                       # details for the events
            self.event_queries.append(q)
            return [{"match_id": 5001, "hero_id": 3, "team": 1}] if "picks_bans" in q else []
        if "string_agg" in q:
            return [{"match_id": m["match_id"], "draft": "b0:3,p1:7"} for m in got]
        if "teamfights" in q:
            return [{"match_id": m["match_id"], "s": 600, "e": 630, "dr": "1", "dd": "3", "g": "900", "nr": 5, "nd": 4, "b": 0} for m in got]
        if "radiant_gold_adv" in q:
            return [{"match_id": m["match_id"], "gold": [0, 100, -50]} for m in got]
        if "objectives" in q:
            return [{"match_id": m["match_id"], "t": 1200, "type": "CHAT_MESSAGE_ROSHAN_KILL", "key": None, "team": 2} for m in got]
        if "kills_log" in q:
            return [{"match_id": m["match_id"], "radiant": True, "smoke": False, "win": 2, "n": "3"} for m in got]
        if "purchase_log" in q:
            return [{"match_id": m["match_id"], "player_slot": 0, "item": "blink", "t": 700} for m in got]
        if "player_matches" in q:
            return [{"match_id": m["match_id"], "player_slot": s, "account_id": s + 1} for m in got for s in (*range(5), *range(128, 133))]
        return got

    def leagues(self): return [{"leagueid": 1, "tier": "premium", "name": "L"}]
    def items(self): return {"blink": {"dname": "Blink Dagger", "cost": 2250}, "branches": {"dname": "Iron Branch", "cost": 50},
                             "x'; drop": {"dname": "Bad", "cost": 9000, "components": ["y"]}}
    def heroes(self): return []
    def pro_players(self): return [{"account_id": 1, "name": "Known"}]
    def player(self, acc): return {"profile": {"personaname": f"steam{acc}"}}
    def patches(self): return [{"name": "7.42", "date": "2026-11-18T21:28:07.019Z"}]


def small(cfg):
    return {**cfg, "data": {**cfg["data"], "history_days": 90}}


def test_ingest_splits_resumes_and_repeats_safely(tmp_path, cfg, monkeypatch):
    st, c = Store(tmp_path / "x.sqlite"), small(cfg)
    assert ingest.run(FakeApi(END, quota=4), st, c, now=END, log=lambda *_: None) is False
    part = st.one("SELECT COUNT(*) FROM matches")
    assert 0 < part < 90
    api = FakeApi(END, limit_days=4)
    assert ingest.run(api, st, c, now=END, log=lambda *_: None) is True
    event = [r[0] for r in st.db.execute("SELECT start_time FROM matches WHERE leagueid=65001")]
    assert len(event) == 40 and min(event) >= 1345000000              # the qualifier block is dropped
    assert st.one("SELECT bans FROM bans WHERE match_id=5001") == "[[3,1]]" and st.one("SELECT COUNT(*) FROM event_done") == 1
    full = st.one("SELECT COUNT(*) FROM matches WHERE leagueid=1")
    assert full >= 90
    assert st.one("SELECT COUNT(*) FROM player_matches") == full * 10
    assert st.one("SELECT COUNT(*) FROM purchases") == full
    assert st.one("SELECT fights FROM fights LIMIT 1") == "[[600,630,1,3,900,5,4,0]]"
    assert st.one("SELECT COUNT(*) FROM scenes") == full == st.one("SELECT COUNT(*) FROM drafts")
    assert st.db.execute("SELECT events, kills_r FROM scenes").fetchone() == ('[[1200,"Rr"]]', "[0,0,3]")
    assert [r[0] for r in st.db.execute("SELECT item FROM items")] == ["blink"]
    monkeypatch.setattr(ingest.time, "time", lambda: END)
    ingest.pull_reference(api, st, lambda *_: None)
    assert dict(st.db.execute("SELECT account_id, name FROM players WHERE account_id < 3")) == {1: "Known", 2: "steam2"}
    again = FakeApi(END)
    ingest.run(again, st, c, now=END, log=lambda *_: None)
    assert st.one("SELECT COUNT(*) FROM matches WHERE leagueid=1") == full and again.windows <= 9


def test_streamer_leagues_are_left_out(league):
    st, maps, _, _, seen = league
    st.upsert("matches", [dict(match_id=1, start_time=END, duration=9, radiant_win=1, radiant_team_id=100, dire_team_id=101,
                               series_id=0, series_type=0, leagueid=3, radiant_score=0, dire_score=0)])
    assert 1 not in set(load_maps(st, config.load(ROOT / "config.toml")).match_id)


def test_timeline_rows():
    ev = [{"match_id": 1, "t": 900, "type": "building_kill", "key": "npc_dota_goodguys_tower1_mid", "team": None},
          {"match_id": 1, "t": 800, "type": "CHAT_MESSAGE_MINIBOSS_KILL", "key": None, "team": 3},
          {"match_id": 1, "t": 950, "type": "building_kill", "key": "npc_dota_badguys_melee_rax_bot", "team": None}]
    n = [{"match_id": 1, "radiant": False, "smoke": True, "win": 1, "n": "2"}, {"match_id": 1, "radiant": False, "smoke": True, "win": 0, "n": 1}]
    row, = ingest.build_scenes([{"match_id": 1, "gold": [0, 5]}, {"match_id": 2, "gold": None}], ev, n)
    assert json.loads(row["events"]) == [[800, "Td"], [900, "tower1d"], [950, "meleer"]]
    assert json.loads(row["smokes_d"]) == [1, 2] and row["kills_r"] == "[]"


def test_single_match_reply_gives_the_same_columns():
    p = {"player_slot": 0, "lh_t": list(range(30)), "gold_t": list(range(0, 3000, 100)), "buyback_log": [{"time": 9}],
         "purchase_log": [{"time": 800, "key": "blink"}, {"time": 700, "key": "blink"}, {"time": 1, "key": "tango"}]}
    row = ingest.rest_row(5, p)
    assert (row["lh10"], row["gold10"], row["gold20"], row["buybacks"], row["dn10"]) == (10, 1000, 2000, 1, None)
    assert ingest.rest_row(5, {"player_slot": 0})["buybacks"] is None          # unparsed is unknown, not zero
    assert ingest.rest_purchases(5, p, {"blink"}) == [{"match_id": 5, "player_slot": 0, "item": "blink", "t": 700}]


# ---- gameplay markers and items --------------------------------------------------

def test_markers_and_items_agree_with_a_hand_count(league):
    st, maps, _, _, seen = league
    now = int(maps.start_time.max()) + DAY
    pm = details.rows(st, maps, now, 120)
    acc = int(pm.account_id.iloc[0])
    mine = pm[pm.account_id == acc]
    cells = dict(zip([m[0] for m in details.MARKERS], details.player_markers(pm, 20)[acc]))
    assert cells["kda"][0] == round((mine.kills.sum() + mine.assists.sum()) / mine.deaths.sum(), 2)
    assert cells["lh10"][0] == round(mine.lh10.mean())             # maps without a parsed replay are ignored
    assert mine.lh10.isna().any()
    assert np.allclose(pm.groupby("match_id").lead10.mean().dropna(), 0)   # one side's lead is the other's deficit
    b = details.bought(st, pm)
    hero = details.hero_builds(pm, b, {}, {i: 5000 for i in b.item.unique()}, 2200, 10)[0]
    item = hero["items"][0]
    x = b[(b.hero_id == hero["id"]) & (b.item == item[0])]
    assert item[1] == len(x) and item[4] == round(x.t.median()) and item[6] == x.won.sum()


def test_scenarios(league, cfg):
    st, maps, lineups, _, seen = league
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    s = scenarios.load_scenes(st, maps, fc.prior)
    live = scenarios.live_model(s)
    assert [m["minute"] for m in live["minutes"]][:3] == [10, 15, 20]
    assert all(m["w"][0] > 0 for m in live["minutes"])                        # being ahead helps
    assert all(m["breaks"][0] < m["breaks"][1] < m["breaks"][2] for m in live["minutes"])
    g = s.iloc[0]
    snap = scenarios.snapshot(s.iloc[:1], 10).iloc[0]
    assert snap.lead == g.gold[10] / 1000
    toy = s.iloc[:1].copy()
    toy["events"] = [[[500, "Rd"], [1000, "Rr"], [1100, "meleer"]]]
    toy["duration"], toy["gold"] = 3000, [list(range(0, 50000, 1000))]
    at = [scenarios.snapshot(toy, m).iloc[0] for m in (10, 20, 25)]
    assert [x.aegis for x in at] == [-1, 1, 0] and [x.rax for x in at] == [0, 1, 1] and at[1].swing == 5
    rows = scenarios.team_rows(s)
    assert rows.groupby("match_id").won.sum().eq(1).all()
    assert rows.groupby("match_id").rosh_first.sum(min_count=2).dropna().eq(1).all()
    league_avg, books = scenarios.playbooks(s, int(maps.start_time.max()), 180)
    book = next(iter(books.values()))
    assert sum(x[0] for x in book["length"]) == book["maps"]


def test_reasons_add_up_to_the_forecast(league, cfg):
    _, maps, lineups, _, seen = league
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    assert sorted(sum(forecast.REASONS.values(), [])) == sorted(fc.cols)          # nothing left out or counted twice
    a, b = [t for t in fc.ratings.teams if fc.ready(t)][:2]
    x, y = fc.reasons(a, b)["points"], fc.reasons(b, a)["points"]
    assert 50 + sum(x.values()) == pytest.approx(100 * fc.map_p(a, b), abs=.4)
    assert all(x[k] == pytest.approx(-y[k], abs=.11) for k in x)


def test_articles_have_every_number(cfg):
    found = publish.articles(cfg)
    assert [a["id"] for a in found] == ["closing", "bogey-teams"]
    for a in found:
        text = " ".join(a["body"])
        assert "{" not in text and "\u2014" not in text and text.count("[chart]") == 1 and a["chart"] and a["author"]


def test_series_that_leave_the_feed_are_hidden():
    log = [{"fixture_id": i, "start": t, "p": p} for i, t, p in (("a", 50, 1), ("b", 300, 1), ("c", 200, 1), ("b", 250, 2))]
    show = lambda listed: [(r["fixture_id"], r["p"]) for r in publish.still_on(log, 100, listed)]
    assert show(None) == [("c", 1), ("b", 2)]                 # feed down: keep everything, latest version only
    assert show({"b"}) == [("b", 2)] and show(set()) == []


def test_win_chance_through_a_match(league, cfg):
    st, maps, lineups, _, seen = league
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    s = scenarios.load_scenes(st, maps, fc.prior)
    live = scenarios.live_model(s)
    chances = swings.curves(live, s)
    g = s.iloc[0]
    assert chances[g.match_id][0] == pytest.approx(min(.98, max(.02, g.prior)))        # starts at the forecast
    snap, w = scenarios.snapshot(s.iloc[:1], 20), live["minutes"][2]                    # and agrees with the Scenarios tab
    z = w["b"] + sum(a * float(snap[c].iloc[0]) for a, c in zip(w["w"], scenarios.STATE))
    assert chances[g.match_id][20] == pytest.approx(1 / (1 + np.exp(-z)))
    ev = [[500, "Rd"], [900, "Rr"], [1100, "meleer"]]
    x = swings.state([0] * 30, ev, 1700)
    assert len(x) == 29 and list(x[[9, 13, 15, 19, 20], 3]) == [-1, -1, 1, 1, 0] and list(x[[18, 19], 2]) == [0, 1]
    p = np.array([.5] * 10 + [.8] * 10 + [.3, 1.0])
    found = swings.moments(p, [[570, "Rd"]], [[560, 600, 1, 4, 900, 5, 5, 0]])
    assert [(a, z) for a, z, *_ in found] == [(9, 11), (20, 21)] and found[0][2] == pytest.approx(.3)
    assert found[0][3] == [["f", 1, 4, 1], ["d", [["Roshan", 1]]]] and found[1][3] == [["end"]]
    # the two teams' records mirror each other, so nothing is won or deserved twice
    luck = swings.team_luck(s, chances, 1)
    n = sum(len(chances[i]) > 20 for i in s.match_id)
    assert sum(v[0] for v in luck.values()) == 2 * n and sum(v[1] for v in luck.values()) == n
    assert sum(v[2] for v in luck.values()) == pytest.approx(n, abs=2)
    c = swings.crossings(s, chances)
    assert sum(r[3] == "closed" for r in c) == sum(r[3] == "rescued" for r in c)


def test_conditions_count_only_what_was_known_and_recover_real_rates():
    import pandas as pd
    m = pd.DataFrame([dict(match_id=i, start_time=i) for i in (1, 2, 3)])
    five = lambda k, h: {k + i: h + i for i in range(5)}
    k = conditions.familiarity(m, {1: {"r": five(10, 1), "d": five(20, 6)}, 2: {"r": five(10, 1), "d": five(20, 1)}, 3: {"r": five(20, 1), "d": five(10, 6)}})
    assert k[1] == (0, 0) and k[2] == (1, 0) and k[3] == (1, 0)                       # a match never counts toward itself
    gold = [0, -1200, -400] + [500] * 27 + [-6000] + [9000] * 5                       # one dip early, a bigger one late
    s = pd.DataFrame([dict(match_id=1, start_time=0, gold=gold, duration=2100, radiant_win=1, prior=.6)])
    a, b = conditions.table(s, {1: (8, 3)}, {(1, True): -2}, warm=0).itertuples(index=False)
    assert (a.won, a.known, a.late, a.early, a.all, a.length) == (1, 5, -2, 1.2, 6, 35) and (b.won, b.known, b.early, b.all) == (0, -5, .5, 9)
    # made-up results where staying close early is worth a known amount
    r = np.random.default_rng(1)
    n = 30000
    z, near = r.normal(0, .8, n), r.random(n) < .4
    t = pd.DataFrame(dict(id=range(n), t=np.sort(r.random(n)) * 400 * 86400, z=z, p=1 / (1 + np.exp(-z)), known=0.0, late=np.nan, early=np.where(near, .1, 9), all=9.0, length=33.0))
    t["won"] = (r.random(n) < 1 / (1 + np.exp(-(z + np.where(near, 1.5, -1))))).astype(int)
    cells = conditions.fit(t)
    w, margin, often = conditions.chance(cells["0_0_5_0"], .5)
    assert w == pytest.approx(1 / (1 + np.exp(-1.5)), abs=.02) and often == pytest.approx(.4, abs=.02) and 0 < margin < .15
    assert conditions.chance(cells["0_0_0_0"], .5)[2] > .99 and "0_1_0_0" not in cells and "0_0_0_5" not in cells
    assert conditions.recipe(cells, .5, .75)[0] == "0_0_1_0" and conditions.recipe(cells, .5, .97) is None
    assert all(abs(said - won) < .04 for _, _, said, won in conditions.tested(t))


def test_fights_add_up():
    import pandas as pd
    m = pd.DataFrame([dict(match_id=1, radiant_team_id=10, dire_team_id=20, radiant_win=1, duration=2400)])
    fights = {1: [[600, 630, 1, 3, 900, 5, 5, 0], [1200, 1230, 2, 2, -400, 5, 5, 0]]}
    f = scenarios.fight_rows(fights, m, {1: [[700, "tower1r"], [1250, "Rd"]]})
    r, d = f[f.team == 10], f[f.team == 20]
    assert list(r.won_fight) == [1, 0] and list(d.won_fight) == [0, 1]        # equal deaths: gold decides
    assert list(r.took) == [True, False] and list(d.took) == [False, True] and list(r.near_rosh) == [False, True]


def test_event_statistics(league, cfg):
    st, maps, _, _, _ = league
    m = maps.tail(60).reset_index(drop=True)
    st.upsert("bans", [{"match_id": int(i), "bans": "[[1,0],[2,1]]"} for i in m.match_id])
    names = dict(st.db.execute("SELECT team_id, name FROM teams"))
    pm = details.derive(st, m)
    sc = scenarios.load_scenes(st, m, dict.fromkeys(m.match_id, .5))
    d = events.describe({"leagueid": 1, "kind": "Majors", "name": "Demo"}, m, pm, sc, scenarios.load_fights(st, m.match_id),
                        [[[1, 0], [2, 1]]] * len(m), names, {}, {})
    assert sum(h["picks"] for h in d["heroes"]) == 600 and sum(t["won"] for t in d["teams"]) == 60
    assert d["champion"] and d["champion"] != d["second"]
    longest = next(r for r in d["records"] if r[0] == "Longest match")
    assert longest[2] == m.duration.max()
    st.db.execute("DELETE FROM bans")


def test_main_stage_ignores_qualifiers():
    day = 86400
    qualifier, main = [i * 3600 for i in range(60)], [60 * day + i * 3600 for i in range(100)]
    assert events.main_stage(qualifier + main) == (main[0], main[-1])
    assert events.main_stage(main + [main[-1] + 20 * day]) == (main[0], main[-1])      # a stray later map is ignored


# ---- fixtures, forecasts, grading ------------------------------------------------

def test_old_names_and_show_matches(cfg):
    then = events.names_then(cfg, {39: "Now", 2163: "Team Liquid"}, events.day("2015-08-09"))
    assert then[39] == "Evil Geniuses" and then[2163] == "Team Liquid"
    assert events.names_then(cfg, {39: "Now"}, events.day("2024-01-01"))[39] == "Now"
    m = pd.DataFrame({"radiant_team_id": [1, 2, 8, 2], "dire_team_id": [2, 1, 9, 1], "radiant_win": [1, 1, 1, 0], "start_time": [1, 2, 3, 4]})
    assert len(events.without_all_stars(m)) == 3 and events.champion(m) == (1, 2)


def test_drafts(league, cfg):
    st, maps, lineups, _, seen = league
    d = drafts.load(st, maps.match_id)
    order = drafts.usual_order(d, maps)
    assert len(d) == len(maps) and [p for p, _ in order].count(1) == 10 and order[7][1] == 1
    mid = maps.match_id.iloc[-1]
    assert {h for p, s, h in d[mid] if p and s == 0} == set(seen[mid]["r"].values())
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    table = drafts.priority(maps.tail(300), d, fc.prior, {})
    assert abs(sum(h["picks"] for h in table["heroes"]) - 3000) < 100 and all(h["won"] <= h["picks"] for h in table["heroes"])
    assert abs(drafts.first_pick(maps, d, fc.prior)[0]["edge"]) < 3        # the demo gives no edge to either
    # the best pairing, and an unfinished draft that agrees with the full one once it is full
    used = {1: {10: 9}, 2: {11: 9}, 3: {}, 4: {}, 5: {}}
    assert drafts.assign((1, 2, 3, 4, 5), [11, 10], used) == {1: 10, 2: 11}
    a, b = lineups[mid]
    x, y = [seen[mid][k] for k in "rd"]
    part = drafts.partial(fc.signals, fc.patch, a, b, list(x.values()), list(y.values()))
    guess = [drafts.assign(five, list(h.values()), fc.signals.heroes) for five, h in ((a, x), (b, y))]
    full = fc.signals.draft(fc.patch, 1, 2, *guess)
    assert all(abs(part[k] - full[k]) < 1e-9 for k in part)
    flip = drafts.partial(fc.signals, fc.patch, b, a, list(y.values()), list(x.values()))
    assert all(abs(part[k] + flip[k]) < 1e-9 for k in part)


def test_targeted_bans_are_spotted():
    # heroes 1 to 60; opponents always ban hero 7 against team 1 and nobody else
    rng, rows, d = np.random.default_rng(0), [], {}
    for i in range(80):
        a, b = (1, 2) if i % 2 else (3, 4)
        h = [int(x) for x in rng.permutation(np.arange(8, 60))[:24]]
        steps = [(i in (7, 8, 12, 13, 14, 15, 16, 17, 22, 23), n % 2, x) for n, x in enumerate(h) for i in [n]]
        if a == 1:
            steps[1] = (False, 1, 7)
        d[i] = steps
        rows.append(dict(match_id=i, radiant_team_id=a, dire_team_id=b, radiant_win=1, patch="p", start_time=i))
    books = drafts.team_books(pd.DataFrame(rows), d, {}, {7: "Seven"}, {50: "Ace"}, {1: (50, 51, 52, 53, 54)}, {50: {7: 30}})
    assert books[1]["target"][0][:4] == ["Seven", "Ace", 40, 100] and not any(t[0] == "Seven" for k in (2, 3, 4) for t in books[k]["target"])


def test_stand_ins_and_form():
    core, sub = (1, 2, 3, 4, 5), (1, 2, 3, 4, 9)
    maps = pd.DataFrame([dict(match_id=i, start_time=i * DAY, radiant_team_id=1, dire_team_id=2, radiant_win=1, series_id=0) for i in range(120)])
    five = {i: (sub if i in (115, 118) else core, (11, 12, 13, 14, 15)) for i in range(120)}
    _, usual, teams = habits.stand_ins(maps, five, dict.fromkeys(range(120), .5), 120 * DAY, days=20)
    assert set(usual[1]) == set(core) and teams[1]["1"] == [2, 2, 50] and teams[1]["0"][1] == 17
    g = pd.DataFrame({"start_time": range(60), "impact": [0.0, .2] * 20 + [1.0, 1.2] * 10})
    assert habits.player_form(g)[0] == 1.0 and habits.player_form(g.head(30)) is None


def test_name_matching():
    assert fixtures.norm("Team Liquid") == fixtures.norm("liquid")
    assert fixtures.norm("Team Esports")            # never collapses to nothing


def test_pandascore_parsing():
    match = {"id": 7, "status": "not_started", "begin_at": "2026-12-23T10:00:00Z", "number_of_games": 3,
             "opponents": [{"type": "Team", "opponent": {"name": "A"}}, {"type": "Team", "opponent": {"name": "B"}}],
             "league": {"name": "DreamLeague"}, "serie": {"full_name": "Season 30"}}
    undecided = {**match, "id": 8, "opponents": match["opponents"][:1]}
    got = fixtures.from_pandascore("t", Http(Reply(200, [match, undecided])))
    assert [(f["fixture_id"], f["a"], f["b"], f["best_of"], f["event"]) for f in got] == [("ps-7", "A", "B", 3, "DreamLeague Season 30")]


def test_announced_tournaments(cfg):
    serie, league = {"id": 5, "full_name": "Season 31 2027", "begin_at": "2027-01-10T10:00:00Z", "end_at": None}, {"name": "DreamLeague"}
    groups = {"id": 1, "name": "Group Stage", "tier": "a", "begin_at": "2027-01-10T10:00:00Z", "end_at": "2027-01-14T10:00:00Z", "prizepool": None}
    finals = {"id": 2, "name": "Playoffs", "tier": "s", "begin_at": "2027-01-15T10:00:00Z", "end_at": "2027-01-20T10:00:00Z", "prizepool": "1000000 United States Dollar"}
    full = [{**t, "serie": serie, "league": league, "teams": [{"name": n} for n in names]} for t, names in ((groups, "AB"), (finals, "BC"))]
    undated = {"id": 6, "full_name": "2027", "league": {"name": "The International"}, "begin_at": None, "end_at": None, "tournaments": []}
    got = fixtures.tournaments("t", Http(Reply(200, []), Reply(200, []), Reply(200, [{**serie, "league": league, "tournaments": [groups]}, undated]), Reply(200, full)))
    e = got[0]
    assert (e["name"], e["tier"], e["prize"], e["teams"]) == ("DreamLeague Season 31 2027", "s", "1000000 United States Dollar", ["A", "B", "C"])
    assert [s["name"] for s in e["stages"]] == ["Group Stage", "Playoffs"] and e["stop"] == e["stages"][1]["stop"]
    assert got[1]["name"] == "The International 2027" and got[1]["start"] is None
    shown = publish.calendar([*got, {**e, "name": "Streamers League"}], {"A": 1}.get, cfg, e["start"])
    assert [x["name"] for x in shown] == [e["name"], "The International 2027"] and [t["id"] for t in shown[0]["teams"]] == [1, None, None]
    assert publish.calendar(None, None, cfg, 0) is None
    # the hand-made list: valid, fills gaps, and gives way to the feed
    listed = fixtures.announced(cfg["home"] / "data" / "calendar.csv")
    assert all(x["start"] <= x["stop"] and x["source"].startswith("https://") and x["tier"] in (None, *fixtures.TIERS) for x in listed)
    both = fixtures.merge(got, listed)
    dl = [x for x in both if x["name"].startswith("DreamLeague Season 31")]
    assert len(dl) == 1 and dl[0]["id"] == 5 and dl[0]["slots"] == 16 and "Team Liquid" in dl[0]["teams"] and "A" in dl[0]["teams"]
    assert len(both) == len(got) + len(listed) - 1 and len(fixtures.merge(None, listed)) == len(listed)


def test_log_is_append_only_and_late_forecasts_never_count(league, cfg, tmp_path):
    st, maps, lineups, _, seen = league
    now = int(maps.start_time.max()) - 5 * DAY
    known = maps[maps.start_time + maps.duration <= now]
    fc = forecast.Forecaster(known, lineups, cfg, seen)
    names = dict(st.db.execute("SELECT team_id, name FROM teams"))
    later = maps[(maps.start_time > now + DAY) & (maps.series_type == 1)]
    first = later.drop_duplicates("series_id").iloc[0]
    fx = [{"fixture_id": "f1", "start": int(first.start_time), "a": names[first.radiant_team_id],
           "b": names[first.dire_team_id], "best_of": 3, "event": "E"},
          {"fixture_id": "f2", "start": int(first.start_time), "a": "Nobody Knows", "b": names[first.dire_team_id],
           "best_of": 3, "event": "E"}]
    path, resolve = tmp_path / "log.csv", fixtures.Resolver(st, tmp_path / "none", known, now)
    fresh, skipped = forecast.issue(fc, fx, resolve, path, now)
    assert len(fresh) == 1 and "not recognised" in skipped[0]["why"]
    original = path.read_text()
    assert forecast.issue(fc, fx, resolve, path, now + 60)[0] == []
    assert forecast.issue(fc, fx, resolve, path, int(first.start_time) + 1)[0] == []
    fx[0]["best_of"] = 5
    forecast.issue(fc, fx, resolve, path, now + 120)
    assert path.read_text().startswith(original)
    log = forecast.read_log(path)
    assert len(forecast.grade(log[:1], maps)) == 1
    backdated = [{**log[0], "issued_at": int(first.start_time) + 30}]
    assert forecast.grade(backdated, maps) == []


def test_small_events_are_graded_but_not_rated(league, cfg):
    st, maps, _, _, seen = league
    st.upsert("matches", [dict(match_id=2, start_time=END, duration=9, radiant_win=1, radiant_team_id=100, dire_team_id=101,
                               series_id=0, series_type=0, leagueid=999, radiant_score=0, dire_score=0)])
    assert 2 not in set(load_maps(st, cfg).match_id) and 2 in set(load_maps(st, cfg, every=True).match_id)


def test_site_builds_and_blocks_bad_data(league, cfg, tmp_path):
    st, maps, lineups, _, seen = league
    st.upsert("players", [{"account_id": 1000, "name": "</script><img src=x>", "country_code": None}])
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    now = fc.data_through + 60
    data = publish.build(st, cfg, fc, maps, lineups, seen, [], [], [], now, tmp_path / "public", inline=True)
    assert "</script><img" not in (tmp_path / "public" / "index.html").read_text()
    assert len(data["teams"]) == 24 and data["players"]
    assert publish.problems(data, maps, now) == []
    assert "days old" in publish.problems(data, maps, now + 30 * DAY)[0]
