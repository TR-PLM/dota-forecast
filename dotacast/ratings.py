"""Online ratings for teams and for individual players, with strict time ordering.

Two ratings run side by side. The team rating follows the organisation. The
lineup rating is the mean of five player ratings, and it moves with players when
they transfer, so a new roster starts with a sensible number.

No look-ahead: features for a series are taken once, before its first map, and a
map's result only counts after that map has finished. Games two and three of a
series therefore never see game one, exactly as in a real pre-match forecast.
"""
import heapq
import math
from collections import defaultdict

import numpy as np
import pandas as pd

FEATURES = ["d_team", "d_lineup", "d_lineup_new", "d_form", "d_h2h", "d_exp", "d_together"]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def elo_p(diff):
    return 1 / (1 + 10 ** (-diff / 400))


class Team:
    __slots__ = ("elo", "n", "form", "last", "lineup", "history")

    def __init__(self, elo):
        self.elo, self.n, self.form, self.last, self.lineup, self.history = elo, 0, 0.0, 0, None, []


class Player:
    __slots__ = ("elo", "n", "last", "team", "history")

    def __init__(self, elo):
        self.elo, self.n, self.last, self.team, self.history = elo, 0, 0, None, []


class Ratings:
    def __init__(self, k_team=24.0, k_player=16.0, new_boost=1.5, start=1500.0):
        self.k_team, self.k_player, self.boost, self.start = k_team, k_player, new_boost, start
        self.teams, self.players = {}, {}
        self.h2h = defaultdict(lambda: [0.0, 0])   # (low id, high id) -> [wins above expectation for low, maps]
        self.together = defaultdict(int)           # lineup -> maps played as five
        self.side = 0.0                            # Radiant advantage in Elo points, learned as we go

    def lineup_elo(self, lineup):
        return sum(self.players[p].elo if p in self.players else self.start for p in lineup) / 5

    def team(self, tid, lineup=None):
        if tid not in self.teams:
            self.teams[tid] = Team(self.lineup_elo(lineup) if lineup else self.start)
        return self.teams[tid]

    def features(self, a, b, lineup_a=None, lineup_b=None):
        """Differences A minus B. Swapping A and B flips every sign."""
        ta, tb = self.team(a, lineup_a), self.team(b, lineup_b)
        la, lb = lineup_a or ta.lineup, lineup_b or tb.lineup
        ra = self.lineup_elo(la) if la else ta.elo
        rb = self.lineup_elo(lb) if lb else tb.elo
        games = [self.players[p].n if p in self.players else 0 for l in (la, lb) if l for p in l]
        thin = 20 / (20 + min(games)) if games else 1.0
        wins, n = self.h2h.get((min(a, b), max(a, b)), (0.0, 0))
        return {"d_team": (ta.elo - tb.elo) / 400, "d_lineup": (ra - rb) / 400,
                "d_lineup_new": (ra - rb) / 400 * thin, "d_form": ta.form - tb.form,
                "d_h2h": (wins if a < b else -wins) / (n + 10),
                "d_exp": math.log1p(ta.n) - math.log1p(tb.n),
                "d_together": math.log1p(self.together.get(la, 0)) - math.log1p(self.together.get(lb, 0))}

    def update(self, when, a, b, a_won, lineup_a=None, lineup_b=None):
        """One finished map, A on Radiant."""
        ta, tb = self.team(a, lineup_a), self.team(b, lineup_b)
        miss = a_won - elo_p(ta.elo - tb.elo + self.side)
        self.side += 0.5 * miss
        for t, s in ((ta, 1), (tb, -1)):
            t.elo += s * miss * self.k_team * (1 + self.boost * math.exp(-t.n / 20))
            t.form += 0.1 * (s * miss - t.form)
            t.n += 1
            t.last = when
            t.history.append((when, t.elo))
        rec = self.h2h[(min(a, b), max(a, b))]
        rec[0] += miss if a < b else -miss
        rec[1] += 1
        if lineup_a and lineup_b:
            gap = a_won - elo_p(self.lineup_elo(lineup_a) - self.lineup_elo(lineup_b) + self.side)
            for tid, lineup, s in ((a, lineup_a, 1), (b, lineup_b, -1)):
                self.together[lineup] += 1
                for p in lineup:
                    pl = self.players.setdefault(p, Player(self.start))
                    pl.elo += s * gap * self.k_player * (1 + self.boost * math.exp(-pl.n / 30))
                    pl.n += 1
                    pl.last, pl.team = when, tid
                    pl.history.append((when, pl.elo))
        if lineup_a:
            ta.lineup = lineup_a
        if lineup_b:
            tb.lineup = lineup_b


def add_series(maps):
    """Label each map with a series key, the series start and its position in the series."""
    m = maps.copy()
    lo = np.minimum(m.radiant_team_id, m.dire_team_id).astype("int64").astype(str)
    hi = np.maximum(m.radiant_team_id, m.dire_team_id).astype("int64").astype(str)
    sid = m.series_id.fillna(0).astype("int64")
    single = "m" + m.match_id.astype(str)
    m["series"] = np.where(sid > 0, "s" + sid.astype(str) + "_" + lo + "_" + hi, single)
    m["series_start"] = m.groupby("series").start_time.transform("min")
    m["map_no"] = m.groupby("series").cumcount() + 1
    m["best_of"] = m.series_type.map({0: 1, 1: 3, 2: 5, 3: 2}).fillna(1).astype(int)
    return m


def replay(maps, lineups, params, until=None):
    """Walk through history. Returns the final ratings and one feature row per map (A = Radiant)."""
    r = Ratings(**{k: params[k] for k in ("k_team", "k_player", "new_boost", "start")})
    m = add_series(maps)
    if until is not None:
        m = m[m.start_time + m.duration <= until]
    pending, rows, seq = [], [], 0

    def settle(before):
        while pending and pending[0][0] <= before:
            r.update(*heapq.heappop(pending)[2])

    m = m.sort_values(["series_start", "series", "start_time"])
    for _, group in m.groupby(["series_start", "series"], sort=True):
        recs = list(group.itertuples(index=False))
        first = recs[0]
        settle(first.series_start)
        a, b = int(first.radiant_team_id), int(first.dire_team_id)
        la, lb = lineups.get(first.match_id, (None, None))
        base = r.features(a, b, la, lb)
        na, nb, side = r.teams[a].n, r.teams[b].n, r.side
        elo = r.teams[a].elo - r.teams[b].elo
        for g in recs:
            s = 1 if int(g.radiant_team_id) == a else -1
            rows.append({"match_id": g.match_id, "series": g.series, "series_start": g.series_start,
                         "map_no": g.map_no, "best_of": g.best_of, "tier": g.tier, "patch": g.patch,
                         "radiant": int(g.radiant_team_id), "dire": int(g.dire_team_id),
                         "min_n": min(na, nb), "has_lineups": la is not None, "won": int(g.radiant_win),
                         "elo_diff": s * elo, "side_elo": side,
                         **{k: s * v for k, v in base.items()}})
            seq += 1
            gl = lineups.get(g.match_id, (None, None))
            heapq.heappush(pending, (g.start_time + g.duration, seq,
                           (g.start_time + g.duration, int(g.radiant_team_id), int(g.dire_team_id),
                            int(g.radiant_win), *gl)))
    settle(float("inf"))
    return r, pd.DataFrame(rows)
