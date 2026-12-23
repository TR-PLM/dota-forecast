"""Extra evidence for the forecast, beyond who won: laning, objectives, closing, patch and hero familiarity.

Everything here obeys the same rule as the ratings: a value used for a series is
fixed before its first map, and a map only counts once it has finished.

PRE features are known before the draft. DRAFT features need the ten heroes, so
they serve only the after-the-draft model. All are differences, A minus B.
"""
import heapq
import json
import math
from collections import defaultdict

import pandas as pd

from . import drafts
from .ratings import add_series, replay

PRE = ["s_lead10", "s_lead20", "s_close", "s_roshan", "s_patch_n", "s_patch_form", "s_rest", "s_busy", "s_pool"]
DRAFT = ["h_exp", "h_skill", "h_meta", "h_team", "h_versus", "h_with"]
STAGES = (0, 2, 8, 10)                        # picks made when each phase of the draft ends
DAY = 86400


def facts(store, match_ids):
    """What happened in each map: heroes by player, gold leads, first Roshan."""
    wanted, out = set(match_ids), {}
    for mid, slot, acc, hero, g10, g20 in store.db.execute(
            "SELECT match_id, player_slot, account_id, hero_id, gold10, gold20 FROM player_matches"):
        if mid in wanted:
            f = out.setdefault(mid, {"r": {}, "d": {}, "g10": [0, 0, 0], "g20": [0, 0, 0], "roshan": None})
            side = 0 if slot < 128 else 1
            if acc and hero:
                f["rd"[side]][acc] = hero
            for key, g in (("g10", g10), ("g20", g20)):
                if g is not None:
                    f[key][side] += g
                    f[key][2] += 1
    for f in out.values():
        for key in ("g10", "g20"):
            r, d, n = f.pop(key)
            f["lead" + key[1:]] = (r - d) / 1000 if n == 10 else None
    for mid, events in store.db.execute("SELECT match_id, events FROM scenes"):
        if mid in out:
            first = next((c for _, c in json.loads(events) if c[0] == "R"), None)
            f = out[mid]
            f["roshan"] = {"Rr": 1, "Rd": -1}.get(first)
    for mid, steps in drafts.load(store, match_ids).items():
        if mid in out:
            out[mid]["picks"] = [(side, hero) for pick, side, hero in steps if pick]
    return out


class Margin:
    """Elo for a margin: each side's typical lead, adjusted for who it was against."""

    def __init__(self, k):
        self.k, self.v, self.n = k, defaultdict(float), defaultdict(int)

    def diff(self, a, b):
        return self.v[a] - self.v[b]

    def update(self, a, b, seen):
        miss = seen - self.diff(a, b)
        for t, s in ((a, 1), (b, -1)):
            self.n[t] += 1
            self.v[t] += s * miss * self.k * (1 + 1.5 * math.exp(-self.n[t] / 20))


class Tally:
    """Wins above expectation, pulled toward zero while the sample is small."""

    def __init__(self, shrink):
        self.shrink, self.v = shrink, {}

    def __call__(self, key):
        w, n = self.v.get(key, (0.0, 0))
        return w / (n + self.shrink)

    def n(self, key):
        return self.v.get(key, (0.0, 0))[1]

    def add(self, key, miss):
        w, n = self.v.get(key, (0.0, 0))
        self.v[key] = (w + miss, n + 1)


class Signals:
    def __init__(self):
        self.lead10, self.lead20, self.roshan = Margin(.04), Margin(.04), Margin(.03)
        self.close = defaultdict(float)
        self.patch_form, self.played = Tally(15), defaultdict(list)
        self.skill, self.meta, self.team_hero = Tally(10), Tally(30), Tally(10)
        self.versus, self.together = Tally(40), Tally(40)
        self.heroes = defaultdict(lambda: defaultdict(int))      # player -> hero -> maps

    def pool(self, lineup):
        """Heroes each player has used in at least five maps, averaged over the five."""
        return sum(math.log1p(sum(n >= 5 for n in self.heroes[p].values())) for p in lineup or ()) / 5

    def pre(self, when, patch, a, b, la, lb):
        def rest(t):
            p = self.played[t]
            return (math.log1p(min(60, (when - p[-1]) / DAY)) if p else math.log1p(60),
                    math.log1p(sum(x > when - 3 * DAY for x in p[-20:])))
        ra, rb = rest(a), rest(b)
        return {"s_lead10": self.lead10.diff(a, b), "s_lead20": self.lead20.diff(a, b),
                "s_close": self.close[a] - self.close[b], "s_roshan": self.roshan.diff(a, b),
                "s_patch_n": math.log1p(self.patch_form.n((a, patch))) - math.log1p(self.patch_form.n((b, patch))),
                "s_patch_form": self.patch_form((a, patch)) - self.patch_form((b, patch)),
                "s_rest": ra[0] - rb[0], "s_busy": ra[1] - rb[1], "s_pool": self.pool(la) - self.pool(lb)}

    def draft(self, patch, a, b, ha, hb):
        """ha and hb are {player: hero}."""
        def one(t, h):
            ids = sorted(h.values())
            return (sum(math.log1p(self.heroes[p][x]) for p, x in h.items()) / 5,
                    sum(self.skill((p, x)) for p, x in h.items()), sum(self.meta((x, patch)) for x in ids),
                    sum(self.team_hero((t, x)) for x in ids),
                    sum(self.together((x, y)) for i, x in enumerate(ids) for y in ids[i + 1:]))
        x, y = one(a, ha), one(b, hb)
        versus = sum(self.versus((i, j)) if i < j else -self.versus((j, i)) for i in ha.values() for j in hb.values() if i != j)
        return {"h_exp": x[0] - y[0], "h_skill": x[1] - y[1], "h_meta": x[2] - y[2],
                "h_team": x[3] - y[3], "h_with": x[4] - y[4], "h_versus": versus}

    def update(self, when, patch, a, b, won, expected, f):
        """One finished map, A on Radiant. `expected` is the pre-series win chance."""
        miss = won - expected
        for t, s in ((a, 1), (b, -1)):
            self.patch_form.add((t, patch), s * miss)
            self.played[t].append(when)
        if not f:
            return
        if f["lead10"] is not None:
            self.lead10.update(a, b, max(-8, min(8, f["lead10"])))
        if f["lead20"] is not None:
            lead = max(-15, min(15, f["lead20"]))
            self.lead20.update(a, b, lead)
            late = won - 1 / (1 + math.exp(-.28 * lead))         # result beyond the 20-minute position
            self.close[a] += .05 * (late - self.close[a])
            self.close[b] += .05 * (-late - self.close[b])
        if f["roshan"]:
            self.roshan.update(a, b, f["roshan"])
        for t, h, s in ((a, f["r"], 1), (b, f["d"], -1)):
            ids = sorted(h.values())
            for p, x in h.items():
                self.skill.add((p, x), s * miss)
                self.meta.add((x, patch), s * miss)
                self.team_hero.add((t, x), s * miss)
                self.heroes[p][x] += 1
            for i, x in enumerate(ids):
                for y in ids[i + 1:]:
                    self.together.add((x, y), s * miss)
        for i in f["r"].values():
            for j in f["d"].values():
                if i != j:
                    self.versus.add((min(i, j), max(i, j)), miss if i < j else -miss)


def replay_all(maps, lineups, params, seen, stages_from=None):
    """Ratings, signals and one complete feature row per map."""
    ratings, rows = replay(maps, lineups, params)
    signals, extra = replay_signals(maps, lineups, seen, rows, stages_from)
    for c in DRAFT:
        if c not in extra:
            extra[c] = float("nan")
    return ratings, signals, rows.merge(extra, on="match_id")


def replay_signals(maps, lineups, seen, rows, stages_from=None):
    """Walk history once more. Returns the final state and one signal row per map, A = Radiant.

    stages_from: from this time on, also work out each draft feature part-way through the draft (h_exp@2 and so on).
    """
    base = rows.set_index("match_id")
    expected = (1 / (1 + 10 ** (-(base.d_team + base.d_lineup) / 2))).to_dict()
    s, pending, out, seq = Signals(), [], [], 0
    m = add_series(maps).sort_values(["series_start", "series", "start_time"])
    for _, group in m.groupby(["series_start", "series"], sort=True):
        recs = list(group.itertuples(index=False))
        g0 = recs[0]
        while pending and pending[0][0] <= g0.series_start:
            s.update(*heapq.heappop(pending)[2])
        a, b = int(g0.radiant_team_id), int(g0.dire_team_id)
        la, lb = lineups.get(g0.match_id, (None, None))
        pre = s.pre(g0.series_start, g0.patch, a, b, la, lb)
        for g in recs:
            f, sign = seen.get(g.match_id), 1 if int(g.radiant_team_id) == a else -1
            row = {"match_id": g.match_id, **{k: sign * v for k, v in pre.items()}}
            if f and len(f["r"]) == 5 and len(f["d"]) == 5:
                row.update(s.draft(g.patch, int(g.radiant_team_id), int(g.dire_team_id), f["r"], f["d"]))
                if stages_from is not None and g.start_time >= stages_from and f.get("picks"):
                    five = sorted(f["r"]), sorted(f["d"])
                    for n in STAGES:
                        known = [[h for side, h in f["picks"][:n] if side == k] for k in (0, 1)]
                        row.update({f"{k}@{n}": v for k, v in drafts.partial(s, g.patch, *five, *known).items()})
            out.append(row)
            seq += 1
            end = g.start_time + g.duration
            heapq.heappush(pending, (end, seq, (end, g.patch, int(g.radiant_team_id), int(g.dire_team_id),
                                                int(g.radiant_win), expected[g.match_id], f)))
    while pending:
        s.update(*heapq.heappop(pending)[2])
    return s, pd.DataFrame(out)
