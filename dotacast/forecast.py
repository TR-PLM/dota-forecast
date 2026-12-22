"""Issue forecasts, keep them in an append-only log, and grade them once results arrive."""
import csv
import hashlib
import json

import numpy as np

from . import __version__
from .model import fit, predict_map, series, usable
from .ratings import FEATURES, add_series, replay

COLS = ["issued_at", "fixture_id", "start", "event", "best_of", "team_a", "team_b", "name_a", "name_b",
        "p_map", "p_a", "p_draw", "p_b", "data_through", "model"]


class Forecaster:
    def __init__(self, maps, lineups, cfg):
        self.ratings, rows = replay(maps, lineups, cfg["ratings"])
        self.kind, self.min_maps = cfg["model"]["production"], cfg["model"]["min_maps"]
        train = usable(rows, cfg)
        if len(train) < 500:
            raise SystemExit(f"Only {len(train)} usable training maps so far; at least 500 are needed.")
        self.model = fit(train, self.kind)
        self.data_through = int((maps.start_time + maps.duration).max())
        recipe = json.dumps([cfg["ratings"], cfg["model"], FEATURES], sort_keys=True, default=str)
        self.version = f"{__version__}-{self.kind}-{hashlib.sha256(recipe.encode()).hexdigest()[:8]}"

    def ready(self, tid):
        t = self.ratings.teams.get(tid)
        return bool(t and t.n >= self.min_maps and t.lineup)

    def map_p(self, a, b):
        f = self.ratings.features(a, b)
        return float(predict_map(self.model, np.array([[f[k] for k in FEATURES]]))[0])

    def matrix(self, ids):
        x = np.array([[self.ratings.features(a, b)[k] for k in FEATURES] for a in ids for b in ids])
        return predict_map(self.model, x).reshape(len(ids), len(ids))


def read_log(path):
    if not path.exists():
        return []
    ints, floats = {"issued_at", "start", "best_of", "team_a", "team_b", "data_through"}, {"p_map", "p_a", "p_draw", "p_b"}
    with path.open(encoding="utf-8") as f:
        return [{k: int(v) if k in ints else float(v) if k in floats else v for k, v in r.items()}
                for r in csv.DictReader(f)]


def issue(fc, fixtures, resolve, path, now):
    """Append one forecast per fixture whenever something changed. Old rows are never edited."""
    latest = {r["fixture_id"]: r for r in read_log(path)}
    fresh, skipped = [], []
    for fx in sorted(fixtures, key=lambda f: f["start"]):
        if fx["start"] <= now:
            continue
        a, b = resolve(fx["a"]), resolve(fx["b"])
        why = ("team not recognised: " + ", ".join(n for n, t in ((fx["a"], a), (fx["b"], b)) if t is None)
               if a is None or b is None else "same team on both sides" if a == b
               else None if fc.ready(a) and fc.ready(b) else "too little history")
        if why:
            skipped.append({**fx, "why": why})
            continue
        p = fc.map_p(a, b)
        pa, draw, pb = series(p, fx["best_of"])
        row = {"issued_at": now, "fixture_id": fx["fixture_id"], "start": fx["start"], "event": fx["event"],
               "best_of": fx["best_of"], "team_a": a, "team_b": b, "name_a": fx["a"], "name_b": fx["b"],
               "p_map": round(p, 4), "p_a": round(pa, 4), "p_draw": round(draw, 4), "p_b": round(pb, 4),
               "data_through": fc.data_through, "model": fc.version}
        old = latest.get(fx["fixture_id"])
        if old is None or any(old[k] != row[k] for k in ("p_map", "start", "team_a", "team_b", "best_of")):
            fresh.append(row)
    if fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerows(fresh)
    return fresh, skipped


def grade(log, maps):
    """Score the last forecast issued before each series really began."""
    groups = {}
    for key, g in add_series(maps).groupby("series"):
        f = g.iloc[0]
        ra, rb = int(f.radiant_team_id), int(f.dire_team_id)
        wins = {ra: 0, rb: 0}
        for x in g.itertuples():
            wins[int(x.radiant_team_id if x.radiant_win else x.dire_team_id)] += 1
        groups.setdefault(frozenset((ra, rb)), []).append((int(g.start_time.min()), key, wins))
    fixtures = {}
    for r in log:
        fixtures.setdefault(r["fixture_id"], []).append(r)
    graded, used = [], set()
    for rows in sorted(fixtures.values(), key=lambda v: v[-1]["start"]):
        last = rows[-1]
        near = [c for c in groups.get(frozenset((last["team_a"], last["team_b"])), [])
                if c[1] not in used and -6 * 3600 <= c[0] - last["start"] <= 24 * 3600]
        if not near:
            continue
        began, key, wins = min(near, key=lambda c: abs(c[0] - last["start"]))
        before = [r for r in rows if r["issued_at"] < began and {r["team_a"], r["team_b"]} == set(wins)]
        if not before:
            continue
        r = before[-1]
        a, b, n = wins[r["team_a"]], wins[r["team_b"]], r["best_of"]
        if (a + b != 2) if n == 2 else (max(a, b) != n // 2 + 1):
            continue                                # unfinished, forfeited or missing maps
        used.add(key)
        result = "a" if a > b else "b" if b > a else "draw"
        p = {"a": r["p_a"], "b": r["p_b"], "draw": r["p_draw"]}
        graded.append({**r, "began": began, "score": f"{a}-{b}", "result": result, "p_result": p[result],
                       "called": max(p, key=p.get) == result})
    return graded
