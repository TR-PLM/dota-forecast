"""The studies behind the articles. Slow, so it is run by hand: python -m dotacast research

Writes reports/research.json. The articles in data/articles take every number from that file.
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import scenarios, swings
from .backtest import bootstrap_gain
from .model import COLS, usable

DAY = 86400
PERIOD = 120                                      # days in one spell of closing results
LEAST = 15                                        # matches a team needs in a spell


def day(t):
    d = dt.datetime.fromtimestamp(t, dt.UTC)
    return f"{d.day} {d:%B %Y}"


def sign(v, d=1):
    return ("+" if v > 0 else "\u2212" if v < 0 else "") + f"{abs(v):.{d}f}"


def walk(use, cols, start, stop):
    """Forecasts for every match, each from a model trained only on earlier ones. pr is Radiant's chance."""
    out, t = [], start
    while t < stop:
        a, b = use[use.series_start < t - DAY], use[(use.series_start >= t) & (use.series_start < min(t + 30 * DAY, stop))].copy()
        if len(b):
            x = b[cols].to_numpy(float)
            m = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=.5, max_iter=1000)).fit(a[cols].to_numpy(float), a.won)
            b["pr"] = m.predict_proba(x)[:, 1]
            b["p"] = (b.pr + 1 - m.predict_proba(-x)[:, 1]) / 2
            out.append(b)
        t += 30 * DAY
    return pd.concat(out)


def by_series(e, series):
    """Average and 95% margin in points, letting matches of one series move together."""
    s = pd.Series(np.asarray(e)).groupby(np.asarray(series)).sum()
    return 100 * float(np.sum(e)) / len(e), 196 * float((s ** 2).sum()) ** .5 / len(e)


def closing(s, chances, use, start, stop, names):
    x = pd.DataFrame([(g.start_time, g.match_id) for g in s.itertuples()], columns=["t", "id"]).set_index("id").t
    rows = []
    for one in s.itertuples(index=False):
        for t, won, p, kind in swings.crossings(pd.DataFrame([one]), chances):
            if kind == "closed":
                rows.append((t, won, p, x[one.match_id]))
    a = pd.DataFrame(rows, columns=["team", "won", "p", "t"])
    a["e"], a["v"], a["q"] = a.won - a.p, a.p * (1 - a.p), a.t // (PERIOD * DAY)
    g = a.groupby(["team", "q"]).agg(n=("e", "size"), e=("e", "sum"), v=("v", "sum"))
    g = g[g.n >= LEAST]
    gap, luck = g.e / g.n, (g.v / g.n ** 2).mean()
    real = max(0.0, gap.var() - luck)
    j = gap.rename("now").reset_index()
    k = j.merge(j.assign(q=j.q - 1).rename(columns={"now": "next"}), on=["team", "q"])
    r = float(k.now.corr(k.next))
    rng = np.random.default_rng(0)
    boot = [np.corrcoef(k[["now", "next"]].to_numpy()[rng.integers(0, len(k), len(k))].T)[0, 1] for _ in range(1000)]
    # one recent team as an example: how much of its record to believe
    z = a[a.t > a.t.max() - 180 * DAY].groupby("team").agg(n=("e", "size"), won=("won", "sum"), e=("e", "sum"), v=("v", "sum"), p=("p", "mean"))
    z = z[z.n >= 30]
    best = (z.e / z.v ** .5).idxmax()
    b = z.loc[best]
    keep = real / (real + b.v / b.n ** 2)
    # does a good closing record mean a team is better than its rating?
    cols = [c for c in COLS["logistic"] if c != "s_close"]
    without, full = walk(use, cols, start, stop), walk(use, COLS["logistic"], start, stop)
    gain = bootstrap_gain(full.won.to_numpy(), full.p, without.p, full.series)
    e = without.won - without.pr
    both = pd.DataFrame({"c": np.r_[without.s_close, -without.s_close], "e": np.r_[e, -e], "s": np.r_[without.series, without.series]})
    top = both[both.c >= both.c.quantile(.8)]
    edge, margin = by_series(top.e, top.s)
    lim = .25
    return {
        "chances": f"{len(a):,}", "won": f"{100 * a.won.mean():.0f}%", "since": day(a.t.min()), "until": day(a.t.max()),
        "spells": f"{len(g):,}", "period": "four-month", "seen": f"{100 * gap.std():.1f}", "luck": f"{100 * luck ** .5:.1f}", "real": f"{100 * real ** .5:.1f}",
        "share": f"{100 * real / gap.var():.0f}%", "pairs": f"{len(k):,}", "r": f"{r:.2f}", "r_low": f"{np.percentile(boot, 2.5):.2f}", "r_high": f"{np.percentile(boot, 97.5):.2f}",
        "team": names.get(int(best), "One team"), "team_won": f"{int(b.won)}", "team_n": f"{int(b.n)}", "team_rate": f"{100 * b.won / b.n:.0f}%",
        "team_usual": f"{100 * b.p:.0f}%", "team_true": f"{100 * (b.p + keep * b.e / b.n):.0f}%",
        "edge": f"{abs(edge):.1f}", "edge_way": "fewer" if edge < 0 else "more", "edge_margin": f"{margin:.1f}", "tested": f"{len(full):,}",
        "gain": f"{gain['mean']:.4f}", "gain_low": f"{gain['low']:.4f}", "gain_high": f"{gain['high']:.4f}",
        "chart": {"kind": "scatter", "points": [[round(100 * float(np.clip(u, -lim, lim)), 1), round(100 * float(np.clip(v, -lim, lim)), 1)] for u, v in zip(k.now, k.next)],
                  "slope": round(float(np.polyfit(k.now, k.next, 1)[0]), 3), "mid": [round(100 * float(k.now.mean()), 2), round(100 * float(k.next.mean()), 2)]}}


def bogey(use, start, stop, names, least=10, before=6):
    # the forecast is made without head-to-head results, or it would already have allowed for a bogey team
    cols = [c for c in COLS["logistic"] if c != "d_h2h"]
    b, full = walk(use, cols, start, stop), walk(use, COLS["logistic"], start, stop)
    gain = bootstrap_gain(full.won.to_numpy(), full.p, b.p, full.series)
    way = np.where(b.radiant < b.dire, 1, -1)
    b["pair"] = [tuple(sorted(x)) for x in zip(b.radiant, b.dire)]
    b["e"], b["v"] = way * (b.won - b.pr), b.pr * (1 - b.pr)
    b["w"], b["x"] = np.where(way > 0, b.won, 1 - b.won), np.where(way > 0, b.pr, 1 - b.pr)
    g = b.groupby("pair").agg(n=("e", "size"), e=("e", "sum"), v=("v", "sum"), w=("w", "sum"), x=("x", "sum"))
    g = g[g.n >= least]
    z = g.e / g.v ** .5
    known = z[[i in names and j in names for i, j in z.index]]
    i, j = known.abs().idxmax()
    top = g.iloc[g.index.get_loc((i, j))]
    if top.e < 0:
        i, j, won, due = j, i, top.n - top.w, top.n - top.x
    else:
        won, due = top.w, top.x
    # past edge over an opponent against the next series between the two
    s = b.groupby(["pair", "series"]).agg(e=("e", "sum"), n=("e", "size"), t=("series_start", "min")).reset_index().sort_values("t")
    c = s.groupby("pair")
    s["pe"], s["pn"] = c.e.cumsum() - s.e, c.n.cumsum() - s.n
    s = s[s.pn >= before]
    past = s.pe / s.pn
    big = past.abs() >= .15
    y, n = np.sign(past[big]) * s.e[big], s.n[big].sum()
    width = .5
    edges = np.arange(-3.25, 3.26, width)
    return {
        "matches": f"{len(b):,}", "since": day(b.series_start.min()), "until": day(b.series_start.max()), "least": str(least), "before": str(before),
        "pairs": f"{len(g):,}", "outside": str(int((z.abs() > 1.96).sum())), "expected": f"{.05 * len(g):.0f}",
        "winner": names.get(int(i), "?"), "loser": names.get(int(j), "?"), "ex_n": str(int(top.n)), "ex_won": str(int(won)), "ex_due": f"{due:.0f}",
        "r": f"{float(past.corr(s.e / s.n)):.2f}", "series": f"{len(s):,}", "big": f"{int(big.sum()):,}", "big_matches": f"{int(n):,}",
        "past": f"{100 * float((past.abs()[big] * s.n[big]).sum() / n):.0f}", "next": sign(100 * float(y.sum() / n)), "next_margin": f"{196 * float((y ** 2).sum()) ** .5 / n:.1f}",
        "gain": f"{gain['mean']:.4f}", "gain_low": sign(gain["low"], 4), "gain_high": sign(gain["high"], 4),
        "chart": {"kind": "bell", "width": width, "from": -3.25, "counts": np.histogram(np.clip(z, -3.2, 3.2), edges)[0].tolist(), "n": len(g)}}


def run(store, fc, maps, rows, cfg, path):
    names = dict(store.db.execute("SELECT team_id, name FROM teams WHERE name IS NOT NULL AND name != ''"))
    use = usable(rows, cfg)
    start, stop = int(rows.series_start.min()) + 270 * DAY, int(rows.series_start.max()) + 1
    s = scenarios.load_scenes(store, maps, fc.prior)
    chances = swings.curves(scenarios.live_model(s), s)
    out = {"made": day(fc.data_through), "closing": closing(s, chances, use, start, stop, names), "bogey": bogey(use, start, stop, names)}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
