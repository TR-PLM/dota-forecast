"""Walk-forward backtest: train on the past, score the next 30 days, step forward, repeat."""
import json

import numpy as np

import pandas as pd

from .model import COLS, DRAFTED, fit, predict_map, series, usable
from .ratings import elo_p, replay
from .signals import STAGES, replay_all

DAY = 86400


def clip(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def log_loss(y, p):
    p = clip(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def scores(y, p):
    y, p = np.asarray(y, float), clip(p)
    return {"n": len(y), "log_loss": float(log_loss(y, p).mean()), "brier": float(((p - y) ** 2).mean()),
            "accuracy": float(np.where(p == 0.5, 0.5, (p > 0.5) == (y > 0.5)).mean())}


def calibration(y, p, bins=10):
    """Scored from the favourite's side, so every forecast lands between 50% and 100%."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    y, p = np.where(p >= 0.5, y, 1 - y), np.where(p >= 0.5, p, 1 - p)
    out = []
    for lo in np.linspace(0.5, 1, bins // 2 + 1)[:-1]:
        hi = lo + 0.5 / (bins // 2)
        k = (p >= lo) & ((p < hi) | (hi >= 1))
        if k.sum():
            f, n = y[k].mean(), int(k.sum())
            z, d = 1.96, 1 + 1.96 ** 2 / n                       # Wilson interval
            mid, half = (f + z * z / (2 * n)) / d, z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / d
            out.append({"lo": float(lo), "hi": float(hi), "n": n, "said": float(p[k].mean()),
                        "won": float(f), "low": float(mid - half), "high": float(mid + half)})
    return out


def bootstrap_gain(y, p, q, groups, reps=1000, seed=0):
    """95% interval for the log loss that p saves over q, resampling whole series."""
    gain = log_loss(y, q) - log_loss(y, p)
    _, g = np.unique(groups, return_inverse=True)
    total, count = np.bincount(g, gain), np.bincount(g)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(total), len(total))
        draws.append(total[pick].sum() / count[pick].sum())
    return {"mean": float(gain.mean()), "low": float(np.quantile(draws, .025)), "high": float(np.quantile(draws, .975))}


def walk_forward(rows, cfg, start, stop, kinds=("ratings", "logistic", "boosting", "draft")):
    use = usable(rows, cfg)
    parts, t = [], start
    while t < stop:
        # one clear day between training and scoring, so no training series is still being played
        past = use[use.series_start < t - DAY]
        now = use[(use.series_start >= t) & (use.series_start < min(t + 30 * DAY, stop))].copy()
        if len(past) >= 500 and past.won.nunique() == 2 and len(now):
            for kind in kinds:
                model = fit(past, kind)
                now[kind] = predict_map(model, now, kind)
                for n in STAGES if kind == "draft" and f"h_exp@{STAGES[0]}" in now else ():
                    # the same model, given only the first n picks and a guess at who plays them
                    now[f"draft@{n}"] = predict_map(model, now[COLS["logistic"] + [f"{h}@{n}" for h in DRAFTED]].to_numpy(float))
            now["elo"] = elo_p(now.elo_diff)
            now["coin"] = 0.5
            parts.append(now)
        t += 30 * DAY
    if not parts:
        raise SystemExit("Not enough history to backtest yet. Finish the backfill first.")
    return pd.concat(parts)


def series_table(pred, kind):
    """One row per finished best-of-1/3/5: the pre-series forecast and who won."""
    out = []
    for _, g in pred.groupby("series"):
        f, need = g.iloc[0], g.best_of.iloc[0] // 2 + 1
        if f.best_of == 2:
            continue
        wins = int(((g.radiant == f.radiant) == (g.won == 1)).sum())
        if max(wins, len(g) - wins) == need:
            out.append((series(f[kind], f.best_of)[0], int(wins == need)))
    return np.array(out) if out else np.empty((0, 2))


def stages(pred, prod):
    """Accuracy as the draft fills up, on maps where every stage could be scored."""
    cols = [f"draft@{n}" for n in STAGES[1:]]
    if cols[0] not in pred:
        return None
    d = pred.dropna(subset=cols)
    return {"n": len(d), "rows": [[label, s["log_loss"], s["accuracy"]] for label, s in
                                  zip(("Nothing yet", "Opening picks (2)", "Middle picks (8)", "All ten picks"),
                                      (scores(d.won, d[c]) for c in (prod, *cols)))]} if len(d) >= 200 else None


def run(maps, lineups, cfg, seen, out=None):
    stop = int(maps.start_time.max()) + 1
    _, _, rows = replay_all(maps, lineups, cfg["ratings"], seen, stages_from=stop - (cfg["model"]["backtest_days"] + 1) * DAY)
    stop = int(rows.series_start.max()) + 1
    start = stop - cfg["model"]["backtest_days"] * DAY
    pred = walk_forward(rows, cfg, start, stop)
    kinds, y = ["coin", "elo", "ratings", "logistic", "boosting"], pred.won.to_numpy()
    prod = cfg["model"]["production"]
    s = series_table(pred, prod)
    d = pred.dropna(subset=["draft"])
    report = {
        "from": int(pred.series_start.min()), "to": stop, "production": prod,
        "maps": {k: scores(y, pred[k]) for k in kinds},
        "gain_over_elo": bootstrap_gain(y, pred[prod], pred.elo, pred.series),
        "gain_over_ratings": bootstrap_gain(y, pred[prod], pred.ratings, pred.series),
        "draft": None if d.empty else {"before": scores(d.won, d[prod]), "after": scores(d.won, d.draft),
                                       "gain": bootstrap_gain(d.won.to_numpy(), d.draft, d[prod], d.series)},
        "stages": stages(pred, prod),
        "by_tier": {t: scores(g.won, g[prod]) for t, g in pred.groupby("tier")},
        "series": scores(s[:, 1], s[:, 0]) if len(s) else None,
        "calibration": calibration(s[:, 1], s[:, 0]) if len(s) else [],
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    return report, pred


def tune(maps, lineups, cfg, log=print):
    """Pick rating speeds using only data from before the backtest year, which stays untouched."""
    stop = int(maps.start_time.max()) - cfg["model"]["backtest_days"] * DAY
    early = maps[maps.start_time < stop]
    span = stop - int(early.start_time.min())
    start = int(early.start_time.min()) + max(int(span * .6), (cfg["model"]["burn_in_days"] + 60) * DAY)
    if start >= stop:
        raise SystemExit("Tuning needs more history before the backtest year. Raise data.history_days and ingest again.")
    best = None
    for kt in (12, 20, 28, 40):
        for kp in (8, 14, 20, 30):
            params = {**cfg["ratings"], "k_team": float(kt), "k_player": float(kp)}
            _, rows = replay(early, lineups, params)
            pred = walk_forward(rows, cfg, start, stop, kinds=("ratings",))
            loss = scores(pred.won, pred.ratings)["log_loss"]
            log(f"  k_team={kt:<3} k_player={kp:<3} log loss {loss:.4f}")
            if best is None or loss < best[0]:
                best = (loss, params)
    path = cfg["root"] / "data" / "params.json"
    path.write_text(json.dumps({"ratings": best[1], "log_loss": best[0]}, indent=1))
    return best
