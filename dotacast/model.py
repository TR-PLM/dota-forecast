"""Win probability for one map, and the step from one map to a whole series."""
from math import comb

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ratings import FEATURES


def fit(rows, kind="logistic"):
    """Rows are oriented Radiant minus Dire, so the intercept is the Radiant advantage."""
    if kind == "logistic":
        # with_mean=False keeps "two identical teams" at zero
        m = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=0.5, max_iter=1000))
    elif kind == "boosting":
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                           min_samples_leaf=100, l2_regularization=5.0, random_state=0)
    else:
        raise ValueError(f"unknown model {kind!r}")
    return m.fit(rows[FEATURES].to_numpy(float), rows.won.to_numpy(int))


def predict_map(model, rows):
    """P(A wins a map) with sides unknown: the average of A on Radiant and A on Dire."""
    x = np.asarray(rows[FEATURES] if hasattr(rows, "columns") else rows, float)
    return (model.predict_proba(x)[:, 1] + 1 - model.predict_proba(-x)[:, 1]) / 2


def series(p, best_of):
    """(A wins, draw, B wins), treating maps as independent at probability p."""
    if best_of == 2:
        return p * p, 2 * p * (1 - p), (1 - p) ** 2
    need = best_of // 2 + 1
    a = sum(comb(need - 1 + k, k) * p ** need * (1 - p) ** k for k in range(need))
    return a, 0.0, 1 - a


def usable(rows, cfg):
    """Maps fit to train and score on: both teams have history and ratings have warmed up."""
    m = cfg["model"]
    first = rows.series_start.min() + m["burn_in_days"] * 86400
    return rows[(rows.min_n >= m["min_maps"]) & (rows.series_start >= first) & rows.has_lineups]
