"""What has to go right: a team's win chance in past matches where a set of conditions held.

Four conditions, each "at least this good": how well the five know their heroes, how early the three richest heroes
finish their first big item, how far behind the team ever fell, and how long the match lasted. For every combination
two small curves are fitted over the pre-match chance: how often the team won, and how often the combination happens.
These describe matches that went that way. They do not show that a condition causes the win.
"""
import numpy as np
import pandas as pd

DAY = 86400
CAP = 40                                          # earlier matches on a hero that count toward familiarity
BIG = 2000                                        # gold cost of a "big item"
SKIP = ("travel_boots", "travel_boots_2", "guardian_greaves")
EARLY = 20                                        # minutes that count as the early game
FAMILIAR = [None, 0, 3, 6]                        # more matches per player than the opponents, on average
ITEMS = [None, 1, 0, -1]                          # minutes late at most; minus is early
BEHIND = [None] + [(w, k) for w in ("early", "all") for k in (5, 3, 2, 1, 0.5)]   # thousands of gold behind at most
LENGTH = [None, ("under", 45), ("under", 40), ("under", 35), ("under", 30), ("over", 40)]
Z = np.arange(-3, 3.01, .15)                      # pre-match log-odds, in bins
LEAST = 120                                       # matches a combination needs


def familiarity(maps, seen):
    """{match_id: (Radiant, Dire)}: earlier matches per player on the hero picked, counting at most CAP each."""
    used, out = {}, {}
    for g in maps.sort_values(["start_time", "match_id"]).itertuples(index=False):
        f = seen.get(g.match_id)
        if not f:
            continue
        if len(f["r"]) == len(f["d"]) == 5:
            out[g.match_id] = tuple(sum(min(CAP, used.get(x, 0)) for x in f[k].items()) / 5 for k in "rd")
        for k in "rd":
            for x in f[k].items():
                used[x] = used.get(x, 0) + 1
    return out


def item_timing(store, maps):
    """{(match_id, is_radiant): minutes later than usual} for the first big item of the three richest heroes at 10 minutes."""
    if maps.empty:
        return {}
    span = (int(maps.match_id.min()), int(maps.match_id.max()))
    b = store.frame("SELECT p.* FROM purchases p JOIN items i USING (item) WHERE i.cost >= ? AND p.t > 0 AND p.match_id BETWEEN ? AND ?", (BIG, *span))
    if b.empty:
        return {}
    b = b[~b["item"].isin(SKIP)].sort_values("t").drop_duplicates(["match_id", "player_slot"])
    pm = store.frame("SELECT match_id, player_slot, hero_id, gold10 FROM player_matches WHERE match_id BETWEEN ? AND ?", span)
    pm = pm[pm.match_id.isin(maps.match_id)].copy()
    pm["side"], pm["gold10"] = pm.player_slot < 128, pd.to_numeric(pm.gold10)
    pm["rank"] = pm.groupby(["match_id", "side"]).gold10.rank(ascending=False, method="first")
    b = b.merge(pm[pm["rank"] <= 3], on=["match_id", "player_slot"])
    usual = b.groupby(["hero_id", "item"]).t.agg(["median", "size"])
    b = b.join(usual, on=["hero_id", "item"])
    b = b[b["size"] >= 15]
    late = ((b.t - b["median"]) / 60).groupby([b.match_id, b.side]).agg(["mean", "size"])
    return late[late["size"] >= 2]["mean"].to_dict()


def table(s, known, items, warm=240):
    """One row per team per match: result, chance beforehand and the four measures."""
    rows, first = [], s.start_time.min() + warm * DAY     # hero counts need time to build up
    for g in s.itertuples(index=False):
        gold = np.asarray(g.gold[:int(g.duration // 60) + 1], float) / 1000
        if g.start_time < first or len(gold) < 10:
            continue
        k = known.get(g.match_id, (np.nan, np.nan))
        for side, won, p in ((True, g.radiant_win, g.prior), (False, 1 - g.radiant_win, 1 - g.prior)):
            lead = gold if side else -gold
            rows.append((g.match_id, g.start_time, won, p, (k[0] - k[1]) * (1 if side else -1), items.get((g.match_id, side), np.nan),
                         max(0, -lead[:EARLY + 1].min()), max(0, -lead.min()), g.duration / 60))
    t = pd.DataFrame(rows, columns=["id", "t", "won", "p", "known", "late", "early", "all", "length"])
    t["z"] = np.log(t.p.clip(.03, .97) / (1 - t.p.clip(.03, .97)))
    return t


def masks(t):
    """For each condition, one yes/no column per option, and which rows can be judged on it."""
    yes = np.ones(len(t), bool)
    known, late, length = t.known.to_numpy(), t.late.to_numpy(), t.length.to_numpy()
    return ([yes if v is None else known >= v for v in FAMILIAR], [yes if v is None else late <= v for v in ITEMS],
            [yes if v is None else t[v[0]].to_numpy() <= v[1] for v in BEHIND],
            [yes if v is None else length < v[1] if v[0] == "under" else length > v[1] for v in LENGTH], ~np.isnan(known), ~np.isnan(late))


def curve(x, yes, n, start, hold, steps=25):
    """Logistic curve through counts by bin. hold pulls each coefficient toward `start`. Returns weights and covariance."""
    w = np.array(start, float)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = (x * (n * p * (1 - p))[:, None]).T @ x + np.diag(hold)
        step = np.linalg.solve(h, x.T @ (yes - n * p) - hold * (w - start))
        w += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-6:
            break
    return w, np.linalg.inv(h)


def fit(t):
    """{"f_i_b_l": [matches, win curve (2), its uncertainty (3), how often it happens (3)]} for every usable combination."""
    fam, item, behind, length, has_known, has_item = masks(t)
    b, won, out = np.digitize(t.z, Z), t.won.to_numpy(), {}
    mid = np.concatenate([[Z[0] - .1], (Z[1:] + Z[:-1]) / 2, [Z[-1] + .1]])
    line, bend = np.column_stack([np.ones(len(mid)), mid]), np.column_stack([np.ones(len(mid)), mid, mid ** 2])
    count = lambda m, w=None: np.bincount(b[m], None if w is None else w[m], len(mid)).astype(float)
    for i, f in enumerate(fam):
        for j, it in enumerate(item):
            base = (has_known if i else True) & (has_item if j else np.ones(len(t), bool))
            total = count(base)
            for k, bh in enumerate(behind):
                for q, ln in enumerate(length):
                    m = base & f & it & bh & ln
                    n = count(m)
                    if n.sum() < LEAST:
                        continue
                    w, cov = curve(line, count(m, won), n, np.array([0.0, 1.0]), np.array([.01, 12.0]))
                    h, _ = curve(bend, n, total, np.array([0.0, 0.0, 0.0]), np.array([.01, .5, 2.0]))
                    out[f"{i}_{j}_{k}_{q}"] = [int(n.sum()), *np.round(w, 3).tolist(), *(float(f"{v:.3g}") for v in (cov[0, 0], cov[0, 1], cov[1, 1])),
                                               *np.round(h, 3).tolist()]
    return out


def chance(cell, p):
    """(win chance, margin in log-odds, how often it happens) for a team given p before the match."""
    z = np.log(p / (1 - p))
    return (1 / (1 + np.exp(-(cell[1] + cell[2] * z))), 1.96 * max(0, cell[3] + 2 * z * cell[4] + z * z * cell[5]) ** .5,
            1 / (1 + np.exp(-(cell[6] + cell[7] * z + cell[8] * z * z))))


def recipe(cells, p, target):
    """The combination most likely to happen among those that reach the target. Whole-match gold is never used."""
    best = None
    for key, c in cells.items():
        i = [int(x) for x in key.split("_")]
        if i[2] > 5 or not any(i):
            continue
        w, _, often = chance(c, p)
        if w >= target and (best is None or often > best[1]):
            best = (key, often, w)
    return best


def tested(t, days=120, targets=(.8, .9, .95)):
    """Pick recipes from older matches only, then see how often teams won in newer matches where the recipe came true."""
    cut = t.t.max() - days * DAY
    cells, new = fit(t[t.t < cut]), t[t.t >= cut]
    fam, item, behind, length, a, b = masks(new)
    out = []
    for target in targets:
        said, won, plan = [], [], {}
        for r, (p, y) in enumerate(zip(new.p, new.won)):
            if p >= target:
                continue
            if round(p, 2) not in plan:
                plan[round(p, 2)] = recipe(cells, round(p, 2), target)
            got = plan[round(p, 2)]
            if not got:
                continue
            i, j, k, q = (int(x) for x in got[0].split("_"))
            if (a[r] or not i) and (b[r] or not j) and fam[i][r] and item[j][r] and behind[k][r] and length[q][r]:
                said.append(got[2])
                won.append(y)
        if len(won) >= 30:
            out.append([target, len(won), round(float(np.mean(said)), 3), round(float(np.mean(won)), 3)])
    return out


def build(store, maps, seen, s):
    """What the site needs, or None when there is too little data."""
    if len(s) < 200:
        return None
    t = table(s, familiarity(maps, seen), item_timing(store, maps))
    if len(t) < 2 * LEAST:
        return None
    return {"cells": fit(t), "matches": int(t.id.nunique()), "with_items": int(t[t.late.notna()].id.nunique()), "tested": tested(t),
            "cap": CAP, "early": EARLY, "familiar": FAMILIAR, "items": ITEMS, "behind": BEHIND, "length": LENGTH}
