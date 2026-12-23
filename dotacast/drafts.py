"""Picks and bans: what gets prioritised, what each team does, and what opponents take away from it."""
from collections import Counter, defaultdict
from itertools import permutations

import numpy as np

DAY = 86400
# standard captains-mode draft, by position in the order
PHASES = {"ban1": range(0, 7), "pick1": range(7, 9), "ban2": range(9, 12), "pick2": range(12, 18), "ban3": range(18, 22), "pick3": range(22, 24)}


def load(store, match_ids):
    """{match_id: [(is_pick, side, hero), ...]} in draft order; side 0 is Radiant."""
    wanted, out = set(match_ids), {}
    for mid, text in store.db.execute("SELECT match_id, draft FROM drafts"):
        if mid in wanted and text:
            steps = [(s[0] == "p", int(s[1]), int(s[3:])) for s in text.split(",")]
            if sum(s[0] for s in steps) == 10 and len({s[2] for s in steps}) == len(steps):
                out[mid] = steps
    return out


def first_side(steps):
    return next(s for p, s, _ in steps if p)


def usual_order(drafts, maps):
    """The most common draft sequence lately, as [is_pick, by the team that picks first]."""
    seen = Counter(tuple((int(p), int(s == first_side(d))) for p, s, _ in d)
                   for d in (drafts.get(m) for m in maps.match_id.tail(300)) if d)
    return [list(x) for x in seen.most_common(1)[0][0]] if seen else []


def standard(drafts, order):
    """Only drafts whose picks and bans fall in the usual places, so a position means the same thing everywhere."""
    want = [bool(p) for p, _ in order]
    return {m: d for m, d in drafts.items() if [p for p, _, _ in d] == want}


def share(residuals, groups=None):
    """Mean in points with a 95% margin; groups keeps maps of one series together."""
    v = np.asarray(residuals, float)
    if not len(v):
        return None
    total = np.bincount(np.unique(groups, return_inverse=True)[1], v) if groups is not None else v
    return [len(v), round(100 * v.mean(), 1), round(196 * float((total ** 2).sum()) ** .5 / len(v), 1)]


def first_pick(maps, drafts, prior):
    """Does picking first help? Results against the pre-match expectation, by patch and by side."""
    rows = [(g.patch, first_side(drafts[g.match_id]), g.radiant_win, prior[g.match_id], g.series_id or g.match_id)
            for g in maps.itertuples(index=False) if g.match_id in drafts and g.match_id in prior]

    def one(sel):
        # from the side of the team that picked first
        won = [w if s == 0 else 1 - w for _, s, w, _, _ in sel]
        gap = [(w - p) if s == 0 else (p - w) for _, s, w, p, _ in sel]
        s = share(gap, [r[4] for r in sel])
        return s and {"maps": s[0], "won": round(100 * float(np.mean(won)), 1), "edge": s[1], "margin": s[2]}
    out = [{"name": "All patches", **one(rows)}] if rows else []
    for name, side in (("First pick on Radiant", 0), ("First pick on Dire", 1)):
        x = [r for r in rows if r[1] == side]
        if len(x) >= 200:
            out.append({"name": name, **one(x)})
    for patch in list(dict.fromkeys(r[0] for r in rows))[::-1][:6]:
        x = [r for r in rows if r[0] == patch]
        if len(x) >= 200:
            out.append({"name": f"Patch {patch}", **one(x)})
    return out


def priority(maps, drafts, prior, heroes, min_seen=10):
    """Per hero: how early it goes, how often each phase, and results when it gets through."""
    n, phase, won, edge, where = 0, defaultdict(Counter), Counter(), defaultdict(list), defaultdict(list)
    at = {i: name for name, r in PHASES.items() for i in r}
    for g in maps.itertuples(index=False):
        d = drafts.get(g.match_id)
        if not d:
            continue
        n += 1
        for i, (pick, side, h) in enumerate(d):
            phase[h][at.get(i, "other")] += 1
            where[h].append(i + 1)
            if pick:
                w, p = (g.radiant_win, prior.get(g.match_id, .5)) if side == 0 else (1 - g.radiant_win, 1 - prior.get(g.match_id, .5))
                won[h] += w
                edge[h].append(w - p)
    out = []
    for h, c in phase.items():
        seen, picks = sum(c.values()), sum(c[k] for k in ("pick1", "pick2", "pick3"))
        if seen >= min_seen:
            out.append({"id": h, "name": heroes.get(h, f"Hero {h}"), "contested": round(100 * seen / n, 1), "picks": picks, "won": int(won[h]),
                        "slot": round(float(np.mean(where[h])), 1), **{k: round(100 * c[k] / n, 1) for k in PHASES},
                        "edge": round(100 * sum(edge[h]) / (len(edge[h]) + 20), 1) if picks >= 10 else None})
    return {"maps": n, "heroes": sorted(out, key=lambda x: -x["contested"])}


def ban_rates(maps, drafts):
    """{patch: ({hero: share of teams banning it}, maps)}, the yardstick for targeted bans."""
    out = {}
    for g in maps.itertuples(index=False):
        if g.match_id in drafts:
            c, _ = out.setdefault(g.patch, (Counter(), []))
            c.update(h for p, _, h in drafts[g.match_id] if not p)
            out[g.patch][1].append(1)
    return {k: ({h: v / (2 * len(n)) for h, v in c.items()}, len(n)) for k, (c, n) in out.items()}


def team_books(maps, drafts, prior, heroes, people, lineups, used, min_maps=15):
    """Draft habits per team. lineups: {team: current five}; used: {player: {hero: maps}}."""
    rates, by_team = ban_rates(maps, drafts), defaultdict(list)
    for g in maps.itertuples(index=False):
        d = drafts.get(g.match_id)
        if not d:
            continue
        p = prior.get(g.match_id, .5)
        for side, team, won, e in ((0, g.radiant_team_id, g.radiant_win, p), (1, g.dire_team_id, 1 - g.radiant_win, 1 - p)):
            by_team[int(team)].append({
                "won": int(won), "gap": won - e, "patch": g.patch, "first": first_side(d) == side,
                "picks": [h for k, s, h in d if k and s == side], "bans": [h for k, s, h in d if not k and s == side],
                "against": [h for k, s, h in d if not k and s != side]})
    out, name = {}, lambda h: heroes.get(h, f"Hero {h}")
    for team, rows in by_team.items():
        n = len(rows)
        if n < min_maps:
            continue
        five = lineups.get(team) or ()
        picks, openers, pairs, bans, faced, usual = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
        won, pair_won, open_won = Counter(), Counter(), Counter()
        for r in rows:
            picks.update(r["picks"]); bans.update(r["bans"]); faced.update(r["against"]); openers.update(r["picks"][:1])
            for h, v in rates[r["patch"]][0].items():
                usual[h] += v
            both = [tuple(sorted((a, b))) for i, a in enumerate(r["picks"]) for b in r["picks"][i + 1:]]
            pairs.update(both)
            if r["won"]:
                won.update(r["picks"]); pair_won.update(both); open_won.update(r["picks"][:1])
        # a pair counts as a favourite only when it appears more often than the two picks would by chance
        lift = {k: v / (picks[k[0]] * picks[k[1]] / n) for k, v in pairs.items() if v >= 4}
        target = []
        for h, v in faced.items():
            if v >= 5 and v > 1.25 * usual[h] and v - usual[h] > 1.64 * max(1, usual[h] * (1 - usual[h] / n)) ** .5:
                who = max(five, key=lambda p: used.get(p, {}).get(h, 0), default=None)
                best = used.get(who, {}).get(h, 0) if who else 0
                target.append([name(h), people.get(who, str(who)) if best >= 5 else "", v, round(100 * v / n), round(100 * usual[h] / n)])
        instead = []
        for h, v in picks.most_common(6):
            gone, there = [r for r in rows if h in r["against"]], [r for r in rows if h not in r["against"]]
            if len(gone) >= 8 and len(there) >= 8:
                a, b = Counter(x for r in gone for x in r["picks"]), Counter(x for r in there for x in r["picks"])
                x = max(a, key=lambda k: a[k] / len(gone) - b[k] / len(there))
                if a[x] >= 4 and a[x] / len(gone) - b[x] / len(there) >= .1:
                    instead.append([name(h), len(gone), name(x), round(100 * a[x] / len(gone)), round(100 * b[x] / len(there))])
        first, second = [r for r in rows if r["first"]], [r for r in rows if not r["first"]]
        out[team] = {"maps": n, "variety": len(picks), "top": round(100 * sum(v for _, v in picks.most_common(10)) / (5 * n)),
                     "picks": [[name(h), v, int(won[h])] for h, v in picks.most_common(8)],
                     "openers": [[name(h), v, int(open_won[h])] for h, v in openers.most_common(5) if v >= 2],
                     "pairs": [[name(a), name(b), pairs[a, b], int(pair_won[a, b]), round(lift[a, b], 1)]
                               for a, b in sorted(lift, key=lambda k: -(pairs[k] * (1 - 1 / lift[k]))) if lift[a, b] >= 1.3][:5],
                     "bans": [[name(h), v] for h, v in bans.most_common(6)],
                     "target": sorted(target, key=lambda x: x[4] - x[3])[:8], "instead": instead[:3],
                     "first": [sum(r["won"] for r in first), len(first)], "second": [sum(r["won"] for r in second), len(second)]}
    return out


def assign(lineup, picked, used):
    """Which player takes which hero: the pairing they have the most experience with. {player: hero}."""
    if not picked:
        return {}
    know = {p: [np.log1p(used.get(p, {}).get(h, 0)) for h in picked] for p in lineup}
    best = max(permutations(lineup, len(picked)), key=lambda who: sum(know[p][i] for i, p in enumerate(who)))
    return dict(zip(best, picked))


def typical(used):
    """Experience a player usually has on the hero he picks: the average weighted by how often he picks it."""
    n = np.array(list(used.values()), float)
    return float((n * np.log1p(n)).sum() / n.sum()) if len(n) and n.sum() else 0.0


def partial(signals, patch, la, lb, pa, pb):
    """Draft features part-way through a draft, A minus B. Empty slots count as a typical pick for that player."""
    ha, hb = assign(la, pa, signals.heroes), assign(lb, pb, signals.heroes)

    def one(five, h):
        ids = sorted(h.values())
        exp = sum(np.log1p(signals.heroes[p].get(h[p], 0)) if p in h else typical(signals.heroes[p]) for p in five) / 5
        return (exp, sum(signals.skill((p, x)) for p, x in h.items()), sum(signals.meta((x, patch)) for x in ids),
                sum(signals.together((x, y)) for i, x in enumerate(ids) for y in ids[i + 1:]))
    x, y = one(la, ha), one(lb, hb)
    versus = sum(signals.versus((i, j)) if i < j else -signals.versus((j, i)) for i in ha.values() for j in hb.values() if i != j)
    return {"h_exp": x[0] - y[0], "h_skill": x[1] - y[1], "h_meta": x[2] - y[2], "h_versus": versus, "h_with": x[3] - y[3]}
