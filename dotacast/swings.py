"""Win chance through a match, and what it says about teams.

curve        Radiant's win chance at every minute, from the in-game model of the Scenarios tab
moments      the teamfights and objectives that moved it, biggest first
team_luck    wins against what the position at 20 minutes was worth
team_closing results after first reaching an 80% chance, or falling to 20%
"""
import numpy as np
import pandas as pd

from .scenarios import DAY, STATE

AHEAD = .8                                        # "in control" and, mirrored, "in trouble"
NAMES = {"R": "Roshan", "tower1": "tier 1 tower", "tower2": "tier 2 tower", "tower3": "tier 3 tower", "tower4": "tier 4 tower",
         "melee": "barracks", "range": "barracks"}


def state(gold, events, duration):
    """[minutes, 4]: lead and five-minute swing in thousands, barracks and Aegis at each whole minute played."""
    n = min(len(gold), int(duration // 60) + 1)
    g = np.asarray(gold[:n], float) / 1000
    back = np.concatenate([np.zeros(min(5, n)), g[:-5]]) if n > 5 else np.zeros(n)
    out = np.zeros((n, 4))
    out[:, 0], out[:, 1] = g, g - back
    at = np.arange(n) * 60
    for t, code in events:
        sign = 1 if code[-1] == "r" else -1
        if code[0] == "R":
            held = (at >= t) & (at < t + 300)
            out[at >= t, 3] = 0
            out[held, 3] = sign
        elif code[:-1] in ("melee", "range"):
            out[at >= t, 2] += sign
    return out


def weights(live, minutes):
    """The in-game model's coefficients at any minute: straight lines between the fitted ones, and the pre-match odds at 0."""
    knots = [0] + [m["minute"] for m in live["minutes"]]
    w = np.array([[live["minutes"][0]["w"][0], 0, 0, 0, 1.0]] + [m["w"] for m in live["minutes"]])
    b = np.array([0.0] + [m["b"] for m in live["minutes"]])
    return np.column_stack([np.interp(minutes, knots, w[:, i]) for i in range(len(STATE))]), np.interp(minutes, knots, b)


def curve(live, gold, events, duration, prior):
    """Radiant's win chance at each whole minute. The result itself is not in it."""
    x = state(gold, events, duration)
    w, b = weights(live, np.arange(len(x)))
    p = min(.98, max(.02, prior))
    return 1 / (1 + np.exp(-((x * w[:, :4]).sum(1) + w[:, 4] * np.log(p / (1 - p)) + b)))


def moments(p, events, fights):
    """[(first minute, last minute, change for Radiant, what happened)] covering every minute with an event in it.

    Gold is only known once a minute, so events that share a minute cannot be told apart and are joined.
    p has the match result added as a last point. That last step is the finish, not the work of one event.
    """
    last = len(p) - 2
    spans = []
    for start, end, dr, dd, *_ in fights:
        spans.append([int(start // 60), int(end // 60) + 1, ("fight", dd, dr)])
    for t, code in events:
        kind = code[:-1]
        name = "Roshan" if code[0] == "R" else NAMES.get(kind)
        if name:
            spans.append([int(t // 60), int(t // 60) + 1, (name, code[-1])])
    out = []
    for a, z, what in sorted(spans, key=lambda s: s[:2]):
        a, z = min(a, last), min(z, last)
        if a >= z:
            continue
        if out and a < out[-1][1]:
            out[-1][1] = max(out[-1][1], z)
            out[-1][2].append(what)
        else:
            out.append([a, z, [what]])
    return [(a, z, float(p[z] - p[a]), describe(w)) for a, z, w in out] + [(last, last + 1, float(p[-1] - p[-2]), [["end"]])]


def describe(what):
    """[label parts]: ["f", kills by Radiant, kills by Dire] and ["r" or "d", objectives taken]."""
    fights = [w for w in what if w[0] == "fight"]
    out = [["f", len(fights), sum(w[1] for w in fights), sum(w[2] for w in fights)]] if fights else []
    for side in "rd":
        took = {}
        for w in what:
            if w[0] != "fight" and w[1] == side:
                took[w[0]] = took.get(w[0], 0) + 1
        if took:
            out.append([side, [[k, n] for k, n in took.items()]])
    return out


def curves(live, s):
    """{match_id: win chance by minute} for load_scenes() rows."""
    return {g.match_id: curve(live, g.gold, g.events, g.duration, g.prior) for g in s.itertuples(index=False)}


def replays(s, chances, fights, names, events):
    """What the site needs to draw each match, newest first."""
    out = []
    for g in s.sort_values("start_time", ascending=False).itertuples(index=False):
        p = np.append(chances[g.match_id], float(g.radiant_win))
        mine = p if g.radiant_win else 1 - p
        big = sorted(moments(p, g.events, fights.get(g.match_id, [])), key=lambda m: -abs(m[2]))[:6]
        out.append({"id": int(g.match_id), "t": int(g.start_time), "e": events.get(g.match_id, ""), "a": names.get(int(g.radiant_team_id), "?"),
                    "b": names.get(int(g.dire_team_id), "?"), "won": int(g.radiant_win), "len": int(g.duration),
                    "p": [round(100 * float(x)) for x in p], "low": round(100 * float(mine[:-1].min())),
                    "moved": round(float(np.abs(np.diff(p[:-1])).sum()), 2),
                    "big": [[a, z, round(100 * d), w] for a, z, d, w in big if abs(d) >= (.1 if w == [["end"]] else .03)]})
    return out


def sides(s):
    """Two rows per match for team tables."""
    for g in s.itertuples(index=False):
        yield g, int(g.radiant_team_id), int(g.radiant_win), 1
        yield g, int(g.dire_team_id), int(1 - g.radiant_win), -1


def tally(rows, least):
    """{team: [matches, won, expected wins, margin]} with a 95% margin for luck alone."""
    out = {}
    for t, x in pd.DataFrame(rows, columns=["team", "won", "p"]).groupby("team") if rows else ():
        if len(x) >= least:
            out[int(t)] = [len(x), int(x.won.sum()), round(float(x.p.sum()), 1), round(1.96 * float((x.p * (1 - x.p)).sum()) ** .5, 1)]
    return out


def team_luck(s, chances, least=20):
    """Wins against what the position at 20 minutes was worth, with both teams' strength already counted."""
    return tally([(t, won, float(p[20] if sign > 0 else 1 - p[20])) for g, t, won, sign in sides(s)
                  for p in [chances[g.match_id]] if len(p) > 20], least)


def crossings(s, chances):
    """First time each side reaches AHEAD, and first time it falls to 1 - AHEAD: (team, won, chance then, kind)."""
    out = []
    for g, t, won, sign in sides(s):
        p = chances[g.match_id][10:]                         # from ten minutes, where the model was fitted
        p = p if sign > 0 else 1 - p
        for kind, hit in (("closed", p >= AHEAD), ("rescued", p <= 1 - AHEAD)):
            if hit.any() and hit.argmax() > 0:               # starting there says nothing about closing
                out.append((t, won, float(p[hit.argmax()]), kind))
    return out


def team_closing(s, chances, least=8):
    c = crossings(s, chances)
    return {kind: tally([r[:3] for r in c if r[3] == kind], least) for kind in ("closed", "rescued")}


def team_table(s, chances, now, days):
    """{team: {luck, closed, rescued}} over the recent window, plus how everyone did."""
    r = s[s.start_time > now - days * DAY]
    if len(r) < 30:
        return None, {}
    luck, close = team_luck(r, chances), team_closing(r, chances)
    c = crossings(r, chances)
    league = {kind: [len(v), sum(x[1] for x in v), round(sum(x[2] for x in v), 1)] for kind in ("closed", "rescued") for v in [[x for x in c if x[3] == kind]]}
    return league, {t: {"luck": luck.get(t), "closed": close["closed"].get(t), "rescued": close["rescued"].get(t)}
                    for t in set(luck) | set(close["closed"]) | set(close["rescued"])}


def persistence(s, chances, days=120):
    """Do deserved-win gaps and closing carry over from one period to the next? Correlation between neighbours."""
    out = {}
    q = (s.start_time // (days * DAY)).astype(int)
    parts = {i: s[q == i] for i in sorted(q.unique())}

    def rate(d):
        return {t: (w - e) / n for t, (n, w, e, _) in d.items()}
    for name, f in (("luck", lambda x: rate(team_luck(x, chances, 25))), ("closed", lambda x: rate(team_closing(x, chances, 15)["closed"])),
                    ("rescued", lambda x: rate(team_closing(x, chances, 15)["rescued"]))):
        v = {i: f(x) for i, x in parts.items()}
        pairs = [(v[i][t], v[i + 1][t]) for i in v if i + 1 in v for t in v[i] if t in v[i + 1]]
        out[name] = [len(pairs), round(float(np.corrcoef(np.array(pairs).T)[0, 1]), 2)] if len(pairs) >= 30 else None
    return out
