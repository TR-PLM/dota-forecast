"""An invented league with known true strengths, for tests and for previewing the site.

Because the true win chances are known, tests can check that the ratings recover
them. Nothing here says anything about how well real Dota 2 can be predicted.
"""
import json

import numpy as np

from .store import Store

DAY = 86400
FIRST = ("Amber Cobalt Crimson Ember Frost Granite Hollow Iron Jade Lunar Marble North Onyx Paper Quartz Rust "
         "Silver Tidal Umber Velvet").split()
SECOND = "Herons Lanterns Foxes Anchors Comets Badgers".split()
ITEMS = [("ember_blade", "Ember Blade", 4000), ("river_cloak", "River Cloak", 2400), ("stone_boots", "Stone Boots", 1400),
         ("moon_staff", "Moon Staff", 5200), ("hawk_eye", "Hawk Eye", 2700), ("iron_bark", "Iron Bark", 3600)]
HEROES = [f"{a}{b}" for a in ("", "Dark ", "Storm ", "Elder ", "Wild ") for b in
          "Archer Bulwark Cinder Druid Echo Falcon Golem Hexer Imp Jester Knight Lancer".split()]
ORDER = "bbBBbBBpPbbBPppPPpbBbBpP"                    # lower case = the side that picks first


def world(path, days=900, teams=36, end=1_797_000_000, seed=7, per_day=7):
    rng = np.random.default_rng(seed)
    st = Store(path)
    skill = {1000 + i: s for i, s in enumerate(rng.normal(0, .55, teams * 5 + 30))}
    pid = list(skill)
    roster = {100 + t: pid[t * 5:t * 5 + 5] for t in range(teams)}
    free = pid[teams * 5:]
    start = end - days * DAY
    names = [f"{a} {b}" for b in SECOND for a in FIRST]
    rng.shuffle(names)
    st.upsert("teams", [{"team_id": t, "name": names[i], "tag": names[i][:3]} for i, t in enumerate(roster)])
    st.upsert("players", [{"account_id": p, "name": f"player{p - 999:03d}", "country_code": None} for p in pid])
    st.upsert("heroes", [{"id": i + 1, "localized_name": h} for i, h in enumerate(HEROES)])
    st.upsert("items", [{"item": k, "name": n, "cost": c} for k, n, c in ITEMS])
    st.upsert("leagues", [{"leagueid": 1, "tier": "premium", "name": "Demo Major"},
                          {"leagueid": 2, "tier": "professional", "name": "Demo Circuit"},
                          {"leagueid": 3, "tier": "professional", "name": "Demo Streamers League"}])
    st.upsert("patches", [{"patch": f"D.{i + 1}", "start_time": start + i * 200 * DAY} for i in range(5)])
    matches, players, buys, scenes, fights, drafts, truth, mid, sid = [], [], [], [], [], [], {}, 10_000, 500
    for d in range(days):
        for p in pid:
            skill[p] += rng.normal(0, .015) - .0004 * skill[p]
        if rng.random() < .12:                       # a transfer
            t, slot, new = rng.choice(list(roster)), rng.integers(5), rng.integers(len(free))
            roster[t][slot], free[new] = free[new], roster[t][slot]
        ids = list(roster)
        for _ in range(per_day):
            a, b = (int(x) for x in rng.choice(ids, 2, replace=False))
            gap = np.mean([skill[p] for p in roster[a]]) - np.mean([skill[p] for p in roster[b]])
            when, stype, sid = start + d * DAY + int(rng.integers(0, 70000)), int(rng.choice([0, 1, 1, 1, 2, 3])), sid + 1
            need, wa, wb, n = {0: 1, 1: 2, 2: 3, 3: 9}[stype], 0, 0, 0
            while max(wa, wb) < need and not (stype == 3 and n == 2):
                rad, dire, g = (a, b, gap) if rng.random() < .5 else (b, a, -gap)
                p = 1 / (1 + np.exp(-(2.2 * g + .08)))
                win = bool(rng.random() < p)
                dur, mid, n = int(np.clip(rng.normal(2200, 400), 1000, 4500)), mid + 1, n + 1
                truth[mid] = (1 / (1 + np.exp(-2.2 * g - .08)) + 1 / (1 + np.exp(-2.2 * g + .08))) / 2
                wa, wb = wa + ((rad == a) == win), wb + ((rad == a) != win)
                matches.append(dict(match_id=mid, start_time=when, duration=dur, radiant_win=win, radiant_team_id=rad,
                                    dire_team_id=dire, series_id=sid, series_type=stype, leagueid=int(rng.choice([1, 2, 2])),
                                    radiant_score=0, dire_score=0))
                if mid % 10:
                    mins, drift = dur // 60, (180 if win else -180)
                    gold = np.cumsum(rng.normal(drift, 900, mins + 1)).astype(int)
                    gold[0] = 0
                    ev = [[int(t), k + ("r" if rng.random() < (.7 if win else .3) else "d")] for t, k in
                          ((rng.normal(800, 120), "tower1"), (rng.normal(1250, 200), "R"), (rng.normal(1500, 200), "T"),
                           (rng.normal(1700, 200), "tower2"), (rng.normal(2100, 200), "melee")) if 0 < t < dur]
                    count = {k: json.dumps(rng.poisson(r, dur // 300 + 1).tolist()) for k, r in
                             (("kills_r", 4), ("kills_d", 4), ("smokes_r", 1.2), ("smokes_d", 1.2))}
                    brawls = []
                    for t in sorted(rng.uniform(300, dur - 60, rng.poisson(6)).astype(int).tolist()):
                        good = rng.random() < (.65 if win else .35)
                        lost, dead = int(rng.integers(0, 3)), int(rng.integers(3, 6))
                        brawls.append([t, t + 30, lost if good else dead, dead if good else lost, 1500 if good else -1500, 5, 5, 0])
                    fights.append(dict(match_id=mid, fights=json.dumps(brawls)))
                    scenes.append(dict(match_id=mid, gold=json.dumps(gold.tolist()), events=json.dumps(sorted(ev)), **count))
                taken = set()
                sides = ([], [])
                for base, team, w in ((0, rad, win), (128, dire, not win)):
                    for pos, p in enumerate(roster[team]):
                        q = skill[p] * .15 + .12 * w + rng.normal(0, .12)
                        gpm = max(150, (680, 600, 520, 340, 270)[pos] * (1 + q))
                        hero = next(h for h in (int(1 + (p * 7 + k) % len(HEROES)) for k in rng.permutation(14)) if h not in taken)
                        taken.add(hero)
                        sides[base > 0].append(hero)
                        early = int(gpm * 7.2 + rng.normal(0, 200))
                        parsed = {} if mid % 10 == 0 else dict(      # some replays never get parsed
                            lane_role=1 + pos % 3, lh10=max(0, early // 75), dn10=int(rng.poisson(5)), gold10=early, xp10=int(early * 1.2),
                            gold20=early * 2, obs_placed=int(rng.poisson((0, 1, 1, 5, 9)[pos])), sen_placed=int(rng.poisson((0, 1, 1, 7, 9)[pos])),
                            camps_stacked=int(rng.poisson(2)), rune_pickups=int(rng.poisson(4)), stuns=float(rng.gamma(3, 9)),
                            firstblood_claimed=int(pos == 1 and w), towers_killed=1, roshans_killed=int(pos == 0 and w),
                            teamfight_participation=float(rng.uniform(.3, .9)), buybacks=int(rng.poisson(.5)))
                        if parsed:
                            spent = 0
                            for j in rng.permutation(6)[:4] if rng.random() < .4 else [(hero + s) % 6 for s in range(4)]:
                                key, _, cost = ITEMS[int(j)]
                                spent += cost
                                t = int(60 * spent / gpm + rng.normal(60, 60))
                                if 0 < t < dur:
                                    buys.append(dict(match_id=mid, player_slot=base + pos, item=key, t=t))
                        players.append(dict(match_id=mid, player_slot=base + pos, account_id=p, hero_id=hero, denies=5, **parsed,
                                            kills=int(max(0, (8, 7, 5, 3, 2)[pos] * (1 + 2 * q))), deaths=int(max(0, 5 * (1 - 1.5 * q))),
                                            assists=int(max(0, (8, 9, 12, 14, 15)[pos] * (1 + q))), gold_per_min=int(gpm),
                                            xp_per_min=int(gpm * 1.1), last_hits=int(gpm / 2), hero_damage=int(gpm * dur / 25),
                                            tower_damage=int(2000 * (1 + q)), hero_healing=0, net_worth=int(gpm * dur / 60)))
                first, left = int(rng.integers(2)), [h for h in rng.permutation(len(HEROES)) + 1 if h not in taken]
                order = [list(rng.permutation(s)) for s in sides]
                draft = []
                for c in ORDER:
                    s = first if c.islower() else 1 - first
                    draft.append(f"{c.lower()}{s}:{(order[s] if c in 'pP' else left).pop()}")
                drafts.append(dict(match_id=mid, draft=",".join(draft)))
                when += dur + 900
    st.upsert("matches", matches)
    st.upsert("player_matches", players)
    st.upsert("purchases", buys)
    st.upsert("scenes", scenes)
    st.upsert("fights", fights)
    st.upsert("drafts", drafts)
    st.meta("demo", 1)
    return st, truth, roster
