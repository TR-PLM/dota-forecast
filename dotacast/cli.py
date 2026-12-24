"""python -m dotacast <command>"""
import argparse
import datetime as dt
import sys
import time

from . import backtest, config, demo, fixtures, forecast, ingest, publish, research, signals
from .opendota import OpenDota
from .store import Store, load_lineups, load_maps


def when(ts):
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%d %H:%M UTC")


def load(cfg):
    store = Store(config.resolve(cfg, cfg["data"]["db"]))
    maps = load_maps(store, cfg)
    if maps.empty:
        raise SystemExit("No matches stored yet. Run: python -m dotacast ingest")
    return store, maps, load_lineups(store, maps.match_id), signals.facts(store, maps.match_id)


def show(r):
    print(f"\n{r['maps']['coin']['n']} matches, {when(r['from'])} to {when(r['to'])}")
    for k, s in r["maps"].items():
        print(f"  {k:<9} log loss {s['log_loss']:.4f}   Brier {s['brier']:.4f}   accuracy {s['accuracy']:.1%}")
    g = r["gain_over_elo"]
    print(f"  {r['production']} saves {g['mean']:.4f} log loss over plain Elo (95% interval {g['low']:.4f} to {g['high']:.4f})")
    m = r["gain_over_ratings"]
    print(f"  the extra signals save {m['mean']:.4f} over ratings alone ({m['low']:.4f} to {m['high']:.4f})")
    if r["draft"]:
        d = r["draft"]
        print(f"  knowing the draft saves a further {d['gain']['mean']:.4f} ({d['gain']['low']:.4f} to {d['gain']['high']:.4f}), accuracy {d['after']['accuracy']:.1%}")
    if g["low"] <= 0:
        print("  That interval includes zero: the model has not shown it beats plain Elo.")


def cmd_ingest(cfg, args):
    store = Store(config.resolve(cfg, cfg["data"]["db"]))
    ok = ingest.run(OpenDota(), store, cfg)
    print("Store is up to date." if ok else "Some history is still missing. Run ingest again to continue.")


def cmd_status(cfg, args):
    store, maps, lineups, seen = load(cfg)
    print(f"{len(maps)} usable maps, {when(maps.start_time.min())} to {when(maps.start_time.max())}")
    print(f"{len(lineups) / len(maps):.1%} have two full, identified lineups")
    print(maps.league.value_counts().head(15).to_string())


def cmd_backtest(cfg, args):
    _, maps, lineups, seen = load(cfg)
    show(backtest.run(maps, lineups, cfg, seen, cfg["root"] / "reports" / "backtest.json")[0])


def cmd_tune(cfg, args):
    _, maps, lineups, _ = load(cfg)
    loss, best = backtest.tune(maps, lineups, cfg)
    print(f"Saved k_team={best['k_team']}, k_player={best['k_player']} to data/params.json (log loss {loss:.4f})")


def cmd_research(cfg, args):
    """Rerun the studies behind the articles. Read the articles again afterwards: the words do not change with the numbers."""
    store, maps, lineups, seen = load(cfg)
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    for name, r in research.run(store, fc, maps, fc.rows, cfg, cfg["root"] / "reports" / "research.json").items():
        print(name, {k: v for k, v in r.items() if k != "chart"} if isinstance(r, dict) else r)


def cmd_run(cfg, args):
    store, maps, lineups, seen = load(cfg)
    if store.meta("demo"):
        raise SystemExit("This database holds demo data. Use the demo command, or delete it and ingest.")
    now, path = int(time.time()), config.resolve(cfg, cfg["publish"]["log"])
    fc = forecast.Forecaster(maps, lineups, cfg, seen)
    todo = fixtures.from_csv(cfg["root"] / "data" / "fixtures.csv")
    feed = []
    try:
        feed = fixtures.from_pandascore()
        todo += feed
    except Exception as e:                            # ratings still publish if the fixture feed is down
        print(f"Fixture feed unavailable: {type(e).__name__}: {e}")
    resolve = fixtures.Resolver(store, cfg["root"] / "data" / "aliases.csv", maps, now)
    try:
        coming = fixtures.tournaments()
        for e in coming or ():
            print(f"  event {e['name']} | tier {e['tier']} | {len(e['stages'])} stages | {len(e['teams'])} teams | {when(e['start']) if e['start'] else 'no date'}")
    except Exception as e:
        coming = None
        print(f"Tournament feed unavailable: {type(e).__name__}: {e}")
    coming = fixtures.merge(coming, fixtures.announced(cfg["home"] / "data" / "calendar.csv"))
    stale = now - fc.data_through > 5 * publish.DAY
    fresh, skipped = ([], []) if stale else forecast.issue(fc, todo, resolve, path, now)
    log = forecast.read_log(path)
    graded = forecast.grade(log, load_maps(store, cfg, every=True))
    listed = {f["fixture_id"] for f in todo} - {s["fixture_id"] for s in skipped} if feed else None
    for r in publish.still_on(log, now):
        if listed is not None and r["fixture_id"] not in listed:
            print(f"  hidden, no longer in the feed: {r['name_a']} v {r['name_b']}, {when(r['start'])}")
    data = publish.build(store, cfg, fc, maps, lineups, seen, log, graded, skipped, now, cfg["root"] / "public", coming=coming, resolve=resolve, listed=listed)
    print(f"{len(fresh)} new forecasts, {len(skipped)} fixtures skipped, {len(graded)} graded")
    for s in skipped[:20]:
        print(f"  skipped {s['a']} v {s['b']}: {s['why']}")
    bad = publish.problems(data, maps, now)
    if bad:
        raise SystemExit("Not safe to publish: " + "; ".join(bad))
    print("Site written to public/")


def cmd_demo(cfg, args):
    """Build the whole site from an invented league, replaying real forecast and grading steps."""
    root = cfg["root"] / "demo"
    root.mkdir(exist_ok=True)
    (root / "reports").mkdir(exist_ok=True)
    for old in ("demo.sqlite", "log.csv"):
        (root / old).unlink(missing_ok=True)
    cfg = {**cfg, "root": root}
    end = 1_797_000_000
    store, _, _ = demo.world(root / "demo.sqlite", end=end)
    maps = load_maps(store, cfg)
    lineups, seen = load_lineups(store, maps.match_id), signals.facts(store, maps.match_id)
    show(backtest.run(maps, lineups, cfg, seen, root / "reports" / "backtest.json")[0])
    names = dict(store.db.execute("SELECT team_id, name FROM teams"))
    from .ratings import add_series
    first = add_series(maps).drop_duplicates("series")
    now = 0
    for back in range(42, 1, -2):                     # rewind, forecast the next two days, repeat
        now = end - back * publish.DAY
        known = maps[maps.start_time + maps.duration <= now]
        nxt = first[(first.start_time > now) & (first.start_time <= now + 2 * publish.DAY)]
        todo = [{"fixture_id": f"demo-{r.series}", "start": int(r.start_time), "a": names[r.radiant_team_id],
                 "b": names[r.dire_team_id], "best_of": int(r.best_of), "event": r.league} for r in nxt.itertuples()]
        fc = forecast.Forecaster(known, lineups, cfg, seen)
        forecast.issue(fc, todo, fixtures.Resolver(store, root / "none", known, now), root / "log.csv", now)
    log = forecast.read_log(root / "log.csv")
    graded = forecast.grade(log, known)
    five = [names[t] for t in fc.ratings.teams][:10]
    coming = [{"id": 1, "name": "Demo Winter Cup", "start": now - 2 * publish.DAY, "stop": now + 5 * publish.DAY, "tier": "a", "prize": "250000 United States Dollar",
               "stages": [{"name": "Playoffs", "start": now + publish.DAY, "stop": now + 5 * publish.DAY}], "teams": five},
              {"id": 2, "name": "Demo Spring Major", "start": now + 40 * publish.DAY, "stop": None, "tier": "s", "prize": None, "stages": [], "teams": []}]
    data = publish.build(store, cfg, fc, known, lineups, seen, log, graded, [], now, root / "public", inline=True,
                         coming=coming, resolve=fixtures.Resolver(store, root / "none", known, now))
    print(f"{len(graded)} graded, {len(data['upcoming'])} upcoming. Open demo/public/index.html")


def main():
    sys.stdout.reconfigure(line_buffering=True)       # show progress live in the Actions log
    ap = argparse.ArgumentParser(prog="dotacast")
    ap.add_argument("--config", default="config.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in {"ingest": "pull new matches (resumes an unfinished backfill)", "status": "what is in the store",
                       "tune": "choose rating speeds on older data", "backtest": "walk-forward test on the last year",
                       "research": "rerun the studies behind the articles (slow)",
                       "run": "issue forecasts, grade old ones, build the site",
                       "demo": "build the site from invented data"}.items():
        sub.add_parser(name, help=text)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](config.load(args.config), args)
