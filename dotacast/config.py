import json
import tomllib
from pathlib import Path


def load(path="config.toml"):
    path = Path(path)
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg["root"] = cfg["home"] = path.resolve().parent
    params = cfg["root"] / "data" / "params.json"
    if params.exists():
        cfg["ratings"].update(json.loads(params.read_text())["ratings"])
    return cfg


def resolve(cfg, relative):
    return cfg["root"] / relative
