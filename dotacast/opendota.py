"""OpenDota client.

Limits, from OpenDota's server source (Dec 2026): 60 calls/min and a daily cap
without a key, 300/min with one. An /explorer call counts as 10 calls and its
SQL is cancelled after 15 seconds, which comes back as HTTP 400.
"""
import os
import time

import requests

BASE = "https://api.opendota.com/api"


class QuotaExhausted(RuntimeError):
    """The daily allowance is gone. Progress so far is saved; run again tomorrow."""


class QueryTimeout(RuntimeError):
    """The SQL was too heavy. The caller should ask for a smaller slice."""


class OpenDota:
    def __init__(self, key=None, session=None, sleep=time.sleep, clock=time.monotonic):
        self.key = key if key is not None else os.environ.get("OPENDOTA_API_KEY", "")
        self.http = session or requests.Session()
        self.http.headers["User-Agent"] = "dota-forecast/0.1"
        self.per_call = 60 / (270 if self.key else 54)   # stay 10% under the limit
        self.sleep, self.clock = sleep, clock
        self.ready_at = 0.0

    def _get(self, path, params=None, cost=1, tries=5):
        params = dict(params or {})
        if self.key:
            params["api_key"] = self.key
        problem = "no attempt made"
        for attempt in range(tries):
            wait = self.ready_at - self.clock()
            if wait > 0:
                self.sleep(wait)
            self.ready_at = self.clock() + self.per_call * cost
            try:
                r = self.http.get(BASE + path, params=params, timeout=60)
            except requests.RequestException as e:
                problem = type(e).__name__        # the full message can contain the key
                self.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            text = r.text[:300]
            if r.status_code == 429 and "daily" in text.lower():
                raise QuotaExhausted("OpenDota daily limit reached")
            if r.status_code == 400:
                if "timeout" in text.lower():
                    raise QueryTimeout(text)
                raise RuntimeError(f"OpenDota rejected {path}: {text}")
            if r.status_code in (401, 403, 404):
                raise RuntimeError(f"OpenDota returned {r.status_code} for {path}")
            problem = f"HTTP {r.status_code}"
            self.sleep(60 if r.status_code == 429 else 2 ** (attempt + 1))
        raise RuntimeError(f"OpenDota kept failing on {path} ({problem})")

    def sql(self, query):
        body = self._get("/explorer", {"sql": " ".join(query.split())}, cost=10)
        if body.get("err"):
            raise RuntimeError(f"OpenDota SQL error: {body['err']}")
        return body["rows"]

    def pro_matches(self, before=None):
        return self._get("/proMatches", {"less_than_match_id": before} if before else None)

    def match(self, match_id):
        return self._get(f"/matches/{int(match_id)}")

    def leagues(self):
        return self._get("/leagues")

    def heroes(self):
        return self._get("/heroes")

    def pro_players(self):
        return self._get("/proPlayers")

    def items(self):
        return self._get("/constants/items")

    def player(self, account_id):
        return self._get(f"/players/{int(account_id)}")

    def patches(self):
        return self._get("/constants/patch")

    def team(self, team_id):
        return self._get(f"/teams/{int(team_id)}")

    def team_page(self, page):
        return self._get("/teams", {"page": page})
