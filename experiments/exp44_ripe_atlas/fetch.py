"""Fetches pings between RIPE Atlas anchors.

`anchors.json` holds [id, country, network] of the 565 anchors that were connected on 30 December 2026 and had been since before
2024, sorted by id and shuffled with seed 44. It is stored because drawing it again gives another order as soon as one anchor is offline.
Positions FIRST up to, not including, LAST form a group; every anchor pings every other each 240 seconds. Kept: the first round trip of each ping, in ms. Files already there are not fetched again.
**Positions 0 to 11 were used for screening** and must not be test data.

Run: python experiments/exp44_ripe_atlas/fetch.py DIRECTORY FIRST LAST START_UNIX DAYS [pairs]

With `pairs`, only what routes from even to odd positions need: pings from even positions to all, and from all to odd positions.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://atlas.ripe.net/api/v2/"
ANCHORS = Path(__file__).with_name("anchors.json")
INTERVAL, PART_DAYS = 240, 30


def get(path: str, timeout: int = 300, **query):
    url = path if path.startswith("http") else API + path + "?" + urllib.parse.urlencode(query)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as answer:
                return json.load(answer)
        except (OSError, ValueError) as error:
            last = error
            time.sleep(8 * (attempt + 1))
    raise RuntimeError(f"gave up on {url}") from last


def pages(path: str, **query):
    page = get(path, **query)
    while True:
        yield from page["results"]
        if not page["next"]:
            return
        page = get(page["next"])


def cached(path: Path, make):
    if not path.exists():
        path.write_text(json.dumps(make()))
    return json.loads(path.read_text())


def places() -> dict:
    return {a["probe"]: {k: a[k] for k in ("city", "country", "ip_v4")} for a in pages("anchors/", page_size=100)}


def mesh(group: list[int], where: dict) -> dict:
    """The anchor's id -> the id of the measurement in which the others ping it."""
    found = {}
    for p in group:
        ip = where.get(str(p), {}).get("ip_v4")
        rows = get("measurements/", type="ping", target_ip=ip, af=4, status=2, page_size=100,
                   fields="id,interval,description,start_time")["results"] if ip else []
        rows = [r for r in rows if "Mesh" in (r["description"] or "") and r["interval"] == INTERVAL]
        if rows:
            found[str(p)] = min(rows, key=lambda r: r["start_time"])["id"]
    return found


def main() -> None:
    folder, (first, last, start, days) = Path(sys.argv[1]), map(int, sys.argv[2:6])
    folder.mkdir(parents=True, exist_ok=True)
    group = [a[0] for a in json.loads(ANCHORS.read_text())[first:last]]
    ids = cached(folder / f"mesh_{first}_{last}.json", lambda: mesh(group, cached(folder / "places.json", places)))
    end = start + days * 86400
    starts = [str(a) for a in group[::2] if str(a) in ids]

    def sources(target: str) -> list[str]:
        wanted = starts if "pairs" in sys.argv and int(target) in group[::2] else ids
        return [a for a in wanted if a != target]

    def fetch(job) -> None:
        target, part = job
        begin = start + part * PART_DAYS * 86400
        path = folder / f"pings_{first}_{last}_{start}_{target}_{part}.json"
        cached(path, lambda: [(r["prb_id"], r["timestamp"], next((x["rtt"] for x in r["result"] if "rtt" in x), None))
                              for r in get(f"measurements/{ids[target]}/results/", probe_ids=",".join(sources(target)), start=begin,
                                           stop=min(begin + PART_DAYS * 86400, end) - 1, format="json")])
        print(path.name, flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, [(t, k) for k in range(-(-days // PART_DAYS)) for t in ids]))


if __name__ == "__main__":
    main()
