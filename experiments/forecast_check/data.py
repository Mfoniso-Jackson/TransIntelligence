"""One product for each shop, with calendar dates, for the sample report. From FreshRetailNet-LT (Dingdong-Inc, CC BY 4.0).

`development`: the development stores of experiment 48, where the settings are chosen.
`test`: the 200 stores that experiment 48 opened for its own test. They are not new to us; no forecasting tool was run on them before.
The stores that are still closed stay closed.

Run: python experiments/forecast_check/data.py TRAIN.parquet OUT.npz development|test
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.exp48_fresh_food.data import STORES, rank  # noqa: E402
from experiments.real_data_screening.fresh_retail_split import part_of  # noqa: E402

COLUMNS = ["store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt", "discount", "holiday_flag"]
LONGEST_GAP_START, FEWEST_COMPLETE = 540, 300


def extract(path: str, part: str) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    stores = np.unique(np.array(pq.read_table(path, columns=["store_id"])["store_id"])).tolist()
    wanted = "held out" if part == "test" else part
    chosen = sorted((s for s in stores if part_of(s) == wanted), key=lambda s: rank("store", s))[:STORES]
    t = pq.read_table(path, columns=COLUMNS, filters=pc.field("store_id").isin(chosen))
    v = {c: np.array(t[c]) for c in COLUMNS if c != "dt"}
    v["day"] = np.array(t["dt"].to_pylist(), dtype="datetime64[D]")
    order = np.lexsort((v["day"], v["product_id"], v["store_id"]))
    v = {k: x[order] for k, x in v.items()}
    cuts = np.flatnonzero(np.diff(v["store_id"]) | np.diff(v["product_id"])) + 1
    best: dict[int, tuple] = {}
    for p in np.split(np.arange(len(order)), cuts):
        store, product = int(v["store_id"][p[0]]), int(v["product_id"][p[0]])
        span = int((v["day"][p[-1]] - v["day"][p[0]]).astype(int)) + 1
        if span >= LONGEST_GAP_START and (v["stock_hour6_22_cnt"][p] == 0).sum() >= FEWEST_COMPLETE:
            best[store] = min(best.get(store, ("~", None)), (rank("product", store, product), p), key=lambda x: x[0])
    picked = [best[s][1] for s in sorted(best)]
    print(f"{part}: {len(chosen)} stores, {len(picked)} with a product that qualifies")
    rows = np.concatenate(picked)
    return {"store": v["store_id"][rows], "product": v["product_id"][rows], "day": v["day"][rows].astype(int), "sold": v["sale_amount"][rows],
            "complete": v["stock_hour6_22_cnt"][rows] == 0, "price": v["discount"][rows], "holiday": v["holiday_flag"][rows]}


def load(path: str) -> list[dict]:
    z = dict(np.load(path))
    cuts = np.flatnonzero(np.diff(z["store"])) + 1
    return [{k: x[p] for k, x in z.items()} for p in np.split(np.arange(len(z["store"])), cuts)]


if __name__ == "__main__":
    if sys.argv[3] not in ("development", "test"):
        raise SystemExit("the part is `development` or `test`")
    np.savez_compressed(sys.argv[2], **extract(sys.argv[1], sys.argv[3]))
