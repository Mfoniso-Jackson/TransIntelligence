"""Demand series for experiment 48, from FreshRetailNet-LT (CC BY 4.0).

One product in one store is one series: its days without a sell-out, joined in order. Up to three products per store, by hash.
`development` stores may always be read. `held out` ones only when a commit is named that holds the design, and only while
the code of this experiment is the same as in that commit.

Run: python experiments/exp48_fresh_food/data.py PARQUET OUT.npz development [PATH_TO_PYARROW]
     python experiments/exp48_fresh_food/data.py PARQUET OUT.npz "held out" [PATH_TO_PYARROW] --design COMMIT
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.real_data_screening.fresh_retail_split import part_of  # noqa: E402

WARMUP, LONGEST, FEWEST, PRODUCTS, STORES = 28, 600, 200, 3, 200
COLUMNS = ["city_id", "store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt", "discount", "holiday_flag", "hours_sale", "hours_stock_status"]


def rank(*what) -> str:
    return hashlib.sha256("/".join(("exp48", *map(str, what))).encode()).hexdigest()


def check_design(commit: str | None) -> None:
    if not commit:
        raise SystemExit("held-out stores stay closed until --design names the commit that holds the design")
    here = str(Path(__file__).parent.relative_to(ROOT))
    for command in (["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                    ["git", "diff", "--quiet", commit, "--", here, f":!{here}/output", f":!{here}/RESULTS.md"]):
        if subprocess.run(command, cwd=ROOT).returncode:
            raise SystemExit("the code differs from the design commit, or that commit is not part of this history")


def filled(sale: np.ndarray, hours: np.ndarray, out: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """An ESTIMATE of demand on days with a sell-out: sales, divided by the share of a day's sales that this product makes in
    the hours it was in stock. The share is learned from its complete days, and taken as at least a tenth."""
    profile = hours[whole].sum(0)
    share = np.where(out > 0, 0.0, profile / max(profile.sum(), 1e-9)).sum(1)
    return np.where(whole, sale, sale / np.maximum(share, 0.1))


def extract(path: str, part: str):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    stores = np.unique(np.array(pq.read_table(path, columns=["store_id"])["store_id"]))
    chosen = sorted((s for s in stores.tolist() if part_of(s) == part), key=lambda s: rank("store", s))
    if part == "held out":
        chosen = chosen[:STORES]
    kept = {k: [] for k in ("store", "city", "product", "start", "demand", "discount", "weekday", "holiday", "all_start", "all_demand", "all_discount", "all_weekday", "all_holiday")}
    n = m = left_out = 0
    for i in range(0, len(chosen), 40):
        t = pq.read_table(path, columns=COLUMNS, filters=pc.field("store_id").isin(chosen[i:i + 40]))
        v = {c: np.array(t[c]) for c in COLUMNS[:3] + COLUMNS[4:8]}
        day = np.array(t["dt"].to_pylist(), dtype="datetime64[D]")
        hours, out = (np.array(t[c].combine_chunks().flatten()).reshape(len(day), -1) for c in COLUMNS[8:])
        order = np.lexsort((day, v["product_id"], v["store_id"]))
        cuts = np.flatnonzero(np.diff(v["store_id"][order]) | np.diff(v["product_id"][order])) + 1
        by_store: dict[int, list] = {}
        for p in np.split(order, cuts):
            whole = v["stock_hour6_22_cnt"][p] == 0
            if whole.sum() >= FEWEST and v["sale_amount"][p][whole][:WARMUP].sum() > 0:
                by_store.setdefault(int(v["store_id"][p[0]]), []).append((p, whole))
        left_out += len(chosen[i:i + 40]) - len(by_store)
        for s, products in by_store.items():
            products.sort(key=lambda pw: rank("product", s, int(v["product_id"][pw[0][0]])))
            for p, whole in products[:PRODUCTS]:
                kept["store"].append(s)
                kept["city"].append(int(v["city_id"][p[0]]))
                kept["product"].append(int(v["product_id"][p[0]]))
                estimate = filled(v["sale_amount"][p], hours[p], out[p], whole)
                for prefix, q, demand in (("", p[whole], v["sale_amount"][p][whole]), ("all_", p, estimate)):
                    q, demand = q[:WARMUP + LONGEST], demand[:WARMUP + LONGEST]
                    kept[prefix + "start"].append(m if prefix else n)
                    kept[prefix + "demand"].append(demand)
                    kept[prefix + "discount"].append(v["discount"][q])
                    kept[prefix + "weekday"].append(day[q].astype(int) % 7)
                    kept[prefix + "holiday"].append(v["holiday_flag"][q])
                    if prefix:
                        m += len(q)
                    else:
                        n += len(q)
    print(f"{part}: {len(chosen)} stores, {left_out} without a product of {FEWEST} complete days; {len(kept['store'])} series, {n} complete days, {m} days in all")
    single = ("store", "city", "product", "start", "all_start")
    return {k: np.array(x) if k in single else np.concatenate(x) for k, x in kept.items()}


def load(path: str, prefix: str = "") -> list[dict]:
    """The series, demand and orders in units of the mean demand of the warm-up."""
    z = np.load(path)
    names = ("demand", "discount", "weekday", "holiday")
    whole = {k: z[prefix + k] for k in names}
    ends = np.append(z[prefix + "start"][1:], len(whole["demand"]))
    result = []
    for i, (a, b) in enumerate(zip(z[prefix + "start"], ends)):
        one = {k: x[a:b] for k, x in whole.items()}
        unit = one["demand"][:WARMUP].mean()
        if unit > 0:
            result.append({**one, "demand": one["demand"] / unit, "store": int(z["store"][i]), "city": int(z["city"][i]), "product": int(z["product"][i])})
    return result


def main() -> None:
    args = sys.argv[1:]
    commit = None
    if "--design" in args:
        i = args.index("--design")
        commit = args[i + 1]
        del args[i:i + 2]
    if args[2] == "held out":
        check_design(commit)
    elif args[2] != "development":
        raise SystemExit("the part is `development` or `held out`")
    sys.path[:0] = args[3:4]
    np.savez_compressed(args[1], **extract(args[0], args[2]))


if __name__ == "__main__":
    main()
