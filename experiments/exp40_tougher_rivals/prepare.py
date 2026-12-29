"""Adds LLMRouterBench (Li et al., 2026, arXiv 2601.07206, MIT licence) and the
topic of every question to experiment 39's arrays. Prints counts and costs, never scores.

Two pools that share no question and no model:
- flagship: large commercial and open models on the hard benchmarks;
- small: models of 7 to 9 billion parameters on the ordinary ones.
Only models with a recorded cost. "openrouter" is itself a router, not a
model, and is left out. In each pool costs are scaled so that the dearest
model averages 5 dollars per 1000 calls, as on SPROUT: otherwise the same
`price` would mean something else in each pool.

Run: PYTHONPATH=. python experiments/exp40_tougher_rivals/prepare.py SPROUT_DIR ROUTERBENCH.pkl BENCH_RELEASE_DIR OUT_DIR
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from experiments.exp39_routing_models.prepare import OnlyTables, projection, routerbench, sprout, words

POOLS = {
    "flagship": ["aime/hybrid", "arc-agi/v1", "gpqa/test", "hle/test", "livecodebench/test", "livemathbench/test", "mmlupro/test_3000", "simpleqa/test",
                 "swe-bench/verified", "tau2/test"],
    "small": ["arcc/test", "bbh/test", "emorynlp/test", "finqa/test", "humaneval/test", "kandk/test", "korbench/test", "math500/test", "mathbench/test",
              "mbpp/test", "medqa/test", "meld/test", "winogrande/valid"],
}
MISSING_TASKS_ALLOWED = 1  # a model may lack one benchmark; that benchmark is then dropped for all
DEAREST = 5.0


def records(root: str, task: str) -> dict[str, dict[int, tuple]]:
    """Per model: index -> (question, score, cost)."""
    out = {}
    for folder in sorted(glob.glob(f"{root}/{task}/*/")):
        files = sorted(glob.glob(f"{folder}/*.json"))
        if not files:
            continue
        with open(files[-1]) as f:
            rows = json.load(f)["records"]
        if sum((r["cost"] or 0) > 0 for r in rows) > len(rows) / 2:
            out[os.path.basename(folder[:-1])] = {r["index"]: (r["origin_query"], r["score"], r["cost"]) for r in rows}
    out.pop("openrouter", None)
    return out


def pool(root: str, tasks: list[str], excluded: set[str]):
    found = {t: records(root, t) for t in tasks}
    every = set().union(*found.values()) - excluded
    models = sorted(m for m in every if sum(m in f for f in found.values()) >= len(tasks) - MISSING_TASKS_ALLOWED)
    prompts, score, cost, topic, dropped = [], [], [], [], 0
    for t, f in found.items():
        lacking = [m for m in models if m not in f]
        if lacking:
            print("  dropped", t, "lacking", lacking)
            continue
        for i in sorted(f[models[0]]):
            rows = [f[m].get(i) for m in models]
            if any(r is None or r[1] is None or r[2] is None or r[0] != rows[0][0] for r in rows):
                dropped += 1
                continue
            prompts.append(str(rows[0][0]))
            score.append([r[1] for r in rows])
            cost.append([1000 * r[2] for r in rows])
            topic.append(t)
    cost = np.array(cost, float)
    return prompts, np.array(score, float), cost * DEAREST / cost.mean(0).max(), np.array(topic), models, dropped, cost.mean(0)


def main() -> None:
    folder, pickle_path, bench, out = sys.argv[1:5]
    prompts, score, cost = sprout(folder, "train")
    project = projection(words(prompts), np.hstack([score, cost]))

    import pyarrow.parquet as pq
    parts = [sprout(folder, s) for s in ("validation", "test")]
    topics = [str(d) for s in ("validation", "test") for p in sorted(glob.glob(f"{folder}/{s}-*.parquet"))
              for d in pq.ParquetFile(p).read(columns=["dataset"])["dataset"].to_pylist()]
    np.savez(f"{out}/sprout.npz", x=words(parts[0][0] + parts[1][0]) @ project, score=np.vstack([p[1] for p in parts]), cost=np.vstack([p[2] for p in parts]), topic=topics)

    prompts, score, cost, _, total = routerbench(pickle_path)
    assert len(prompts) == total
    with open(pickle_path, "rb") as f:
        names = OnlyTables(f).load()["eval_name"]
    np.savez(f"{out}/routerbench.npz", x=words(prompts) @ project, score=score, cost=cost, topic=[str(n).split("-")[0].split(".")[0] for n in names])

    for name, tasks in POOLS.items():
        prompts, score, cost, topic, models, dropped, dollars = pool(bench, tasks, set())
        np.savez(f"{out}/{name}.npz", x=words(prompts) @ project, score=score, cost=cost, topic=topic)
        assert score.min() >= 0 and score.max() <= 1, "scores are expected between 0 and 1"
        print(name, len(prompts), "questions,", dropped, "incomplete ones left out;", len(np.unique(topic)), "topics")
        for m, d in zip(models, dollars):
            print(f"   {m:<34}{d:9.3f} dollars per 1000 calls")


if __name__ == "__main__":
    main()
