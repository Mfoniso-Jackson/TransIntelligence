"""R2-Bench and EmbedLLM, as collected in RoutingCompendium (Varangot-Reille et al., 2026),
in the form of experiment 39's arrays. Prints counts, never scores.

Neither records what a call cost. It is estimated from published prices per
token (R2-Bench) or a price by model size (EmbedLLM, the collection's
table), the length of the question and a fixed length of answer. Then
scaled, as in experiment 40, so that the dearest model averages 5 dollars per 1000 calls.

Run: PYTHONPATH=. python experiments/exp41_test_first/prepare.py SPROUT_DIR COMPENDIUM_DIR OUT_DIR
"""
from __future__ import annotations

import ast
import sys

import numpy as np

from experiments.exp39_routing_models.prepare import projection, sprout, words
from experiments.exp40_tougher_rivals.prepare import DEAREST

ANSWER_TOKENS = 500
SIZES = ((4, 0.10), (8, 0.20), (21, 0.30), (41, 0.80), (80, 0.90), (110, 1.80))


def price(cost: str) -> tuple[float, float]:
    value = ast.literal_eval(cost)
    if isinstance(value, dict):
        return value["input"], value["output"]
    p = next((p for size, p in SIZES if value <= size), 1.80 + 0.03 * (value - 110))
    return p, p


def main() -> None:
    import pyarrow.parquet as pq
    folder, compendium, out = sys.argv[1:4]
    prompts, score, cost = sprout(folder, "train")
    project = projection(words(prompts), np.hstack([score, cost]))
    for name in ("R2Bench", "EmbedLLM"):
        file = pq.ParquetFile(f"{compendium}/{name}-perf.parquet")
        models, prompts, topics, parts = None, [], [], []
        for batch in file.iter_batches(1000, columns=["prompt", "dataset", "models_name", "models_performance"]):  # small, to spare memory
            names = batch["models_name"].flatten().to_pylist()
            models = models or names[:len(names) // len(batch)]
            assert names == models * len(batch), "every question should list the same models in the same order"
            prompts += batch["prompt"].to_pylist()
            topics += batch["dataset"].to_pylist()
            parts.append(batch["models_performance"].flatten().to_numpy(zero_copy_only=False).reshape(len(batch), len(models)))
        prices = {r["model"]: price(r["cost"]) for r in pq.read_table(f"{compendium}/{name}-cost.parquet").to_pylist()}
        priced = [i for i, m in enumerate(models) if m in prices]
        score = np.vstack(parts).astype(float)[:, priced]
        first = {}
        for i, q in enumerate(prompts):  # a question asked twice counts once
            first.setdefault(q, i)
        keep = np.array([i for i in first.values() if np.isfinite(score[i]).all()])
        prompts, score = [prompts[i] for i in keep], score[keep]
        low, high = score.min(), score.max()
        score = (score - low) / (high - low)
        tokens = np.array([len(p) / 4 for p in prompts])
        p = np.array([prices[models[i]] for i in priced])
        cost = tokens[:, None] * p[:, 0] + ANSWER_TOKENS * p[:, 1]
        topic = np.array(topics)[keep]
        np.savez(f"{out}/{name.lower()}.npz", x=words(prompts) @ project, score=score, cost=cost * DEAREST / cost.mean(0).max(), topic=topic)
        print(name, len(prompts), "questions,", len(priced), "models,", len(np.unique(topic)), "topics; scores rescaled from range", low, high)


if __name__ == "__main__":
    main()
