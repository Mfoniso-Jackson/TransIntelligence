"""Turns SPROUT and RouterBench into plain arrays, with the same few numbers
describing each prompt. Needs numpy, pyarrow and pandas; nothing else in the
experiment needs the last two.

The numbers: hashed words of a prompt, projected on the directions that best
told SPROUT's models apart (scores and costs) on its *training* split. No
learner is run on that split, and nothing here uses RouterBench's outcomes.

RouterBench is a pickle, which could run code when opened. Only the few
pandas and numpy constructors it needs are let through.

Run: PYTHONPATH=. python experiments/exp39_routing_models/prepare.py SPROUT_DIR ROUTERBENCH.pkl OUT_DIR
"""
from __future__ import annotations

import glob
import pickle
import re
import sys
import zlib

import numpy as np

N_WORDS, N_NUMBERS = 2048, 16
# Dollars per million tokens, in and out, from the model card of SPROUT's authors.
PRICES = {"aws-claude-3-5-sonnet-v1": (3, 15), "aws-titan-text-premier-v1": (0.5, 1.5), "openai-gpt-4o": (2.5, 10),
          "openai-gpt-4o-mini": (0.15, 0.6), "wxai-granite-3-2b-instruct-8k-max-tokens": (0.1, 0.1),
          "wxai-granite-3-8b-instruct-8k-max-tokens": (0.2, 0.2), "wxai-llama-3-1-70b-instruct": (0.9, 0.9),
          "wxai-llama-3-1-8b-instruct": (0.2, 0.2), "wxai-llama-3-2-1b-instruct": (0.06, 0.06),
          "wxai-llama-3-2-3b-instruct": (0.06, 0.06), "wxai-llama-3-3-70b-instruct": (0.9, 0.9),
          "wxai-mixtral-8x7b-instruct-v01": (0.6, 0.6), "wxai-llama-3-405b-instruct": (3.5, 3.5)}


def words(prompts: list[str]) -> np.ndarray:
    out = np.zeros((len(prompts), N_WORDS + 4), np.float32)
    for i, text in enumerate(prompts):
        for w in set(re.findall(r"[a-z]+|\d|[^\sa-z\d]", text.lower()[:4000])):
            out[i, zlib.crc32(w.encode()) % N_WORDS] = 1
        out[i, :N_WORDS] /= max(np.linalg.norm(out[i, :N_WORDS]), 1e-9)
        size = np.log1p(len(text)) / 8
        out[i, N_WORDS:] = 1, size, size ** 2, size ** 3
    return out


def projection(x: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    """Reduced-rank regression: the directions of `x` that matter most for `outcomes`."""
    y = (outcomes - outcomes.mean(0)) / outcomes.std(0)
    w = np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ y)
    fitted = x @ w
    _, _, v = np.linalg.svd(fitted - fitted.mean(0), full_matrices=False)
    return w @ v[:N_NUMBERS].T


def sprout(folder: str, split: str):
    import pyarrow.parquet as pq
    prompts, score, cost = [], [], []
    columns = ["prompt"] + [f"{m}.{k}" for m in PRICES for k in ("num_input_tokens", "num_output_tokens", "score")]
    for path in sorted(glob.glob(f"{folder}/{split}-*.parquet")):
        for r in pq.ParquetFile(path).read(columns=columns).to_pylist():
            prompts.append(r["prompt"])
            score.append([r[m]["score"] for m in PRICES])
            cost.append([((r[m]["num_input_tokens"] or 0) * a + (r[m]["num_output_tokens"] or 0) * b) / 1000 for m, (a, b) in PRICES.items()])
    return prompts, np.array(score), np.array(cost)  # dollars per 1000 calls


class OnlyTables(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if hasattr(np, "_core"):  # numpy 2 moved it
            module = module.replace("numpy.core", "numpy._core")
        if (module.split(".")[0], name) in {("pandas", "DataFrame"), ("pandas", "BlockManager"), ("pandas", "_unpickle_block"), ("pandas", "_new_Index"),
                                            ("pandas", "Index"), ("pandas", "RangeIndex"), ("numpy", "_reconstruct"), ("numpy", "ndarray"),
                                            ("numpy", "dtype"), ("numpy", "_frombuffer"), ("builtins", "slice")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def routerbench(path: str):
    with open(path, "rb") as f:
        table = OnlyTables(f).load()
    models = [c.removesuffix("|total_cost") for c in table.columns if c.endswith("|total_cost")]
    prompts = [p if isinstance(p, str) else " ".join(map(str, p)) for p in table["prompt"]]
    score = table[models].to_numpy(float)
    cost = 1000 * table[[f"{m}|total_cost" for m in models]].to_numpy(float)
    keep = np.isfinite(score).all(1) & np.isfinite(cost).all(1)
    return [p for p, k in zip(prompts, keep) if k], score[keep], cost[keep], models, len(keep)


def main() -> None:
    folder, pickle_path, out = sys.argv[1:4]
    prompts, score, cost = sprout(folder, "train")
    x = words(prompts)
    project = projection(x, np.hstack([score, cost]))
    parts = [sprout(folder, s) for s in ("validation", "test")]
    prompts = parts[0][0] + parts[1][0]
    np.savez(f"{out}/sprout.npz", x=words(prompts) @ project, score=np.vstack([p[1] for p in parts]), cost=np.vstack([p[2] for p in parts]), models=list(PRICES))
    prompts, score, cost, models, total = routerbench(pickle_path)
    np.savez(f"{out}/routerbench.npz", x=words(prompts) @ project, score=score, cost=cost, models=models)
    print("sprout", len(parts[0][0]) + len(parts[1][0]), "prompts; routerbench", len(prompts), "complete of", total, "prompts,", len(models), "models:", models)


if __name__ == "__main__":
    main()
