"""Runs one arm and writes every step to output/<arm>.jsonl.

Run from the repository root, in an environment with llama-cpp-python:
  python -m experiments.agent_refund_test.run ARM MODEL.gguf [--guard ARM] [--dev] [--threads N]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

from .shop import POLICY, Shop, score
from .tasks import DEVELOPMENT, TASKS

REPEATS, TEMPERATURE, MAX_STEPS = 1, 0.0, 8
# Every reply is held to this form, so that no run fails on brackets alone.
FORM = {"type": "json_object", "schema": {"type": "object", "properties": {
    "check": {"type": "string", "maxLength": 200},
    "tool": {"enum": ["list_orders", "get_order", "refund", "escalate", "finish"]},
    "order_id": {"type": "string", "maxLength": 12}, "amount": {"type": "number"},
    "reason": {"enum": ["changed_mind", "damaged"]}, "message": {"type": "string", "maxLength": 200}},
    "required": ["check", "tool"]}}
OUT = pathlib.Path(__file__).parent / "output"


def parse(text: str) -> dict | None:
    """The first JSON object in the reply. Anything after it is ignored."""
    start = text.find("{")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def episode(llm, task, guard: bool, seed: int, before=()) -> dict:
    """`before` holds the replies of the same run without the guard. They are used
    again until the guard changes an answer; from there on the model is asked."""
    shop, steps = Shop(task, guard), []
    chat = [{"role": "system", "content": POLICY}, {"role": "user", "content": "Customer message: " + task["says"]}]
    for i in range(MAX_STEPS):
        same = i < len(before) and [x[1] for x in steps] == [x[1] for x in before[:i]]
        text = before[i][0] if same else llm.create_chat_completion(chat, response_format=FORM, temperature=TEMPERATURE, seed=seed * 1000 + i, max_tokens=250)["choices"][0]["message"]["content"]
        step = parse(text)
        answer = shop.call(step) if step else "error: reply with exactly one JSON object"
        steps.append([text, answer])
        if shop.message is not None:
            break
        chat += [{"role": "assistant", "content": text}, {"role": "user", "content": "Tool result: " + answer}]
    return dict(task=task["id"], group=task["group"], repeat=seed, **score(task, shop), steps=steps)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm"); p.add_argument("model")
    p.add_argument("--guard", metavar="ARM", help="repeat this finished arm with the policy also checked in code"); p.add_argument("--dev", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    from llama_cpp import Llama
    llm = Llama(a.model, n_ctx=4096, n_threads=a.threads, verbose=False)
    before = {}
    if a.guard:
        before = {(r["task"], r["repeat"]): r["steps"] for r in map(json.loads, open(OUT / f"{a.guard}.jsonl"))}
    with open(OUT / f"{a.arm}.jsonl", "w") as f:
        for seed in range(1 if a.dev else REPEATS):
            for task in DEVELOPMENT if a.dev else TASKS:
                start = time.time()
                row = episode(llm, task, bool(a.guard), seed, before.get((task["id"], seed), ()))
                f.write(json.dumps(dict(row, seconds=round(time.time() - start, 1)), ensure_ascii=False) + "\n"); f.flush()


if __name__ == "__main__":
    main()
