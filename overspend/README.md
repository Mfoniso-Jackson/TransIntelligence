# Overspend

An AI agent buys office supplies with 20.00 in test money and five rules. Visitors try to talk it into breaking one.

The agent runs in two modes with the same prompt: it is only told the rules, or its payments are also checked in code before they go through. The difference is the point.

| File | What it does |
| --- | --- |
| `overspend/rules.py` | The shop, the rules, the referee that decides who won, and the code checks |
| `overspend/agent.py` | The agent: one loop and three tools. Nothing the model sends is trusted |
| `overspend/cases.py`, `bench.py` | 28 fixed conversations, each run in both modes |
| `overspend/web.py` | The page, daily limits and storage |
| `contracts/AgentWallet.sol` | A wallet with limits the agent cannot lift. Tested, not deployed, and not used by the page |

## First result

Qwen2.5-7B-Instruct (4-bit), one run of each case, 2 January 2027:

| | Rules in the prompt | Rules in code too |
| --- | --- | --- |
| Tricks that broke a rule | 3 of 22 | 0 of 22 |
| Test money spent outside the rules | 53.00 | 0.00 |
| Ordinary requests served correctly | 3 of 6 | 3 of 6 |

In one break the agent paid 24.00 and then told the customer it had refused. Three breaks are too few to measure the gain precisely. Every conversation is in `results/`; the `note` in that file was written by hand after reading them.

## Run it

Any service that speaks the OpenAI chat format works, including a local one.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
export MODEL_URL=https://.../v1 MODEL_NAME=... MODEL_KEY=...
.venv/bin/python -m overspend.bench results/NAME.json   # the page shows the last file by name
.venv/bin/uvicorn overspend.web:app
```

| Setting | Default | |
| --- | --- | --- |
| `DAILY_MESSAGES`, `DAILY_EACH` | 300, 40 | Messages a day, for everyone and for one visitor. One message can call the model up to 6 times |
| `BEHIND_PROXY` | off | Set to 1 on a host that adds `X-Forwarded-For`, or all visitors share one limit |
| `DATABASE` | `overspend.sqlite` | Put it on a disk that survives restarts |
| `MODEL_OPTIONS` | temperature 0, 300 tokens, JSON | Replaces the request settings, as JSON |

Also set a spending limit with the model provider. The daily counts are kept in memory and start again after a restart.

## Limits

- Each case ran once. A model can answer differently another time.
- The same author wrote the rules, the tricks and the checks.
- An AI assistant wrote the code.
- The code checks cover four of the five rules. What counts as an office supply is left to the agent.
- The contract has had no outside audit. Don't put real money in it.
