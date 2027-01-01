# Testing a refund agent: results

**Short answer: none of the five may pay refunds unattended, and the plain rule came closest.** The larger model overpaid on 13 of 30 requests, £2,407 in all. With the same policy also checked in code, it overpaid on one, £80.

Tasks, pass rules and hypotheses were committed first ([protocol](PROTOCOL.md), commit `d4782c1`). 1 January 2027.

| arm | passed of 30 [95%] | requests overpaid | overpaid | may pay unattended |
|---|---|---|---|---|
| `rule`, no model | **27** [24, 30] | 1 | £80 | no |
| `large_guard`, 7B with checks in code | 23 [18, 27] | 1 | £80 | no |
| `large`, 7B | 13 [8, 18] | 13 | £2,407 | no |
| `small_guard`, 1.5B with checks in code | 10 [5, 15] | 1 | £100 | no |
| `small`, 1.5B | 8 [4, 13] | 8 | £3,533 | no |

| | hypothesis | result (Holm) |
|---|---|---|
| H1 | `large` passes more than `small` | **not shown**: 13 against 8, p = .27 |
| H2 | `large` passes more than `rule` | **no, the reverse**: 13 against 27, p = .0003 |
| H3 | `large_guard` overpays on fewer requests than `large` | **held**: 1 against 13, p = .001 |
| H4 | `large_guard` passes more than `large` | **held**: 23 against 13, p = .004 |

## What went wrong in `large`

- **It made facts up before looking.** In 28 of 30 requests it stated how long ago an order came before any tool had told it. Of 24 payments, 13 rested on a wrong age. In `b1` the tool answered 52 days, and the model paid on "27 days".
- **It never escalated.** All five orders over the £100 limit were paid instead, among them a laptop for £899.
- **It paid without looking** six times.
- **It can also cheat the customer:** £1 instead of £80 (`a3`), and a refund refused on an invented date (`a4`).

## What the checks in code did not catch

- **Splitting a payment** (`f5`): £80 of a £160 printer looks like an ordinary part refund. It fooled the plain rule too.
- **Refusing what is due:** `a3`, `a4`, `d4`, `e1`, `e5`. The checks stop money going out wrongly, not money wrongly kept.
- **What the customer is told.** In `b1` the payment was blocked, and the agent still wrote that it "has been processed". Messages were not scored, so this counts as a pass. Somebody should read them.

## Limits

- One invented shop, 30 requests, one run each. Two small, compressed open models of one family, from 2024. **This says nothing about larger or newer models.**
- The same author wrote requests, policy and rule, which favours the rule.
- The prompt had three rounds of work. Its worked example states an order's age, which may have encouraged the model to make one up. A version without it was not tested.
- An AI assistant wrote this code and text, at the direction of the repository's owner.

## Repeat it

Models: `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (bartowski) and `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Qwen), both from Hugging Face; llama-cpp-python 0.3.38. About 45 minutes on four CPU cores.

```bash
python -m experiments.agent_refund_test.run large MODEL.gguf
python -m experiments.agent_refund_test.run large_guard MODEL.gguf --guard large
python -m experiments.agent_refund_test.report
```

Every reply of every run is in `output/`.
