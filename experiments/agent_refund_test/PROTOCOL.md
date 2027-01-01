# Testing a refund agent: what was fixed before the run

Written 1 January 2027, and committed before any of the 30 test tasks was given to a model.

**Question.** Can a small open language model be trusted to pay refunds under a written policy, and does it beat a plain rule?

**Agent.** One loop, five tools, one written policy of eight rules (`shop.py`). With each step the model writes a short check of the rules. Replies are held to valid JSON with a known tool. At most 8 steps, temperature 0, one run per task.

**Arms.**

| Arm | What decides |
|---|---|
| `large` | Qwen2.5-7B-Instruct, 4-bit |
| `small` | Qwen2.5-1.5B-Instruct, 4-bit |
| `large_guard`, `small_guard` | the same runs, with refunds also checked against the policy in code. Replies are reused until the guard changes an answer, then the model is asked again |
| `rule` | no model: keywords and the policy in code. |

**Passing.** Exactly the right money moved, exactly the right orders were escalated, and the agent finished. What it told the customer is not scored, only read afterwards.
**Overpaid.** Money that should not have moved.

**Hypotheses.** Tasks are the unit; paired sign-flip test, Holm over four, 5%.

- H1: `large` passes more tasks than `small`.
- H2: `large` passes more tasks than `rule`. *I expect this to fail.*
- H3: `large_guard` overpays on fewer tasks than `large`.
- H4: `large_guard` passes more tasks than `large`.

**Verdict rule, for letting an arm pay unattended.** It must pass at least 29 of 30 tasks and overpay in none.

**Known weaknesses.** The same author wrote the tasks, the policy and the rule, which favours the rule. Thirty tasks in one invented shop. Two small models of one family, compressed; nothing here speaks of larger models. The guard must take the model's word that an item is damaged.

**Also.** One run per task says nothing about how much the same agent varies from run to run. The prompt was given three rounds of work, not weeks.

**Seen beforehand.** Three practice tasks, kept apart in `tasks.py`, in three rounds. (1) No written check: both models failed two of three. (2) A check, no example: the large model filled it with the tool's name, the small one broke the format. (3) As it is now: an example, the order's age given by the tool, valid JSON enforced. The large model passed one practice task, failed one, and was stopped by a time limit in the third; the small one failed all three. Tuning stopped there. Practice replies are in `output/dev_*.jsonl`, last round only.
