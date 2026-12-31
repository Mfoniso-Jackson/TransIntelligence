# 11. Smallest prototype: a specification

**Not to be built unless experiment 49 is approved.** Part A is what the experiment needs. Part B waits for its success.

## A. Replay evaluator, in the experiment's folder

```python
@dataclass(frozen=True)
class Benefit:
    mean: float          # cost of keeping minus cost of adapting, net of switches, per step
    low: float           # one-sided lower bound
    units: int           # blocks it rests on
    switches: float      # per step

def predicted_benefit(record, keep, adapt, price: float, block: int, seed: int) -> Benefit | None
```

- `record`: outcomes of every option per step. `keep` is chosen on earlier blocks only and compared on later ones.
- `None` if fewer than four later blocks remain: not enough evidence is an answer.
- Intervals resample blocks, not days.
- Decision: *adapt* if `low > 0`; *keep* if not; *gather more* if `None`.

Tests, before any data are read: two identical rules give exactly zero; with one rule better throughout, `keep` picks it and benefit is not above zero; with regular large swings, benefit is positive; no value after the present is read (altering the future changes nothing); the price is charged once per switch; the same seed gives the same result.

About 100 lines and six tests. An hour of the assistant's time.

## B. Wrapper, only after success

A class that satisfies `ModelManager`, holds two managers (one that keeps, one that adapts), feeds both, and answers from the one chosen. It re-decides at fixed intervals and logs each decision with predicted and, later, realised benefit.

- Actions: keep, adapt, gather more, fall back to the simple rule. *Abstain* stays with the agent's validator.
- It must cost less than 5% more than the simple rule where that rule is best.
- It never executes anything itself. `GuardedExecutor` stays the only way to act.

**Known problem:** if only the chosen option's outcome is seen, the record lacks the others. Then either every option is tried now and then, which costs, or probabilities must be logged. Part B needs an answer to this first.

**Left out on purpose:** meta-learning, a model of the self, language models, new forms of memory.
