# Architecture assessment

30 December 2026. What the code supports today, and the smallest changes that experiments 48 and 49 need.

| Need | Today | Gap |
|---|---|---|
| State with several numbers | `ContextForm(n)` in the world models and the manager (39 to 41) | `AdaptiveAgent` turns the state into **one float** (`encoder`), so the agent cannot use it; planners likewise |
| Many actions | one independent model per action; tried with up to 23 | nothing is shared between neighbouring actions; learning slows as actions grow |
| Ordered or continuous actions | not supported | an adapter with a grid is enough for 48. The grid itself costs 3 to 5% in screening |
| Delayed outcomes | `receive_feedback` by decision id; the manager puts late outcomes in order, up to 100 back | no experiment with the present manager; doubt does not know that an answer is on its way |
| Missing outcomes | the decision stays in `awaiting_feedback` for ever | no expiry; nothing learns from silence |
| Outcomes known only as a bound | **not expressible**: `Transition` holds one number | matters for ordering: demand is cut off by sell-outs |
| Outcomes of actions not taken | not expressible in one call; `observe` can be called once per action | works through an adapter, but time and surprise would count each as a step. **To be tested** |
| Partial observability | which hidden source drives the state can be inferred (23, 36) | only among named candidates |
| Several changes at once | each action has its own drift rate | shared causes (all products in a store) are not modelled |
| Unknown functional form | forms are given; the old governor can compare models | the manager compares drift rates, not forms |
| Assumptions monitored | `diagnostics.py`, `monitor.py` | used by the old governor alone; no bounded false-alarm rate |
| Real data adapters | `ScalingAdapter`; each experiment has its own reader | fine for replay. No live ingestion, and none is needed yet |
| Independent evaluation | environments are plain callables, separate from the library | good |

## Essential, for experiment 48

1. **An ordering environment and grid adapter**, in the experiment's folder, not in the library.
2. **A test that telling the manager the outcomes of several actions in one step is sound** (clock, surprise, rechecks). If it is not, one new method: `observe_all(transitions)`.
3. **Continuous integration**: the test suite on every push. Small, and overdue.
4. **Data scripts for the network data**, so that others can repeat 37 to 46.

Nothing in the kernel needs rewriting. No existing experiment is touched: items 1 and 4 are new files, and item 2 only adds.

## Useful, not urgent

- `AdaptiveAgent` accepting a state of several numbers: the `encoder`'s return type and the planners' interface. Needed before the agent meets real data with context.
- Expiry for outcomes that never come.
- Bounded outcomes as a field of `Transition`. Only if 48's reward (profit, always seen) proves insufficient.
- A page in the README on which manager to use.
- `floored` as a named default in the library. Today it is assembled in an experiment's file.

## Speculative: no work without an experiment asking for it

- The assumption monitor of the [proposal](research-proposal.md).
- Sharing between neighbouring actions, or between products.
- Learning functional forms.
- Merging the three generations of managers.
- A further self-model.

## What not to do

Do not add the monitor "to have it". The repository already has three monitoring modules that its best method does not use.
