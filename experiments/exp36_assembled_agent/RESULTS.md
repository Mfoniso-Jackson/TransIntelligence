# Experiment 36 results: the assembled agent where actions have lasting effects

Ran: `PYTHONPATH=. python experiments/exp36_assembled_agent/run.py` (32 min
on 4 cores). Complete output: `output/main.txt`. Settings for the outside
methods: `output/calibration.txt`. A check made afterwards:
`output/hindsight.txt`. This is experiment 35 in the
[blueprint](../../docs/phase10-blueprint.md), which numbered it before a
follow-up took that number.

**In short.** All four hypotheses held. Every part of the agent earns its
place: removing any one of drift handling, structure inference, planning or
probing costs 3 to 59 points. The whole agent has 37% less regret than a
simple, tuned regression on all readings that plans equally far. That lead
comes from the maintenance world and from sudden failures. In ordinary
stock-keeping the two are level. **The worlds were built so that each part
could matter**, so this shows that the parts work together, not how often
real problems need them.

## Hypothesis

Fixed, with settings, seeds and the decision rule, in commit `3a426de`,
before evaluation.

- **H1.** Removing any one of the four parts costs something, on average
  over six changing cells.
- **H2.** The agent beats `everything`, the simple alternative, on average.
- **H3.** Where a part should be useless, having it costs under 1 point.
- **H4.** In `outages`, kept out of all tuning, the agent is less than 1
  point worse than `everything`.

Rule: keep each part for which H1 holds. Recommend the agent over
`everything` for problems like these only if H2 holds.

## Background

The assembled agent had run in one experiment since number 20 (experiment
23), with an older governor and no probing. Everything since then was tested
in problems where a choice has no effect on what comes later.

## Methodology

Two worlds in which actions have prices and lasting effects
(`environments/domains/lasting.py`). In both, one of three watched sources
also pushes the state. The agent is not told which, and midway another one
takes over.

| | `stock` | `upkeep` |
|---|---|---|
| state | goods in store, some spoiling | wear of a machine |
| actions | wait, small order, two bulk suppliers | run, clean, two rival repairs |
| effect of an action | adds an amount | removes a share |
| why look ahead | orders have a fixed price | repairs pay back later |
| what changes | how much each order delivers | how well each repair works |

The changes are drift, jumps and outages. There are three controls, each
making one part useless: nothing changes; no source matters; actions are free.

New in the kernel:

- `LookaheadValues`. The existing planner scores only where a plan ends, so
  it cannot weigh a cost now against a benefit later. This adds up rewards
  along the way, by dynamic programming.
- `PlannedInvestigator`: probing asks what an action is worth from here on,
  not where it leads next.
- `AdaptiveAgent` takes an optional `values` part. Without it, it behaves as
  before; experiment 23 reproduces exactly.

The agent was not tuned here. Its settings come from experiments 23 and 35.
Its horizon, 8 steps, is where knowing the truth stops helping.

## Baselines

- `everything`: each action's outcome regressed on every reading, forgetting
  old data, planning the same 8 steps, mildly optimistic. It does no
  inference about structure.
- Discounted LinUCB, told the prices, looking one step ahead.
- Q-learning on a grid of states.
- `old_governor`: the agent with the governor of experiment 27, no probing.
- `told_structure`: the agent told which source matters.

The outside methods were tuned on ten development seeds. The chosen settings
of LinUCB and Q-learning are at the edge of their grids, so those two might
do somewhat better. They are far behind.

## Variables

Independent: player, world, kind of change. Controlled per seed: the world,
its noise and missing readings, 100 steps of random warm-up. 40 seeds of 2000
steps.

## Metrics

Regret: what a player earns less than `truth`, which knows the present
exactly but not the future, as a percentage of what random play loses to
`truth`. Differences are in points of that. Also probes and how often the
right source was identified.

## Results

| | stock: drift | jumps | outages | upkeep: drift | jumps | outages | **mean** |
|---|---|---|---|---|---|---|---|
| **agent** | 1.9 | 2.6 | 4.9 | 6.4 | 5.6 | 12.2 | **5.6** |
| no drift handling | 3.5 | 4.2 | 23.0 | 15.2 | 13.9 | 41.3 | 16.9 |
| no structure | 4.3 | 5.8 | 9.0 | 10.2 | 10.1 | 15.1 | 9.1 |
| no planning | 18.4 | 18.4 | 18.8 | 111.5 | 102.8 | 119.1 | 64.8 |
| no probing | 2.4 | 8.2 | 57.6 | 12.5 | 10.9 | 40.5 | 22.0 |
| told structure | 1.0 | 1.5 | 3.6 | 4.0 | 4.1 | 8.3 | 3.7 |
| old governor | 3.1 | 3.5 | 27.3 | 16.5 | 16.4 | 37.0 | 17.3 |
| `everything` | 2.0 | 2.4 | 9.7 | 10.1 | 8.9 | 20.1 | 8.9 |
| LinUCB | 22.7 | 23.9 | 33.1 | 109.2 | 104.3 | 117.3 | 68.4 |
| Q-learning | 27.7 | 30.7 | 30.3 | 58.5 | 53.2 | 55.9 | 42.7 |

Controls:

| | without the part | agent | `everything` |
|---|---|---|---|
| nothing changes: drift handling (stock, upkeep) | 0.4, 0.9 | 0.4, 1.3 | 0.4, 2.0 |
| no source matters: structure | 0.6, 6.9 | 0.6, 6.9 | 1.3, 14.0 |
| free actions: planning | 4.5, 12.7 | 3.7, 11.5 | 2.6, 9.5 |

The right source was identified on 81 to 82% of steps where it changed hands.

## Statistical analysis

Paired by seed; bootstrap intervals; permutation tests, Holm-adjusted over
all 23 comparisons.

| | points | 95% interval | p |
|---|---|---|---|
| H1 cost of removing drift handling | 11.3 | [9.7, 12.9] | .0005 |
| H1 cost of removing structure | 3.5 | [2.7, 4.3] | .0005 |
| H1 cost of removing planning | 59.2 | [56.1, 62.6] | .0005 |
| H1 cost of removing probing | 16.4 | [11.2, 22.6] | .0005 |
| H2 agent minus `everything` | -3.3 | [-3.9, -2.6] | .0005 |
| H3 cost of drift handling in `still` | 0.2 | [0.0, 0.4] | .16 |
| H3 cost of structure in `undriven` | 0.0 | [0.0, 0.0] | 1 |
| H3 cost of planning in `free` | -1.0 | [-2.0, -0.1] | .16 |
| H4 agent minus `everything`, outages | -6.3 | [-8.3, -4.6] | .0005 |

**H1 to H4: supported.** Each part's removal also costs something in each
world separately (all p = .0005).

**Afterwards: the rival at its best.** `everything` was tuned without
outages, where it lost most. Eight more settings were therefore tried on the
evaluation seeds themselves, which favours it unfairly. The best, 7.6, is
still behind the agent's 5.6: 2.0 points [1.3, 2.8]. By this fairer measure
the agent has 27% less regret, not 37%.

## Limitations

- **I built the worlds to exercise these four parts.** H1 shows that the
  parts work and combine. It says nothing about how often they are needed.
- The agent's form fits the worlds: effects are linear in the state, and the
  push enters just as its inference assumes. It is told what every outcome
  pays, and which three sources to consider.
- The state is one number once structure is known. There are four actions.
- `outages` was held out of tuning, but I had seen the reference player
  run in it.
- Readings of the state are exact, and feedback comes at once.
- With free actions `everything` did better than the agent in both worlds
  (2.6 against 3.7, 9.5 against 11.5). This was not tested.
- No comparison with a published method for planning under change.

## Interpretation

**Planning matters most, by far.** Methods that look one step ahead do about
as badly as random play in the maintenance world. The earlier planner could
not have helped here, because it ignores costs on the way.

**The parts guard against different failures.** Without probing, an action
that failed once is never tried again, so an outage does lasting damage.
Without drift handling, the agent believes for too long in what used to work.

**Structure inference earns least**: 3.5 points, against a simple rival that
regresses on everything. With only three candidates, inference has little to
save. It might matter more with many; that is a hypothesis.

**Where the simple method is enough.** In stock-keeping with drift or jumps,
`everything` does as well as the agent, with far fewer parts.

## Future experiments

1. Real logged data. Everything so far is simulated by the author of the
   method, and that is now the largest gap.
2. Many candidate sources, and an unknown shape of response (experiment 37
   in the renumbered plan).
3. More than one number that matters at once (experiment 38).
