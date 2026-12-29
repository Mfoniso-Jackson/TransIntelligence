# Phase 10 blueprint

Written 28 December 2026, against `main` at `a9c8fd4` plus experiment 33.
It answers the Phase 10 mission brief. No kernel code changes with it.

> **Update.** The milestone in section 14 was narrowly missed in experiment
> 34 and reached in experiment 35, a follow-up that this plan did not
> foresee: [phase10-transfer.md](phase10-transfer.md). The experiments
> numbered 35 to 40 below therefore became 36 to 41, and since experiment 37 used
> real data, those not yet run move up once more. Experiment 36, the
> assembled agent, has run too, in two worlds simpler than environments A
> to D, because the agent's state is still one number. The text below is
> unchanged.

How to read the labels on recommendations:
**[E]** evidence from this repository's experiments,
**[A]** a reasoned architectural proposal,
**[H]** a hypothesis that needs an experiment,
**[C]** a commercial assumption that needs customers to confirm it.

## Summary

- The brief asks whether the architecture generalises. Experiment 33,
  designed before the brief arrived, gives a first answer: **mostly not
  yet**. With settings frozen, the self-model helped in three new domains
  out of three. The governor did not keep its advantage, and discounted
  LinUCB, a method published in 2019, beat the combination in all three by
  28 to 113%.
- So the next job is not to widen the architecture. It is to find a
  governor that holds up outside the environments it was developed in.
- There is no measured advantage to sell yet. The commercial work for the
  next 90 days is to test demand and obtain logged data, not build a product.
- **The most important next milestone:** one adaptive method, with one
  frozen configuration, that is no worse than discounted LinUCB on domains
  nobody has tuned on, and better on some.

---

## 1. Repository audit

### What was run for this audit

- All **416 tests pass** (254 + 88 + 74, in three parallel groups).
- Experiment 23 was re-run in full and matches its saved output. Samples of
  22 and 29, and the default per-action governor, match their earlier
  results exactly.
- Experiments 1-20 were last fully re-run in the first audit
  ([audit-phase7-8.md](audit-phase7-8.md)). They were **not** re-run now;
  their tests pass.
- There is no continuous integration, so nothing checks this automatically.

### Maturity by capability

"Used by an agent" means it runs inside `AdaptiveAgent` in some experiment.
"Beyond home" means shown to help outside the original environments.

| capability | implemented | tested alone | used by an agent | experimentally supported | beyond home |
|---|---|---|---|---|---|
| Entities, observations, states, events, frames | yes | yes | yes (23), not frames | frames: within limits (1-4) | no |
| Relative reasoning | yes | yes | no | partly (1, 2) | no |
| Geometric reasoning | yes | yes | no | no experiment | no |
| Change detection | yes | yes | through the governor | yes (5, 13, 21) | no |
| Causal estimation and discovery | yes, linear | yes | partial correlation only (23) | yes (6-10) | no |
| Counterfactuals | yes | yes | no | yes (7, 10) | no |
| Dynamics models | yes, one-number state | yes | yes | yes (11, 13, 15) | as a baseline (33) |
| Multi-step planning, beam search | yes | yes | supported, but every agent study looks one step ahead | partly (12, 14, 16) | no |
| Monte Carlo simulation | yes | yes | no | yes (17) | no |
| Guarded execution | yes | yes | yes (23) | safety rule, not a hypothesis | no |
| Beliefs, assumption checks | yes | yes | beliefs (23) | not on their own | no |
| Model registry, rollback | yes | yes | yes (23) | yes, when regimes return (21) | no |
| `AdaptiveModelGovernor` | yes | yes | yes (23) | partly (21-27) | **not shown** (33) |
| `PerActionGovernor` | yes | yes | no | yes at home (30) | **no: reversed in one of three** (33) |
| `learn_moves` | yes | yes | no | partly (31) | no detectable effect (33) |
| Value-of-information investigation | yes | yes | no | partly (22, 25) | not tested |
| Self-model | yes | yes | no | yes with the per-action governor (32) | **yes, three of three** (33) |
| Memory with recall | yes | yes | recent window only (23) | not on its own | no |
| Semantic memory, SQLite, providers | yes | yes | no | no experiment | no |
| Domain packages | two ten-line demos, three empty | - | no | - | - |

### What the audit changes

1. **`AdaptiveAgent` appears in one experiment out of thirteen** (23). The
   other studies since experiment 20 drive the governors directly. Those
   results are about governance, not about the assembled agent.
2. The best components (per-action governor and self-model) have never run
   inside the assembled agent.
3. Reasoning modules are islands. Geometric, relative and counterfactual
   reasoning have no caller in the agent or the governors.
4. No earlier experiment had an exploring rival from outside the project.
   Experiment 33 did, and it won away from home.

## 2. Architecture and maturity

```
 observations -> AdaptiveAgent -> validator -> executor -> world
                     |                                        |
                     |   ModelManager (protocol)              |
                     +-- AdaptiveModelGovernor                |
                     +-- PerActionGovernor <--- outcomes -----+
                     |        ^
                     +-- Investigator: self-model, value of information
```

The boundaries are sound: a governor or investigator can be replaced
without touching the agent, and nothing reaches the world except through
the validator. What is narrow is what passes through them. State is one
number, predictions are one number, actions are a fixed list.

Overall: **a well-tested research prototype**. It is not an agent platform,
and nothing in it has met real data.

## 3. What experiments 21 to 33 establish

| finding | strength | scope |
|---|---|---|
| Governance makes far fewer false revisions than resetting (21) | strong | home |
| Recalling old models pays when regimes return (21, 23) | strong | home |
| Inferring structure and governing models help only together (23): -56% | strong | one world |
| Judging whether errors lean one way stops noise passing for change (24) | strong | home |
| Probing is wasted where nothing changes (22, 25) | strong | home |
| Revising only what changed helps (27, 30) | strong at home | **not away** (33) |
| Learning how worlds change helps over long lives, costs in short ones (31) | mixed | no effect away |
| Knowing which answers are stale helps, given a quick enough governor (32, 33) | **strongest** | home and three domains |
| Never adapting is hard to beat when change is mild (21, 27) | strong | home |
| Discounted LinUCB beats the adopted system away from home (33) | strong | three domains |

**One correction to the brief.** It describes a steady progression to
success. Up to experiment 32 the evidence did read that way. Experiment 33
shows part of it was fit to one family of environments.

## 4. What is unresolved

| question from the brief | state after experiment 33 |
|---|---|
| RQ1 Does governance transfer? | Not so far, in three one-step domains. Untested where actions have lasting effects |
| RQ2 Which mechanisms are domain-independent? | The self-model looks it. Sudden-change detection does not |
| RQ3 Can it learn a useful representation of a new domain? | Untested |
| RQ4 Can it tell that its assumptions do not fit? | Untested. It lost without noticing, which is a warning |
| RQ5 Does experience from one domain help in another? | Untested. Nothing is carried over today |
| RQ6 Do the self-model and investigation keep their benefits? | Self-model yes; learned investigation untested |
| RQ7 What is the least that reliable adaptation needs? | Unknown. Fading old data and retrying are candidates [H] |

Also open: why sliding windows did badly while smooth fading did well; how
the governors compare with published change-detection bandits; whether any
of this survives real data.

## 5. Research thesis

> An adaptive agent transfers to the extent that it (a) does not commit in
> advance to one way the world can change, (b) keeps track of which of its
> answers are out of date, and (c) can tell from its own record that its
> assumptions are failing, and fall back on something simpler.

(b) has support **[E]**. (a) is the leading explanation of experiment 33's
failure **[H]**. (c) is untested **[H]**.

**What would refute it.** A governor that allows for gradual change still
loses to discounted LinUCB on fresh domains. Then the added machinery is
not worth having for this class of problem, and the honest course is to
adopt the simple method as the default and look for value elsewhere:
structure inference, recall of old regimes, auditability.

## 6. Cross-domain benchmark

### What exists

Order routing, congestion and sources (experiment 33) cover part of the
brief's environments B and D and add a multi-agent one. All three are
one-step problems with a one-number state. They have been seen, so from now
on they are **development domains**.

### The four environments

None of these is implemented as specified here.

| | A. Resource management | B. Market simulation | C. Hypothesis evaluation | D. Dynamic knowledge |
|---|---|---|---|---|
| **State** | stock of three resources, orders in transit | position, recent returns, spread | summary of evidence for each of several causal graphs | a graph of facts, each with source and age |
| **Observed** | stocks, with noise; demand after the fact | prices, own fills; never the regime | noisy result of each experiment run | reports, some missing, some contradictory |
| **Actions** | how much of each to order (set of sizes) | target position, or wait | which variable to set, at what cost; or stop and answer | which fact to check, with which source; or answer |
| **Dynamics** | production, use, decay, delivery delays | returns with volatility regimes; own trades move price | the true graph is fixed, then rewired once | facts change at different rates; sources decay |
| **Utility** | value served less holding and shortage cost | return less costs, less a penalty on risk | correct answer less experiments paid for | correct answers less checks paid for |
| **Hidden** | demand regime, true delay | regime, impact | the graph, confounders | the truth, each source's reliability |
| **Changes** | delay lengthens, a constraint tightens | calm to turbulent; edge decays | rewiring; an instrument goes out of calibration | burst of changes; a source turns bad |
| **Feedback** | late | late and noisy | only for what was tested | sometimes never |
| **Assumption it breaks** | one-number state, immediate effects | Gaussian noise, sudden change | actions chosen for payoff | numeric state, feedback always comes |
| **Mechanism it can test** | planning, vector state | risk, drift, abstaining | causal reasoning, value of information | beliefs, memory, investigation |

**B is a decision problem, not a claim that anything here predicts prices.**

### Protocol

1. Each environment is a *generator* of configurations: parameters, kinds
   of change, sizes. Development uses one set. A held-out set, with at
   least one kind of change absent from development, is run **once per
   frozen method**.
2. Each held-out environment has a structural twin used as a **negative
   control**: the same domain relabelled. A method that "transfers" to a
   relabelled copy has shown nothing, so that score is reported separately.
3. Every environment also has a version where nothing changes, and one
   where the state shown is irrelevant. Adapting must not pay there.
4. Same observations, same warm-up and the same seeds for every method.
   Compute time is reported; any extra information a method gets is listed.
5. Settings, hypotheses, seeds and the adoption rule are committed first.

### Methods compared

| method | A | B | C | D |
|---|---|---|---|---|
| 1. Static (never adapts) | yes | yes | yes | yes |
| 2. Model-free | Q-learning on a grid | Q-learning on a grid | no: one episode is too short to learn from trial and error; random and round-robin designs instead | discounted bandit over sources |
| 3. Model-based | planner on a refitted model | the same | Bayesian experiment choice | Bayesian filter per fact |
| 4. Single adaptive model | sliding window, calibrated reset | the same | the same | the same |
| 5. **Discounted LinUCB** (added) | one step ahead only | yes | no: no per-step payoff | yes |
| 6. `AdaptiveModelGovernor` | after vector state | yes | only if hypotheses are cast as models | yes |
| 7. `PerActionGovernor` | after vector state | yes | no: actions gather evidence | yes |
| 8. 7 with `learn_moves` | as 7 | yes | no | yes |
| 9. 7 with the self-model | as 7 | yes | no | yes |
| 10. Integrated agent | yes | yes | yes | yes |

LinUCB is added because leaving it out hid the main weakness until now
**[E]**. A published change-detection bandit (Besson et al. 2022) should
join it **[A]**.

### Metrics

Regret or task loss first. Then: trials to recover after a known change;
prediction error and calibration; revisions when nothing changed; loss on
return to an earlier regime; investigation cost; compute per decision; and
loss when the assumed form is wrong. **Transfer efficiency** is the loss
with frozen settings relative to the same method tuned in the domain. For
LinUCB in experiment 33 the penalty was at most 6%.

## 7. Architectural proposals

Order matters: each step waits for the experiment that would justify it.

**7.1 Expect gradual change as well as sudden change [A, from E].** Let the
per-action model fade old data at a rate it judges from its own prediction
record, and keep the detector for jumps. Candidate rates compete on
one-step-ahead likelihood, the same way `learn_moves` already chooses
between two rules. Files: a new `drift.py` in `meta_intelligence/`,
`per_action.py` behind a config option that is off by default.
*Gate: experiment 34.*

**7.2 Notice failing assumptions [A].** Run a cheap discounted model beside
the governor, scored on the same outcomes. If it predicts better for long
enough, serve it. That bounds the loss when the clever method is wrong.
It costs one extra regression. *Gate: experiment 34, second arm.*

**7.3 Unknown functional form [A].** `ModelSpec` and the older governor can
already hold several forms; the per-action governor takes one. Let forms
compete per action on predictive likelihood, which charges for complexity
without a hand-set penalty. *Gate: experiment 36.*

**7.4 Vector state [A].** Is one number a fundamental limit? For A, C and D,
yes: they cannot be stated in it without choosing the right compression by
hand. But experiment 23 shows that compressing by inferred structure can
work well **[E]**, so the scalar route stays as a baseline.

- Make `ModelManager` generic in its state type. Existing scalar managers
  keep working unchanged.
- Add `VectorTransition` and `VectorPrediction` (mean vector, covariance)
  next to the scalar records, not in place of them.
- Add a `VectorDynamicsModel`: linear, regularised, one regression per
  output, optionally restricted to parents found by the causal module.
- Graph-shaped and variable-sized states come later, if D needs them.

Standard library only holds up to roughly ten dimensions. Beyond that, an
optional NumPy extra is a decision to take openly. *Gate: experiment 37.*

**7.5 Actions [A].** Give an action a cost, a duration, constraints and a
flag for "gathers information only". Continuous actions first as a set of
candidates proposed per state, so the planner needs no change. Hierarchies
wait until a benchmark needs them. `GuardedExecutor` stays the only way out.

**7.6 Combining the governors [A].** Do not merge them. Move one mechanism at
a time to `PerActionGovernor` and keep it only if it earns its place:

| mechanism | expected value | why |
|---|---|---|
| Recall of retired models | high | clear benefit when regimes return (21, 23) |
| Noise-aware evidence | medium | per-action makes about 1.2 false revisions per noise burst (30) |
| Revision price | medium | saved 17 and 29% at a high price (27); matters commercially |
| Registry and audit trail | needed for any real use | not a performance question |
| Suspension | low | refits quickly enough already |

**7.7 Real use [A].** Needed before any live action, none of it built: data
connectors with schema checks; a decision log that can be replayed; offline
evaluation from logs; approval queues; access control and secrets; durable
storage with recovery; monitoring; rate and loss limits; a kill switch.
Start in **shadow mode**: the system recommends, someone else decides, and
both are scored.

## 8. Experiment programme

33 was in use, so numbering starts at 34. For all of them:

- **Controlled:** environment history, noise, warm-up, information and seeds
  are the same for every method. Settings are frozen from development.
- **Statistics:** paired by seed, bootstrap 95% intervals, permutation
  tests, Holm correction across all comparisons. "Not worse" means the upper
  limit is under 10%.
- **Baselines:** never adapting, calibrated reset, discounted LinUCB, and
  the current per-action governor with its self-model.
- **Confound to watch:** the person who designs the domains knows the method.

### Experiment 34: gradual change (the brief's A and D, first part)

- **Hypothesis:** adding fading at a learned rate to the per-action governor
  removes its loss to LinUCB on fresh domains, without giving up its
  advantage at home.
- **Varied:** fading (none, fixed, learned) × jump detection (on, off) ×
  self-model (on, off); plus the fallback arm of 7.2.
- **Metrics:** regret, false revisions, recovery time, chosen fading rate
  against the true rate of change.
- **Confounds:** fading also causes retries, because faded answers drift
  back to average. Separated by fading only the action that was tried.
- **Negative control:** worlds that never change. The learned rate should be
  close to no fading.
- **Falsified if** the new governor is still significantly worse than LinUCB
  in at least two of the fresh domains.
- **Adopt if** no worse than LinUCB in every fresh domain and no worse than
  the present governor at home. If fading alone does as well, adopt that
  and retire the detector.

### Experiment 35: the assembled agent on the benchmark (A)

- **Hypothesis:** the integrated agent beats its best single component in
  environments where actions have lasting effects.
- **Varied:** environment (B and D first, then A and C); components removed
  one at a time.
- **Metrics:** section 6. **Confounds:** more components means more settings;
  each ablation gets the same tuning budget.
- **Negative control:** relabelled twins; versions with an irrelevant state.
- **Falsified if** removing any component costs nothing in all of them.
- **Adopt** each component only where its removal costs something.

### Experiment 36: unknown functional form (C)

- **Hypothesis:** letting forms compete per action comes within 10% of being
  told the right form.
- **Varied:** true form (including one not on the list), noise, data per
  regime. **Baselines added:** each fixed form; an oracle.
- **Metrics:** regret, form chosen, trials to choose.
- **Confound:** a wrong form looks like change. Compared in unchanging worlds.
- **Negative control:** truly linear worlds, where extra forms can only cost.
- **Falsified if** a fixed linear form does as well throughout.
- **Adopt if** within 10% of the oracle and better than linear where the
  truth is curved.

### Experiment 37: vector state (B)

- **Hypothesis:** a vector model beats the best scalar compression when two
  or more variables matter for the decision, and not when one does.
- **Varied:** number of relevant variables (1, 2, 4) and of irrelevant ones.
- **Baselines added:** the hand-chosen scalar; the scalar inferred as in 23.
- **Metrics:** regret, prediction error, samples needed, compute.
- **Confound:** parameter count; compared at equal data.
- **Negative control:** one relevant variable, where the scalar should win.
- **Falsified if** the inferred scalar does as well at 2 and 4.
- **Justifies** the generic `ModelManager` if supported.

### Experiment 38: carrying experience across domains (D)

- **Hypothesis:** what was learned about *how worlds change* (rate, size,
  whether changes are jumps) speeds learning in a new domain.
- **Varied:** source domain (similar, different, misleading, none).
- **Metrics:** regret over the first 500 trials, and in total.
- **Confound:** the scaling adapter may do the work; it is held fixed.
- **Negative control:** a record from a shuffled history. If that helps too,
  the gain is only a better default.
- **Falsified if** the matched record is no better than the shuffled one.
- **Adopt if** it helps when matched and costs under 10% when misleading.

### Experiment 39: a wider self-model (E)

- **Hypothesis:** tracking how reliable each *component* has been, and not
  only which answers are stale, improves the choice between them.
- **Varied:** nothing, stale answers, stale answers plus component record.
- **Baselines added:** the fallback of 7.2, which is the simple version.
- **Metrics:** regret, calibration of its reliability estimates.
- **Confound:** extra switching. **Negative control:** a scrambled record.
- **Falsified if** it does not beat the simple fallback.
- **Adopt** only if it beats that fallback on fresh domains.

### Experiment 40: paying for everything (F)

- **Hypothesis:** one budget across probing, revising and computing beats
  setting each separately.
- **Varied:** prices of each. **Baselines added:** separate thresholds.
- **Metrics:** total cost. **Confound:** the price unit; swept over two
  orders of magnitude.
- **Negative control:** zero prices, where the two should agree.
- **Falsified if** separate thresholds are within 5% throughout.
- **Adopt if** a customer problem has more than one of these prices.

**Priority:** 34, then 35, then 36 and 37. 38 to 40 wait for a governor that
holds up.

## 9. Scientific and competitive position

| approach | relation to this project |
|---|---|
| Discounted and change-detection bandits: [Russac et al. 2019](https://proceedings.neurips.cc/paper/2019/hash/263fc48aae39f219b4c71d9d4bb4aed2-Abstract.html), [Besson et al. 2022](https://jmlr.org/papers/v23/20-1384.html) | The closest rivals, with regret guarantees this project lacks. The first beat it away from home |
| Multiple-model RL: [Doya et al. 2002](https://mlanthology.org/neco/2002/doya2002neco-multiple), [da Silva et al. 2006](https://mlanthology.org/icml/2006/dasilva2006icml-dealing) | The governor's keep, recall and add behaviour is a variant. Not yet compared |
| Continual RL: [Khetarpal et al. 2022](https://jair.org/index.php/jair/article/view/13673) | Sets out the problem, benchmarks and metrics. Section 6 should be checked against it |
| World models: [DreamerV3, Hafner et al. 2025](https://www.nature.com/nature-index/article/10.1038/s41586-025-08744-2) | One configuration over 150 tasks: the standard for a claim to generalise. Far larger models and data |
| Meta-learning: [Nagabandi et al. 2019](https://arxiv.org/abs/1803.11347) | Learns how to adapt, on a real robot. The main rival for experiment 38 |
| Cognitive architectures: [Soar, Laird 2022](https://arxiv.org/abs/2205.03854) | Broader, decades older. The module map here resembles that tradition |
| LLM agents: [Sumers et al. 2023](https://arxiv.org/abs/2309.02427) | A frame for memory, action and decisions in language agents. This kernel has no language ability |
| Bayesian decision systems | Value of information and sequential testing are borrowed from here |

1. **Already established:** every individual mechanism in the repository.
2. **Built independently here:** their combination behind one small interface
   with a guarded action path.
3. **Demonstrated:** section 3, in simulation.
4. **Possibly novel:** the interaction found in experiment 23; the finding
   that a self-model is useless on a slow governor and useful on a quick one
   (29, 32); and that it kept its value away from home when the governor
   did not (33). A proper literature search has not been done for any of them.
   *Added December 2026: a search now covers experiments 34 to 41 ([related-work.md](related-work.md), 7b) and
   found no new mechanism there. The three items above were not searched specifically.*
5. **Untested:** real data, planning with governance, transfer of
   experience, comparison with most of the rivals above.
6. **For a publishable result:** a public benchmark with held-out
   generators; at least three published rivals; one frozen configuration; a
   claim narrow enough to be wrong. The best candidate is *when does tracking
   stale answers help an adaptive agent?* A careful account of why methods
   developed in one simulator failed elsewhere would also be useful.

**The main risk** is presenting a synthesis of known methods as a theory of
intelligence. The hypothesis in the master context is a motivation. Nothing
here tests it as a whole, and papers should not claim it.

## 10. Commercial assessment

The starting point: **no commercial advantage has been demonstrated.** In
the domains nearest to paying problems (`order_routing`, `sources`) a free,
published method did better **[E]**.

Scores from 1 (poor) to 5 (good) are judgements, not measurements **[C]**.

| criterion (weight) | Finance | Robotics | Science | Cyber | Enterprise decisions |
|---|---|---|---|---|---|
| Problem is costly and measurable (20) | 4 | 4 | 4 | 4 | 3 |
| Fit with what is built (20) | 3 | 1 | 2 | 2 | 3 |
| Logged data for offline tests (20) | 3 | 2 | 2 | 2 | 5 |
| Time to a pilot (15) | 3 | 1 | 2 | 2 | 4 |
| Reaching customers (10) | 2 | 2 | 2 | 2 | 4 |
| Regulatory ease (5) | 2 | 2 | 4 | 3 | 4 |
| Defensibility (10) | 3 | 4 | 3 | 3 | 2 |
| **Out of 100** | **61** | **45** | **52** | **51** | **72** |

Dropping or tripling any single weight leaves the first place unchanged.
Changing the scores could change it.

| | Finance | Robotics | Science | Cyber | Enterprise decisions |
|---|---|---|---|---|---|
| **Specific problem** | choosing a broker algorithm for each order | keeping a controller right as hardware wears | choosing the next costly experiment | detectors that go stale as attacks change | choosing which model or vendor handles each request, as quality and price move |
| **Why it is hard today** | few samples per broker, conditions shift | failures are rare and expensive | small data, high cost | labels arrive late | choices are set by hand and go stale |
| **What could help here** | governance, stale-answer tracking | per-action revision | value of information, causal discovery | separating noise from change | stale-answer tracking, revision price, audit trail |
| **Data needed** | order and fill records | telemetry | experiment records | labelled alerts | request logs with outcome and cost |
| **Integration** | order systems | real-time control | lab systems | security tooling | an API gateway or its logs |
| **Competition** | brokers and trading platforms; [bandit routing is published](https://pubsonline.informs.org/doi/references/10.1287/opre.2024.0771) | robot makers, meta-learning labs | very well funded: [Lila](https://sacra.com/c/lila-sciences/), [Periodic](https://techcrunch.com/2025/09/30/former-openai-and-deepmind-researchers-raise-whopping-300m-seed-to-automate-science) | established vendors, [active research](https://arxiv.org/pdf/2010.03856) | crowded: gateways and routers, and [ParetoBandit](https://arxiv.org/abs/2604.00136), which already uses forgetting |
| **Regulation** | best execution; US bank model-risk guidance [revised April 2026](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) | product safety | depends on field | privacy, access to sensitive logs | privacy, customer contracts |
| **Rough time to a first version** | long | longest | long | long | shortest |
| **Winning customers** | slow, few buyers | slow | slow | slow | easiest to start, easiest to lose |
| **Willingness to pay** | plausible: [42% of European buy-side firms surveyed use an algo wheel](https://www.bloomberg.com/professional/insights/artificial-intelligence/eet-2025-technology-algo-and-tca-trends/) | unknown | plausible | plausible | unknown; vendors charge small fees |
| **Defensibility** | performance data | hardware know-how | proprietary results | threat data | weak unless audit and governance matter |

### Recommendation

> **Update after experiments 39 to 41.** This was tested on real questions and
> AI models. Testing the models once and keeping the best was not significantly worse
> than the manager unless something changed, and the lead over other learners
> was under a point of 100. Model routing is therefore not pursued as a product. See
> [experiment 41](../experiments/exp41_test_first/RESULTS.md). The original text follows.

**Enterprise decisions, starting with routing requests among AI models or
vendors [C].** Outcomes and costs are logged, mistakes are reversible, and
rivals can be compared offline before anyone relies on it. It is the best
place to *find out* whether there is a product. It is not the most
defensible: the method would have to beat simple forgetting, or customers
would have to value something else, such as a record of why each change of
model was made.

**Go only if** (1) the system beats discounted LinUCB on a real log it was
not tuned on, and (2) at least three of ten organisations interviewed offer
data for a shadow-mode trial. If (1) fails and (2) holds, the product is
governance and audit around a standard method. If both fail, stay with
research.

### Layers and licensing [C]

| layer | contents | suggested terms |
|---|---|---|
| Core | this kernel, benchmark, experiments | open source: credibility depends on others checking it |
| Engine | service, connectors, decision log, approval, monitoring | hosted, or commercial licence for self-hosting |
| Applications | one product, for one problem | proprietary |

Build the Engine only when an application needs it. The licence choice
deserves legal advice.

## 11. Technical roadmap

Complexity: S, M or L relative to experiments already done here.

### Stage 1: current-state validation (S)

- **Deliverables:** this audit; automatic tests on every pull request.
- **Files:** `.github/workflows/tests.yml` (new), docs.
- **Tasks:** run the three test groups in parallel; re-run experiments 1-20
  once in full. **Depends on:** nothing.
- **Question:** does everything still reproduce?
- **Accept when** tests run automatically and any mismatch is documented.
- **Risk:** long experiments do not fit in automatic runs; use samples.
- **Milestone:** first automatic run passes.

### Stage 2: a governor that survives outside home (M)

This comes before the benchmark's larger environments, unlike in the
brief: there is no point measuring a known failure more precisely.

- **Deliverables:** experiment 34, a domain generator, two published rivals.
- **Files:** `meta_intelligence/drift.py` (new), `per_action.py`,
  `environments/domains/generator.py` (new), `experiments/exp34_*`.
- **Depends on:** experiment 33. **Question:** RQ1, RQ2.
- **Accept when** the rule in section 8 is applied, whichever way it goes.
- **Risk:** tuning to the new domains. Held-out set run once.
- **Milestone:** the central milestone of section 14.

### Stage 3: cross-domain benchmark (L)

- **Deliverables:** environments B and D, then A and C; experiment 35.
- **Files:** `environments/domains/*`, `agents/adaptive.py` only if a gap
  appears, `experiments/exp35_*`.
- **Tasks:** generators, twins, reference players, rivals.
- **Depends on:** stage 2. **Question:** RQ1, RQ3, RQ4.
- **Accept when** each environment separates good from bad reference players
  and the integrated agent has run in at least two.
- **Risk:** four environments at once. Build two first.
- **Milestone:** benchmark usable by someone else.

### Stage 4: architectural generalisation (L)

- **Deliverables:** competing forms, vector state; experiments 36 and 37.
- **Files:** `world_models/`, `prediction/model.py`, `agents/interfaces.py`,
  `meta_intelligence/interfaces.py`. **Depends on:** stage 3 showing need.
- **Question:** RQ3, RQ4. **Accept when** scalar results are bit-identical
  and each addition passes its own gate.
- **Risk:** a broad refactor that breaks old results. New types beside old.
- **Milestone:** environment A solved without a hand-chosen scalar.

### Stage 5: generalised governance (M)

- **Deliverables:** recall and price in the per-action governor; experiments
  38 and 39. **Files:** `per_action.py`, `model_registry.py`, `self_*.py`.
- **Depends on:** stages 2 and 4. **Question:** RQ5, RQ6.
- **Accept when** each mechanism is kept or dropped on evidence.
- **Risk:** complexity. **Milestone:** one recommended governor, not two.

### Stage 6: scientific validation (M)

- **Deliverables:** held-out run of everything; a paper draft; someone
  outside reproduces it. **Files:** `docs/`, `experiments/`.
- **Depends on:** stage 3. **Question:** RQ7.
- **Accept when** the limits of generalisation are stated with numbers.
- **Risk:** results too narrow. Publish the negative ones too.
- **Milestone:** submission.

### Stage 7: developer infrastructure (L)

- **Deliverables:** replayable decision log, offline evaluation, service API,
  shadow mode. **Files:** a separate package; the kernel does not depend on it.
- **Depends on:** a customer problem (stage 8 interviews), stage 2.
- **Question:** can offline scores predict live ones?
- **Accept when** a log can be replayed exactly and security is reviewed.
- **Risk:** building a platform nobody asked for. **Milestone:** first shadow run.

### Stage 8: commercial first version (L)

- **Deliverables:** interviews, one data partner, one shadow trial.
- **Depends on:** the two conditions in section 10. Interviews start now.
- **Question:** will anyone pay? **Accept when** a customer's own measure
  improves against their present method.
- **Risk:** no advantage over standard methods. **Milestone:** a paid pilot.

## 12. First 90 days

| days | research | engineering | commercial |
|---|---|---|---|
| 1-30 | Experiment 34: design, commit, run, decide | automatic tests; domain generator; two published rivals | write the problem in one page; list 20 organisations |
| 31-60 | Environments B and D; run the integrated agent in both | per-action governor and self-model inside `AdaptiveAgent` | ten interviews; ask each for logged data |
| 61-90 | Experiment 35; start 36 if 34 succeeded | offline replay of one real or public log | go or no-go by the two conditions |

**Decision at day 30.** If experiment 34 fails its rule, adopt discounted
regression as the default model manager, keep the self-model and the recall
of old regimes, and rewrite section 5.

## 13. Five highest priorities

1. **Run experiment 34**: can a governor that expects gradual change match
   discounted LinUCB on fresh domains? [H, prompted by E]
2. **Make strong outside rivals compulsory** in every experiment. [E]
3. **Put the best governor and the self-model inside `AdaptiveAgent`** and
   test it whole. [A]
4. **Build a held-out domain generator**, so transfer is measured on worlds
   nobody tuned on. [A]
5. **Ask ten organisations** whether stale model choices cost them money,
   and whether they would share logs. [C]

## 14. The next milestone

> **One adaptive method, with one frozen configuration, that is no worse
> than discounted LinUCB (upper limit under 10%) in every held-out domain
> and significantly better in at least one.**

Everything else, from vector states to a product, is worth more once this
is reached, and may not be worth doing if it cannot be.
