# 2. Is the paper ready?

> **Later the same day:** points 1 to 9 were applied in [draft 4](../paper/draft.md) ([plan](paper-revision-plan.md)). Doing point 1 for the paper's own tables brought up something new: by the ratio interval, experiment 38's "not worse" would have narrowly failed (12% against a limit of 10%). The paper says so. What follows describes draft 3.

Reviewer-style reading of draft 3. **Verdict: the numbers stand; the paper is not ready to submit.** What is missing is mostly outside the text: authors, an outside reader, and a venue that accepts how it was made.

## Assessment

| Aspect | Judgement |
|---|---|
| Question | Clear: what happens to a simulated advantage outside the simulator? |
| Contribution | A documented case, with corrections. Modest, and honestly put |
| Novelty | No new algorithm, correctly stated. Similar warnings exist in the literature; the value is in the record |
| Design | Hypotheses committed first (except 45), Holm within experiments, rivals given hindsight |
| Baselines | Good after repairs. **DAL is still our rebuild** |
| Statistics | Sound in the main; three points below |
| Reproducibility | Good for a reader with time. No archived release, no outside rerun |
| External validity | Latency twice, one retailer, one set of language-model benchmarks |
| Limitations | Frank |
| Literature | One recent paper and one line of work missing |
| AI disclosure | Drafted, but not on the first page, and not yet corrected by the authors |

## Must be fixed

1. **Intervals beyond -100%.** Tables 1 and 2 show, for example, -68% [-104, -34]. Regret cannot fall by more than all of it. The method divides a resampled *difference* by the rival's *fixed* mean. Resampling both together gives possible values, and conclusions stay the same in 20 of 20 comparisons from experiment 46's saved scores, e.g. -52.7% [-96.5, -16.5] becomes [-64.2, -28.1] ([table](audit/ratio_intervals.txt)). Explain this in the text and print ratio intervals beside the committed ones; do not replace them silently.
2. **"Fourteen" should be fifteen**, and the abstract must except experiment 45 from "committed before evaluation".
3. **A new paper by DAL's authors** ([2610.25782](https://arxiv.org/abs/2610.25782), October 2026) treats drifting environments and a learned schedule of forced exploration. It may be stronger than what we rebuilt. Cite it and say it was not run.
4. **Table 1 mixes systems and measures**: predecessor, tracker, first and second repair; regret and cost. Add a column naming the version.

## Should be fixed

5. **Small samples.** Route results rest on 18 to 20 units. On RIPE Atlas one route of a third of a millisecond weighs heavily: without it, no comparison with rivals tuned in hindsight is significant. This belongs beside the number, not only further down.
6. **A sequence of choices.** The method was changed after 37, 38 and 42, then won in 43. Only experiment 44 is a clean repeat. Say so where 43 is reported.
7. **Two hindsight figures** for LinUCB in simulated domains (-17% as a share of random play, -16% by mean regret): name the measure each time.
8. **"When adapting pays"** is offered as our pattern, but others have shown it: [Žliobaitė et al. 2015](https://centaur.reading.ac.uk/38834/1/NEUCOM-D-13-01447R2.pdf), [Regol et al. 2025](https://arxiv.org/abs/2505.14903), [Dasari 2026](https://arxiv.org/abs/2608.19488), [Vaquet and Hinder 2026](https://arxiv.org/abs/2611.37631). Cite them.
9. **Practical size.** Half a millisecond, 0.6 points of 100. Keep both in the abstract.
10. **Seven references are cited unread** (marked †). *Since then: four read, one dropped, two left.*

## The experiments the brief names

| Exp. | Finding | What a reviewer will ask |
|---|---|---|
| 33 | transfer failed: 28 to 113% more regret | nothing; the strongest part of the story |
| 35-36 | wins in our own domains | they are ours; 36 has no published rival |
| 37 | verdict turned on which LinUCB was named | well handled |
| 43-44 | significant lead on routes | points 1, 5, 6 |
| 45 | DAL had been weakened by our rebuild | why no code from its authors? They have not been asked |
| 46 | randomised rivals do not close the gap | not run on language models (47) |
| 48 | loss of 6% | assumed prices, quieter days only; stated |

Every quoted number in the check matched its output. That shows faithful copying, not that the experiments are right.
