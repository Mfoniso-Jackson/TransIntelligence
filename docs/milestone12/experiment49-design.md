# 8. Experiment 49: a design to review

**Proposal only. Not approved, not implemented, not run.** It replaces the outline in Milestone 11.

**Question.** On a short record, does the *predicted* benefit of adapting agree with the *later* benefit, and does acting on it beat always or never adapting?

## Set-up

- **Unit:** one store or one pair of servers. **Record:** the first 28, 56 or 84 days in stores; 5, 10 or 20 days on routes. **Later period:** the following 84 days, or 30.
- **Two choices:** *keep* (the best single option or rule on the record, then unchanged) and *adapt* (retuned LinUCB; it beat our manager in stores, so ours is a second version on routes only).
- **Benefit** = cost of keeping minus cost of adapting in the later period, less a price per switch.
- The record holds the outcomes of *all* options. In use one would see only those chosen, so this is the easy case. If it fails here, the hard case need not be tried.

## Hypotheses

| | Statement | Shown if |
|---|---|---|
| **H1, primary** | On routes, the chooser costs less than the better of always and never adapting, that one named on development data | 95% interval below zero, **and** at least 5% less regret |
| H2 | Predicted benefit is calibrated | slope of later on predicted benefit: interval contains 1 and excludes 0 |
| H3 | In stores the chooser is not worse than always adapting | upper limit under 1% |
| H4 | It beats simple change detection as a chooser | as H1, without the 5% |

**Expected beforehand:** H1 fails or passes narrowly (the ceiling was 13.6%). H3 passes for a dull reason: adapting always wins there. H2 is open, and the most interesting.

## Choosers compared

1. always adapt; 2. never adapt; 3. adapt at random, with the same frequency; 4. adapt if a change detector fired on the record; 5. hindsight headroom as in Milestone 11; 6. **proposed: replay out of sample, adapt if the lower bound of net benefit is above zero**; 7. **Regol et al.'s forecast with a quantile**; 8. safe improvement after Chandak et al., where its assumptions allow. Each gets the same number of settings on development data.

## Data

| Part | Data | Status |
|---|---|---|
| Development | experiments 43 and 44; the screening and development stores | **used** |
| Test, routes | RIPE Atlas servers from the frozen list that were never opened, other months | independent units, same network and method of measuring |
| Test, stores | the 435 FreshRetailNet stores never opened | independent units, **same retailer and dates: not a new domain** |
| Left out | language models | change there is simulated |

RIPE Atlas data may be used for research only. Three AWS regions remain unopened: too few to test anything.

## Outcomes and statistics

- Primary: later cost net of switches, per unit. Secondary: calibration, wrong adaptations, missed ones, results by record length, computing time.
- Paired by unit. Routes that share a server go into one cluster, at least 40 clusters. Sign-flip tests, ratio intervals, Holm over H1 to H4.
- **Sample size before the test:** simulate power from the spread in experiment 44. If 40 clusters cannot show a 5% gain with 80% power, enlarge the test, or stop.
- Practical limit: 5% of regret, *and* the same in milliseconds beside it.
- Switching prices: zero, and two levels fixed beforehand. They are assumed, not observed.

## Negative controls

- Days shuffled within a record: predicted benefit must be about zero.
- Two copies of one rule: predicted benefit must be zero.
- One rule better throughout, nothing changing: the chooser must say *keep the better one*, not *adapt*. The old formula fails this.

## Stops

- A negative control fails, or power is too low: no test data are opened.
- H1 fails: no decision layer, and the monitor of assumptions stays unbuilt.
- H1 passes on routes only: it is a statement about routes.

Effort: about half a day of the assistant's time, mostly downloads. **Requires explicit approval.**
