# 20. Payment routing: does our method have a place?

1 January 2027. Desk research; nobody was contacted and nothing was run. **Verdict: abandon as a product.** The problem is real and fits our method, but companies already solve it with methods of the same family.

## Fit

A shop that uses several payment providers picks one for each payment, sees whether that one succeeded, and never learns what the others would have done. Success rates move. That is the setting in which our method did best on network routes.

## Already done

| Who | What | Gain reported |
|---|---|---|
| [Dream11, 2023](https://arxiv.org/abs/2308.01028) | sliding-window UCB and two other learners, live, assigned at random, about 240 million payments | 0.92% more successes than fixed rules, over 25 days |
| [Juspay, 2025](https://arxiv.org/abs/2510.16735) | a sliding window with 5 to 10% exploration, described as a non-stationary bandit; live | up to 1.15% over fixed rules |
| [Adyen, 2024, revised 2025](https://arxiv.org/abs/2412.00569) | one learner against another, live, 5% of traffic each | **0.1% over a simple learner**, estimated at 9 million payments a year |

All three report on their own systems. Dream11 and Juspay do not say in every place whether a gain is in points or relative.

Juspay says its engine is available as open source. Search excerpts of its repository agree; we have not checked the licence.

## Why not us

1. **The large gain is taken.** It comes from replacing fixed rules with *any* sensible learner. What is left is better learner against good learner: 0.1% in Adyen's test.
2. **That pays only at a size that has its own team.** With an assumed 20% margin, 0.1% more sales on 10 million a year is worth 2,000. Platform fees in search excerpts start at about 2,000 a month.
3. **We have not shown that we would win.** Outcomes are yes or no, where our outlier cap did harm in simulation (experiment 38).
4. **No data.** The public sets that we found are synthetic, or by their description have no choice of provider. Testing needs a company's private logs.
5. **Card data brings security rules** (PCI DSS) and a long sale.

## What it teaches about the other ideas

The pattern of AI models and ordering repeats: **replacing nothing or a fixed rule with a simple learner pays; replacing a simple learner with ours pays little.** So an avenue is worth a look only where fixed rules are still common *and* no supplier sells the simple learner. We know of none yet.

This favours what does not need our method to win: independent testing of whether someone's clever system beats a simple rule. It has no customer yet either.

## What would reopen it

A payment company that offers logs with random assignment and asks for a comparison. That would also be good material for the paper.
