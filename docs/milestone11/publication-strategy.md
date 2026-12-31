# Publication strategy

About `docs/paper/draft.md`, then titled "A shrinking advantage", second draft (retitled "Lost and partly regained" on 31 December 2026).

> **Update, 30 December 2026.** Draft 3 includes experiment 48 as one short section, since it is a single clear loss and not a second paper. The checks from the audit and a proposed AI disclosure are in. Open:
> the venue's answer on AI-assisted work, authors, an outside reader, an archived release.

> **Milestone 12.** Pull request #23 is merged, and TMLR's pages have since been read: see [outside review and venues](../milestone12/external-review-protocol.md), which replaces the section on venues below.

## Recommendation

**Keep it one paper, and keep it a case study.** Finish it without waiting for the next benchmark. If the ordering experiments succeed or fail clearly, they are a second paper, about when adaptation pays.

| Option | For | Against | Verdict |
|---|---|---|---|
| Case study, as now | Matches the evidence; the reversals and corrections are its content; no claim of a new method needed | A single project; lessons are observations | **Do this** |
| A paper about adaptive decision governance | Would name the programme's idea | The governance work (21 to 32) is simulated and did **not** transfer (33). The idea has close relatives in the literature | No evidence for it yet |
| Split: experiments and architecture | Two papers | The architecture has one ablation, in worlds built for it (36). Reviewers would ask for a real task and published agents as rivals | Not now |

## Readiness

| Criterion | State | What is missing |
|---|---|---|
| Novelty | **Weak for the method**, and the draft says so. The record itself is unusual | Do not claim more |
| Rigour | Good within experiments: committed designs, corrections, hindsight checks | Say plainly that the record is our own git history |
| Related work | Twenty papers read, ten of them with appendices; one in abstract only; seven old ones known from index records | Read or keep marked |
| Baseline fairness | Improved after two failures of our own, both reported | DAL is a rebuild. Bandit over bandit and predictive sampling not run |
| Statistics | Sound choice of tests; 18 units for the network data is few | Add the t and leave-one-out checks from the [audit](experiment46-independent-audit.md) |
| Reproducibility | Code, seeds and outputs public | Archive a release; commit download scripts; one outside reproduction |
| Significance | Small effects, honestly given | The lessons on evaluation carry the paper |
| Limitations | Complete | - |
| Authorship and AI use | **Open, and could decide the venue** | See below |

## The venue question to settle first

The code, the experiments and much of the text were produced with an AI assistant. According to search excerpts of TMLR's own pages (the pages could not be opened from here):
- authors must say so in a footnote on the first page, and take full responsibility for everything;
- the journal expects "the ideas, claims and results" to be **human-sourced**, not produced by such tools.

The second point may rule this paper out there, or require a real division of labour that the authors can defend. **Read the current policy, and ask the editors before submitting.** Do not describe the work as more human than it was.

| Venue | Fit | Caution |
|---|---|---|
| TMLR | Judges whether claims are supported, not how novel they are: the best fit in kind | The AI policy above |
| MLRC / NeurIPS reproducibility track | Welcomes negative and partial results | Built for reproductions of *others'* work; the 2026 window has closed; goes through TMLR |
| ICBINB workshops ("I Can't Believe It's Not Better") | Negative results are the topic; short papers | Themes differ each year; check the next call |
| arXiv, with the repository | No gate but moderation; gives a date and invites readers | Not peer review |

**Order:** outside reader, then arXiv, then a workshop or TMLR once the policy question is answered.

## Before anyone reads it

1. Decide on pull request #23, which holds the paragraph on randomised rivals.
2. Add the experiment 46 corrections listed in the audit.
3. Authors, title, disclosure: **yours to decide.**
4. An outside reader reruns one table. Table 2's simulated rows need no data.
5. Archive a release with a DOI.
