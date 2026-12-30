# 4. Outside review, and where to submit

## A. The outside reader

Someone who has not worked on the project, comfortable with Python and with paired statistics. They need no knowledge of our code.

1. **Before reading the results**, run from a clean clone at a named commit: `python -m pytest`, then `PYTHONPATH=. python experiments/exp45_dal_as_stated/run.py domains`. It needs no downloads. Compare with `output/domains.txt`.
2. **One real table:** `experiments/exp44_ripe_atlas/` (fetch about 40 minutes, run about 5). Compare with `output/results.txt`.
3. **One rival:** read `rivals.py` for DAL or LinUCB against its paper. Is it weaker than it should be? This has gone wrong twice.
4. **Three claims of their own choice** from the abstract, traced to an output file.
5. **Write down:** what differed, what could not be run, what they would not believe. Their report goes into the repository unedited, if they agree.

**Passes if** both tables come out the same within rounding and no rival turns out to be broken. Otherwise the paper waits.

Questions to ask them: Which claim is stated too strongly? What would you have tried first? Would this be useful to you if every number were true?

## B. Venues

Policies read on the official pages on 30 December 2026, unless marked.

| Venue | Fit | AI use | Obstacle |
|---|---|---|---|
| **[TMLR](https://jmlr.org/tmlr/)** | **Best.** Asks whether claims are supported and of interest; novelty is not required | Tools allowed and must be named in a first-page footnote. But: ["the ideas, claims and results found in submissions are human-sourced"](https://jmlr.org/tmlr/faq.html). AI cannot be an author | **Our draft disclosure says that the assistant drafted many of the hypotheses. As written, that conflicts with this expectation** |
| [Machine Learning Reproducibility Challenge](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/) | Good | through TMLR first | 2026 closed; no 2027 call found |
| "I Can't Believe It's Not Better" workshops | Good for negative results | no policy found | 2026 closed; no 2027 call found |
| arXiv | a preprint, not a review | [significant use must be reported](https://info.arxiv.org/help/moderation/index.html) | new authors need an [endorsement](https://info.arxiv.org/help/endorsement.html) |

**Recommendation: TMLR, but write to its editors first**, describing plainly how the work was made. If they say no, publish it as an open technical report with an archived release. Do not soften the disclosure to pass.

TMLR reviews double blind, and its submissions are public. The repository carries the author's name, so an anonymous copy would be needed. **Nothing has been submitted and nobody has been contacted.**
