"""Places without a state, for rivals that have no use for one."""
from __future__ import annotations

from environments.domains.generated import GeneratedDomain
from experiments.exp34_expecting_drift.players import Away

# Without a state, `tilts` hardly changes and `state_irrelevant` is a second plain drift.
CHANGING = ("cycles", "swaps", "shocks", "bursts", "mixed", "state_irrelevant", "ramps", "outages", "speeding_up")


def stateless(kind: str, n_trials: int, seed: int) -> Away:
    """A generated domain of experiments 34 and 35, its state held at zero."""
    domain = GeneratedDomain(kind, n_trials, seed)
    domain.states = [0.0] * n_trials
    return Away(domain)
