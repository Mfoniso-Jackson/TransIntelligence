"""Decides, action by action, whether what was learned before a change
still holds after it (docs/phase8-meta-intelligence.md).

A change in what one action does says little about the others. Rather
than relearn everything from data since the change, `still_valid` asks of
each action whether one model explains its old and new outcomes as well
as two would (Chow, 1960), so that agreeing data can be pooled.
"""
from __future__ import annotations

import math
from typing import Hashable, Mapping, Sequence

from transintelligence.prediction import Transition
from transintelligence.reasoning.causal import ordinary_least_squares
from transintelligence.world_models import FunctionalForm


def by_action(transitions: Sequence[Transition]) -> dict[Hashable, list[Transition]]:
    groups: dict[Hashable, list[Transition]] = {}
    for t in transitions:
        groups.setdefault(t.action, []).append(t)
    return groups


def chi_squared_p_value(x: float, dof: int) -> float:
    """Upper tail, for the 1 to 3 degrees of freedom needed here."""
    if x <= 0:
        return 1.0
    if dof == 2:
        return math.exp(-x / 2)
    tail = math.erfc(math.sqrt(x / 2))
    if dof == 1:
        return tail
    if dof == 3:
        return tail + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    raise ValueError("only 1 to 3 degrees of freedom are supported")


def _squared_error(transitions: Sequence[Transition], form: FunctionalForm) -> float | None:
    """Of the best fit; None if it cannot be determined."""
    rows = [list(form.features(t.state)) for t in transitions]
    try:
        b = ordinary_least_squares(rows, [t.next_state for t in transitions])
    except ValueError:
        return None
    return sum((t.next_state - sum(c * x for c, x in zip(b, row))) ** 2 for t, row in zip(transitions, rows))


def still_valid(old: Mapping[Hashable, Sequence[Transition]], new: Mapping[Hashable, Sequence[Transition]],
                form: FunctionalForm, sigma: float, alpha: float) -> set[Hashable]:
    """Actions whose new outcomes do not contradict their old ones at
    level `alpha`. "Not contradicted" is weaker than "confirmed": with few
    new outcomes only a large change shows. Actions lacking either kind of
    data are left out, since nothing can be compared.

    `sigma` is the noise level before the change. If the new outcomes
    scatter more than that around their own fits, the larger level is
    used, so that a burst of noise is not read as a change."""
    p = form.n_parameters
    fits: dict[Hashable, tuple[float, int]] = {}
    spread, dof = 0.0, 0
    for action, outcomes in new.items():
        before = old.get(action, ())
        if not outcomes or len(before) <= p:
            continue
        pooled, apart = _squared_error([*before, *outcomes], form), _squared_error(before, form)
        if pooled is None or apart is None:
            continue
        used = min(len(outcomes), p)
        if len(outcomes) > p:
            own = _squared_error(outcomes, form)
            if own is None:
                continue
            apart += own
            spread += own
            dof += len(outcomes) - p
        fits[action] = (pooled - apart, used)
    variance = max(sigma ** 2, spread / dof if dof >= 5 else 0.0)
    return {a for a, (gain, used) in fits.items() if chi_squared_p_value(gain / variance, used) >= alpha}
