"""Decision rules of protocol 2.0.0 (amendment 2.0.0, section 6).

``classify_contrast`` puts every (estimate, 95% CI) of a difference A - B in exactly one
label. The labels partition the plane, in this precedence:

1. ``superior``: CI lower bound > 0 and estimate >= threshold (2 pp).
2. ``above_zero_practically_equivalent``: CI lower bound > 0, estimate < threshold, and
   the CI inside [-margin, +margin] (margin 2 pp).
3. ``practically_inconclusive``: CI lower bound > 0, estimate < threshold, CI upper bound
   above the margin.
4. ``rule_equivalent``: the CI contains 0 and lies inside [-margin, +margin].
5. ``inconclusive``: the CI contains 0 and is not inside [-margin, +margin].
6. ``below_zero_practically_equivalent``: CI upper bound < 0 and CI lower bound >= -margin.
7. ``below_zero``: CI upper bound < 0 and CI lower bound < -margin.

A case with a CI above zero and inside the margin is labelled 2, never 4, so no case has
two labels (the 1.1.0 labels "practically inconclusive" and "practically equivalent"
could both apply). ``incomplete`` replaces every label when a record is absent.

H1 is an intersection-union test: ``supported`` iff part (a) (``h1_primary``: label 1)
and part (b) (natural environment: CI lower bound > -1 pp) both hold; otherwise
``not_supported``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sediment.protocol2.design import (
    EQUIVALENCE_MARGIN_PP,
    H1_MIN_DIFFERENCE_PP,
    H1_NATURAL_FLOOR_PP,
)

SUPERIOR = "superior"
ABOVE_ZERO_EQUIVALENT = "above_zero_practically_equivalent"
PRACTICALLY_INCONCLUSIVE = "practically_inconclusive"
RULE_EQUIVALENT = "rule_equivalent"
INCONCLUSIVE = "inconclusive"
BELOW_ZERO_EQUIVALENT = "below_zero_practically_equivalent"
BELOW_ZERO = "below_zero"
INCOMPLETE = "incomplete"
CONTRAST_LABELS: tuple[str, ...] = (SUPERIOR, ABOVE_ZERO_EQUIVALENT, PRACTICALLY_INCONCLUSIVE, RULE_EQUIVALENT, INCONCLUSIVE,
                                    BELOW_ZERO_EQUIVALENT, BELOW_ZERO)
LABEL_TEXT = {
    SUPERIOR: "above zero, estimate >= 2 pp",
    ABOVE_ZERO_EQUIVALENT: "above zero, practically equivalent (CI inside [-2, 2] pp)",
    PRACTICALLY_INCONCLUSIVE: "above zero, estimate < 2 pp (practically inconclusive)",
    RULE_EQUIVALENT: "rule-equivalent (CI contains 0, inside [-2, 2] pp)",
    INCONCLUSIVE: "inconclusive (CI contains 0, not inside [-2, 2] pp)",
    BELOW_ZERO_EQUIVALENT: "below zero, practically equivalent (CI inside [-2, 2] pp)",
    BELOW_ZERO: "below zero (CI below -2 pp at its lower bound)",
    INCOMPLETE: "incomplete (an expected record is absent)",
}

SUPPORTED = "supported"
NOT_SUPPORTED = "not_supported"
H1_LABELS: tuple[str, ...] = (SUPPORTED, NOT_SUPPORTED, INCOMPLETE)


def classify_contrast(estimate: float | None, lo: float | None, hi: float | None, *, threshold: float = H1_MIN_DIFFERENCE_PP,
                      margin: float = EQUIVALENCE_MARGIN_PP) -> str:
    """The single label of a difference in pp with its 95% CI (module docstring)."""
    if estimate is None or lo is None or hi is None:
        return INCOMPLETE
    if lo > hi:
        raise ValueError(f"CI lower bound {lo} above upper bound {hi}")
    inside = lo >= -margin and hi <= margin
    if lo > 0:
        if estimate >= threshold:
            return SUPERIOR
        return ABOVE_ZERO_EQUIVALENT if inside else PRACTICALLY_INCONCLUSIVE
    if hi < 0:
        return BELOW_ZERO_EQUIVALENT if lo >= -margin else BELOW_ZERO
    return RULE_EQUIVALENT if inside else INCONCLUSIVE


def part_a_passes(estimate: float, lo: float) -> bool:
    return estimate >= H1_MIN_DIFFERENCE_PP and lo > 0


def part_b_passes(lo: float) -> bool:
    return lo > H1_NATURAL_FLOOR_PP


def _contrast_fields(c: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    ci = c.get("ci_pp") or (None, None)
    return c.get("estimate_pp"), ci[0], ci[1]


def h1_decision(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """H1 from the (a) and (b) contrasts (``estimate_pp``, ``ci_pp``, ``complete``).

    Returns the status (``supported``, ``not_supported`` or ``incomplete``), the pass
    flag of each part, and the descriptive label of each contrast. Part (a) failing with
    a CI that contains 0 and lies inside [-2, 2] pp has the label ``rule_equivalent``
    ("rule-equivalent at unit load")."""
    ea, la, ha = _contrast_fields(a)
    eb, lb, hb = _contrast_fields(b)
    complete = bool(a.get("complete")) and bool(b.get("complete")) and None not in (ea, la, ha, eb, lb, hb)
    label_a = classify_contrast(ea, la, ha) if complete else INCOMPLETE
    label_b = classify_contrast(eb, lb, hb) if complete else INCOMPLETE
    if not complete:
        return {"status": INCOMPLETE, "a_passes": None, "b_passes": None, "label_a": label_a, "label_b": label_b}
    pa, pb = part_a_passes(ea, la), part_b_passes(lb)
    return {"status": SUPPORTED if pa and pb else NOT_SUPPORTED, "a_passes": pa, "b_passes": pb, "label_a": label_a,
            "label_b": label_b}


def replication_passes(c: Mapping[str, Any]) -> bool | None:
    e, lo, _ = _contrast_fields(c)
    return None if e is None or lo is None or not c.get("complete") else part_a_passes(e, lo)


def below_zero(c: Mapping[str, Any]) -> bool | None:
    _, _, hi = _contrast_fields(c)
    return None if hi is None or not c.get("complete") else hi < 0


def above_zero(c: Mapping[str, Any]) -> bool | None:
    _, lo, _ = _contrast_fields(c)
    return None if lo is None or not c.get("complete") else lo > 0


__all__ = [
    "CONTRAST_LABELS",
    "H1_LABELS",
    "INCOMPLETE",
    "LABEL_TEXT",
    "NOT_SUPPORTED",
    "SUPPORTED",
    "above_zero",
    "below_zero",
    "classify_contrast",
    "h1_decision",
    "part_a_passes",
    "part_b_passes",
    "replication_passes",
]
