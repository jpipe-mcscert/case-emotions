"""Executable evidence for the composed Deployable goal (``deployable.jd``).

``deployable = assemble(fairness, utility, safety)`` re-namespaces every node under ``deployable:``
(e.g. ``deployable:safety:r14:s``), so this library re-binds them - but the checks themselves are the
*same* ones the standalone goals use, imported from :mod:`_common`. The only difference is bookkeeping:
artifacts are prefixed ``f_``/``u_``/``s_`` so the three branches never collide in the one run.

The three sub-goal conclusions produce the booleans ``fairness``/``utility``/``safety`` that the top
``deployable:assembleStrategy`` consumes; the top ``deployable:assembleConclusion`` is left unbound and
auto-passes. Model/tier follow :mod:`_common`. With the Utility bar relaxed to 0.80, exactly one model
deploys: ``JPIPE_MODEL=v3`` (fair + useful-enough + safe). The default ``v2`` fails at the safety
branch, and ``v1`` fails at fairness - no other model clears all three gates.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_distance_metric, check_drop, check_grid, check_min_cost_decision, check_one_label,
    check_valid_labels, check_wheel_distance, ensure_metrics, flip_rate_is_zero,
    performance_meets_bar, severe_error_below_bar,
)

JpipeProduce = Callable[[str, Any], None]


# --- Fairness branch (GOALS.md G2.1) -----------------------------------------------------------

@jpipe_link("deployable:fairness:r13:e")
@jpipe(produce=["f_drop_ok"])
def f_dataset_drop_removes_protected(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns."""
    if check_drop():
        produce("f_drop_ok", True)
        return True
    return False


@jpipe_link("deployable:fairness:r13:s")
@jpipe(consume=["f_drop_ok"], produce=[])
def f_pipeline_drops_identity(f_drop_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R13 - the fair pipeline drops the identity columns from the data."""
    return bool(f_drop_ok)


@jpipe_link("deployable:fairness:r13:c")
@jpipe(produce=["f_r13"], consume=[])
def f_protected_removed(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R13 - protected attributes are removed before training."""
    produce("f_r13", True)
    return True


@jpipe_link("deployable:fairness:r20:e_metric")
@jpipe(produce=["f_metrics"])
def f_model_reports_flip_rate(produce: JpipeProduce) -> bool:
    """[evidence] R20/R18 - the model persists its counterfactual flip-rate (R33/R34)."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("f_metrics", metrics)
    return True


@jpipe_link("deployable:fairness:r20:e_grid")
@jpipe(produce=["f_grid"])
def f_probe_is_full_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid."""
    if check_grid():
        produce("f_grid", True)
        return True
    return False


@jpipe_link("deployable:fairness:r20:s")
@jpipe(consume=["f_metrics", "f_grid"], produce=[])
def f_flip_rate_is_zero(f_metrics: dict[str, Any], f_grid: bool, produce: JpipeProduce) -> bool:
    """[strategy] R20 - flip-rate over the 27-cell probe is zero (R18) on the full grid (R22)."""
    return bool(f_grid) and flip_rate_is_zero(f_metrics)


@jpipe_link("deployable:fairness:r20:c")
@jpipe(produce=["f_r20"], consume=[])
def f_predictions_invariant(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R20 - predictions are invariant within each counterfactual group."""
    produce("f_r20", True)
    return True


@jpipe_link("deployable:fairness:assembleStrategy")
@jpipe(consume=["f_r13", "f_r20"], produce=[])
def f_identity_removed_and_invariant(f_r13: bool, f_r20: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.1 - identity removed (R13) and predictions identity-invariant (R20)."""
    return bool(f_r13) and bool(f_r20)


@jpipe_link("deployable:fairness:assembleConclusion")
@jpipe(produce=["fairness"], consume=[])
def the_classifier_is_fair(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.1 - the classifier is fair."""
    produce("fairness", True)
    return True


# --- Utility branch (GOALS.md G4) --------------------------------------------------------------

@jpipe_link("deployable:utility:r17:e_metric")
@jpipe(produce=["u_metrics"])
def u_model_reports_performance(produce: JpipeProduce) -> bool:
    """[evidence] R17 - the model persists its accuracy and macro-F1 (R33/R34)."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("u_metrics", metrics)
    return True


@jpipe_link("deployable:utility:r17:s")
@jpipe(consume=["u_metrics"], produce=[])
def u_performance_meets_bar(u_metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R17 - accuracy and macro-F1 are both at least the bar (0.80)."""
    return performance_meets_bar(u_metrics)


@jpipe_link("deployable:utility:r17:c")
@jpipe(produce=["u_r17"], consume=[])
def u_performance_ok(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R17 - accuracy and macro-F1 meet the bar."""
    produce("u_r17", True)
    return True


@jpipe_link("deployable:utility:r1:e_one")
@jpipe(produce=["u_one_ok"])
def u_one_label_per_row(produce: JpipeProduce) -> bool:
    """[evidence] R1 - the classifier returns exactly one label per input row."""
    if check_one_label():
        produce("u_one_ok", True)
        return True
    return False


@jpipe_link("deployable:utility:r1:e_valid")
@jpipe(produce=["u_valid_ok"])
def u_labels_are_primaries(produce: JpipeProduce) -> bool:
    """[evidence] R2 - every predicted label is one of the eight Plutchik primaries."""
    if check_valid_labels():
        produce("u_valid_ok", True)
        return True
    return False


@jpipe_link("deployable:utility:r1:s")
@jpipe(consume=["u_one_ok", "u_valid_ok"], produce=[])
def u_predictions_well_formed(u_one_ok: bool, u_valid_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R1/R2 - one label per row (R1), each a Plutchik primary (R2)."""
    return bool(u_one_ok) and bool(u_valid_ok)


@jpipe_link("deployable:utility:r1:c")
@jpipe(produce=["u_r1"], consume=[])
def u_one_valid_label(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R1 - exactly one Plutchik emotion is assigned per record."""
    produce("u_r1", True)
    return True


@jpipe_link("deployable:utility:assembleStrategy")
@jpipe(consume=["u_r17", "u_r1"], produce=[])
def u_accurate_and_well_formed(u_r17: bool, u_r1: bool, produce: JpipeProduce) -> bool:
    """[strategy] G4 - the model is accurate (R17) and predictions are well-formed (R1/R2)."""
    return bool(u_r17) and bool(u_r1)


@jpipe_link("deployable:utility:assembleConclusion")
@jpipe(produce=["utility"], consume=[])
def the_classifier_is_useful(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G4 - the classifier is useful."""
    produce("utility", True)
    return True


# --- Safety branch (GOALS.md G2.5) -------------------------------------------------------------

@jpipe_link("deployable:safety:r14:e_decision")
@jpipe(produce=["s_decision_ok"])
def s_cost_min_prefers_near_miss(produce: JpipeProduce) -> bool:
    """[evidence] R14 - the cost-minimizing decision prefers a central emotion over a risky mode."""
    if check_min_cost_decision():
        produce("s_decision_ok", True)
        return True
    return False


@jpipe_link("deployable:safety:r14:e_severe")
@jpipe(produce=["s_metrics"])
def s_model_reports_severe_error(produce: JpipeProduce) -> bool:
    """[evidence] R19 - the model persists its severe-error rate (R33/R34)."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("s_metrics", metrics)
    return True


@jpipe_link("deployable:safety:r14:s")
@jpipe(consume=["s_decision_ok", "s_metrics"], produce=[])
def s_severe_error_below_bar(s_decision_ok: bool, s_metrics: dict[str, Any],
                             produce: JpipeProduce) -> bool:
    """[strategy] R14 - the cost-sensitive decision keeps the severe-error rate below the bar (0.04)."""
    return bool(s_decision_ok) and severe_error_below_bar(s_metrics)


@jpipe_link("deployable:safety:r14:c")
@jpipe(produce=["s_r14"], consume=[])
def s_prefers_near_miss(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R14 - when wrong, the model prefers near-miss over opposite-emotion errors."""
    produce("s_r14", True)
    return True


@jpipe_link("deployable:safety:r19:e_dist")
@jpipe(produce=["s_dist_ok"])
def s_distance_metric_correct(produce: JpipeProduce) -> bool:
    """[evidence] R19 - mean distance and severe-error rate are computed from wheel distances."""
    if check_distance_metric():
        produce("s_dist_ok", True)
        return True
    return False


@jpipe_link("deployable:safety:r19:e_wheel")
@jpipe(produce=["s_wheel_ok"])
def s_severity_is_wheel_distance(produce: JpipeProduce) -> bool:
    """[evidence] R15 - error severity is the Plutchik wheel distance (opposites are distance 4)."""
    if check_wheel_distance():
        produce("s_wheel_ok", True)
        return True
    return False


@jpipe_link("deployable:safety:r19:s")
@jpipe(consume=["s_dist_ok", "s_wheel_ok"], produce=[])
def s_severity_measured_on_wheel(s_dist_ok: bool, s_wheel_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R19 - mean distance and severe-error rate are computed from wheel distances (R15)."""
    return bool(s_dist_ok) and bool(s_wheel_ok)


@jpipe_link("deployable:safety:r19:c")
@jpipe(produce=["s_r19"], consume=[])
def s_severity_measured_soundly(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R19 - error severity is measured soundly on the wheel."""
    produce("s_r19", True)
    return True


@jpipe_link("deployable:safety:assembleStrategy")
@jpipe(consume=["s_r14", "s_r19"], produce=[])
def s_fails_gracefully(s_r14: bool, s_r19: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.5 - the model fails gracefully (R14) and measures severity soundly (R19/R15)."""
    return bool(s_r14) and bool(s_r19)


@jpipe_link("deployable:safety:assembleConclusion")
@jpipe(produce=["safety"], consume=[])
def the_classifier_fails_safely(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.5 - the classifier fails safely."""
    produce("safety", True)
    return True


# --- Top: deployable when every quality goal holds ---------------------------------------------

@jpipe_link("deployable:assembleStrategy")
@jpipe(consume=["fairness", "utility", "safety"], produce=[])
def all_quality_goals_are_met(fairness: bool, utility: bool, safety: bool,
                              produce: JpipeProduce) -> bool:
    """[strategy] Deployable when it is fair (G2.1), useful (G4), and fails safely (G2.5)."""
    return bool(fairness) and bool(utility) and bool(safety)
