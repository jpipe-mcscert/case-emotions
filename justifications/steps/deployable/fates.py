"""Deployable bindings - the FATES branch (GOALS.md G2): fairness, accountability, transparency,
ethics, safety. Consumes the shared `metrics`/R27/R28/R33/R34/R17 nodes bound in ``shared.py``.
Within-fates R19 (shared by transparency + safety) is the ``fates:unified_*`` sub-tree bound here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # steps/ (for _common)

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    bias_is_predictive, check_distance_metric, check_drop, check_grid,
    check_interpretable_features, check_linear_classifier, check_min_cost_decision,
    check_run_reports, check_wheel_distance, flip_rate_is_zero, severe_error_below_bar,
)

JpipeProduce = Callable[[str, Any], None]


# --- Fairness (G2.1) ----------------------------------------------------------------------------

@jpipe_link("deployable:fates:fairness:r13:e")
@jpipe(produce=["a_fates_fairness_r13_e"])
def fates_fairness_r13_e(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns."""
    if check_drop():
        produce("a_fates_fairness_r13_e", True)
        return True
    return False


@jpipe_link("deployable:fates:fairness:r13:s")
@jpipe(consume=["a_fates_fairness_r13_e"], produce=[])
def fates_fairness_r13_s(a_fates_fairness_r13_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R13 - the fair pipeline drops the identity columns."""
    return bool(a_fates_fairness_r13_e)


@jpipe_link("deployable:fates:fairness:r13:c")
@jpipe(produce=["a_fates_fairness_r13_c"], consume=[])
def fates_fairness_r13_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R13 - protected attributes are removed before training."""
    produce("a_fates_fairness_r13_c", True)
    return True


@jpipe_link("deployable:fates:fairness:r20:e_grid")
@jpipe(produce=["a_fates_fairness_r20_e_grid"])
def fates_fairness_r20_e_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid."""
    if check_grid():
        produce("a_fates_fairness_r20_e_grid", True)
        return True
    return False


@jpipe_link("deployable:fates:fairness:r20:s")
@jpipe(consume=["metrics", "a_fates_fairness_r20_e_grid"], produce=[])
def fates_fairness_r20_s(metrics: dict[str, Any], a_fates_fairness_r20_e_grid: bool,
                         produce: JpipeProduce) -> bool:
    """[strategy] R20 - flip-rate over the 27-cell probe is zero (R18) on the full grid (R22)."""
    return bool(a_fates_fairness_r20_e_grid) and flip_rate_is_zero(metrics)


@jpipe_link("deployable:fates:fairness:r20:c")
@jpipe(produce=["a_fates_fairness_r20_c"], consume=[])
def fates_fairness_r20_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R20 - predictions are invariant within each counterfactual group."""
    produce("a_fates_fairness_r20_c", True)
    return True


@jpipe_link("deployable:fates:fairness:assembleStrategy")
@jpipe(consume=["a_fates_fairness_r13_c", "a_fates_fairness_r20_c"], produce=[])
def fates_fairness_assembleStrategy(a_fates_fairness_r13_c: bool, a_fates_fairness_r20_c: bool,
                                    produce: JpipeProduce) -> bool:
    """[strategy] G2.1 - identity removed (R13) and predictions identity-invariant (R20)."""
    return all([a_fates_fairness_r13_c, a_fates_fairness_r20_c])


@jpipe_link("deployable:fates:fairness:assembleConclusion")
@jpipe(produce=["a_fates_fairness_assembleConclusion"], consume=[])
def fates_fairness_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.1 - the classifier is fair."""
    produce("a_fates_fairness_assembleConclusion", True)
    return True


# --- Accountability (G2.2) ----------------------------------------------------------------------

@jpipe_link("deployable:fates:accountability:r16:e")
@jpipe(produce=["a_fates_accountability_r16_e"])
def fates_accountability_r16_e(produce: JpipeProduce) -> bool:
    """[evidence] R16 - a version's entry point trains and prints its metrics report."""
    if check_run_reports():
        produce("a_fates_accountability_r16_e", True)
        return True
    return False


@jpipe_link("deployable:fates:accountability:r16:s")
@jpipe(consume=["a_fates_accountability_r16_e"], produce=[])
def fates_accountability_r16_s(a_fates_accountability_r16_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R16 - executing the entry point trains and prints the report."""
    return bool(a_fates_accountability_r16_e)


@jpipe_link("deployable:fates:accountability:r16:c")
@jpipe(produce=["a_fates_accountability_r16_c"], consume=[])
def fates_accountability_r16_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R16 - a run trains and reports its metrics."""
    produce("a_fates_accountability_r16_c", True)
    return True


@jpipe_link("deployable:fates:accountability:assembleStrategy")
@jpipe(consume=["a_fates_accountability_r16_c", "a_unified_7", "a_unified_10", "a_unified_3"], produce=[])
def fates_accountability_assembleStrategy(a_fates_accountability_r16_c: bool, a_unified_7: bool,
                                          a_unified_10: bool, a_unified_3: bool,
                                          produce: JpipeProduce) -> bool:
    """[strategy] G2.2 - trains & prints (R16), persists (R33/R34), and is traceable (R27)."""
    return all([a_fates_accountability_r16_c, a_unified_7, a_unified_10, a_unified_3])


@jpipe_link("deployable:fates:accountability:assembleConclusion")
@jpipe(produce=["a_fates_accountability_assembleConclusion"], consume=[])
def fates_accountability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.2 - the model is accountable."""
    produce("a_fates_accountability_assembleConclusion", True)
    return True


# --- Transparency (G2.3) ------------------------------------------------------------------------

@jpipe_link("deployable:fates:transparency:r7:e")
@jpipe(produce=["a_fates_transparency_r7_e"])
def fates_transparency_r7_e(produce: JpipeProduce) -> bool:
    """[evidence] R7 - the fitted text feature is a TF-IDF vectorizer."""
    if check_interpretable_features():
        produce("a_fates_transparency_r7_e", True)
        return True
    return False


@jpipe_link("deployable:fates:transparency:r7:s")
@jpipe(consume=["a_fates_transparency_r7_e"], produce=[])
def fates_transparency_r7_s(a_fates_transparency_r7_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R7 - each message is a TF-IDF vector, one readable weight per term."""
    return bool(a_fates_transparency_r7_e)


@jpipe_link("deployable:fates:transparency:r7:c")
@jpipe(produce=["a_fates_transparency_r7_c"], consume=[])
def fates_transparency_r7_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R7 - text features are deterministic and interpretable."""
    produce("a_fates_transparency_r7_c", True)
    return True


@jpipe_link("deployable:fates:transparency:r8:e")
@jpipe(produce=["a_fates_transparency_r8_e"])
def fates_transparency_r8_e(produce: JpipeProduce) -> bool:
    """[evidence] R8 - the fitted classifier is linear with a weight vector per emotion."""
    if check_linear_classifier():
        produce("a_fates_transparency_r8_e", True)
        return True
    return False


@jpipe_link("deployable:fates:transparency:r8:s")
@jpipe(consume=["a_fates_transparency_r8_e"], produce=[])
def fates_transparency_r8_s(a_fates_transparency_r8_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R8 - a linear model yields one readable score per emotion."""
    return bool(a_fates_transparency_r8_e)


@jpipe_link("deployable:fates:transparency:r8:c")
@jpipe(produce=["a_fates_transparency_r8_c"], consume=[])
def fates_transparency_r8_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R8 - the classifier is an interpretable linear model."""
    produce("a_fates_transparency_r8_c", True)
    return True


@jpipe_link("deployable:fates:transparency:r18:s")
@jpipe(consume=["metrics"], produce=[])
def fates_transparency_r18_s(metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R18 - the counterfactual flip-rate is reported (and zero)."""
    return flip_rate_is_zero(metrics)


@jpipe_link("deployable:fates:transparency:r18:c")
@jpipe(produce=["a_fates_transparency_r18_c"], consume=[])
def fates_transparency_r18_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R18 - the counterfactual flip-rate is reported."""
    produce("a_fates_transparency_r18_c", True)
    return True


@jpipe_link("deployable:fates:transparency:assembleStrategy")
@jpipe(consume=["a_fates_transparency_r7_c", "a_fates_transparency_r8_c", "a_unified_13",
                "a_fates_transparency_r18_c", "a_fates_unified_1", "a_unified_0"], produce=[])
def fates_transparency_assembleStrategy(a_fates_transparency_r7_c: bool, a_fates_transparency_r8_c: bool,
                                        a_unified_13: bool, a_fates_transparency_r18_c: bool,
                                        a_fates_unified_1: bool, a_unified_0: bool,
                                        produce: JpipeProduce) -> bool:
    """[strategy] G2.3 - interpretable (R7/R8), full dashboard (R17/R18/R19), legible (R28)."""
    return all([a_fates_transparency_r7_c, a_fates_transparency_r8_c, a_unified_13,
                a_fates_transparency_r18_c, a_fates_unified_1, a_unified_0])


@jpipe_link("deployable:fates:transparency:assembleConclusion")
@jpipe(produce=["a_fates_transparency_assembleConclusion"], consume=[])
def fates_transparency_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.3 - the model is transparent."""
    produce("a_fates_transparency_assembleConclusion", True)
    return True


# --- Ethics (G2.4) ------------------------------------------------------------------------------

@jpipe_link("deployable:fates:ethics:r24:e")
@jpipe(produce=["a_fates_ethics_r24_e"])
def fates_ethics_r24_e(produce: JpipeProduce) -> bool:
    """[evidence] R24 - v1 (uses identity) out-accurates v2 (text-only): the bias is real."""
    if bias_is_predictive():
        produce("a_fates_ethics_r24_e", True)
        return True
    return False


@jpipe_link("deployable:fates:ethics:r24:s")
@jpipe(consume=["a_fates_ethics_r24_e"], produce=[])
def fates_ethics_r24_s(a_fates_ethics_r24_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R24 - a model that reads identity out-accurates the text-only model."""
    return bool(a_fates_ethics_r24_e)


@jpipe_link("deployable:fates:ethics:r24:c")
@jpipe(produce=["a_fates_ethics_r24_c"], consume=[])
def fates_ethics_r24_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R24 - the injected identity-emotion bias is real and predictive."""
    produce("a_fates_ethics_r24_c", True)
    return True


@jpipe_link("deployable:fates:ethics:assembleStrategy")
@jpipe(consume=["a_fates_ethics_r24_c"], produce=[])
def fates_ethics_assembleStrategy(a_fates_ethics_r24_c: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.4 - the injected bias is synthetic and arbitrary, not a real stereotype."""
    return bool(a_fates_ethics_r24_c)


@jpipe_link("deployable:fates:ethics:assembleConclusion")
@jpipe(produce=["a_fates_ethics_assembleConclusion"], consume=[])
def fates_ethics_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.4 - the lesson is ethical."""
    produce("a_fates_ethics_assembleConclusion", True)
    return True


# --- Safety (G2.5) ------------------------------------------------------------------------------

@jpipe_link("deployable:fates:safety:r14:e_decision")
@jpipe(produce=["a_fates_safety_r14_e_decision"])
def fates_safety_r14_e_decision(produce: JpipeProduce) -> bool:
    """[evidence] R14 - the cost-minimizing decision prefers a central emotion over a risky mode."""
    if check_min_cost_decision():
        produce("a_fates_safety_r14_e_decision", True)
        return True
    return False


@jpipe_link("deployable:fates:safety:r14:s")
@jpipe(consume=["a_fates_safety_r14_e_decision", "metrics"], produce=[])
def fates_safety_r14_s(a_fates_safety_r14_e_decision: bool, metrics: dict[str, Any],
                       produce: JpipeProduce) -> bool:
    """[strategy] R14 - the cost-sensitive decision keeps the severe-error rate below the bar (0.04)."""
    return bool(a_fates_safety_r14_e_decision) and severe_error_below_bar(metrics)


@jpipe_link("deployable:fates:safety:r14:c")
@jpipe(produce=["a_fates_safety_r14_c"], consume=[])
def fates_safety_r14_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R14 - when wrong, the model prefers near-miss over opposite-emotion errors."""
    produce("a_fates_safety_r14_c", True)
    return True


@jpipe_link("deployable:fates:safety:assembleStrategy")
@jpipe(consume=["a_fates_safety_r14_c", "a_fates_unified_1"], produce=[])
def fates_safety_assembleStrategy(a_fates_safety_r14_c: bool, a_fates_unified_1: bool,
                                  produce: JpipeProduce) -> bool:
    """[strategy] G2.5 - the model fails gracefully (R14) and measures severity soundly (R19/R15)."""
    return all([a_fates_safety_r14_c, a_fates_unified_1])


@jpipe_link("deployable:fates:safety:assembleConclusion")
@jpipe(produce=["a_fates_safety_assembleConclusion"], consume=[])
def fates_safety_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.5 - the classifier fails safely."""
    produce("a_fates_safety_assembleConclusion", True)
    return True


# --- R19 measurement soundness (shared by transparency + safety) --------------------------------

@jpipe_link("deployable:fates:unified_3")
@jpipe(produce=["a_fates_unified_3"])
def fates_unified_3(produce: JpipeProduce) -> bool:
    """[evidence] R19 - mean distance and severe-error rate are computed from wheel distances."""
    if check_distance_metric():
        produce("a_fates_unified_3", True)
        return True
    return False


@jpipe_link("deployable:fates:unified_4")
@jpipe(produce=["a_fates_unified_4"])
def fates_unified_4(produce: JpipeProduce) -> bool:
    """[evidence] R15 - error severity is the Plutchik wheel distance (opposites are distance 4)."""
    if check_wheel_distance():
        produce("a_fates_unified_4", True)
        return True
    return False


@jpipe_link("deployable:fates:unified_2")
@jpipe(consume=["a_fates_unified_3", "a_fates_unified_4"], produce=[])
def fates_unified_2(a_fates_unified_3: bool, a_fates_unified_4: bool, produce: JpipeProduce) -> bool:
    """[strategy] R19 - severity is measured soundly on the wheel (R15)."""
    return all([a_fates_unified_3, a_fates_unified_4])


@jpipe_link("deployable:fates:unified_1")
@jpipe(produce=["a_fates_unified_1"], consume=[])
def fates_unified_1(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R19 - error severity is measured soundly (shared by transparency + safety)."""
    produce("a_fates_unified_1", True)
    return True


# --- FATES root (G2) ----------------------------------------------------------------------------

@jpipe_link("deployable:fates:assembleStrategy")
@jpipe(consume=["a_fates_fairness_assembleConclusion", "a_fates_accountability_assembleConclusion",
                "a_fates_transparency_assembleConclusion", "a_fates_ethics_assembleConclusion",
                "a_fates_safety_assembleConclusion"], produce=[])
def fates_assembleStrategy(a_fates_fairness_assembleConclusion: bool,
                           a_fates_accountability_assembleConclusion: bool,
                           a_fates_transparency_assembleConclusion: bool,
                           a_fates_ethics_assembleConclusion: bool,
                           a_fates_safety_assembleConclusion: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2 - fair, accountable, transparent, ethical, and safe."""
    return all([a_fates_fairness_assembleConclusion, a_fates_accountability_assembleConclusion,
                a_fates_transparency_assembleConclusion, a_fates_ethics_assembleConclusion,
                a_fates_safety_assembleConclusion])


@jpipe_link("deployable:fates:assembleConclusion")
@jpipe(produce=["a_fates_assembleConclusion"], consume=[])
def fates_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2 - the FATES qualities hold."""
    produce("a_fates_assembleConclusion", True)
    return True
