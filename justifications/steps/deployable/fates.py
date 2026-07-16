"""Deployable bindings (fates) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import (
    check_min_cost_decision,
    fair_training_columns,
    flip_rate_is_zero,
    protected_attribute_names,
    severe_error_below_bar,
)
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:fates:accountability:assembleConclusion")
@jpipe(produce=["a_fates_accountability_assembleConclusion"], consume=[])
def fates_accountability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The model is accountable (G2.2)"""
    produce("a_fates_accountability_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:accountability:assembleStrategy")
@jpipe(consume=['a_unified_13', 'a_unified_16', 'a_unified_19', 'a_unified_6'], produce=[])
def fates_accountability_assembleStrategy(a_unified_13, a_unified_16, a_unified_19, a_unified_6, produce: JpipeProduce) -> bool:
    """[strategy] A run trains, prints, persists, and is traceable"""
    return all([a_unified_13, a_unified_16, a_unified_19, a_unified_6])


@jpipe_link("deployable:fates:assembleConclusion")
@jpipe(produce=["a_fates_assembleConclusion"], consume=[])
def fates_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The FATES qualities hold (G2)"""
    produce("a_fates_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:assembleStrategy")
@jpipe(consume=['a_fates_fairness_assembleConclusion', 'a_fates_accountability_assembleConclusion', 'a_fates_transparency_assembleConclusion', 'a_fates_ethics_assembleConclusion', 'a_fates_safety_assembleConclusion'], produce=[])
def fates_assembleStrategy(a_fates_fairness_assembleConclusion, a_fates_accountability_assembleConclusion, a_fates_transparency_assembleConclusion, a_fates_ethics_assembleConclusion, a_fates_safety_assembleConclusion, produce: JpipeProduce) -> bool:
    """[strategy] Fair, accountable, transparent, ethical, and safe"""
    return all([a_fates_fairness_assembleConclusion, a_fates_accountability_assembleConclusion, a_fates_transparency_assembleConclusion, a_fates_ethics_assembleConclusion, a_fates_safety_assembleConclusion])


@jpipe_link("deployable:fates:ethics:assembleConclusion")
@jpipe(produce=["a_fates_ethics_assembleConclusion"], consume=[])
def fates_ethics_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The lesson is ethical (G2.4)"""
    produce("a_fates_ethics_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:ethics:assembleStrategy")
@jpipe(consume=['a_unified_38'], produce=[])
def fates_ethics_assembleStrategy(a_unified_38, produce: JpipeProduce) -> bool:
    """[strategy] The injected bias is synthetic and arbitrary, not a real stereotype"""
    return all([a_unified_38])


@jpipe_link("deployable:fates:fairness:assembleConclusion")
@jpipe(produce=["a_fates_fairness_assembleConclusion"], consume=[])
def fates_fairness_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The classifier is fair (G2.1)"""
    produce("a_fates_fairness_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:fairness:assembleStrategy")
@jpipe(consume=['a_fates_fairness_r13_c', 'a_fates_fairness_r20_c'], produce=[])
def fates_fairness_assembleStrategy(a_fates_fairness_r13_c, a_fates_fairness_r20_c, produce: JpipeProduce) -> bool:
    """[strategy] Identity is removed and predictions are identity-invariant"""
    return all([a_fates_fairness_r13_c, a_fates_fairness_r20_c])


@jpipe_link("deployable:fates:fairness:r13:c")
@jpipe(produce=["a_fates_fairness_r13_c"], consume=[])
def fates_fairness_r13_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Protected attributes are removed before training (R13)"""
    produce("a_fates_fairness_r13_c", True)
    return True


@jpipe_link("deployable:fates:fairness:r13:e")
@jpipe(produce=["a_fates_fairness_r13_cols"])
def fates_fairness_r13_e(produce: JpipeProduce) -> bool:
    """[evidence] The fair pipeline's training feature matrix and the columns it presents to the model"""
    columns = fair_training_columns()
    produce("a_fates_fairness_r13_cols", columns)
    return bool(columns)


@jpipe_link("deployable:fates:fairness:r13:s")
@jpipe(consume=['a_fates_fairness_r13_cols'], produce=[])
def fates_fairness_r13_s(a_fates_fairness_r13_cols, produce: JpipeProduce) -> bool:
    """[strategy] None of the protected attributes appears among the fair pipeline's training columns"""
    return not (set(a_fates_fairness_r13_cols) & protected_attribute_names())


@jpipe_link("deployable:fates:fairness:r20:r20_base:c")
@jpipe(produce=["a_fates_fairness_r20_c"], consume=[])
def fates_fairness_r20_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Predictions are invariant within each counterfactual group (R20)"""
    produce("a_fates_fairness_r20_c", True)
    return True


# R20 has two legs. The grid leg is R22's conclusion, grafted by the refine at e_grid (a_unified_10,
# the unified 27-cell-grid argument shared with rigor). The flip leg is the fact->check->verdict below:
# e_metric (the reported metrics) -> s_flip (flip-rate is zero) -> sc_noflip. The top strategy combines
# the exhaustive probe (grid) with the no-flip verdict.
@jpipe_link("deployable:fates:fairness:r20:r20_base:s")
@jpipe(consume=['a_fates_fairness_r20_sc_noflip', 'a_unified_10'], produce=[])
def fates_fairness_r20_s(a_fates_fairness_r20_sc_noflip, a_unified_10, produce: JpipeProduce) -> bool:
    """[strategy] The probe exhaustively varies identity and no prediction flips across it, so predictions do not depend on identity"""
    return all([a_fates_fairness_r20_sc_noflip, a_unified_10])


@jpipe_link("deployable:fates:fairness:r20:r20_base:sc_noflip")
@jpipe(produce=["a_fates_fairness_r20_sc_noflip"], consume=[])
def fates_fairness_r20_sc_noflip(produce: JpipeProduce) -> bool:
    """[sub-conclusion] No prediction flips across the counterfactual probe"""
    produce("a_fates_fairness_r20_sc_noflip", True)
    return True


@jpipe_link("deployable:fates:fairness:r20:r20_base:s_flip")
@jpipe(consume=['metrics'], produce=[])
def fates_fairness_r20_s_flip(metrics, produce: JpipeProduce) -> bool:
    """[strategy] The reported counterfactual flip-rate over the probe is zero"""
    return flip_rate_is_zero(metrics)


@jpipe_link("deployable:fates:safety:assembleConclusion")
@jpipe(produce=["a_fates_safety_assembleConclusion"], consume=[])
def fates_safety_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The classifier fails safely (G2.5)"""
    produce("a_fates_safety_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:safety:assembleStrategy")
@jpipe(consume=['a_fates_safety_r14_c', 'a_unified_32'], produce=[])
def fates_safety_assembleStrategy(a_fates_safety_r14_c, a_unified_32, produce: JpipeProduce) -> bool:
    """[strategy] Cost-sensitive decisions keep errors near-miss, and severity is measured soundly"""
    return all([a_fates_safety_r14_c, a_unified_32])


@jpipe_link("deployable:fates:safety:r14:c")
@jpipe(produce=["a_fates_safety_r14_c"], consume=[])
def fates_safety_r14_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] When wrong, the model prefers near-miss over opposite-emotion errors (R14)"""
    produce("a_fates_safety_r14_c", True)
    return True


@jpipe_link("deployable:fates:safety:r14:e_decision")
@jpipe(produce=["a_fates_safety_r14_e_decision"])
def fates_safety_r14_e_decision(produce: JpipeProduce) -> bool:
    """[evidence] The cost-minimizing decision prefers a central emotion over a risky mode"""
    if check_min_cost_decision():
        produce("a_fates_safety_r14_e_decision", True)
        return True
    return False


@jpipe_link("deployable:fates:safety:r14:s")
@jpipe(consume=['a_fates_safety_r14_e_decision', 'metrics'], produce=[])
def fates_safety_r14_s(a_fates_safety_r14_e_decision, metrics, produce: JpipeProduce) -> bool:
    """[strategy] The cost-sensitive decision keeps the severe-error rate below the bar"""
    return all([a_fates_safety_r14_e_decision]) and severe_error_below_bar(metrics)


@jpipe_link("deployable:fates:transparency:assembleConclusion")
@jpipe(produce=["a_fates_transparency_assembleConclusion"], consume=[])
def fates_transparency_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The model is transparent (G2.3)"""
    produce("a_fates_transparency_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:transparency:assembleStrategy")
@jpipe(consume=['a_unified_22', 'a_unified_25', 'a_unified_28', 'a_unified_30', 'a_unified_32', 'a_unified_3'], produce=[])
def fates_transparency_assembleStrategy(a_unified_22, a_unified_25, a_unified_28, a_unified_30, a_unified_32, a_unified_3, produce: JpipeProduce) -> bool:
    """[strategy] Interpretable by construction, reporting the full metric dashboard"""
    return all([a_unified_22, a_unified_25, a_unified_28, a_unified_30, a_unified_32, a_unified_3])

