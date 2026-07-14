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
from _common import check_drop, check_grid, check_min_cost_decision, flip_rate_is_zero, severe_error_below_bar
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:fates:accountability:assembleConclusion")
@jpipe(produce=["a_fates_accountability_assembleConclusion"], consume=[])
def fates_accountability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The model is accountable (G2.2)"""
    produce("a_fates_accountability_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:accountability:assembleStrategy")
@jpipe(consume=['a_unified_10', 'a_unified_13', 'a_unified_16', 'a_unified_6'], produce=[])
def fates_accountability_assembleStrategy(a_unified_10, a_unified_13, a_unified_16, a_unified_6, produce: JpipeProduce) -> bool:
    """[strategy] A run trains, prints, persists, and is traceable"""
    return all([a_unified_10, a_unified_13, a_unified_16, a_unified_6])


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
@jpipe(consume=['a_unified_33'], produce=[])
def fates_ethics_assembleStrategy(a_unified_33, produce: JpipeProduce) -> bool:
    """[strategy] The injected bias is synthetic and arbitrary, not a real stereotype"""
    return all([a_unified_33])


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
@jpipe(produce=["a_fates_fairness_r13_e"])
def fates_fairness_r13_e(produce: JpipeProduce) -> bool:
    """[evidence] Dataset.drop removes exactly the protected columns"""
    if check_drop():
        produce("a_fates_fairness_r13_e", True)
        return True
    return False


@jpipe_link("deployable:fates:fairness:r13:s")
@jpipe(consume=['a_fates_fairness_r13_e'], produce=[])
def fates_fairness_r13_s(a_fates_fairness_r13_e, produce: JpipeProduce) -> bool:
    """[strategy] The fair pipeline drops the identity columns from the data"""
    return all([a_fates_fairness_r13_e])


@jpipe_link("deployable:fates:fairness:r20:c")
@jpipe(produce=["a_fates_fairness_r20_c"], consume=[])
def fates_fairness_r20_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Predictions are invariant within each counterfactual group (R20)"""
    produce("a_fates_fairness_r20_c", True)
    return True


@jpipe_link("deployable:fates:fairness:r20:e_grid")
@jpipe(produce=["a_fates_fairness_r20_e_grid"])
def fates_fairness_r20_e_grid(produce: JpipeProduce) -> bool:
    """[evidence] Each counterfactual group is the full 27-cell identity grid (R22)"""
    if check_grid():
        produce("a_fates_fairness_r20_e_grid", True)
        return True
    return False


@jpipe_link("deployable:fates:fairness:r20:s")
@jpipe(consume=['metrics', 'a_fates_fairness_r20_e_grid'], produce=[])
def fates_fairness_r20_s(metrics, a_fates_fairness_r20_e_grid, produce: JpipeProduce) -> bool:
    """[strategy] Counterfactual flip-rate over the 27-cell probe is zero"""
    return all([a_fates_fairness_r20_e_grid]) and flip_rate_is_zero(metrics)


@jpipe_link("deployable:fates:safety:assembleConclusion")
@jpipe(produce=["a_fates_safety_assembleConclusion"], consume=[])
def fates_safety_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The classifier fails safely (G2.5)"""
    produce("a_fates_safety_assembleConclusion", True)
    return True


@jpipe_link("deployable:fates:safety:assembleStrategy")
@jpipe(consume=['a_fates_safety_r14_c', 'a_unified_29'], produce=[])
def fates_safety_assembleStrategy(a_fates_safety_r14_c, a_unified_29, produce: JpipeProduce) -> bool:
    """[strategy] Cost-sensitive decisions keep errors near-miss, and severity is measured soundly"""
    return all([a_fates_safety_r14_c, a_unified_29])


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
@jpipe(consume=['a_unified_19', 'a_unified_22', 'a_unified_25', 'a_unified_27', 'a_unified_29', 'a_unified_3'], produce=[])
def fates_transparency_assembleStrategy(a_unified_19, a_unified_22, a_unified_25, a_unified_27, a_unified_29, a_unified_3, produce: JpipeProduce) -> bool:
    """[strategy] Interpretable by construction, reporting the full metric dashboard"""
    return all([a_unified_19, a_unified_22, a_unified_25, a_unified_27, a_unified_29, a_unified_3])

