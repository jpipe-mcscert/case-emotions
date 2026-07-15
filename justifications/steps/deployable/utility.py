"""Deployable bindings (utility) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import check_classify_tool, check_one_label, check_valid_labels
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:utility:assembleConclusion")
@jpipe(produce=["a_utility_assembleConclusion"], consume=[])
def utility_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The classifier is useful (G4)"""
    produce("a_utility_assembleConclusion", True)
    return True


@jpipe_link("deployable:utility:assembleStrategy")
@jpipe(consume=['a_unified_28', 'a_utility_r1_c', 'a_utility_r35_c'], produce=[])
def utility_assembleStrategy(a_unified_28, a_utility_r1_c, a_utility_r35_c, produce: JpipeProduce) -> bool:
    """[strategy] Accurate and well-formed predictions"""
    return all([a_unified_28, a_utility_r1_c, a_utility_r35_c])


@jpipe_link("deployable:utility:r1:r1_base:c")
@jpipe(produce=["a_utility_r1_c"], consume=[])
def utility_r1_r1_base_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Exactly one Plutchik emotion is assigned per record (R1)"""
    produce("a_utility_r1_c", True)
    return True


@jpipe_link("deployable:utility:r1:r1_base:e_one")
@jpipe(produce=["a_utility_r1_e_one"])
def utility_r1_r1_base_e_one(produce: JpipeProduce) -> bool:
    """[evidence] The classifier returns one label per input row"""
    if check_one_label():
        produce("a_utility_r1_e_one", True)
        return True
    return False


# R1's label-validity evidence is refined by R2: instead of a bare leaf, it is discharged by R2's
# conclusion (the hook sub-conclusion below), whose own strategy/evidence run check_valid_labels.
@jpipe_link("deployable:utility:r1:r1_base:s")
@jpipe(consume=['a_utility_r1_e_one', 'a_utility_r1_hook'], produce=[])
def utility_r1_r1_base_s(a_utility_r1_e_one, a_utility_r1_hook, produce: JpipeProduce) -> bool:
    """[strategy] Predictions are well-formed: one label per row, each a Plutchik primary"""
    return all([a_utility_r1_e_one, a_utility_r1_hook])


@jpipe_link("deployable:utility:r1:hook")
@jpipe(produce=["a_utility_r1_hook"], consume=[])
def utility_r1_hook(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Every predicted label is one of the eight Plutchik primaries (R2)"""
    produce("a_utility_r1_hook", True)
    return True


@jpipe_link("deployable:utility:r1:r2:s")
@jpipe(consume=['a_utility_r1_r2_e'], produce=[])
def utility_r1_r2_s(a_utility_r1_r2_e, produce: JpipeProduce) -> bool:
    """[strategy] The predicted label vocabulary is a subset of the eight primaries"""
    return all([a_utility_r1_r2_e])


@jpipe_link("deployable:utility:r1:r2:e")
@jpipe(produce=["a_utility_r1_r2_e"])
def utility_r1_r2_e(produce: JpipeProduce) -> bool:
    """[evidence] A label-vocabulary check over the predictions passes"""
    if check_valid_labels():
        produce("a_utility_r1_r2_e", True)
        return True
    return False


@jpipe_link("deployable:utility:r35:c")
@jpipe(produce=["a_utility_r35_c"], consume=[])
def utility_r35_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] A classify tool returns exactly one Plutchik label from a saved model (R35)"""
    produce("a_utility_r35_c", True)
    return True


@jpipe_link("deployable:utility:r35:e")
@jpipe(produce=["a_utility_r35_e"])
def utility_r35_e(produce: JpipeProduce) -> bool:
    """[evidence] classify() returns a single Plutchik label, including for a text-only model"""
    if check_classify_tool():
        produce("a_utility_r35_e", True)
        return True
    return False


@jpipe_link("deployable:utility:r35:s")
@jpipe(consume=['a_utility_r35_e'], produce=[])
def utility_r35_s(a_utility_r35_e, produce: JpipeProduce) -> bool:
    """[strategy] The classify facade loads a persisted model and yields one valid emotion"""
    return all([a_utility_r35_e])

