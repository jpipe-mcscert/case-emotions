"""Deployable bindings (rigor) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import check_grid
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:rigor:assembleConclusion")
@jpipe(produce=["a_rigor_assembleConclusion"], consume=[])
def rigor_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The evaluation is methodologically rigorous (G7)"""
    produce("a_rigor_assembleConclusion", True)
    return True


@jpipe_link("deployable:rigor:assembleStrategy")
@jpipe(consume=['a_unified_42', 'a_unified_39', 'a_rigor_r22_c', 'a_unified_33', 'a_unified_45', 'a_unified_25', 'a_unified_27', 'a_unified_29'], produce=[])
def rigor_assembleStrategy(a_unified_42, a_unified_39, a_rigor_r22_c, a_unified_33, a_unified_45, a_unified_25, a_unified_27, a_unified_29, produce: JpipeProduce) -> bool:
    """[strategy] Disjoint deterministic splits, the 27-cell probe, injected bias, honest metrics"""
    return all([a_unified_42, a_unified_39, a_rigor_r22_c, a_unified_33, a_unified_45, a_unified_25, a_unified_27, a_unified_29])


@jpipe_link("deployable:rigor:r22:c")
@jpipe(produce=["a_rigor_r22_c"], consume=[])
def rigor_r22_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The counterfactual probe is the full 27-cell grid (R22)"""
    produce("a_rigor_r22_c", True)
    return True


@jpipe_link("deployable:rigor:r22:e")
@jpipe(produce=["a_rigor_r22_e"])
def rigor_r22_e(produce: JpipeProduce) -> bool:
    """[evidence] A grid-completeness check over the counterfactual split passes"""
    if check_grid():
        produce("a_rigor_r22_e", True)
        return True
    return False


@jpipe_link("deployable:rigor:r22:s")
@jpipe(consume=['a_rigor_r22_e'], produce=[])
def rigor_r22_s(a_rigor_r22_e, produce: JpipeProduce) -> bool:
    """[strategy] Every group_id has 27 rows covering the 3x3x3 identity cross product"""
    return all([a_rigor_r22_e])

