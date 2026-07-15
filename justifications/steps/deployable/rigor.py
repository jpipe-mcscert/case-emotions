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
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:rigor:assembleConclusion")
@jpipe(produce=["a_rigor_assembleConclusion"], consume=[])
def rigor_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The evaluation is methodologically rigorous (G7)"""
    produce("a_rigor_assembleConclusion", True)
    return True


# R22's argument is now the shared unified_10/11/12 sub-tree (bound in shared.py) - `refine` unified
# rigor's own R22 claim with the copy grafted under fairness. Rigor consumes R22's conclusion here as
# a_unified_10 instead of a branch-local a_rigor_r22_c.
@jpipe_link("deployable:rigor:assembleStrategy")
@jpipe(consume=['a_unified_45', 'a_unified_42', 'a_unified_10', 'a_unified_36', 'a_unified_48', 'a_unified_28', 'a_unified_30', 'a_unified_32'], produce=[])
def rigor_assembleStrategy(a_unified_45, a_unified_42, a_unified_10, a_unified_36, a_unified_48, a_unified_28, a_unified_30, a_unified_32, produce: JpipeProduce) -> bool:
    """[strategy] Disjoint deterministic splits, the 27-cell probe, injected bias, honest metrics"""
    return all([a_unified_45, a_unified_42, a_unified_10, a_unified_36, a_unified_48, a_unified_28, a_unified_30, a_unified_32])

