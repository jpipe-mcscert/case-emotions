"""Deployable bindings (pedagogy) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import ensure_metrics
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:pedagogy:assembleConclusion")
@jpipe(produce=["a_pedagogy_assembleConclusion"], consume=[])
def pedagogy_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The tutorial is pedagogically clear (G5)"""
    produce("a_pedagogy_assembleConclusion", True)
    return True


@jpipe_link("deployable:pedagogy:assembleStrategy")
@jpipe(consume=['a_unified_10', 'a_unified_25', 'a_unified_27', 'a_unified_29', 'a_unified_0', 'a_unified_3', 'a_unified_42', 'a_unified_36', 'a_unified_33'], produce=[])
def pedagogy_assembleStrategy(a_unified_10, a_unified_25, a_unified_27, a_unified_29, a_unified_0, a_unified_3, a_unified_42, a_unified_36, a_unified_33, produce: JpipeProduce) -> bool:
    """[strategy] Every version reports all metrics over the same shared, biased, committed data"""
    return all([a_unified_10, a_unified_25, a_unified_27, a_unified_29, a_unified_0, a_unified_3, a_unified_42, a_unified_36, a_unified_33])

