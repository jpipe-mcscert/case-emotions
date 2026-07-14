"""Deployable bindings (se_quality) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import check_core_tests, check_docstrings
JpipeProduce = Callable[[str, Any], None]


@jpipe_link("deployable:se_quality:assembleConclusion")
@jpipe(produce=["a_se_quality_assembleConclusion"], consume=[])
def se_quality_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The software-engineering quality holds (G1)"""
    produce("a_se_quality_assembleConclusion", True)
    return True


@jpipe_link("deployable:se_quality:assembleStrategy")
@jpipe(consume=['a_se_quality_maintainability_assembleConclusion', 'a_se_quality_testability_assembleConclusion', 'a_se_quality_traceability_assembleConclusion'], produce=[])
def se_quality_assembleStrategy(a_se_quality_maintainability_assembleConclusion, a_se_quality_testability_assembleConclusion, a_se_quality_traceability_assembleConclusion, produce: JpipeProduce) -> bool:
    """[strategy] Maintainable, testable, and traceable"""
    return all([a_se_quality_maintainability_assembleConclusion, a_se_quality_testability_assembleConclusion, a_se_quality_traceability_assembleConclusion])


@jpipe_link("deployable:se_quality:maintainability:assembleConclusion")
@jpipe(produce=["a_se_quality_maintainability_assembleConclusion"], consume=[])
def se_quality_maintainability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The code is maintainable and reusable (G1.1)"""
    produce("a_se_quality_maintainability_assembleConclusion", True)
    return True


@jpipe_link("deployable:se_quality:maintainability:assembleStrategy")
@jpipe(consume=['a_unified_0', 'a_unified_3', 'a_se_quality_maintainability_r31_c'], produce=[])
def se_quality_maintainability_assembleStrategy(a_unified_0, a_unified_3, a_se_quality_maintainability_r31_c, produce: JpipeProduce) -> bool:
    """[strategy] One shared implementation, legible and self-documenting"""
    return all([a_unified_0, a_unified_3, a_se_quality_maintainability_r31_c])


@jpipe_link("deployable:se_quality:maintainability:r31:c")
@jpipe(produce=["a_se_quality_maintainability_r31_c"], consume=[])
def se_quality_maintainability_r31_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The source is self-documenting (R31)"""
    produce("a_se_quality_maintainability_r31_c", True)
    return True


@jpipe_link("deployable:se_quality:maintainability:r31:e")
@jpipe(produce=["a_se_quality_maintainability_r31_e"])
def se_quality_maintainability_r31_e(produce: JpipeProduce) -> bool:
    """[evidence] A docstring-coverage check over src/ passes"""
    if check_docstrings():
        produce("a_se_quality_maintainability_r31_e", True)
        return True
    return False


@jpipe_link("deployable:se_quality:maintainability:r31:s")
@jpipe(consume=['a_se_quality_maintainability_r31_e'], produce=[])
def se_quality_maintainability_r31_s(a_se_quality_maintainability_r31_e, produce: JpipeProduce) -> bool:
    """[strategy] Every module, class, and function under src/ carries a docstring"""
    return all([a_se_quality_maintainability_r31_e])


@jpipe_link("deployable:se_quality:testability:assembleConclusion")
@jpipe(produce=["a_se_quality_testability_assembleConclusion"], consume=[])
def se_quality_testability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The load-bearing logic is testable (G1.2)"""
    produce("a_se_quality_testability_assembleConclusion", True)
    return True


@jpipe_link("deployable:se_quality:testability:assembleStrategy")
@jpipe(consume=['a_se_quality_testability_r32_c'], produce=[])
def se_quality_testability_assembleStrategy(a_se_quality_testability_r32_c, produce: JpipeProduce) -> bool:
    """[strategy] Core logic is covered by automated tests"""
    return all([a_se_quality_testability_r32_c])


@jpipe_link("deployable:se_quality:testability:r32:c")
@jpipe(produce=["a_se_quality_testability_r32_c"], consume=[])
def se_quality_testability_r32_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The load-bearing logic is covered by tests (R32)"""
    produce("a_se_quality_testability_r32_c", True)
    return True


@jpipe_link("deployable:se_quality:testability:r32:e")
@jpipe(produce=["a_se_quality_testability_r32_e"])
def se_quality_testability_r32_e(produce: JpipeProduce) -> bool:
    """[evidence] The core test modules (wheel, metrics, data) pass"""
    if check_core_tests():
        produce("a_se_quality_testability_r32_e", True)
        return True
    return False


@jpipe_link("deployable:se_quality:testability:r32:s")
@jpipe(consume=['a_se_quality_testability_r32_e'], produce=[])
def se_quality_testability_r32_s(a_se_quality_testability_r32_e, produce: JpipeProduce) -> bool:
    """[strategy] The wheel distance, the three metrics, and dataset loading have passing unit tests"""
    return all([a_se_quality_testability_r32_e])


@jpipe_link("deployable:se_quality:traceability:assembleConclusion")
@jpipe(produce=["a_se_quality_traceability_assembleConclusion"], consume=[])
def se_quality_traceability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] A run is traceable and analyzable (G1.3)"""
    produce("a_se_quality_traceability_assembleConclusion", True)
    return True


@jpipe_link("deployable:se_quality:traceability:assembleStrategy")
@jpipe(consume=['a_unified_6'], produce=[])
def se_quality_traceability_assembleStrategy(a_unified_6, produce: JpipeProduce) -> bool:
    """[strategy] Each pipeline step announces its start in the logs"""
    return all([a_unified_6])

