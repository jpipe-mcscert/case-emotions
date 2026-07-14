"""Deployable bindings - the SE-quality branch (GOALS.md G1): maintainability, testability,
traceability. R28 (legible stages) and R27 (traceability) are shared with FATES, so they live in
``shared.py`` (`a_unified_0`, `a_unified_3`); this branch consumes them.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # steps/ (for _common)

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import check_core_tests, check_docstrings, check_shared_implementation

JpipeProduce = Callable[[str, Any], None]


# --- Maintainability (G1.1): R29 + R28(shared) + R31 --------------------------------------------

@jpipe_link("deployable:se_quality:maintainability:r29:e")
@jpipe(produce=["a_se_quality_maintainability_r29_e"])
def se_quality_maintainability_r29_e(produce: JpipeProduce) -> bool:
    """[evidence] R29 - the thin entry points carry no ML logic (import no sklearn)."""
    if check_shared_implementation():
        produce("a_se_quality_maintainability_r29_e", True)
        return True
    return False


@jpipe_link("deployable:se_quality:maintainability:r29:s")
@jpipe(consume=["a_se_quality_maintainability_r29_e"], produce=[])
def se_quality_maintainability_r29_s(a_se_quality_maintainability_r29_e: bool,
                                     produce: JpipeProduce) -> bool:
    """[strategy] R29 - all logic lives in src/; each entry point only configures its version."""
    return bool(a_se_quality_maintainability_r29_e)


@jpipe_link("deployable:se_quality:maintainability:r29:c")
@jpipe(produce=["a_se_quality_maintainability_r29_c"], consume=[])
def se_quality_maintainability_r29_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R29 - the three versions share one implementation."""
    produce("a_se_quality_maintainability_r29_c", True)
    return True


@jpipe_link("deployable:se_quality:maintainability:r31:e")
@jpipe(produce=["a_se_quality_maintainability_r31_e"])
def se_quality_maintainability_r31_e(produce: JpipeProduce) -> bool:
    """[evidence] R31 - a docstring-coverage check over src/ passes."""
    if check_docstrings():
        produce("a_se_quality_maintainability_r31_e", True)
        return True
    return False


@jpipe_link("deployable:se_quality:maintainability:r31:s")
@jpipe(consume=["a_se_quality_maintainability_r31_e"], produce=[])
def se_quality_maintainability_r31_s(a_se_quality_maintainability_r31_e: bool,
                                     produce: JpipeProduce) -> bool:
    """[strategy] R31 - every module, class, and function under src/ carries a docstring."""
    return bool(a_se_quality_maintainability_r31_e)


@jpipe_link("deployable:se_quality:maintainability:r31:c")
@jpipe(produce=["a_se_quality_maintainability_r31_c"], consume=[])
def se_quality_maintainability_r31_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R31 - the source is self-documenting."""
    produce("a_se_quality_maintainability_r31_c", True)
    return True


@jpipe_link("deployable:se_quality:maintainability:assembleStrategy")
@jpipe(consume=["a_se_quality_maintainability_r29_c", "a_unified_0",
                "a_se_quality_maintainability_r31_c"], produce=[])
def se_quality_maintainability_assembleStrategy(a_se_quality_maintainability_r29_c: bool,
                                                a_unified_0: bool,
                                                a_se_quality_maintainability_r31_c: bool,
                                                produce: JpipeProduce) -> bool:
    """[strategy] G1.1 - one shared implementation (R29), legible (R28), self-documenting (R31)."""
    return all([a_se_quality_maintainability_r29_c, a_unified_0, a_se_quality_maintainability_r31_c])


@jpipe_link("deployable:se_quality:maintainability:assembleConclusion")
@jpipe(produce=["a_se_quality_maintainability_assembleConclusion"], consume=[])
def se_quality_maintainability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.1 - the code is maintainable and reusable."""
    produce("a_se_quality_maintainability_assembleConclusion", True)
    return True


# --- Testability (G1.2): R32 --------------------------------------------------------------------

@jpipe_link("deployable:se_quality:testability:r32:e")
@jpipe(produce=["a_se_quality_testability_r32_e"])
def se_quality_testability_r32_e(produce: JpipeProduce) -> bool:
    """[evidence] R32 - the core test modules (wheel, metrics, data) pass."""
    if check_core_tests():
        produce("a_se_quality_testability_r32_e", True)
        return True
    return False


@jpipe_link("deployable:se_quality:testability:r32:s")
@jpipe(consume=["a_se_quality_testability_r32_e"], produce=[])
def se_quality_testability_r32_s(a_se_quality_testability_r32_e: bool, produce: JpipeProduce) -> bool:
    """[strategy] R32 - wheel distance, the three metrics, and dataset loading have passing tests."""
    return bool(a_se_quality_testability_r32_e)


@jpipe_link("deployable:se_quality:testability:r32:c")
@jpipe(produce=["a_se_quality_testability_r32_c"], consume=[])
def se_quality_testability_r32_c(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R32 - the load-bearing logic is covered by tests."""
    produce("a_se_quality_testability_r32_c", True)
    return True


@jpipe_link("deployable:se_quality:testability:assembleStrategy")
@jpipe(consume=["a_se_quality_testability_r32_c"], produce=[])
def se_quality_testability_assembleStrategy(a_se_quality_testability_r32_c: bool,
                                            produce: JpipeProduce) -> bool:
    """[strategy] G1.2 - the load-bearing logic is covered by automated tests."""
    return bool(a_se_quality_testability_r32_c)


@jpipe_link("deployable:se_quality:testability:assembleConclusion")
@jpipe(produce=["a_se_quality_testability_assembleConclusion"], consume=[])
def se_quality_testability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.2 - the load-bearing logic is testable."""
    produce("a_se_quality_testability_assembleConclusion", True)
    return True


# --- Traceability (G1.3): R27 is shared -> consumes a_unified_3 ----------------------------------

@jpipe_link("deployable:se_quality:traceability:assembleStrategy")
@jpipe(consume=["a_unified_3"], produce=[])
def se_quality_traceability_assembleStrategy(a_unified_3: bool, produce: JpipeProduce) -> bool:
    """[strategy] G1.3 - each pipeline step announces its start in the logs (R27)."""
    return bool(a_unified_3)


@jpipe_link("deployable:se_quality:traceability:assembleConclusion")
@jpipe(produce=["a_se_quality_traceability_assembleConclusion"], consume=[])
def se_quality_traceability_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.3 - a run is traceable and analyzable."""
    produce("a_se_quality_traceability_assembleConclusion", True)
    return True


# --- SE quality root (G1) -----------------------------------------------------------------------

@jpipe_link("deployable:se_quality:assembleStrategy")
@jpipe(consume=["a_se_quality_maintainability_assembleConclusion",
                "a_se_quality_testability_assembleConclusion",
                "a_se_quality_traceability_assembleConclusion"], produce=[])
def se_quality_assembleStrategy(a_se_quality_maintainability_assembleConclusion: bool,
                                a_se_quality_testability_assembleConclusion: bool,
                                a_se_quality_traceability_assembleConclusion: bool,
                                produce: JpipeProduce) -> bool:
    """[strategy] G1 - maintainable (G1.1), testable (G1.2), and traceable (G1.3)."""
    return all([a_se_quality_maintainability_assembleConclusion,
                a_se_quality_testability_assembleConclusion,
                a_se_quality_traceability_assembleConclusion])


@jpipe_link("deployable:se_quality:assembleConclusion")
@jpipe(produce=["a_se_quality_assembleConclusion"], consume=[])
def se_quality_assembleConclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1 - the software-engineering quality holds."""
    produce("a_se_quality_assembleConclusion", True)
    return True
