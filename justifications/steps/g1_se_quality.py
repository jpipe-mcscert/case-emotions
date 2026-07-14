"""Executable evidence for the Software-engineering-quality goal (GOALS.md G1) - ``g1_se_quality.jd``.

``se_quality = assemble(maintainability, testability, traceability)``. Every check comes from
:mod:`_common`. G1 is version-independent (code quality), so it passes for any ``JPIPE_MODEL`` and needs
no model training - the evidence is pytest nodes and static source checks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_core_tests, check_docstrings, check_shared_implementation, check_step_comments,
    check_step_traceability,
)

JpipeProduce = Callable[[str, Any], None]


# --- Maintainability (G1.1): shared impl (R29), legible stages (R28), self-documenting (R31) ------

@jpipe_link("se_quality:maintainability:r29:e")
@jpipe(produce=["m_r29"])
def m_shared_impl(produce: JpipeProduce) -> bool:
    """[evidence] R29 - the thin entry points carry no ML logic (import no sklearn)."""
    if check_shared_implementation():
        produce("m_r29", True)
        return True
    return False


@jpipe_link("se_quality:maintainability:r29:s")
@jpipe(consume=["m_r29"], produce=[])
def m_one_implementation(m_r29: bool, produce: JpipeProduce) -> bool:
    """[strategy] R29 - all logic lives in src/; each entry point only configures its version."""
    return bool(m_r29)


@jpipe_link("se_quality:maintainability:r29:c")
@jpipe(produce=["mc_r29"], consume=[])
def m_r29_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R29 - the three versions share one implementation."""
    produce("mc_r29", True)
    return True


@jpipe_link("se_quality:maintainability:r28:e")
@jpipe(produce=["m_r28"])
def m_step_comments(produce: JpipeProduce) -> bool:
    """[evidence] R28 - the entry point source carries numbered # Step N comments."""
    if check_step_comments():
        produce("m_r28", True)
        return True
    return False


@jpipe_link("se_quality:maintainability:r28:s")
@jpipe(consume=["m_r28"], produce=[])
def m_stages_legible(m_r28: bool, produce: JpipeProduce) -> bool:
    """[strategy] R28 - each entry point marks its stages with numbered step comments."""
    return bool(m_r28)


@jpipe_link("se_quality:maintainability:r28:c")
@jpipe(produce=["mc_r28"], consume=[])
def m_r28_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R28 - the ordered pipeline stages are legible in the source."""
    produce("mc_r28", True)
    return True


@jpipe_link("se_quality:maintainability:r31:e")
@jpipe(produce=["m_r31"])
def m_docstrings(produce: JpipeProduce) -> bool:
    """[evidence] R31 - a docstring-coverage check over src/ passes."""
    if check_docstrings():
        produce("m_r31", True)
        return True
    return False


@jpipe_link("se_quality:maintainability:r31:s")
@jpipe(consume=["m_r31"], produce=[])
def m_self_documenting(m_r31: bool, produce: JpipeProduce) -> bool:
    """[strategy] R31 - every module, class, and function under src/ carries a docstring."""
    return bool(m_r31)


@jpipe_link("se_quality:maintainability:r31:c")
@jpipe(produce=["mc_r31"], consume=[])
def m_r31_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R31 - the source is self-documenting."""
    produce("mc_r31", True)
    return True


@jpipe_link("se_quality:maintainability:assembleStrategy")
@jpipe(consume=["mc_r29", "mc_r28", "mc_r31"], produce=[])
def is_maintainable(mc_r29: bool, mc_r28: bool, mc_r31: bool, produce: JpipeProduce) -> bool:
    """[strategy] G1.1 - one shared implementation (R29), legible (R28), self-documenting (R31)."""
    return bool(mc_r29) and bool(mc_r28) and bool(mc_r31)


@jpipe_link("se_quality:maintainability:assembleConclusion")
@jpipe(produce=["maintainability"], consume=[])
def code_is_maintainable(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.1 - the code is maintainable and reusable."""
    produce("maintainability", True)
    return True


# --- Testability (G1.2): core logic under tests (R32) --------------------------------------------

@jpipe_link("se_quality:testability:r32:e")
@jpipe(produce=["te_r32"])
def te_core_tests(produce: JpipeProduce) -> bool:
    """[evidence] R32 - the core test modules (wheel, metrics, data) pass."""
    if check_core_tests():
        produce("te_r32", True)
        return True
    return False


@jpipe_link("se_quality:testability:r32:s")
@jpipe(consume=["te_r32"], produce=[])
def te_logic_tested(te_r32: bool, produce: JpipeProduce) -> bool:
    """[strategy] R32 - wheel distance, the three metrics, and dataset loading have passing tests."""
    return bool(te_r32)


@jpipe_link("se_quality:testability:r32:c")
@jpipe(produce=["tec_r32"], consume=[])
def te_r32_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R32 - the load-bearing logic is covered by tests."""
    produce("tec_r32", True)
    return True


@jpipe_link("se_quality:testability:assembleStrategy")
@jpipe(consume=["tec_r32"], produce=[])
def is_testable(tec_r32: bool, produce: JpipeProduce) -> bool:
    """[strategy] G1.2 - the load-bearing logic is covered by automated tests."""
    return bool(tec_r32)


@jpipe_link("se_quality:testability:assembleConclusion")
@jpipe(produce=["testability"], consume=[])
def logic_is_testable(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.2 - the load-bearing logic is testable."""
    produce("testability", True)
    return True


# --- Traceability (G1.3): per-step logs (R27) ----------------------------------------------------

@jpipe_link("se_quality:traceability:r27:e")
@jpipe(produce=["tr_r27"])
def tr_step_logs(produce: JpipeProduce) -> bool:
    """[evidence] R27 - a run emits a log record at the start of every numbered step."""
    if check_step_traceability():
        produce("tr_r27", True)
        return True
    return False


@jpipe_link("se_quality:traceability:r27:s")
@jpipe(consume=["tr_r27"], produce=[])
def tr_run_traceable(tr_r27: bool, produce: JpipeProduce) -> bool:
    """[strategy] R27 - each pipeline step announces its start in the logs."""
    return bool(tr_r27)


@jpipe_link("se_quality:traceability:r27:c")
@jpipe(produce=["trc_r27"], consume=[])
def tr_r27_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R27 - each pipeline step is traceable in the logs."""
    produce("trc_r27", True)
    return True


@jpipe_link("se_quality:traceability:assembleStrategy")
@jpipe(consume=["trc_r27"], produce=[])
def is_traceable(trc_r27: bool, produce: JpipeProduce) -> bool:
    """[strategy] G1.3 - each pipeline step announces its start in the logs."""
    return bool(trc_r27)


@jpipe_link("se_quality:traceability:assembleConclusion")
@jpipe(produce=["traceability"], consume=[])
def run_is_traceable(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G1.3 - a run is traceable and analyzable."""
    produce("traceability", True)
    return True


# --- Root: SE quality holds when its three sub-goals hold ---------------------------------------

@jpipe_link("se_quality:assembleStrategy")
@jpipe(consume=["maintainability", "testability", "traceability"], produce=[])
def se_quality_holds(maintainability: bool, testability: bool, traceability: bool,
                     produce: JpipeProduce) -> bool:
    """[strategy] G1 - maintainable (G1.1), testable (G1.2), and traceable (G1.3)."""
    return all([maintainability, testability, traceability])
