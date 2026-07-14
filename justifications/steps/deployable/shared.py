"""Deployable bindings - cross-branch shared nodes + the root strategy.

`deployable = assemble(se_quality, fates, reproducible_science, utility)` is the one and only entry
point. Requirements used by more than one branch unify into single `deployable:unified_*` nodes
(R28, R27, the metrics evidence, R33, R34, R17) - bound here, once, and consumed by every branch that
needs them. Loaded together with the per-branch modules via `-l 'steps/deployable/*.py'`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # steps/ (for _common)

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_metrics_persisted, check_persist_model, check_step_comments, check_step_traceability,
    ensure_metrics, performance_meets_bar,
)

JpipeProduce = Callable[[str, Any], None]


# --- R28 legible stages (se_quality:maintainability + fates:transparency) ------------------------

@jpipe_link("deployable:unified_2")
@jpipe(produce=["a_unified_2"])
def unified_2(produce: JpipeProduce) -> bool:
    """[evidence] R28 - the entry point source carries numbered # Step N comments."""
    if check_step_comments():
        produce("a_unified_2", True)
        return True
    return False


@jpipe_link("deployable:unified_1")
@jpipe(consume=["a_unified_2"], produce=[])
def unified_1(a_unified_2: bool, produce: JpipeProduce) -> bool:
    """[strategy] R28 - each entry point marks its stages with numbered step comments."""
    return bool(a_unified_2)


@jpipe_link("deployable:unified_0")
@jpipe(produce=["a_unified_0"], consume=[])
def unified_0(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R28 - the ordered pipeline stages are legible in the source."""
    produce("a_unified_0", True)
    return True


# --- R27 per-step traceability (se_quality:traceability + fates:accountability) ------------------

@jpipe_link("deployable:unified_5")
@jpipe(produce=["a_unified_5"])
def unified_5(produce: JpipeProduce) -> bool:
    """[evidence] R27 - a run emits a log record at the start of every numbered step."""
    if check_step_traceability():
        produce("a_unified_5", True)
        return True
    return False


@jpipe_link("deployable:unified_4")
@jpipe(consume=["a_unified_5"], produce=[])
def unified_4(a_unified_5: bool, produce: JpipeProduce) -> bool:
    """[strategy] R27 - each pipeline step announces its start in the logs."""
    return bool(a_unified_5)


@jpipe_link("deployable:unified_3")
@jpipe(produce=["a_unified_3"], consume=[])
def unified_3(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R27 - each pipeline step is traceable in the logs."""
    produce("a_unified_3", True)
    return True


# --- The metrics evidence (fates fairness/transparency/safety + utility R17) ---------------------

@jpipe_link("deployable:unified_6")
@jpipe(produce=["metrics"])
def unified_6(produce: JpipeProduce) -> bool:
    """[evidence] shared - the model persists its metrics (R33/R34); feeds every metric strategy."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


# --- R33 persist model (fates:accountability + reproducibility) ----------------------------------

@jpipe_link("deployable:unified_9")
@jpipe(produce=["a_unified_9"])
def unified_9(produce: JpipeProduce) -> bool:
    """[evidence] R33 - a persisted model round-trips its predictions."""
    if check_persist_model():
        produce("a_unified_9", True)
        return True
    return False


@jpipe_link("deployable:unified_8")
@jpipe(consume=["a_unified_9"], produce=[])
def unified_8(a_unified_9: bool, produce: JpipeProduce) -> bool:
    """[strategy] R33 - a saved model reloads and reproduces its predictions without retraining."""
    return bool(a_unified_9)


@jpipe_link("deployable:unified_7")
@jpipe(produce=["a_unified_7"], consume=[])
def unified_7(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R33 - the trained model is persisted for reuse."""
    produce("a_unified_7", True)
    return True


# --- R34 persist metrics record (fates:accountability + reproducibility + provenance) ------------

@jpipe_link("deployable:unified_12")
@jpipe(produce=["a_unified_12"])
def unified_12(produce: JpipeProduce) -> bool:
    """[evidence] R34 - the metrics record round-trips as JSON."""
    if check_metrics_persisted():
        produce("a_unified_12", True)
        return True
    return False


@jpipe_link("deployable:unified_11")
@jpipe(consume=["a_unified_12"], produce=[])
def unified_11(a_unified_12: bool, produce: JpipeProduce) -> bool:
    """[strategy] R34 - the metrics JSON is written and round-trips with its version and tier."""
    return bool(a_unified_12)


@jpipe_link("deployable:unified_10")
@jpipe(produce=["a_unified_10"], consume=[])
def unified_10(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R34 - statistics are persisted as a self-describing record."""
    produce("a_unified_10", True)
    return True


# --- R17 accuracy & macro-F1 meet the bar (fates:transparency + utility) -------------------------

@jpipe_link("deployable:unified_14")
@jpipe(consume=["metrics"], produce=[])
def unified_14(metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R17 - accuracy and macro-F1 are both at least the bar (0.80)."""
    return performance_meets_bar(metrics)


@jpipe_link("deployable:unified_13")
@jpipe(produce=["a_unified_13"], consume=[])
def unified_13(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R17 - accuracy and macro-F1 meet the bar."""
    produce("a_unified_13", True)
    return True


# --- Root: deployable when every quality goal holds ---------------------------------------------

@jpipe_link("deployable:assembleStrategy")
@jpipe(consume=["a_se_quality_assembleConclusion", "a_fates_assembleConclusion",
                "a_reproducible_science_assembleConclusion", "a_utility_assembleConclusion"], produce=[])
def all_quality_goals_hold(a_se_quality_assembleConclusion: bool, a_fates_assembleConclusion: bool,
                           a_reproducible_science_assembleConclusion: bool,
                           a_utility_assembleConclusion: bool, produce: JpipeProduce) -> bool:
    """[strategy] G0 - SE quality (G1), FATES (G2), reproducible science (G3), and utility (G4) all hold."""
    return all([a_se_quality_assembleConclusion, a_fates_assembleConclusion,
                a_reproducible_science_assembleConclusion, a_utility_assembleConclusion])
