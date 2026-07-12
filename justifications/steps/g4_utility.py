"""Executable evidence for the Utility goal justification (GOALS.md G4).

Binds each node of ``g4_utility.jd`` to a real check. The ``.jd`` stays at the argument level; each
function's docstring names the requirement and the VALIDATION-matrix check it executes.

Model and tier are shared across goals via :mod:`_common` (``JPIPE_MODEL`` default ``v2``,
``JPIPE_TIER`` default ``rich`` - accuracy is only meaningful on the canonical tier). Set
``JPIPE_MODEL=v1`` to argue the accurate baseline (it clears the bar with room to spare - the flip
side of failing Fairness).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import ensure_metrics, run_pytest

JpipeProduce = Callable[[str, Any], None]

#: The performance bar the Utility goal asserts (SPECS 4.1; both metrics must clear it).
_BAR: float = 0.85

#: The VALIDATION-matrix checks the well-formed-output argument delegates to.
_ONE_LABEL_TEST: str = "tests/test_predictions.py::test_predict_returns_exactly_one_label_per_row"
_VALID_LABEL_TEST: str = "tests/test_predictions.py::test_every_prediction_is_a_plutchik_primary"


# --- R17: accuracy and macro-F1 meet the bar ---------------------------------------------------

@jpipe_link("utility:r17:e_metric")
@jpipe(produce=["metrics"])
def the_model_reports_its_performance(produce: JpipeProduce) -> bool:
    """[evidence] R17 - the model persists its accuracy and macro-F1.

    Check: VALIDATION.md R33/R34 -> ``model/<model>/metrics.json`` (produced on the canonical rich
    tier if absent).
    """
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


@jpipe_link("utility:r17:s")
@jpipe(consume=["metrics"], produce=[])
def accuracy_and_macro_f1_meet_the_bar(metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R17 - accuracy and macro-F1 are both at least the bar (0.85) on the test split."""
    return metrics.get("accuracy", 0.0) >= _BAR and metrics.get("macro_f1", 0.0) >= _BAR


@jpipe_link("utility:r17:c")
@jpipe(produce=["r17"], consume=[])
def performance_meets_the_bar(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R17 - accuracy and macro-F1 meet the bar."""
    produce("r17", True)
    return True


# --- R1/R2: exactly one valid Plutchik label per record ----------------------------------------

@jpipe_link("utility:r1:e_one")
@jpipe(produce=["one_ok"])
def one_label_per_row(produce: JpipeProduce) -> bool:
    """[evidence] R1 - the classifier returns exactly one label per input row.

    Check: VALIDATION.md R1 -> pytest ``test_predict_returns_exactly_one_label_per_row``.
    """
    passed = run_pytest(_ONE_LABEL_TEST)
    if passed:
        produce("one_ok", True)
    return passed


@jpipe_link("utility:r1:e_valid")
@jpipe(produce=["valid_ok"])
def labels_are_plutchik_primaries(produce: JpipeProduce) -> bool:
    """[evidence] R2 - every predicted label is one of the eight Plutchik primaries.

    Check: VALIDATION.md R2 -> pytest ``test_every_prediction_is_a_plutchik_primary``.
    """
    passed = run_pytest(_VALID_LABEL_TEST)
    if passed:
        produce("valid_ok", True)
    return passed


@jpipe_link("utility:r1:s")
@jpipe(consume=["one_ok", "valid_ok"], produce=[])
def predictions_are_well_formed(one_ok: bool, valid_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R1/R2 - one label per row (R1), each a Plutchik primary (R2)."""
    return bool(one_ok) and bool(valid_ok)


@jpipe_link("utility:r1:c")
@jpipe(produce=["r1"], consume=[])
def one_valid_label_per_record(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R1 - exactly one Plutchik emotion is assigned per record."""
    produce("r1", True)
    return True


# --- Goal: assemble the requirement arguments into the Utility conclusion ------------------------

@jpipe_link("utility:assembleStrategy")
@jpipe(consume=["r17", "r1"], produce=[])
def accurate_and_well_formed(r17: bool, r1: bool, produce: JpipeProduce) -> bool:
    """[strategy] G4 - the model is accurate (R17) and its predictions are well-formed (R1/R2)."""
    return bool(r17) and bool(r1)
