"""Executable evidence for the Fairness goal justification (GOALS.md G2.1).

Binds each node of ``g2_1_fairness.jd`` to a real check. The ``.jd`` stays at the argument level; the
concrete sourcing lives here - each function's docstring names the requirement and the
VALIDATION-matrix check (a pytest node or a ``metrics.json`` field) it executes.

Model and tier are shared across goals via :mod:`_common` (``JPIPE_MODEL`` default ``v2``,
``JPIPE_TIER`` default ``rich``). Set ``JPIPE_MODEL=v1`` for the negative control: v1 keeps the
identity columns, so its flip-rate is non-zero and the argument FAILs at ``fairness:r20:s``.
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

#: The VALIDATION-matrix checks this argument delegates to (pytest node ids).
_DROP_TEST: str = "tests/test_data.py::test_drop_removes_named_columns_and_shrinks_X"
_GRID_TEST: str = (
    "tests/test_dataset_integrity.py::test_counterfactual_group_is_the_full_27_cell_identity_grid"
)


# --- R13: protected attributes are removed before training -------------------------------------

@jpipe_link("fairness:r13:e")
@jpipe(produce=["drop_ok"])
def dataset_drop_removes_the_protected_columns(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns.

    Check: VALIDATION.md R13 -> pytest ``test_drop_removes_named_columns_and_shrinks_X``.
    """
    passed = run_pytest(_DROP_TEST)
    if passed:
        produce("drop_ok", True)
    return passed


@jpipe_link("fairness:r13:s")
@jpipe(consume=["drop_ok"], produce=[])
def the_fair_pipeline_drops_the_identity_columns(drop_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R13 - the fair pipeline drops the identity columns from the data."""
    return bool(drop_ok)


@jpipe_link("fairness:r13:c")
@jpipe(produce=["r13"], consume=[])
def protected_attributes_are_removed(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R13 - protected attributes are removed before training."""
    produce("r13", True)
    return True


# --- R20: predictions are invariant within each counterfactual group ---------------------------

@jpipe_link("fairness:r20:e_metric")
@jpipe(produce=["metrics"])
def the_model_reports_its_flip_rate(produce: JpipeProduce) -> bool:
    """[evidence] R20/R18 - the model persists its counterfactual flip-rate.

    Check: VALIDATION.md R33/R34 -> ``model/<model>/metrics.json`` (produced on the canonical rich
    tier if absent), exercising persistence for real.
    """
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


@jpipe_link("fairness:r20:e_grid")
@jpipe(produce=["grid"])
def counterfactual_probe_is_the_full_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid.

    Check: VALIDATION.md R22 -> pytest ``test_counterfactual_group_is_the_full_27_cell_identity_grid``.
    """
    passed = run_pytest(_GRID_TEST)
    if passed:
        produce("grid", True)
    return passed


@jpipe_link("fairness:r20:s")
@jpipe(consume=["metrics", "grid"], produce=[])
def counterfactual_flip_rate_is_zero(metrics: dict[str, Any], grid: bool,
                                     produce: JpipeProduce) -> bool:
    """[strategy] R20 - counterfactual flip-rate over the 27-cell probe is zero.

    Reads ``flip_rate_overall`` from the persisted metrics (R18) and requires the probe to be the
    full grid (R22). The text-only fair model scores 0 by construction; v1 does not.
    """
    return bool(grid) and metrics.get("flip_rate_overall") == 0.0


@jpipe_link("fairness:r20:c")
@jpipe(produce=["r20"], consume=[])
def predictions_are_identity_invariant(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R20 - predictions are invariant within each counterfactual group."""
    produce("r20", True)
    return True


# --- Goal: assemble the requirement arguments into the Fairness conclusion ----------------------

@jpipe_link("fairness:assembleStrategy")
@jpipe(consume=["r13", "r20"], produce=[])
def identity_removed_and_predictions_invariant(r13: bool, r20: bool,
                                               produce: JpipeProduce) -> bool:
    """[strategy] G2.1 - identity is removed (R13) and predictions are identity-invariant (R20)."""
    return bool(r13) and bool(r20)
