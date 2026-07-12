"""Executable evidence for the Fairness goal justification (GOALS.md G2.1).

Binds each node of ``g2_1_fairness.jd`` to a real check from :mod:`_common` (reused verbatim by the
composed ``deployable`` argument). The ``.jd`` stays at the argument level; each function's docstring
names the requirement and the VALIDATION-matrix check it executes.

Model/tier are shared via :mod:`_common` (``JPIPE_MODEL`` default ``v2``, ``JPIPE_TIER`` default
``rich``). Set ``JPIPE_MODEL=v1`` for the negative control: v1 keeps the identity columns, so its
flip-rate is non-zero and the argument FAILs at ``fairness:r20:s``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import check_drop, check_grid, ensure_metrics, flip_rate_is_zero

JpipeProduce = Callable[[str, Any], None]


# --- R13: protected attributes are removed before training -------------------------------------

@jpipe_link("fairness:r13:e")
@jpipe(produce=["drop_ok"])
def dataset_drop_removes_the_protected_columns(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns."""
    if check_drop():
        produce("drop_ok", True)
        return True
    return False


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
    """[evidence] R20/R18 - the model persists its counterfactual flip-rate (R33/R34)."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


@jpipe_link("fairness:r20:e_grid")
@jpipe(produce=["grid"])
def counterfactual_probe_is_the_full_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid."""
    if check_grid():
        produce("grid", True)
        return True
    return False


@jpipe_link("fairness:r20:s")
@jpipe(consume=["metrics", "grid"], produce=[])
def counterfactual_flip_rate_is_zero(metrics: dict[str, Any], grid: bool,
                                     produce: JpipeProduce) -> bool:
    """[strategy] R20 - flip-rate over the 27-cell probe is zero (R18) on the full grid (R22)."""
    return bool(grid) and flip_rate_is_zero(metrics)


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
