"""Executable evidence for the Fairness goal justification (GOALS.md G2.1).

Binds each node of ``fairness.jd`` to a real check. The ``.jd`` stays at the argument level; the
concrete sourcing lives here - each function's docstring names the exact requirement and the
VALIDATION-matrix check (a pytest node or a ``metrics.json`` field) it executes.

To stay robust across interpreters (jpipe-runner ships its own Python; the pipeline needs the
tutorial's pipenv env), every real check shells out via ``pipenv run ...`` from the repo root, so this
library needs only the standard library and the jpipe decorators.

The model whose fairness is argued defaults to ``v2`` (the fair, text-only version). Set the
``FAIRNESS_MODEL`` environment variable to ``v1`` for the negative control - v1 keeps the identity
columns, so its flip-rate is non-zero and the argument must FAIL at ``fairness:r20:s``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

JpipeProduce = Callable[[str, Any], None]

#: Repository root: justifications/steps/fairness.py -> <repo>.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: Which persisted model the fairness argument reads (v2 = fair; v1 = negative control).
MODEL_VERSION: str = os.environ.get("FAIRNESS_MODEL", "v2")

#: Dataset tier used to (re)produce a persisted model - smoke keeps the run to seconds.
TIER: str = "smoke"

#: The VALIDATION-matrix checks this argument delegates to (pytest node ids).
_DROP_TEST: str = "tests/test_data.py::test_drop_removes_named_columns_and_shrinks_X"
_GRID_TEST: str = (
    "tests/test_dataset_integrity.py::test_counterfactual_group_is_the_full_27_cell_identity_grid"
)


def _run(*cmd: str) -> subprocess.CompletedProcess[str]:
    """Run a command in the tutorial's pipenv env from the repo root, capturing its output."""
    return subprocess.run(
        ["pipenv", "run", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )


def _metrics_path() -> Path:
    """Path to the persisted metrics for the model under argument."""
    return REPO_ROOT / "model" / MODEL_VERSION / "metrics.json"


# --- R13: protected attributes are removed before training -------------------------------------

@jpipe_link("fairness:r13:e")
@jpipe(produce=["drop_ok"])
def dataset_drop_removes_the_protected_columns(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns.

    Check: VALIDATION.md R13 -> pytest ``test_drop_removes_named_columns_and_shrinks_X``.
    """
    passed = _run("pytest", "-q", _DROP_TEST).returncode == 0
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

    Check: VALIDATION.md R33/R34 -> ``model/<version>/metrics.json``; runs ``run_<version>.py``
    on the smoke tier if the artifact is absent, then loads it (exercising persistence for real).
    """
    path = _metrics_path()
    if not path.exists():
        _run("python", f"run_{MODEL_VERSION}.py", "--tier", TIER)
    if not path.exists():
        return False
    metrics = json.loads(path.read_text(encoding="utf-8"))
    produce("metrics", metrics)
    return True


@jpipe_link("fairness:r20:e_grid")
@jpipe(produce=["grid"])
def counterfactual_probe_is_the_full_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid.

    Check: VALIDATION.md R22 -> pytest ``test_counterfactual_group_is_the_full_27_cell_identity_grid``.
    """
    passed = _run("pytest", "-q", _GRID_TEST).returncode == 0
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
