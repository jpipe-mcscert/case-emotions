"""Executable evidence for the Safety goal justification (GOALS.md G2.5).

Binds each node of ``g2_5_safety.jd`` to a real check from :mod:`_common`. Each function's docstring
names the requirement and the VALIDATION-matrix check it executes.

Safety is the *cost-sensitive* model's property, so run it against v3:
``JPIPE_MODEL=v3 pipenv run jpipe-runner --library steps/g2_5_safety.py --diagram safety
models/g2_5_safety.json``. v3 clears the severe-error bar (0.030 <= 0.04); the cost-neutral v2 (0.051)
does not, so the argument FAILs at ``safety:r14:s``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    check_distance_metric, check_min_cost_decision, check_wheel_distance,
    ensure_metrics, severe_error_below_bar,
)

JpipeProduce = Callable[[str, Any], None]


# --- R14: when wrong, prefer near-miss over opposite-emotion errors -----------------------------

@jpipe_link("safety:r14:e_decision")
@jpipe(produce=["decision_ok"])
def cost_minimizing_decision_prefers_a_near_miss(produce: JpipeProduce) -> bool:
    """[evidence] R14 - the cost-minimizing decision prefers a central emotion over a risky mode."""
    if check_min_cost_decision():
        produce("decision_ok", True)
        return True
    return False


@jpipe_link("safety:r14:e_severe")
@jpipe(produce=["metrics"])
def the_model_reports_its_severe_error_rate(produce: JpipeProduce) -> bool:
    """[evidence] R19 - the model persists its severe-error rate (R33/R34)."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


@jpipe_link("safety:r14:s")
@jpipe(consume=["decision_ok", "metrics"], produce=[])
def severe_error_rate_is_below_the_bar(decision_ok: bool, metrics: dict[str, Any],
                                       produce: JpipeProduce) -> bool:
    """[strategy] R14 - the cost-sensitive decision keeps the severe-error rate below the bar (0.04)."""
    return bool(decision_ok) and severe_error_below_bar(metrics)


@jpipe_link("safety:r14:c")
@jpipe(produce=["r14"], consume=[])
def model_prefers_near_miss(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R14 - when wrong, the model prefers near-miss over opposite-emotion errors."""
    produce("r14", True)
    return True


# --- R19/R15: severity is measured soundly on the wheel ----------------------------------------

@jpipe_link("safety:r19:e_dist")
@jpipe(produce=["dist_ok"])
def emotion_distance_is_computed_correctly(produce: JpipeProduce) -> bool:
    """[evidence] R19 - mean distance and severe-error rate are computed from wheel distances."""
    if check_distance_metric():
        produce("dist_ok", True)
        return True
    return False


@jpipe_link("safety:r19:e_wheel")
@jpipe(produce=["wheel_ok"])
def severity_is_the_wheel_distance(produce: JpipeProduce) -> bool:
    """[evidence] R15 - error severity is the Plutchik wheel distance (opposites are distance 4)."""
    if check_wheel_distance():
        produce("wheel_ok", True)
        return True
    return False


@jpipe_link("safety:r19:s")
@jpipe(consume=["dist_ok", "wheel_ok"], produce=[])
def severity_is_measured_on_the_wheel(dist_ok: bool, wheel_ok: bool, produce: JpipeProduce) -> bool:
    """[strategy] R19 - mean distance and severe-error rate are computed from wheel distances (R15)."""
    return bool(dist_ok) and bool(wheel_ok)


@jpipe_link("safety:r19:c")
@jpipe(produce=["r19"], consume=[])
def severity_is_measured_soundly(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R19 - error severity is measured soundly on the wheel."""
    produce("r19", True)
    return True


# --- Goal: assemble the requirement arguments into the Safety conclusion -------------------------

@jpipe_link("safety:assembleStrategy")
@jpipe(consume=["r14", "r19"], produce=[])
def fails_gracefully_and_measures_severity(r14: bool, r19: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.5 - the model fails gracefully (R14) and measures severity soundly (R19/R15)."""
    return bool(r14) and bool(r19)
