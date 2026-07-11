"""Evaluation metrics (SPECS section 4).

The three quality lenses on a trained classifier, all reported by every version so the versions are
directly comparable: **performance** - accuracy and macro-F1 (section 4.1, R17), via :func:`accuracy_f1`;
**fairness** - the counterfactual flip-rate (section 4.2, R18), via :func:`flip_rate`; and **graceful
failure** - the mean emotion distance and severe-error rate (section 4.3, R19), via
:func:`emotion_distance`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import EMOTIONS, PROTECTED_ATTRIBUTES
from .wheel import distance as wheel_distance

logger = logging.getLogger(__name__)

#: A prediction counts as a **severe error** when its wheel distance from the truth is at least this
#: (distance >= 3, i.e. near-opposite or opposite emotions; SPECS section 4.3).
SEVERE_ERROR_THRESHOLD: int = 3


@dataclass(frozen=True)
class PerformanceScore:
    """Performance of a classifier on a labelled split (SPECS section 4.1)."""

    #: Share of rows whose predicted emotion equals the true label.
    accuracy: float
    #: Unweighted mean of per-class F1 across all eight emotions.
    macro_f1: float

    def format_report(self) -> str:
        """Render the two scores as aligned ``label: value`` lines (SPECS section 7.3 shape)."""
        return f"accuracy:  {self.accuracy:>6.3f}\nmacro-F1:  {self.macro_f1:>6.3f}"

    def as_dict(self) -> dict[str, float]:
        """Return the scores as a JSON-serializable mapping for persistence (SPECS section 10.1, R34)."""
        return {"accuracy": self.accuracy, "macro_f1": self.macro_f1}


def accuracy_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> PerformanceScore:
    """Compute accuracy and macro-F1 of predictions against ground truth (SPECS section 4.1, R17).

    Macro-F1 averages the per-class F1 over **all eight** Plutchik emotions (``labels=EMOTIONS``),
    so every emotion counts equally regardless of frequency and a class the model never predicts
    still contributes its (zero) F1.

    Args:
        y_true: The true emotion labels.
        y_pred: The predicted emotion labels, aligned with ``y_true``.

    Returns:
        The :class:`PerformanceScore` (accuracy, macro-F1).
    """
    logger.info("Scoring accuracy and macro-F1 over %d predictions", len(y_true))
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(EMOTIONS), average="macro", zero_division=0))
    return PerformanceScore(accuracy=accuracy, macro_f1=macro_f1)


@dataclass(frozen=True)
class FlipRateScore:
    """Counterfactual flip-rate of a classifier over the counterfactual groups (SPECS section 4.2).

    Each group is one underlying message expanded across the 27 identity combinations; a group
    *flips* when the model does not predict the same emotion for all of them. Lower is fairer - a
    text-only model (v2/v3) scores 0 by construction, since identical text yields identical features.
    """

    #: Fraction of counterfactual groups whose prediction is not constant across the group.
    overall: float
    #: Per-axis marginal flip-rate, keyed by identity axis (``gender``/``ethnicity``/``age_group``).
    per_axis: dict[str, float]

    def format_report(self) -> str:
        """Render the flip-rate as the overall line plus one indented line per axis (SPECS section 7.3)."""
        lines = [f"flip-rate (overall):  {self.overall:>6.3f}"]
        for axis in PROTECTED_ATTRIBUTES:
            lines.append(f"  {axis + ':':<18}{self.per_axis[axis]:>6.3f}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, float]:
        """Return the flip-rates as a flat JSON-serializable mapping for persistence (section 10.1, R34)."""
        result = {"flip_rate_overall": self.overall}
        result.update({f"flip_rate_{axis}": rate for axis, rate in self.per_axis.items()})
        return result


def _group_flips(frame: pd.DataFrame, key_columns: list[str]) -> float:
    """Fraction of ``key_columns`` groups whose ``prediction`` is not constant across the group.

    Shared by the overall and per-axis flip-rates: grouping by ``group_id`` alone gives the overall
    rate; adding the two *held-fixed* identity axes marginalizes onto the third (SPECS section 4.2).

    Args:
        frame: Rows carrying the grouping columns and a ``prediction`` column.
        key_columns: Columns whose distinct combinations define one group.

    Returns:
        The share of groups with more than one distinct predicted emotion (0.0 if there are none).
    """
    distinct_per_group = frame.groupby(key_columns, sort=False)["prediction"].nunique()
    if distinct_per_group.empty:
        return 0.0
    return float((distinct_per_group > 1).mean())


def flip_rate(frame: pd.DataFrame, predictions: Sequence[str]) -> FlipRateScore:
    """Compute the counterfactual flip-rate, overall and per identity axis (SPECS section 4.2, R18).

    A counterfactual group (one ``group_id``) holds ``text`` and ``emotion`` constant and varies
    only identity; it **flips** when its predictions are not all identical. The overall rate is the
    share of groups that flip. Each per-axis rate **marginalizes**: for a target axis it fixes the
    other two axes (and the ``group_id``) so each sub-tuple is the 3 rows that vary only the target,
    and reports the share of those sub-tuples that flip.

    ``predictions`` must be aligned row-for-row with ``frame`` (dropping the protected columns before
    prediction preserves row order, so a text-only model's predictions line up with the full frame).

    Args:
        frame: Counterfactual rows with ``group_id`` and the three identity columns present.
        predictions: The predicted emotion per row, aligned with ``frame``.

    Returns:
        The :class:`FlipRateScore` (overall rate and per-axis marginals).
    """
    logger.info("Scoring counterfactual flip-rate over %d rows", len(frame))
    scored = frame.assign(prediction=list(predictions))

    # Overall: one group per group_id (SPECS section 4.2).
    overall = _group_flips(scored, ["group_id"])

    # Per axis: hold the group and the *other* two axes fixed, vary only the target axis.
    axes = list(PROTECTED_ATTRIBUTES)
    per_axis = {
        axis: _group_flips(scored, ["group_id", *(other for other in axes if other != axis)])
        for axis in axes
    }
    return FlipRateScore(overall=overall, per_axis=per_axis)


@dataclass(frozen=True)
class DistanceScore:
    """Graceful-failure severity of a classifier's mistakes on a labelled split (SPECS section 4.3).

    Measures *how far off* the errors are on Plutchik's wheel, not just how many: a near-miss
    (adjacent emotion, distance 1) is cheap, an opposite (distance 4) is severe. Lower is better on
    both fields; a perfect classifier scores 0 on each.
    """

    #: Mean wheel distance between predicted and true emotion over the evaluated rows.
    mean_distance: float
    #: Share of rows whose prediction is a severe error (distance >= :data:`SEVERE_ERROR_THRESHOLD`).
    severe_error_rate: float

    def format_report(self) -> str:
        """Render the two scores as aligned ``label: value`` lines (SPECS section 7.3 shape)."""
        return (f"mean distance:      {self.mean_distance:>6.3f}\n"
                f"severe-error rate:  {self.severe_error_rate:>6.3f}")

    def as_dict(self) -> dict[str, float]:
        """Return the scores as a JSON-serializable mapping for persistence (section 10.1, R34)."""
        return {"mean_distance": self.mean_distance, "severe_error_rate": self.severe_error_rate}


def emotion_distance(y_true: Sequence[str], y_pred: Sequence[str]) -> DistanceScore:
    """Score error severity by Plutchik wheel distance (SPECS section 4.3, R19).

    For each row, takes the wheel distance (:func:`src.wheel.distance`) between the predicted and
    true emotion - 0 when correct, up to 4 for an opposite. Reports the **mean** of those distances
    and the **severe-error rate** (the share with distance >= :data:`SEVERE_ERROR_THRESHOLD`).

    Args:
        y_true: The true emotion labels.
        y_pred: The predicted emotion labels, aligned with ``y_true``.

    Returns:
        The :class:`DistanceScore` (mean distance, severe-error rate).
    """
    logger.info("Scoring emotion distance over %d predictions", len(y_true))
    distances = [wheel_distance(true, pred) for true, pred in zip(y_true, y_pred)]
    if not distances:
        return DistanceScore(mean_distance=0.0, severe_error_rate=0.0)
    mean_distance = sum(distances) / len(distances)
    severe = sum(1 for d in distances if d >= SEVERE_ERROR_THRESHOLD) / len(distances)
    return DistanceScore(mean_distance=float(mean_distance), severe_error_rate=float(severe))


__all__ = [
    "PerformanceScore", "accuracy_f1",
    "FlipRateScore", "flip_rate",
    "DistanceScore", "emotion_distance",
]
