"""Evaluation metrics (SPECS §4).

This module grows with the tutorial. v1 needs only the **performance** lens — accuracy and
macro-F1 (§4.1, R17) — provided here by :func:`accuracy_f1`. The fairness flip-rate (§4.2, R18) and
the graceful-failure emotion distance (§4.3, R19) join in the v2/v3 steps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from collections.abc import Sequence

from sklearn.metrics import accuracy_score, f1_score

from . import EMOTIONS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerformanceScore:
    """Performance of a classifier on a labelled split (SPECS §4.1)."""

    #: Share of rows whose predicted emotion equals the true label.
    accuracy: float
    #: Unweighted mean of per-class F1 across all eight emotions.
    macro_f1: float

    def format_report(self) -> str:
        """Render the two scores as aligned ``label: value`` lines (SPECS §7.3 shape)."""
        return f"accuracy:  {self.accuracy:>6.3f}\nmacro-F1:  {self.macro_f1:>6.3f}"

    def as_dict(self) -> dict[str, float]:
        """Return the scores as a JSON-serializable mapping for persistence (SPECS §10.1, R34)."""
        return {"accuracy": self.accuracy, "macro_f1": self.macro_f1}


def accuracy_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> PerformanceScore:
    """Compute accuracy and macro-F1 of predictions against ground truth (SPECS §4.1, R17).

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


__all__ = ["PerformanceScore", "accuracy_f1"]
