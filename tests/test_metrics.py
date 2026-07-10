"""Tests for the performance metric (R32; SPECS §4.1)."""

from __future__ import annotations

import pytest

from src import EMOTIONS
from src.metrics import PerformanceScore, accuracy_f1


def test_perfect_predictions() -> None:
    """Identical predictions over all 8 emotions score accuracy 1.0 and macro-F1 1.0."""
    labels = list(EMOTIONS)
    score = accuracy_f1(labels, labels)
    assert score == PerformanceScore(accuracy=1.0, macro_f1=1.0)


def test_macro_f1_averages_over_all_eight_emotions() -> None:
    """Perfect predictions on a *subset* of emotions still average over all 8 (SPECS §4.1).

    Four emotions predicted perfectly, the other four absent (F1 0) → macro-F1 = 4/8 = 0.5.
    """
    labels = ["joy", "sadness", "anger", "trust"]
    score = accuracy_f1(labels, labels)
    assert score.accuracy == pytest.approx(1.0)
    assert score.macro_f1 == pytest.approx(0.5)


def test_known_mixed_case() -> None:
    """Hand-computed example pins accuracy and macro-F1 (averaged over all 8 emotions).

    y_true = joy, joy, sadness, anger ; y_pred = joy, sadness, sadness, anger
    → 3/4 correct = 0.75 accuracy.
    Per-class F1: joy 2/3, sadness 2/3, anger 1, other five 0 → mean over 8 = (2/3+2/3+1)/8.
    """
    y_true = ["joy", "joy", "sadness", "anger"]
    y_pred = ["joy", "sadness", "sadness", "anger"]
    score = accuracy_f1(y_true, y_pred)
    assert score.accuracy == pytest.approx(0.75)
    assert score.macro_f1 == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 8)


def test_format_report_shape() -> None:
    """The report renders the two labelled metric lines (SPECS §7.3 shape)."""
    report = PerformanceScore(accuracy=0.5, macro_f1=0.25).format_report()
    assert "accuracy:" in report
    assert "macro-F1:" in report
