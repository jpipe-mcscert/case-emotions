"""Tests for the Plutchik wheel geometry (R32; SPECS section 4.3)."""

from __future__ import annotations

import numpy as np
import pytest

from src import EMOTIONS
from src.wheel import COST_MATRIX, WHEEL_SIZE, cost_matrix_for, distance


def test_distance_of_an_emotion_to_itself_is_zero() -> None:
    """Every emotion is distance 0 from itself (SPECS section 4.3)."""
    assert all(distance(e, e) == 0 for e in EMOTIONS)


def test_adjacent_emotions_are_distance_one() -> None:
    """Neighbours on the wheel are a near-miss, distance 1 (joy<->trust, and the wrap joy<->anticipation)."""
    assert distance("joy", "trust") == 1
    assert distance("joy", "anticipation") == 1  # wraps around position 7 -> 0


def test_opposite_emotions_are_distance_four() -> None:
    """Emotions four apart on the wheel are opposites, the maximum distance 4 (joy<->sadness)."""
    assert distance("joy", "sadness") == 4
    assert distance("trust", "disgust") == 4


def test_distance_is_symmetric_and_within_range() -> None:
    """d(a, b) == d(b, a) and every distance lies in {0..4} (SPECS section 4.3)."""
    for a in EMOTIONS:
        for b in EMOTIONS:
            d = distance(a, b)
            assert d == distance(b, a)
            assert 0 <= d <= WHEEL_SIZE // 2


def test_unknown_emotion_raises() -> None:
    """A non-Plutchik label is rejected with a clear error."""
    with pytest.raises(ValueError, match="unknown emotion"):
        distance("joy", "ecstasy")


def test_cost_matrix_matches_distance() -> None:
    """COST_MATRIX[i, j] equals distance(EMOTIONS[i], EMOTIONS[j]); it is 8x8, symmetric, zero diag."""
    assert COST_MATRIX.shape == (WHEEL_SIZE, WHEEL_SIZE)
    assert np.array_equal(COST_MATRIX, COST_MATRIX.T)
    assert np.all(np.diagonal(COST_MATRIX) == 0)
    for i, true in enumerate(EMOTIONS):
        for j, pred in enumerate(EMOTIONS):
            assert COST_MATRIX[i, j] == distance(true, pred)


def test_cost_matrix_for_follows_the_given_label_order() -> None:
    """cost_matrix_for aligns rows/columns to *its* label order, not the wheel order (SPECS section 5.3).

    A classifier's ``classes_`` are alphabetical, so the matrix must be built from that order for the
    costs to line up with its probability columns.
    """
    labels = sorted(EMOTIONS)  # alphabetical, like LogisticRegression.classes_
    matrix = cost_matrix_for(labels)
    assert matrix.shape == (len(labels), len(labels))
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            assert matrix[i, j] == distance(a, b)


def test_cost_matrix_power_makes_the_cost_convex() -> None:
    """A power > 1 raises each wheel distance to that exponent, staying symmetric with a zero diagonal.

    v3's convex cost (SPECS section 5.3) prices opposite-emotion errors super-linearly - at power 2 an
    opposite (4^2=16) costs 16x an adjacent (1^2=1), versus the raw 4:1.
    """
    convex = cost_matrix_for(EMOTIONS, power=2.0)
    assert convex.shape == (WHEEL_SIZE, WHEEL_SIZE)
    assert np.array_equal(convex, convex.T)
    assert np.all(np.diagonal(convex) == 0)
    assert np.array_equal(convex, COST_MATRIX ** 2)  # power squares the raw distances elementwise
    assert convex[EMOTIONS.index("joy"), EMOTIONS.index("sadness")] == 16.0  # opposites
    assert convex[EMOTIONS.index("joy"), EMOTIONS.index("trust")] == 1.0     # adjacent
