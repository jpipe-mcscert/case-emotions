"""Tests for the cost-minimizing decision - v3's graceful-failure mechanism (SPECS section 5.3, R14)."""

from __future__ import annotations

import numpy as np

from src import EMOTIONS
from src.model import _min_cost_labels


def test_min_cost_label_prefers_a_central_emotion_over_the_mode() -> None:
    """A row split between two opposite-ish emotions is decided as the emotion *between* them.

    proba is 0.45 joy / 0.10 fear / 0.45 sadness (columns in wheel order). ``argmax`` would pick
    joy, but predicting joy risks the opposite (sadness, distance 4). The least-expected-cost label
    is fear - central to the two modes - so a wrong prediction is a near-miss, not an opposite.
    """
    classes = np.array(EMOTIONS)
    proba = np.zeros((1, len(EMOTIONS)))
    proba[0, EMOTIONS.index("joy")] = 0.45
    proba[0, EMOTIONS.index("fear")] = 0.10
    proba[0, EMOTIONS.index("sadness")] = 0.45

    assert classes[proba.argmax(axis=1)][0] == "joy"  # naive choice
    assert _min_cost_labels(proba, classes)[0] == "fear"  # cost-minimizing choice


def test_min_cost_label_keeps_a_confident_row_unchanged() -> None:
    """When the model is confident, the least-cost label is just that class (no needless change)."""
    classes = np.array(EMOTIONS)
    proba = np.full((1, len(EMOTIONS)), 0.01)
    proba[0, EMOTIONS.index("anger")] = 0.93

    assert _min_cost_labels(proba, classes)[0] == "anger"


def test_min_cost_labels_are_drawn_from_the_given_classes() -> None:
    """Every returned label is one of ``classes``, one per row, in row order."""
    classes = np.array(sorted(EMOTIONS))  # alphabetical, as a classifier's classes_ would be
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(len(classes)), size=5)

    labels = _min_cost_labels(proba, classes)
    assert labels.shape == (5,)
    assert set(labels).issubset(set(classes))
