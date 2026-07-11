"""Plutchik wheel geometry: emotion order, pairwise distance, and the cost matrix (SPECS section 4.3).

The eight primary emotions sit at positions 0-7 on the wheel (the shared :data:`src.EMOTIONS`
order). The **wheel distance** between two emotions is the shorter way round that ring -
``min(|i-j|, 8-|i-j|) in {0..4}`` (R15) - so ``0`` is the same emotion, ``1`` an adjacent near-miss,
and ``4`` an opposite (e.g. joy <-> sadness). :func:`distance` is the definition; :data:`COST_MATRIX`
is the same distances as an 8x8 matrix, ready to price misclassifications for the graceful-failure
metric (section 4.3, R19) and v3's cost-sensitive training (section 5.3, R14).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from . import EMOTIONS

logger = logging.getLogger(__name__)

#: Number of primary emotions on the wheel (the ring's circumference for the modular distance).
WHEEL_SIZE: int = len(EMOTIONS)

#: Position (0-7) of each emotion on the wheel, derived from the shared :data:`src.EMOTIONS` order.
_POSITION: dict[str, int] = {emotion: index for index, emotion in enumerate(EMOTIONS)}


def _position(emotion: str) -> int:
    """Return the wheel position of ``emotion``; raise ``ValueError`` if it is not a Plutchik label."""
    try:
        return _POSITION[emotion]
    except KeyError:
        raise ValueError(f"unknown emotion {emotion!r}; expected one of {EMOTIONS}") from None


def distance(a: str, b: str) -> int:
    """Wheel distance between two emotions (SPECS section 4.3, R15).

    Places both on the wheel at their positions ``i``, ``j`` and takes the shorter arc between them:
    ``min(|i-j|, 8-|i-j|)``. The result is in ``{0, 1, 2, 3, 4}`` - ``0`` same emotion, ``1``
    adjacent (near-miss), ``4`` opposite. Symmetric in its arguments.

    Args:
        a: One emotion label (a Plutchik primary).
        b: The other emotion label.

    Returns:
        The wheel distance as an integer in ``{0..4}``.

    Raises:
        ValueError: If either argument is not one of the eight Plutchik labels.
    """
    delta = abs(_position(a) - _position(b))
    return min(delta, WHEEL_SIZE - delta)


def cost_matrix_for(labels: Sequence[str], power: float = 1.0) -> np.ndarray:
    """Build the pairwise wheel-distance cost matrix over ``labels``, in the given order (section 4.3, section 5.3).

    Entry ``[i, j]`` is ``distance(labels[i], labels[j]) ** power`` - the cost of predicting
    ``labels[j]`` when the truth is ``labels[i]``. Symmetric with a zero diagonal. Taking the label
    order as an argument lets a caller align the matrix to *its* class ordering (e.g. a classifier's
    alphabetical ``classes_``), which need not match the wheel order (SPECS section 5.3, cost-sensitive
    training).

    ``power`` shapes the cost's curvature. At the default ``1.0`` the cost is the raw wheel distance
    ``{0..4}`` (the section 4.3 metric's units). A ``power > 1`` makes the cost **convex** - opposite-emotion
    errors become disproportionately expensive relative to near-misses (at ``power=2``, an opposite
    costs ``16`` against an adjacent's ``1``, a 16:1 ratio versus the raw 4:1) - so a cost-minimizing
    decision trades a few near-misses to avoid opposites (SPECS section 5.3). This is a *decision* knob only;
    the evaluation metric (:func:`src.metrics.emotion_distance`) always scores raw wheel distance.

    Args:
        labels: The emotion labels, in the order the matrix rows/columns should follow.
        power: Exponent applied to each wheel distance. ``1.0`` is raw distance; ``> 1`` is convex.

    Returns:
        A ``len(labels)xlen(labels)`` float matrix of (optionally convex) wheel distances.
    """
    return np.array([[distance(a, b) ** power for b in labels] for a in labels], dtype=float)


#: The 8x8 wheel-distance cost matrix in the canonical :data:`src.EMOTIONS` order:
#: ``COST_MATRIX[i, j] = distance(EMOTIONS[i], EMOTIONS[j])``. Symmetric, zero on the diagonal,
#: entries in ``{0..4}`` - the misclassification cost of predicting emotion ``j`` when the truth is
#: emotion ``i`` (SPECS section 4.3, section 5.3).
COST_MATRIX: np.ndarray = cost_matrix_for(EMOTIONS)


__all__ = ["distance", "cost_matrix_for", "COST_MATRIX", "WHEEL_SIZE"]
