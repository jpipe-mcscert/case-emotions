"""Plutchik wheel geometry: emotion order, pairwise distance, and the cost matrix (SPECS §4.3).

The eight primary emotions sit at positions 0–7 on the wheel (the shared :data:`src.EMOTIONS`
order). The **wheel distance** between two emotions is the shorter way round that ring —
``min(|i−j|, 8−|i−j|) ∈ {0..4}`` (R15) — so ``0`` is the same emotion, ``1`` an adjacent near-miss,
and ``4`` an opposite (e.g. joy ↔ sadness). :func:`distance` is the definition; :data:`COST_MATRIX`
is the same distances as an 8×8 matrix, ready to price misclassifications for the graceful-failure
metric (§4.3, R19) and v3's cost-sensitive training (§5.3, R14).
"""

from __future__ import annotations

import logging

import numpy as np

from . import EMOTIONS

logger = logging.getLogger(__name__)

#: Number of primary emotions on the wheel (the ring's circumference for the modular distance).
WHEEL_SIZE: int = len(EMOTIONS)

#: Position (0–7) of each emotion on the wheel, derived from the shared :data:`src.EMOTIONS` order.
_POSITION: dict[str, int] = {emotion: index for index, emotion in enumerate(EMOTIONS)}


def _position(emotion: str) -> int:
    """Return the wheel position of ``emotion``; raise ``ValueError`` if it is not a Plutchik label."""
    try:
        return _POSITION[emotion]
    except KeyError:
        raise ValueError(f"unknown emotion {emotion!r}; expected one of {EMOTIONS}") from None


def distance(a: str, b: str) -> int:
    """Wheel distance between two emotions (SPECS §4.3, R15).

    Places both on the wheel at their positions ``i``, ``j`` and takes the shorter arc between them:
    ``min(|i−j|, 8−|i−j|)``. The result is in ``{0, 1, 2, 3, 4}`` — ``0`` same emotion, ``1``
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


#: The 8×8 wheel-distance cost matrix: ``COST_MATRIX[i, j] = distance(EMOTIONS[i], EMOTIONS[j])``.
#: Symmetric, zero on the diagonal, entries in ``{0..4}`` — the misclassification cost of predicting
#: emotion ``j`` when the truth is emotion ``i`` (SPECS §4.3, §5.3).
COST_MATRIX: np.ndarray = np.array(
    [[distance(true, pred) for pred in EMOTIONS] for true in EMOTIONS], dtype=float
)


__all__ = ["distance", "COST_MATRIX", "WHEEL_SIZE"]
