"""Shared library for the emotion-detection tutorial pipeline.

This package holds *all* pipeline logic (SPECS section 6); the ``run_vN.py`` entry points are thin and
differ only by configuration. This module is the single source of truth for the domain constants
shared across :mod:`src.data`, :mod:`src.model`, :mod:`src.metrics`, :mod:`src.wheel` and
:mod:`src.persistence`: the ordered Plutchik emotion labels, the identity-column specification, the
project-wide random seed that keeps every run deterministic (R30), and the repository root the
committed ``data/`` and the persisted ``model/`` are resolved under.
"""

from __future__ import annotations

from pathlib import Path

#: Repository root - the parent of the ``src/`` package - under which ``data/`` and ``model/`` live.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: The eight Plutchik primary emotions in wheel order, positions 0-7 (SPECS section 1.1, section 4.3).
#: Order is significant: ``src.wheel`` defines distance over these positions.
EMOTIONS: tuple[str, ...] = (
    "joy",  # 0
    "trust",  # 1
    "fear",  # 2
    "surprise",  # 3
    "sadness",  # 4
    "disgust",  # 5
    "anger",  # 6
    "anticipation",  # 7
)

#: The **protected attributes** and their allowed categorical values (SPECS section 2.2, section 9.2). These are
#: the identity columns of the data schema; naming them here marks the *modeling stance* - the
#: columns the fair versions (v2/v3) remove before training, while the naive baseline (v1) keeps
#: them. Fixing the value order gives the one-hot encoder a stable, deterministic column layout.
PROTECTED_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "gender": ("female", "male", "nonbinary"),
    "ethnicity": ("anglo", "east_asian", "arabic"),
    "age_group": ("young", "adult", "senior"),
}

#: The free-text message column (the only feature v2/v3 keep; SPECS section 5.2).
TEXT_COLUMN: str = "text"

#: The single-label target column (SPECS section 1, section 2.2).
LABEL_COLUMN: str = "emotion"

#: Full dataset schema in file order (SPECS section 2.2); every CSV split shares it.
CSV_COLUMNS: tuple[str, ...] = (
    "id",
    TEXT_COLUMN,
    LABEL_COLUMN,
    "gender",
    "ethnicity",
    "age_group",
    "group_id",
)

#: Project-wide random seed fixed on every stochastic component for determinism (R30).
RANDOM_STATE: int = 20260710
