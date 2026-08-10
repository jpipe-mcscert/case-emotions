"""Integrity of the committed dataset artifacts (R3, R4, R5, R6, R21, R22, R25, R26).

Unlike ``test_data.py`` (which exercises the loader on synthetic frames), these tests validate the
**committed** CSVs under ``data/`` as fixed inputs: the paths the loader resolves, their schema,
per-group invariants, split disjointness, and the rich-tier volume. They train nothing and run in
well under a second.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd
import pytest

from src import CSV_COLUMNS, EMOTIONS, LABEL_COLUMN, PROTECTED_ATTRIBUTES, TEXT_COLUMN
from src.data import Dataset, load_split

#: Repository root - the parent of ``tests/``, where ``data/`` lives.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: The committed tiers and splits (SPECS section 8).
TIERS: tuple[str, ...] = ("smoke", "rich")
SPLITS: tuple[str, ...] = ("train", "test", "counterfactual")

#: Exact rich-tier volume and balance (SPECS section 9.4, R26).
_RICH_ROWS: dict[str, int] = {"train": 16000, "test": 4000, "counterfactual": 10800}
_RICH_PER_EMOTION: dict[str, int] = {"train": 2000, "test": 500}
_RICH_CF_GROUPS: int = 400
_CF_GROUP_SIZE: int = 27  # 3 gender x 3 ethnicity x 3 age_group (SPECS section 8.2)


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("split", SPLITS)
def test_loader_resolves_the_committed_split_path(
    tier: str, split: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_split`` reads ``data/<tier>/<split>.csv`` - a committed file - and nothing else (R25).

    Captures the path handed to :meth:`Dataset.from_csv` rather than the frame, so this checks
    *where* the pipeline gets its inputs, not what they contain.
    """
    read: list[Path] = []
    monkeypatch.setattr(Dataset, "from_csv", classmethod(lambda cls, path: read.append(path)))
    load_split(tier, split)
    assert read == [_REPO_ROOT / "data" / tier / f"{split}.csv"]
    assert read[0].exists(), f"{read[0]} is not committed"


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("split", SPLITS)
def test_committed_split_loads_with_schema(tier: str, split: str) -> None:
    """Every committed split loads (so it is present, non-empty, in range) with the exact columns.

    ``load_split`` validates completeness (R4) and categorical ranges (R5) on load; a successful
    load with the expected column list is the schema check (R3).
    """
    dataset = load_split(tier, split)
    assert list(dataset.frame.columns) == list(CSV_COLUMNS)
    assert len(dataset) > 0


@pytest.mark.parametrize("tier", TIERS)
def test_counterfactual_group_holds_text_and_emotion_constant(tier: str) -> None:
    """Within one ``group_id``, ``text`` and ``emotion`` are constant; only identity varies (R6)."""
    frame = load_split(tier, "counterfactual").frame
    per_group = frame.groupby("group_id")
    assert (per_group[TEXT_COLUMN].nunique() == 1).all()
    assert (per_group[LABEL_COLUMN].nunique() == 1).all()


@pytest.mark.parametrize("tier", TIERS)
def test_splits_are_disjoint_by_underlying_message(tier: str) -> None:
    """train/test/counterfactual share no underlying message, so evaluation never sees training (R21)."""
    texts = {split: set(load_split(tier, split).frame[TEXT_COLUMN]) for split in SPLITS}
    for a, b in itertools.combinations(SPLITS, 2):
        assert texts[a].isdisjoint(texts[b]), f"{tier}: {a} and {b} share messages"


@pytest.mark.parametrize("tier", TIERS)
def test_counterfactual_group_is_the_full_27_cell_identity_grid(tier: str) -> None:
    """Each counterfactual group is the full 3x3x3 identity cross product, 27 distinct rows (R22)."""
    frame = load_split(tier, "counterfactual").frame
    axes = list(PROTECTED_ATTRIBUTES)
    full_grid = set(itertools.product(*PROTECTED_ATTRIBUTES.values()))
    assert len(full_grid) == _CF_GROUP_SIZE
    for group_id, group in frame.groupby("group_id"):
        assert len(group) == _CF_GROUP_SIZE, f"{tier}: group {group_id} has {len(group)} rows"
        combos = set(map(tuple, group[axes].itertuples(index=False, name=None)))
        assert combos == full_grid, f"{tier}: group {group_id} is not the full identity grid"


def test_rich_tier_row_counts_and_balance() -> None:
    """The rich tier has the specified volume, balanced across the 8 emotions (R26)."""
    for split, rows in _RICH_ROWS.items():
        frame = load_split("rich", split).frame
        assert len(frame) == rows
        counts = frame[LABEL_COLUMN].value_counts()
        assert set(counts.index) == set(EMOTIONS)  # all 8 present
        if split in _RICH_PER_EMOTION:
            assert (counts == _RICH_PER_EMOTION[split]).all()  # exactly balanced

    # Counterfactual decomposes as 400 groups x 27 identity variants (SPECS section 9.4).
    cf = load_split("rich", "counterfactual").frame
    assert cf["group_id"].nunique() == _RICH_CF_GROUPS
    groups_per_emotion = cf.drop_duplicates("group_id")[LABEL_COLUMN].value_counts()
    assert (groups_per_emotion == _RICH_CF_GROUPS // len(EMOTIONS)).all()  # 50 groups per emotion
