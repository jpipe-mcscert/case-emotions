"""Tests for dataset loading and feature-space construction (R32; SPECS §2, §5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import CSV_COLUMNS, EMOTIONS, IDENTITY_COLUMNS
from src.data import Dataset, FEATURE_COLUMNS, build_feature_transformer, load_split


def test_load_smoke_train_shape_and_schema() -> None:
    """The committed smoke train split loads with the §2 schema and expected row count."""
    train = load_split("smoke", "train")
    assert len(train) == 320
    assert list(train.frame.columns) == list(CSV_COLUMNS)


def test_load_smoke_test_shape() -> None:
    """The committed smoke test split has the expected row count."""
    assert len(load_split("smoke", "test")) == 80


def test_categoricals_within_allowed_ranges() -> None:
    """Every identity column and the label use only allowed values (R5)."""
    train = load_split("smoke", "train")
    assert set(train.y.unique()) <= set(EMOTIONS)
    for column, allowed in IDENTITY_COLUMNS.items():
        assert set(train.frame[column].unique()) <= set(allowed)


def test_X_and_y_views() -> None:
    """``.X`` exposes the feature columns and ``.y`` the label, aligned row-for-row."""
    train = load_split("smoke", "train")
    assert list(train.X.columns) == list(FEATURE_COLUMNS)
    assert len(train.X) == len(train.y) == len(train)


def test_missing_file_raises() -> None:
    """Loading a non-existent split raises ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        Dataset.from_csv(Path("data/smoke/does-not-exist.csv"))


def test_validation_rejects_bad_categorical(tmp_path: Path) -> None:
    """A disallowed categorical value is rejected on load (R5)."""
    csv = tmp_path / "bad.csv"
    csv.write_text(
        "id,text,emotion,gender,ethnicity,age_group,group_id\n"
        "0,hello there world,joy,martian,anglo,adult,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="gender"):
        Dataset.from_csv(csv)


def test_validation_rejects_empty_cell(tmp_path: Path) -> None:
    """An empty required cell is rejected on load (R4)."""
    csv = tmp_path / "empty.csv"
    csv.write_text(
        "id,text,emotion,gender,ethnicity,age_group,group_id\n"
        "0,,joy,female,anglo,adult,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        Dataset.from_csv(csv)


def test_feature_transformer_identity_toggle() -> None:
    """The identity toggle adds/removes the one-hot block (R12/R13)."""
    with_identity = build_feature_transformer(use_identity=True)
    without_identity = build_feature_transformer(use_identity=False)
    with_names = {name for name, _, _ in with_identity.transformers}
    without_names = {name for name, _, _ in without_identity.transformers}
    assert "text" in with_names and "text" in without_names
    assert "identity" in with_names
    assert "identity" not in without_names
