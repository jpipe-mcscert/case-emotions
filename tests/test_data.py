"""Tests for dataset loading and feature-space construction (R32; SPECS section 2, section 5)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import CSV_COLUMNS, EMOTIONS, PROTECTED_ATTRIBUTES, TEXT_COLUMN
from src.data import Dataset, FEATURE_COLUMNS, build_feature_transformer, load_split


def test_load_smoke_train_shape_and_schema() -> None:
    """The committed smoke train split loads with the section 2 schema and expected row count."""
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
    for column, allowed in PROTECTED_ATTRIBUTES.items():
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


def test_validation_rejects_bad_emotion(tmp_path: Path) -> None:
    """A disallowed ``emotion`` label is rejected on load (R5).

    The label is a categorical field of the section 2 schema like the identity columns, so an
    unknown emotion must not reach training silently.
    """
    csv = tmp_path / "bad_emotion.csv"
    csv.write_text(
        "id,text,emotion,gender,ethnicity,age_group,group_id\n"
        "0,hello there world,elation,female,anglo,adult,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="emotion"):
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


def test_feature_transformer_adds_categorical_block() -> None:
    """Passing categorical columns adds the one-hot block; an empty list is text-only (R12/R13)."""
    with_categorical = build_feature_transformer(list(PROTECTED_ATTRIBUTES))
    text_only = build_feature_transformer([])
    with_names = {name for name, _, _ in with_categorical.transformers}
    without_names = {name for name, _, _ in text_only.transformers}
    assert "text" in with_names and "text" in without_names
    assert "categorical" in with_names
    assert "categorical" not in without_names


def test_drop_removes_named_columns_and_shrinks_X() -> None:
    """``drop`` of the protected attributes leaves a text-only feature view (R13)."""
    train = load_split("smoke", "train")
    fair = train.drop(*PROTECTED_ATTRIBUTES)
    # The protected columns are gone from the frame and from the feature view.
    for column in PROTECTED_ATTRIBUTES:
        assert column not in fair.frame.columns
    assert list(fair.X.columns) == [TEXT_COLUMN]
    # Non-feature views still work and align.
    assert len(fair.y) == len(fair) == len(train)
    assert len(fair.group_ids) == len(train)


def test_drop_is_generic_single_column() -> None:
    """``drop`` removes exactly the named column and nothing else (generic mechanism)."""
    train = load_split("smoke", "train")
    dropped = train.drop("gender")
    assert "gender" not in dropped.frame.columns
    assert "ethnicity" in dropped.frame.columns and "age_group" in dropped.frame.columns
    assert list(dropped.X.columns) == [c for c in FEATURE_COLUMNS if c != "gender"]
