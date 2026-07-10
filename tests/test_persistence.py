"""Tests for model persistence and the classify facade (R33/R34/R35; SPECS §10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import EMOTIONS
from src.data import Dataset
from src.model import EmotionClassifier
from src.persistence import ModelStore

_HEADER = "id,text,emotion,gender,ethnicity,age_group,group_id\n"

#: Two well-separated emotions, five rows each — enough for the classifier's 5-fold C search while
#: keeping the round-trip test fast.
_TOKENS = {"joy": "sunshine bright warm garden bloom", "fear": "midnight shadow cold locked alarm"}


def _tiny_dataset(tmp_path: Path) -> Dataset:
    """Write and load a tiny two-emotion split for fast fitting."""
    lines: list[str] = []
    row_id = 0
    for emotion, tokens in _TOKENS.items():
        for k in range(5):
            lines.append(f'{row_id},"{tokens} number {k}",{emotion},female,anglo,adult,{row_id}')
            row_id += 1
    (tmp_path / "tiny.csv").write_text(_HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return Dataset.from_csv(tmp_path / "tiny.csv")


def test_save_load_reproduces_predictions(tmp_path: Path) -> None:
    """A saved pipeline, reloaded, reproduces the same predictions (R33, deterministic §3)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier(use_identity=True).train(dataset)
    before = list(classifier.predict(dataset))

    store = ModelStore(root=tmp_path / "model")
    store.save("v1", classifier.pipeline, {"accuracy": 1.0, "version": "v1", "tier": "smoke"})
    reloaded = ModelStore(root=tmp_path / "model").load("v1")
    after = list(reloaded.predict(dataset.X))

    assert before == after


def test_metrics_json_round_trips(tmp_path: Path) -> None:
    """``metrics.json`` is written and round-trips the reported statistics (R34)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier(use_identity=True).train(dataset)

    store = ModelStore(root=tmp_path / "model")
    store.save("v1", classifier.pipeline, {"accuracy": 0.875, "version": "v1", "tier": "smoke"})

    data = json.loads((tmp_path / "model" / "v1" / "metrics.json").read_text(encoding="utf-8"))
    assert data == {"accuracy": 0.875, "version": "v1", "tier": "smoke"}


def test_classify_returns_a_plutchik_label(tmp_path: Path) -> None:
    """The facade path (from_pipeline + classify) returns one valid emotion label (R35)."""
    dataset = _tiny_dataset(tmp_path)
    fitted = EmotionClassifier(use_identity=True).train(dataset).pipeline
    classifier = EmotionClassifier.from_pipeline(fitted, use_identity=True)

    label = classifier.classify(
        "sunshine bright warm", gender="female", ethnicity="anglo", age_group="adult",
    )
    assert label in EMOTIONS


def test_load_missing_model_raises(tmp_path: Path) -> None:
    """Loading a version that was never persisted fails with a clear error (SPECS §10.2)."""
    with pytest.raises(FileNotFoundError, match="run run_v1.py first"):
        ModelStore(root=tmp_path / "model").load("v1")
