"""Tests for model persistence and the classify facade (R33/R34/R35; SPECS section 10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.model
from src import EMOTIONS, PROTECTED_ATTRIBUTES
from src.data import Dataset
from src.model import (
    COST_POWER,
    CV_FOLDS,
    CostMinimizingClassifier,
    EmotionClassifier,
    _fitted_searches,
)
from src.persistence import ModelStore

_HEADER = "id,text,emotion,gender,ethnicity,age_group,group_id\n"

#: Two well-separated emotions, five rows each - enough for the classifier's 5-fold C search while
#: keeping the round-trip test fast.
_TOKENS = {"joy": "sunshine bright warm garden bloom", "fear": "midnight shadow cold locked alarm"}


def _tiny_dataset(tmp_path: Path, per_class: int = 5) -> Dataset:
    """Write and load a tiny two-emotion split for fast fitting.

    ``per_class`` rows per emotion; the default 5 suits plain fitting, while cost-sensitive training
    (nested cross-validation for probability calibration) needs a few more members per class.
    """
    lines: list[str] = []
    row_id = 0
    for emotion, tokens in _TOKENS.items():
        for k in range(per_class):
            lines.append(f'{row_id},"{tokens} number {k}",{emotion},female,anglo,adult,{row_id}')
            row_id += 1
    (tmp_path / "tiny.csv").write_text(_HEADER + "\n".join(lines) + "\n", encoding="utf-8")
    return Dataset.from_csv(tmp_path / "tiny.csv")


def test_save_load_reproduces_predictions(tmp_path: Path) -> None:
    """A saved pipeline, reloaded, reproduces the same predictions (R33, deterministic section 3)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier().train(dataset)
    before = list(classifier.predict(dataset))

    store = ModelStore(root=tmp_path / "model")
    store.save("v1", classifier.pipeline, {"accuracy": 1.0, "version": "v1", "tier": "smoke"})
    reloaded = ModelStore(root=tmp_path / "model").load("v1")
    after = list(reloaded.predict(dataset.X))

    assert before == after


def test_metrics_json_round_trips(tmp_path: Path) -> None:
    """``metrics.json`` is written and round-trips the reported statistics (R34)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier().train(dataset)

    store = ModelStore(root=tmp_path / "model")
    store.save("v1", classifier.pipeline, {"accuracy": 0.875, "version": "v1", "tier": "smoke"})

    data = json.loads((tmp_path / "model" / "v1" / "metrics.json").read_text(encoding="utf-8"))
    assert data == {"accuracy": 0.875, "version": "v1", "tier": "smoke"}
    assert not (tmp_path / "model" / "v1" / "predictions.json").exists()


def test_predictions_json_round_trips(tmp_path: Path) -> None:
    """Given test predictions, ``save`` writes them in row order beside the metrics (R33)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier().train(dataset)
    predicted = classifier.predict(dataset).tolist()

    ModelStore(root=tmp_path / "model").save("v1", classifier.pipeline, {}, predictions=predicted)

    data = json.loads((tmp_path / "model" / "v1" / "predictions.json").read_text(encoding="utf-8"))
    assert data == {"split": "test", "labels": predicted}


def test_classify_returns_a_plutchik_label(tmp_path: Path) -> None:
    """The facade path (from_pipeline + classify) returns one valid emotion label (R35)."""
    dataset = _tiny_dataset(tmp_path)
    fitted = EmotionClassifier().train(dataset).pipeline
    classifier = EmotionClassifier.from_pipeline(fitted)

    label = classifier.classify("sunshine bright warm")
    assert label in EMOTIONS


def test_fair_model_is_text_only_but_classify_still_works(tmp_path: Path) -> None:
    """A model trained after dropping the protected attributes is text-only, yet classify works."""
    dataset = _tiny_dataset(tmp_path).drop(*PROTECTED_ATTRIBUTES)
    classifier = EmotionClassifier().train(dataset)

    # The fitted transformer has no one-hot ("categorical") block - it learned from text only.
    transformer_names = {name for name, _, _ in classifier.pipeline.named_steps["features"].transformers}
    assert "categorical" not in transformer_names
    # The facade classifies from text alone.
    label = classifier.classify("midnight shadow cold")
    assert label in EMOTIONS


def test_cost_sensitive_model_persists_its_decision_rule(tmp_path: Path) -> None:
    """A v3 cost-sensitive model bakes the min-cost decision into the pipeline, so a reloaded model
    keeps it with no extra wiring - the classify facade inherits graceful decisions (SPECS section 5.3, section 10)."""
    dataset = _tiny_dataset(tmp_path, per_class=8).drop(*PROTECTED_ATTRIBUTES)
    classifier = EmotionClassifier(cost_sensitive=True).train(dataset)
    before = list(classifier.predict(dataset))

    store = ModelStore(root=tmp_path / "model")
    store.save("v3", classifier.pipeline, {"version": "v3", "tier": "smoke"})
    reloaded = ModelStore(root=tmp_path / "model").load("v3")

    # The reloaded pipeline's classifier is the cost-minimizing wrapper, and it reproduces predictions.
    wrapper = reloaded.named_steps["classifier"]
    assert isinstance(wrapper, CostMinimizingClassifier)
    # The convex cost exponent round-trips with the serialized model, so decisions stay identical.
    assert wrapper.cost_power == COST_POWER
    after = list(reloaded.predict(dataset.X))
    assert before == after
    assert all(label in EMOTIONS for label in after)


@pytest.mark.parametrize("cost_sensitive", [False, True], ids=["argmax", "cost-sensitive"])
def test_training_drops_the_cv_paths_without_changing_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost_sensitive: bool
) -> None:
    """A trained model keeps no per-fold coefficient paths, and predicts as if it had kept them.

    The paths are what makes a persisted pipeline large (v3 holds one search per calibration fold);
    prediction reads only the refit coefficients, so dropping them must not move a single label.
    """
    dataset = _tiny_dataset(tmp_path, per_class=8).drop(*PROTECTED_ATTRIBUTES)
    trimmed = EmotionClassifier(cost_sensitive=cost_sensitive).train(dataset)
    monkeypatch.setattr(src.model, "_fitted_searches", lambda _estimator: iter(()))
    untrimmed = EmotionClassifier(cost_sensitive=cost_sensitive).train(dataset)
    monkeypatch.undo()  # the walk recurses through the module name: restore it before walking

    def searches(classifier: EmotionClassifier) -> list:
        return list(_fitted_searches(classifier.pipeline.named_steps["classifier"]))

    assert len(searches(trimmed)) == (CV_FOLDS if cost_sensitive else 1)  # one per calibration fold
    assert all(hasattr(search, "coefs_paths_") for search in searches(untrimmed))
    assert not any(hasattr(search, "coefs_paths_") for search in searches(trimmed))
    assert list(trimmed.predict(dataset)) == list(untrimmed.predict(dataset))


def test_cost_sensitive_training_logs_the_c_of_each_calibration_fold(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """v3 selects one C per calibration fold, and the trace names each of them (R27)."""
    dataset = _tiny_dataset(tmp_path, per_class=8).drop(*PROTECTED_ATTRIBUTES)
    with caplog.at_level("INFO", logger="src.model"):
        EmotionClassifier(cost_sensitive=True).train(dataset)

    [record] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Selected C=")]
    assert record.endswith("one per calibration fold")
    assert len(record.removeprefix("Selected C=").split(" by ")[0].split(", ")) == CV_FOLDS


def test_predict_reads_only_the_columns_the_model_was_fitted_on(tmp_path: Path) -> None:
    """A text-only model fed a split that still holds the protected attributes ignores them."""
    full = _tiny_dataset(tmp_path)
    text_only = full.drop(*PROTECTED_ATTRIBUTES)
    classifier = EmotionClassifier().train(text_only)

    assert list(classifier.pipeline.feature_names_in_) == ["text"]
    assert list(classifier.predict(full)) == list(classifier.predict(text_only))


def test_predict_refuses_a_split_missing_a_fitted_column(tmp_path: Path) -> None:
    """A model fitted on the protected attributes cannot predict on a split stripped of them."""
    full = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier().train(full)

    with pytest.raises(KeyError):
        classifier.predict(full.drop(*PROTECTED_ATTRIBUTES))


def test_load_missing_model_raises(tmp_path: Path) -> None:
    """Loading a version that was never persisted fails with a clear error (SPECS section 10.2)."""
    with pytest.raises(FileNotFoundError, match="run run_v1.py first"):
        ModelStore(root=tmp_path / "model").load("v1")


def test_model_dir_variable_relocates_the_default_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``EMOTION_MODEL_DIR`` moves where a default store reads and writes (SPECS section 10.1)."""
    monkeypatch.setenv("EMOTION_MODEL_DIR", str(tmp_path / "elsewhere"))
    assert ModelStore().root == tmp_path / "elsewhere"
    monkeypatch.delenv("EMOTION_MODEL_DIR")
    assert ModelStore().root.name == "model"


def test_save_without_predictions_removes_stale_ones(tmp_path: Path) -> None:
    """A save without predictions leaves no earlier run's ``predictions.json`` behind (R33)."""
    dataset = _tiny_dataset(tmp_path)
    classifier = EmotionClassifier().train(dataset)
    store = ModelStore(root=tmp_path / "model")
    store.save("v1", classifier.pipeline, {}, predictions=classifier.predict(dataset).tolist())

    store.save("v1", classifier.pipeline, {})

    assert not (tmp_path / "model" / "v1" / "predictions.json").exists()
