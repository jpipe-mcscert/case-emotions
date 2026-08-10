"""Prediction contract and model interpretability (R1, R2, R7, R8).

Trains a v1 model on the small ``smoke`` train split (all 8 emotions) and inspects both its outputs
and its fitted internals; R8 additionally trains a v3 model, because that is the version whose
classifier step is wrapped. Each training is shared across the module.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV

from src import EMOTIONS, PROTECTED_ATTRIBUTES
from src.data import load_split
from src.model import EmotionClassifier


@pytest.fixture(scope="module")
def trained_v1() -> EmotionClassifier:
    """A v1 classifier fitted once on the smoke train split (text + one-hot protected attributes)."""
    return EmotionClassifier().train(load_split("smoke", "train"))


@pytest.fixture(scope="module")
def trained_v3() -> EmotionClassifier:
    """A v3 classifier fitted once on the smoke train split - text only, calibrated, cost-minimizing."""
    return EmotionClassifier(cost_sensitive=True).train(
        load_split("smoke", "train").drop(*PROTECTED_ATTRIBUTES))


def _linear_scorers(classifier: EmotionClassifier) -> list[LogisticRegressionCV]:
    """Every linear scorer inside a fitted pipeline's classifier step (R8).

    R8 binds the *scorer*, not the decision rule, so the walk reaches through v3's wrappers to the
    innermost estimators: ``CostMinimizingClassifier`` -> ``CalibratedClassifierCV`` ->
    ``calibrated_classifiers_[k].estimator``, one per calibration fold. v1 and v2 wrap nothing, so
    their classifier step *is* the scorer and the walk returns it unchanged.

    Args:
        classifier: A fitted :class:`~src.model.EmotionClassifier`.

    Returns:
        The linear scoring estimators reachable from the pipeline's classifier step.
    """
    step = classifier.pipeline.named_steps["classifier"]
    step = getattr(step, "estimator_", step)  # unwrap v3's cost-minimizing decision
    calibrated = getattr(step, "calibrated_classifiers_", None)
    return [fold.estimator for fold in calibrated] if calibrated is not None else [step]


def test_predict_returns_exactly_one_label_per_row(trained_v1: EmotionClassifier) -> None:
    """``predict`` yields one label per input row, aligned with the split (R1)."""
    test = load_split("smoke", "test")
    predictions = trained_v1.predict(test)
    assert predictions.shape == (len(test),)


def test_classify_returns_a_single_label(trained_v1: EmotionClassifier) -> None:
    """``classify`` of one message returns exactly one emotion label (R1)."""
    label = trained_v1.classify("the room went quiet when the letter arrived")
    assert isinstance(label, str)


def test_every_prediction_is_a_plutchik_primary(trained_v1: EmotionClassifier) -> None:
    """Every predicted label is drawn from the eight Plutchik primaries (R2)."""
    predictions = trained_v1.predict(load_split("smoke", "test"))
    assert set(predictions) <= set(EMOTIONS)


def test_text_features_are_tfidf(trained_v1: EmotionClassifier) -> None:
    """The fitted text feature is a deterministic, interpretable TF-IDF vectorizer (R7)."""
    transformers = trained_v1.pipeline.named_steps["features"].transformers_
    text_transformer = next(trans for name, trans, _ in transformers if name == "text")
    assert isinstance(text_transformer, TfidfVectorizer)
    # Each dimension is a readable term/bigram - interpretability by construction.
    assert len(text_transformer.get_feature_names_out()) > 0


def test_classifier_scores_with_a_linear_model_per_emotion(
        trained_v1: EmotionClassifier, trained_v3: EmotionClassifier) -> None:
    """Every version scores with a linear model holding one weight vector per emotion (R8).

    v3 is checked too, and it is the reason this walks rather than reads the step directly: its
    classifier step is a ``CostMinimizingClassifier`` over a ``CalibratedClassifierCV``, so it has
    no ``coef_`` of its own and holds one scorer per calibration fold. Its *decision* is not linear
    in the features - that is R14's business - but the scorer underneath it still is, which is what
    R8 binds (ADR-004, and ADR-014 prices the decision only).
    """
    for version, classifier in (("v1", trained_v1), ("v3", trained_v3)):
        # The step as a whole must still score every emotion, whatever wraps it.
        step = classifier.pipeline.named_steps["classifier"]
        assert set(step.classes_) == set(EMOTIONS), f"{version}: classifier step lost an emotion"

        scorers = _linear_scorers(classifier)
        assert scorers, f"{version}: no linear scorer reachable from the classifier step"
        for scorer in scorers:
            assert isinstance(scorer, LogisticRegressionCV), (
                f"{version}: innermost estimator is {type(scorer).__name__}, not a linear model")
            assert set(scorer.classes_) == set(EMOTIONS), f"{version}: scorer lost an emotion"
            # One weight vector (a readable score) per emotion over the feature space.
            assert scorer.coef_.shape[0] == len(EMOTIONS), f"{version}: not one weight row per emotion"
            assert np.isfinite(scorer.coef_).all(), f"{version}: non-finite weights"
