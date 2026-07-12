"""Prediction contract and model interpretability (R1, R2, R7, R8).

Trains one v1 model on the small ``smoke`` train split (all 8 emotions) and inspects both its
outputs and its fitted internals. The single training is shared across the module.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV

from src import EMOTIONS
from src.data import load_split
from src.model import EmotionClassifier


@pytest.fixture(scope="module")
def trained_v1() -> EmotionClassifier:
    """A v1 classifier fitted once on the smoke train split (text + one-hot protected attributes)."""
    return EmotionClassifier().train(load_split("smoke", "train"))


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


def test_classifier_is_linear_with_a_score_per_emotion(trained_v1: EmotionClassifier) -> None:
    """The classifier is a linear logistic-regression model exposing one score per emotion (R8)."""
    classifier = trained_v1.pipeline.named_steps["classifier"]
    assert isinstance(classifier, LogisticRegressionCV)  # linear model
    assert set(classifier.classes_) == set(EMOTIONS)
    # One weight vector (a readable score) per emotion over the feature space.
    assert classifier.coef_.shape[0] == len(EMOTIONS)
    assert np.isfinite(classifier.coef_).all()
