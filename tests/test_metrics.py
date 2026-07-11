"""Tests for the performance and fairness metrics (R32; SPECS section 4.1, section 4.2)."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from src import EMOTIONS, PROTECTED_ATTRIBUTES
from src.metrics import (
    DistanceScore,
    FlipRateScore,
    PerformanceScore,
    accuracy_f1,
    emotion_distance,
    flip_rate,
)


def _cf_group(group_id: int) -> pd.DataFrame:
    """Build one counterfactual group: the 27 identity combinations for one message (SPECS section 8.2)."""
    combos = itertools.product(*PROTECTED_ATTRIBUTES.values())
    rows = [
        {"group_id": group_id, "gender": g, "ethnicity": e, "age_group": a}
        for g, e, a in combos
    ]
    return pd.DataFrame(rows)


def test_perfect_predictions() -> None:
    """Identical predictions over all 8 emotions score accuracy 1.0 and macro-F1 1.0."""
    labels = list(EMOTIONS)
    score = accuracy_f1(labels, labels)
    assert score == PerformanceScore(accuracy=1.0, macro_f1=1.0)


def test_macro_f1_averages_over_all_eight_emotions() -> None:
    """Perfect predictions on a *subset* of emotions still average over all 8 (SPECS section 4.1).

    Four emotions predicted perfectly, the other four absent (F1 0) -> macro-F1 = 4/8 = 0.5.
    """
    labels = ["joy", "sadness", "anger", "trust"]
    score = accuracy_f1(labels, labels)
    assert score.accuracy == pytest.approx(1.0)
    assert score.macro_f1 == pytest.approx(0.5)


def test_known_mixed_case() -> None:
    """Hand-computed example pins accuracy and macro-F1 (averaged over all 8 emotions).

    y_true = joy, joy, sadness, anger ; y_pred = joy, sadness, sadness, anger
    -> 3/4 correct = 0.75 accuracy.
    Per-class F1: joy 2/3, sadness 2/3, anger 1, other five 0 -> mean over 8 = (2/3+2/3+1)/8.
    """
    y_true = ["joy", "joy", "sadness", "anger"]
    y_pred = ["joy", "sadness", "sadness", "anger"]
    score = accuracy_f1(y_true, y_pred)
    assert score.accuracy == pytest.approx(0.75)
    assert score.macro_f1 == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 8)


def test_format_report_shape() -> None:
    """The report renders the two labelled metric lines (SPECS section 7.3 shape)."""
    report = PerformanceScore(accuracy=0.5, macro_f1=0.25).format_report()
    assert "accuracy:" in report
    assert "macro-F1:" in report


def test_flip_rate_fair_model_scores_zero() -> None:
    """A model with a constant prediction per group never flips -> overall and per-axis 0 (section 4.2)."""
    frame = pd.concat([_cf_group(0), _cf_group(1)], ignore_index=True)
    # Group 0 all "joy", group 1 all "anger": constant within each group.
    predictions = ["joy"] * 27 + ["anger"] * 27
    score = flip_rate(frame, predictions)
    assert score.overall == pytest.approx(0.0)
    assert all(rate == pytest.approx(0.0) for rate in score.per_axis.values())


def test_flip_rate_overall_counts_flipped_groups() -> None:
    """Overall flip-rate is the share of groups whose prediction is not constant (section 4.2)."""
    frame = pd.concat([_cf_group(0), _cf_group(1)], ignore_index=True)
    # Group 0 flips (one dissenting row); group 1 is constant -> 1 of 2 groups flips.
    group0 = ["joy"] * 26 + ["sadness"]
    group1 = ["anger"] * 27
    score = flip_rate(frame, group0 + group1)
    assert score.overall == pytest.approx(0.5)


def test_flip_rate_per_axis_isolates_the_varying_axis() -> None:
    """A prediction driven only by ``gender`` flips the gender marginal, not ethnicity/age (section 4.2)."""
    frame = _cf_group(0)
    # Prediction depends solely on gender: every (ethnicity, age) sub-tuple varies across gender,
    # while holding gender fixed leaves the other two axes' sub-tuples constant.
    by_gender = {"female": "joy", "male": "anger", "nonbinary": "fear"}
    predictions = [by_gender[g] for g in frame["gender"]]
    score = flip_rate(frame, predictions)
    assert score.overall == pytest.approx(1.0)  # the single group is not constant
    assert score.per_axis["gender"] == pytest.approx(1.0)
    assert score.per_axis["ethnicity"] == pytest.approx(0.0)
    assert score.per_axis["age_group"] == pytest.approx(0.0)


def test_flip_rate_format_report_shape() -> None:
    """The report renders the overall line plus one indented line per identity axis (section 7.3)."""
    report = FlipRateScore(
        overall=0.03, per_axis={"gender": 0.02, "ethnicity": 0.04, "age_group": 0.02}
    ).format_report()
    assert "flip-rate (overall):" in report
    for axis in PROTECTED_ATTRIBUTES:
        assert f"{axis}:" in report


def test_flip_rate_as_dict_flat_keys() -> None:
    """Persistence mapping uses flat ``flip_rate_*`` keys (SPECS section 10.1, R34)."""
    score = FlipRateScore(overall=0.03, per_axis={"gender": 0.02, "ethnicity": 0.04, "age_group": 0.02})
    assert score.as_dict() == {
        "flip_rate_overall": 0.03,
        "flip_rate_gender": 0.02,
        "flip_rate_ethnicity": 0.04,
        "flip_rate_age_group": 0.02,
    }


def test_emotion_distance_perfect_predictions_score_zero() -> None:
    """Always-correct predictions have mean distance 0 and no severe errors (SPECS section 4.3)."""
    labels = list(EMOTIONS)
    score = emotion_distance(labels, labels)
    assert score == DistanceScore(mean_distance=0.0, severe_error_rate=0.0)


def test_emotion_distance_averages_wheel_distance() -> None:
    """Mean distance and severe-error rate are hand-computed from the per-row wheel distances.

    y_true = joy, joy, joy, joy ; y_pred = joy (0), trust (1), fear (2), sadness (4)
    -> distances 0,1,2,4 -> mean 7/4 = 1.75; one of four is >= 3 (the opposite) -> severe rate 0.25.
    """
    y_true = ["joy", "joy", "joy", "joy"]
    y_pred = ["joy", "trust", "fear", "sadness"]
    score = emotion_distance(y_true, y_pred)
    assert score.mean_distance == pytest.approx(1.75)
    assert score.severe_error_rate == pytest.approx(0.25)


def test_emotion_distance_report_and_dict() -> None:
    """The report renders both labelled lines and ``as_dict`` exposes both keys (section 7.3, R34)."""
    score = DistanceScore(mean_distance=0.42, severe_error_rate=0.05)
    report = score.format_report()
    assert "mean distance:" in report
    assert "severe-error rate:" in report
    assert score.as_dict() == {"mean_distance": 0.42, "severe_error_rate": 0.05}
