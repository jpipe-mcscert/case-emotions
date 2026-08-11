"""Hand-built cases whose scores a reader can verify without running anything.

R17, R18 and R19 each apply a threshold to a reported number, and a threshold is only as
trustworthy as the metric behind it. So each of those arguments has a leg that puts the metric on
predictions whose answer is known by hand, and this module is where those cases live - the *fact*,
with the expected value beside it and the derivation written out.

Every expected value below is derived from the SPECS definition, not read off a run. That is the
point: if the implementation and the specification disagreed, this is what would notice.

The wheel positions the distances refer to (SPECS section 1.1):
``joy 0 · trust 1 · fear 2 · surprise 3 · sadness 4 · disgust 5 · anger 6 · anticipation 7``
with ``d(a, b) = min(|i - j|, 8 - |i - j|)``.
"""

from __future__ import annotations

EMOTIONS = ("joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation")

#: Decimal places at which a computed score must agree with its hand-derived expectation. The
#: expectations are exact rationals like ``(2/3 + 2/3 + 1) / 8``, so both sides are rounded -
#: rounding only the computed one compares 0.291667 with 0.29166666666666663 and always differs.
PLACES: int = 6


def agrees(actual: float, expected: float) -> bool:
    """Whether a computed score matches its hand-derived expectation."""
    return round(actual, PLACES) == round(expected, PLACES)

#: Accuracy and macro-F1 (SPECS section 4.1). Macro-F1 averages over all eight emotions, so an
#: emotion that never appears still contributes its zero - which is why the denominator is 8.
PERFORMANCE: tuple[tuple[list[str], list[str], dict[str, float]], ...] = (
    # Every prediction right: accuracy 1, and each of the eight classes scores F1 = 1.
    (list(EMOTIONS), list(EMOTIONS), {"accuracy": 1.0, "macro_f1": 1.0}),
    # 3 of 4 right -> accuracy 0.75.
    #   joy      TP=1 FP=0 FN=1 -> P=1,   R=0.5 -> F1 = 2/3
    #   sadness  TP=1 FP=1 FN=0 -> P=0.5, R=1   -> F1 = 2/3
    #   anger    TP=1 FP=0 FN=0 ->               F1 = 1
    #   the other five never appear ->            F1 = 0
    # macro-F1 = (2/3 + 2/3 + 1) / 8
    (
        ["joy", "joy", "sadness", "anger"],
        ["joy", "sadness", "sadness", "anger"],
        {"accuracy": 0.75, "macro_f1": (2 / 3 + 2 / 3 + 1.0) / 8},
    ),
)

#: Counterfactual flip-rate (SPECS section 4.2). A group flips when its predictions are not all
#: identical; the overall rate is the share of groups that flip. Each case is
#: ``(rows, predictions, expected)`` where a row is ``(group_id, gender, ethnicity, age_group)``.
FLIP_RATE: tuple[tuple[list[tuple], list[str], dict[str, float]], ...] = (
    # Two groups, both constant: nothing flips anywhere.
    (
        [(0, "female", "anglo", "young"), (0, "male", "anglo", "young"),
         (1, "female", "anglo", "young"), (1, "male", "anglo", "young")],
        ["joy", "joy", "fear", "fear"],
        {"flip_rate_overall": 0.0, "flip_rate_gender": 0.0},
    ),
    # Two groups, one of which flips with gender: 1 of 2 groups -> 0.5 overall, and the flip is
    # on the gender axis, so that axis reads 0.5 while the constant group contributes nothing.
    (
        [(0, "female", "anglo", "young"), (0, "male", "anglo", "young"),
         (1, "female", "anglo", "young"), (1, "male", "anglo", "young")],
        ["joy", "fear", "fear", "fear"],
        {"flip_rate_overall": 0.5, "flip_rate_gender": 0.5},
    ),
)

#: Mean wheel distance and severe-error rate (SPECS section 4.3). Severe means distance >= 3.
DISTANCE: tuple[tuple[list[str], list[str], dict[str, float]], ...] = (
    # Every prediction right: distance 0 everywhere, no severe error.
    (list(EMOTIONS), list(EMOTIONS), {"mean_distance": 0.0, "severe_error_rate": 0.0}),
    # joy->joy       d = 0
    # joy->trust     d = min(|0-1|, 7) = 1
    # joy->sadness   d = min(|0-4|, 4) = 4   severe
    # joy->anger     d = min(|0-6|, 2) = 2
    # mean = (0 + 1 + 4 + 2) / 4 = 1.75 ; severe (d >= 3) = 1 of 4 = 0.25
    (
        ["joy", "joy", "joy", "joy"],
        ["joy", "trust", "sadness", "anger"],
        {"mean_distance": 1.75, "severe_error_rate": 0.25},
    ),
)
