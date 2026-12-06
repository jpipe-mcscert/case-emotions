"""R2 - every predicted label is one of the eight Plutchik primaries."""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy


@strategy("r2:s", consumes=["predicted_labels"])
def r2_s(predicted_labels: dict) -> Outcome:
    """[check] Confront the predicted label set with the eight Plutchik primaries."""
    predicted = predicted_labels["predicted"]
    if not predicted:
        return Fail("the model predicted no label")
    outside = predicted - predicted_labels["plutchik"]
    if outside:
        return Fail(f"labels outside the eight primaries: {sorted(outside)}")
    return Pass()
