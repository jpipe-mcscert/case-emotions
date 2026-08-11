"""R2 - every predicted label is one of the eight Plutchik primaries."""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link


@jpipe_link("r2:s")
@jpipe(consume=["predicted_labels"])
def r2_s(predicted_labels) -> bool:
    """[check] Confront the predicted label set with the eight Plutchik primaries."""
    predicted = predicted_labels["predicted"]
    return bool(predicted) and predicted <= predicted_labels["plutchik"]
