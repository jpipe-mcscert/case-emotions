"""R1 - exactly one Plutchik emotion is assigned per record.

Well-formedness is two independent claims - one label out per record in, and that label drawn
from the eight primaries - and they fail separately: a model could return the right number of
labels from a wrong vocabulary, or the right vocabulary at the wrong cardinality. The membership
half is R2's argument, grafted here rather than restated, so the node names are `r1_base`.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy


@strategy("r1_base:s_one", consumes=["batch_predictions"])
def r1_s_one(batch_predictions: dict) -> Outcome:
    """[check] Compare the prediction count with the input row count."""
    rows, labels = batch_predictions["rows"], batch_predictions["labels"]
    if rows > 0 and len(labels) == rows:
        return Pass()
    return Fail(f"{len(labels)} labels for {rows} records")
