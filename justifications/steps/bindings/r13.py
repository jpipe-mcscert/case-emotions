"""R13 - protected attributes are removed before training.

Removal, not disuse. A pipeline that kept the columns and narrowed its transformer would satisfy
the second leg and fail the first, which is why one cannot stand in for the other: v2 is fair
because the attribute is *not there*, not because a model declines to look at it.

Under `JPIPE_MODEL=v1` both legs fail, by design - v1 keeps the columns, and that is the failure
the tutorial exists to make visible.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import schema


@strategy("r13:s_cols", consumes=["training_dataset"])
def r13_s_cols(training_dataset: set) -> Outcome:
    """[check] Confront the dropped dataset's columns with the protected-attribute set."""
    kept = training_dataset & set(schema.IDENTITY_AXES)
    if kept:
        return Fail(f"the training data still holds {sorted(kept)}")
    return Pass()


@strategy("r13:s_feats", consumes=["feature_space"])
def r13_s_feats(feature_space: set) -> Outcome:
    """[check] Confront the fitted feature space's inputs with the text column."""
    if feature_space != {"text"}:
        return Fail(f"the features are built from {sorted(feature_space)}, not text alone")
    return Pass()
