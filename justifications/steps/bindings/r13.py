"""R13 - protected attributes are removed before training.

Removal, not disuse. A pipeline that kept the columns and narrowed its transformer would satisfy
the second leg and fail the first, which is why one cannot stand in for the other: v2 is fair
because the attribute is *not there*, not because a model declines to look at it.

Under `JPIPE_MODEL=v1` both legs fail, by design - v1 keeps the columns, and that is the failure
the tutorial exists to make visible.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import schema


@jpipe_link("r13:s_cols")
@jpipe(consume=["training_dataset"])
def r13_s_cols(training_dataset) -> bool:
    """[check] Confront the dropped dataset's columns with the protected-attribute set."""
    return not (training_dataset & set(schema.IDENTITY_AXES))


@jpipe_link("r13:s_feats")
@jpipe(consume=["feature_space"])
def r13_s_feats(feature_space) -> bool:
    """[check] Confront the fitted feature space's inputs with the text column."""
    return feature_space == {"text"}
