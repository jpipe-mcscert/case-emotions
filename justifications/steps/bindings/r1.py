"""R1 - exactly one Plutchik emotion is assigned per record.

Well-formedness is two independent claims - one label out per record in, and that label drawn
from the eight primaries - and they fail separately: a model could return the right number of
labels from a wrong vocabulary, or the right vocabulary at the wrong cardinality. The membership
half is R2's argument, grafted here rather than restated, so the node names are `r1_base`.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link


@jpipe_link("r1_base:s_one")
@jpipe(consume=["batch_predictions"])
def r1_s_one(batch_predictions) -> bool:
    """[check] Compare the prediction count with the input row count."""
    return (
        batch_predictions["rows"] > 0
        and len(batch_predictions["labels"]) == batch_predictions["rows"]
    )
