"""R3 - every split has the exact column schema."""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import schema


@jpipe_link("r3:s")
@jpipe(consume=["committed_splits"])
def r3_s(committed_splits) -> bool:
    """[check] Confront each split's header with the SPECS 2.2 column sequence."""
    return all(
        tuple(frame.columns) == schema.COLUMNS for frame in committed_splits.values()
    )
