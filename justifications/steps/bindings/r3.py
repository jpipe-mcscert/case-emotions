"""R3 - every split has the exact column schema."""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import schema


@strategy("r3:s", consumes=["committed_splits"])
def r3_s(committed_splits: dict) -> Outcome:
    """[check] Confront each split's header with the SPECS 2.2 column sequence."""
    wrong = sorted(
        f"{tier}/{split}"
        for (tier, split), frame in committed_splits.items()
        if tuple(frame.columns) != schema.COLUMNS
    )
    if wrong:
        return Fail(f"header differs from SPECS 2.2 in {wrong}")
    return Pass()
