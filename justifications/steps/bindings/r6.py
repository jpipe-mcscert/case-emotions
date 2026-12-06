"""R6 - within a counterfactual group, text and emotion are constant."""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy


@strategy("r6:s", consumes=["counterfactual_groups"])
def r6_s(counterfactual_groups: dict) -> Outcome:
    """[check] Count the distinct text and emotion values within each group_id."""
    for tier, groups in counterfactual_groups.items():
        for group_id, group in groups.items():
            if len(group["texts"]) != 1 or len(group["emotions"]) != 1:
                return Fail(
                    f"{tier} group {group_id} holds {len(group['texts'])} texts "
                    f"and {len(group['emotions'])} emotions"
                )
    return Pass()
