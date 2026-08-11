"""R6 - within a counterfactual group, text and emotion are constant."""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link


@jpipe_link("r6:s")
@jpipe(consume=["counterfactual_groups"])
def r6_s(counterfactual_groups) -> bool:
    """[check] Count the distinct text and emotion values within each group_id."""
    return all(
        len(group["texts"]) == 1 and len(group["emotions"]) == 1
        for groups in counterfactual_groups.values()
        for group in groups.values()
    )
