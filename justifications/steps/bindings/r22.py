"""R22 - each counterfactual group is the full 27-cell identity grid.

Exhaustiveness is what lets a zero flip-rate mean anything: a probe covering only some identities
could report no flip while leaving the sensitive combination untried. R20 refines its evidence
with this argument for exactly that reason.
"""

from __future__ import annotations

import itertools

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import schema


@strategy("r22:s", consumes=["counterfactual_groups"])
def r22_s(counterfactual_groups: dict) -> Outcome:
    """[check] Confront each group's identity cells with the 3x3x3 cross product."""
    grid = set(
        itertools.product(*(sorted(schema.CATEGORICAL_RANGES[a]) for a in schema.IDENTITY_AXES))
    )
    if not counterfactual_groups:
        return Fail("no counterfactual group to confront")
    for tier, groups in counterfactual_groups.items():
        for group_id, group in groups.items():
            if group["identities"] != grid:
                return Fail(
                    f"{tier} group {group_id} covers {len(group['identities'])} of the 27 cells"
                )
    return Pass()
