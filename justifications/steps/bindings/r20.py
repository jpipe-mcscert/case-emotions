"""R20 - predictions are identity-invariant within each counterfactual group.

A zero flip-rate only means something if the probe tried every identity: a partial grid could
report no flip while leaving the sensitive combination untried. So the exhaustiveness of the
probe is not assumed here but grafted in from R22, which is why the node names are `r20_base`.
"""

from __future__ import annotations

from collections import defaultdict

from jpipe_runner import Fail, Outcome, Pass, strategy


@strategy("r20_base:s_flip", consumes=["probe_predictions"])
def r20_s_flip(probe_predictions: dict) -> Outcome:
    """[check] Check that every counterfactual group receives a single prediction."""
    # Owned by the argument rather than delegated to src.metrics.flip_rate: no flip, overall or
    # along any one axis, is exactly one label per group, which needs no metric to see.
    frame, predicted = probe_predictions["frame"], probe_predictions["labels"]
    if len(predicted) != len(frame):
        return Fail(f"{len(predicted)} predictions for a probe of {len(frame)} rows")
    labels: dict[object, set[str]] = defaultdict(set)
    for group_id, label in zip(frame["group_id"], predicted):
        labels[group_id].add(label)
    if not labels:
        return Fail("the probe holds no group")
    flipped = sorted(group for group, seen in labels.items() if len(seen) > 1)
    if flipped:
        example = flipped[0]
        return Fail(
            f"predictions flip across identities in {len(flipped)} of {len(labels)} groups, "
            f"e.g. group {example}: {sorted(labels[example])}"
        )
    return Pass()
