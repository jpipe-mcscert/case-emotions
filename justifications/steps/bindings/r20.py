"""R20 - predictions are identity-invariant within each counterfactual group.

A zero flip-rate only means something if the probe tried every identity: a partial grid could
report no flip while leaving the sensitive combination untried. So the exhaustiveness of the
probe is not assumed here but grafted in from R22, which is why the node names are `r20_base`.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo


@strategy("r20_base:s_flip", consumes=["probe_predictions"])
def r20_s_flip(probe_predictions: dict) -> Outcome:
    """[check] Confront the probe's flip-rate, overall and per axis, with zero."""
    repo.src_on_path()
    from src.metrics import flip_rate

    scored = flip_rate(probe_predictions["frame"], probe_predictions["labels"]).as_dict()
    flipped = {name: value for name, value in scored.items() if value != 0.0}
    if flipped:
        return Fail(f"predictions flip across identities: {flipped}")
    return Pass()
