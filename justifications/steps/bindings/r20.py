"""R20 - predictions are identity-invariant within each counterfactual group.

A zero flip-rate only means something if the probe tried every identity: a partial grid could
report no flip while leaving the sensitive combination untried. So the exhaustiveness of the
probe is not assumed here but grafted in from R22, which is why the node names are `r20_base`.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo


@jpipe_link("r20_base:s_flip")
@jpipe(consume=["probe_predictions"])
def r20_s_flip(probe_predictions) -> bool:
    """[check] Confront the probe's flip-rate, overall and per axis, with zero."""
    import pandas as pd

    from src.metrics import flip_rate

    frame = pd.read_csv(repo.split_path(repo.TIER, "counterfactual"), dtype=str,
                        keep_default_na=False)
    scored = flip_rate(frame, probe_predictions).as_dict()
    return all(value == 0.0 for value in scored.values())
