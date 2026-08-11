"""R14 - when wrong, the model prefers near-miss over opposite-emotion errors.

Two legs, because the rule and its effect are different claims. The rule leg runs the decision on
a posterior deliberately split between two opposite emotions, where the most likely label and the
least costly one disagree - a cost-neutral argmax picks a pole, a cost-minimising rule picks
something between. The effect leg compares what v3 actually records against the cost-neutral v2.

Severe-error rate is where v3's gain shows. Mean distance is not: v2 already minimises it, so
graceful failure is bought at a price, and pretending otherwise would misdescribe the trade.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import fixtures


@jpipe_link("r14:s_rule")
@jpipe(consume=["decision_rule"])
def r14_s_rule(decision_rule) -> bool:
    """[check] Run the rule on a probability split between two opposite emotions."""
    import numpy as np

    wheel = list(fixtures.EMOTIONS)
    # Mass split evenly between joy (0) and sadness (4) - opposite poles, distance 4. Argmax
    # would take either pole; minimising expected cost should take a label between them.
    posterior = np.zeros((1, len(wheel)))
    posterior[0][wheel.index("joy")] = 0.5
    posterior[0][wheel.index("sadness")] = 0.5
    chosen = decision_rule["labels"](posterior, np.array(wheel), decision_rule["power"])[0]
    return chosen not in ("joy", "sadness")


@jpipe_link("r14:s_rate")
@jpipe(consume=["per_version_metrics"])
def r14_s_rate(per_version_metrics) -> bool:
    """[check] Compare v3's severe-error rate with v2's."""
    return (
        per_version_metrics["v3"]["severe_error_rate"]
        < per_version_metrics["v2"]["severe_error_rate"]
    )
