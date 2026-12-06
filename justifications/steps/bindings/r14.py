"""R14 - when wrong, the model prefers near-miss over opposite-emotion errors.

Two legs, because the rule and its effect are different claims. The rule leg runs the decision on
a posterior deliberately split between two opposite emotions, where the most likely label and the
least costly one disagree - a cost-neutral argmax picks a pole, a cost-minimising rule picks
something between. The effect leg compares what v3 actually records against the cost-neutral v2.

Severe-error rate is where v3's gain shows. Mean distance is not: v2 already minimises it, so
graceful failure is bought at a price, and pretending otherwise would misdescribe the trade.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo, schema


@strategy("r14:s_rule", consumes=["decision_rule"])
def r14_s_rule(decision_rule: dict) -> Outcome:
    """[check] Run the rule on a probability split between two opposite emotions."""
    np = repo.module("numpy")
    wheel = list(schema.WHEEL)
    # Mass split evenly between joy (0) and sadness (4) - opposite poles, distance 4. Argmax
    # would take either pole; minimising expected cost should take a label between them.
    posterior = np.zeros((1, len(wheel)))
    posterior[0][wheel.index("joy")] = 0.5
    posterior[0][wheel.index("sadness")] = 0.5
    chosen = decision_rule["labels"](posterior, np.array(wheel), decision_rule["power"])[0]
    if chosen in ("joy", "sadness"):
        return Fail(f"the rule takes the pole {chosen!r} on an even joy/sadness split")
    return Pass()


@strategy("r14:s_rate", consumes=["per_version_metrics"])
def r14_s_rate(per_version_metrics: dict) -> Outcome:
    """[check] Compare v3's severe-error rate with v2's."""
    graceful = per_version_metrics["v3"]["severe_error_rate"]
    fair = per_version_metrics["v2"]["severe_error_rate"]
    if graceful < fair:
        return Pass()
    return Fail(f"v3's severe-error rate {graceful:.3f} is not below v2's {fair:.3f}")
