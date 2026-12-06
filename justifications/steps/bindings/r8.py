"""R8 - the classifier scores with an interpretable linear model, one score per emotion.

Both legs read the same fact, the persisted pipeline's classifier step, and each reaches the
*innermost* estimator, because the nesting differs by version: v1/v2 score with the step
itself, while v3 wraps a calibrated classifier holding one fitted linear model per fold. That
is why the second leg speaks of *each* coefficient matrix.

Scope is the scorer, not the decision rule. v3 decides by minimum expected cost, which is not
linear in the features; whether that decision is sound is R14's claim, not this one.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo, schema


@strategy("r8:s_family", consumes=["classifier_step"])
def r8_s_family(classifier_step) -> Outcome:
    """[check] Confront the innermost estimator of the classifier step with the linear family."""
    # Imported here, not at module level: scikit-learn costs half a second to import, and every
    # runner process loads this module, including the dry runs of `make validate`.
    LinearClassifierMixin = repo.module("sklearn.linear_model._base").LinearClassifierMixin  # noqa: N806

    scorers = repo.linear_scorers(classifier_step)
    if not scorers:
        return Fail("the classifier step holds no estimator")
    nonlinear = [type(s).__name__ for s in scorers if not isinstance(s, LinearClassifierMixin)]
    if nonlinear:
        return Fail(f"not a linear classifier: {sorted(set(nonlinear))}")
    return Pass()


@strategy("r8:s_rows", consumes=["classifier_step"])
def r8_s_rows(classifier_step) -> Outcome:
    """[check] Confront each coefficient matrix's rows with the eight Plutchik emotions."""
    emotions = schema.EMOTIONS
    scorers = repo.linear_scorers(classifier_step)
    if not scorers:
        return Fail("the classifier step holds no estimator")
    for scorer in scorers:
        if scorer.coef_.shape[0] != len(emotions) or set(scorer.classes_) != set(emotions):
            return Fail(
                f"a coefficient matrix has {scorer.coef_.shape[0]} rows for classes "
                f"{sorted(scorer.classes_)}"
            )
    return Pass()
