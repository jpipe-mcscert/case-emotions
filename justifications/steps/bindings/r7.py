"""R7 - text features are deterministic and interpretable.

Both legs read the same fact, the fitted text-feature step, and each says which part of it it
reads: the step's parameters for determinism, its vocabulary and feature names for
interpretability. R7's third clause - computable on CPU with no external resources - is argued
under R9 and deliberately not restated here.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

#: Constructor parameters through which a scikit-learn transformer draws on chance. TF-IDF has
#: none of them; a stochastic text representation (hashing with a seed, a sampled projection)
#: would carry at least one.
STOCHASTIC_PARAMETERS: frozenset[str] = frozenset(
    {"random_state", "random_seed", "seed", "n_samples", "subsample", "sample_size"}
)


@strategy("r7:s_det", consumes=["text_feature_step"])
def r7_s_det(text_feature_step) -> Outcome:
    """[check] Inspect the text step's parameters for a random seed or sampling component."""
    stochastic = set(text_feature_step.get_params()) & STOCHASTIC_PARAMETERS
    if stochastic:
        return Fail(f"the text step draws on chance through {sorted(stochastic)}")
    return Pass()


@strategy("r7:s_terms", consumes=["text_feature_step"])
def r7_s_terms(text_feature_step) -> Outcome:
    """[check] Confront the feature names with the fitted vocabulary."""
    names = list(text_feature_step.get_feature_names_out())
    if not names:
        return Fail("the text step names no feature")
    if set(names) != set(text_feature_step.vocabulary_):
        return Fail("the feature names are not the fitted vocabulary's terms")
    return Pass()
