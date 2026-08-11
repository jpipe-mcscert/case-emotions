"""R7 - text features are deterministic and interpretable.

Both legs read the same fact, the fitted text-feature step, and each says which part of it it
reads: the step's parameters for determinism, its vocabulary and feature names for
interpretability. R7's third clause - computable on CPU with no external resources - is argued
under R9 and deliberately not restated here.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

#: Constructor parameters through which a scikit-learn transformer draws on chance. TF-IDF has
#: none of them; a stochastic text representation (hashing with a seed, a sampled projection)
#: would carry at least one.
STOCHASTIC_PARAMETERS: frozenset[str] = frozenset(
    {"random_state", "random_seed", "seed", "n_samples", "subsample", "sample_size"}
)


@jpipe_link("r7:s_det")
@jpipe(consume=["text_feature_step"])
def r7_s_det(text_feature_step) -> bool:
    """[check] Inspect the text step's parameters for a random seed or sampling component."""
    return not (set(text_feature_step.get_params()) & STOCHASTIC_PARAMETERS)


@jpipe_link("r7:s_terms")
@jpipe(consume=["text_feature_step"])
def r7_s_terms(text_feature_step) -> bool:
    """[check] Confront the feature names with the fitted vocabulary."""
    names = list(text_feature_step.get_feature_names_out())
    vocabulary = text_feature_step.vocabulary_
    return bool(names) and set(names) == set(vocabulary)
