"""R24 - the injected identity-emotion bias is real and predictive.

The generator conditions only the *identity metadata* on the emotion - the text itself carries no
stereotype - so the association is exploitable only by a model that reads identity. That is what
makes the tutorial's lesson about mechanism rather than prejudice, and it is why the second leg
is an accuracy gap: if v1, which keeps the identity columns, out-accurates the text-only v2, the
bias is real and predictive. Were the gap absent, the whole fairness story would have nothing to
bite on.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import schema

#: What the generator draws from the emotion label, and must not: identity, but never the text.
BIAS_SYMBOLS: tuple[str, ...] = ("BiasAssigner", "BIAS_STRENGTH")


@jpipe_link("r24:s_gen")
@jpipe(consume=["generator_source"])
def r24_s_gen(generator_source) -> bool:
    """[check] Read which columns the generator draws from the emotion label."""
    import ast

    if not all(symbol in generator_source for symbol in BIAS_SYMBOLS):
        return False
    # The bias assigner must produce identity values and nothing else: its own source may name
    # the identity axes, but must not touch the text column.
    tree = ast.parse(generator_source)
    assigner = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "BiasAssigner"),
        None,
    )
    if assigner is None:
        return False
    body = ast.unparse(assigner)
    names_identity = any(axis in body for axis in schema.IDENTITY_AXES)
    return names_identity and '"text"' not in body and "'text'" not in body


@jpipe_link("r24:s_gap")
@jpipe(consume=["per_version_metrics"])
def r24_s_gap(per_version_metrics) -> bool:
    """[check] Confront v1's reported accuracy with v2's."""
    return per_version_metrics["v1"]["accuracy"] > per_version_metrics["v2"]["accuracy"]
