"""R24 - the injected identity-emotion bias is real and predictive.

The generator conditions only the *identity metadata* on the emotion - the text itself carries no
stereotype - so the association is exploitable only by a model that reads identity. That is what
makes the tutorial's lesson about mechanism rather than prejudice, and it is why the second leg
is an accuracy gap: if v1, which keeps the identity columns, out-accurates the text-only v2, the
bias is real and predictive. Were the gap absent, the whole fairness story would have nothing to
bite on.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import schema

#: What the generator draws from the emotion label, and must not: identity, but never the text.
BIAS_SYMBOLS: tuple[str, ...] = ("BiasAssigner", "BIAS_STRENGTH")


@strategy("r24:s_gen", consumes=["generator_source"])
def r24_s_gen(generator_source: str) -> Outcome:
    """[check] Read which columns the generator draws from the emotion label."""
    import ast

    missing = [symbol for symbol in BIAS_SYMBOLS if symbol not in generator_source]
    if missing:
        return Fail(f"the generator does not show {missing}")
    # The bias assigner must produce identity values and nothing else: its own source may name
    # the identity axes, but must not touch the text column.
    tree = ast.parse(generator_source)
    assigner = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "BiasAssigner"),
        None,
    )
    if assigner is None:
        return Fail("the generator defines no BiasAssigner class")
    body = ast.unparse(assigner)
    if not any(axis in body for axis in schema.IDENTITY_AXES):
        return Fail("the bias assigner names no identity axis")
    if '"text"' in body or "'text'" in body:
        return Fail("the bias assigner touches the text column")
    return Pass()


@strategy("r24:s_gap", consumes=["per_version_metrics"])
def r24_s_gap(per_version_metrics: dict) -> Outcome:
    """[check] Confront v1's reported accuracy with v2's."""
    accurate = per_version_metrics["v1"]["accuracy"]
    fair = per_version_metrics["v2"]["accuracy"]
    if accurate > fair:
        return Pass()
    return Fail(f"v1's accuracy {accurate:.3f} is not above v2's {fair:.3f}")
