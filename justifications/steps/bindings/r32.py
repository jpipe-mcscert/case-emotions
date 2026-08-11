"""R32 - the load-bearing logic is covered by tests.

Coverage, not results. R32 asks whether each named unit *has* a test, not whether the suite is
green: delete `tests/test_wheel.py` and the suite still passes while R32 is violated. So this
argument reads the committed tests as source and looks for a unit nothing exercises - it never
runs them.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

#: The units R32 names, and the callables a test must reach for to be exercising each.
LOAD_BEARING: dict[str, tuple[str, ...]] = {
    "wheel distance": ("distance",),
    "accuracy / macro-F1": ("accuracy_f1",),
    "counterfactual flip-rate": ("flip_rate",),
    "emotion distance": ("emotion_distance",),
    "dataset loading": ("load_split", "from_csv"),
}


@jpipe_link("r32:s")
@jpipe(consume=["committed_tests"])
def r32_s(committed_tests) -> bool:
    """[check] Map each unit R32 names to the tests that exercise it."""
    suite = "\n".join(committed_tests.values())
    return all(
        any(f"{name}(" in suite for name in names) for names in LOAD_BEARING.values()
    )
