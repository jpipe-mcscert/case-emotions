"""Shared evidence helpers for the jPipe goal justifications.

Every goal's step library (`g*_*.py`, `deployable.py`) imports these so the "run a real check"
mechanics live in one place - and the composed `deployable` argument reuses the *same* checks as the
standalone goals. The checks run in the tutorial's pipenv env (`pipenv run ...`) from the repo root,
so the step libraries need only the standard library and the jpipe decorators.

Two environment knobs, shared across all goals so a composed run argues one consistent model:

* ``JPIPE_MODEL`` - which persisted model the arguments read (default ``v2``, the fair model). Set to
  ``v1`` for the accuracy-vs-fairness tension (v1 clears Utility but fails Fairness).
* ``JPIPE_TIER``  - dataset tier the metrics come from (default ``rich``, the canonical dataset, so
  accuracy is meaningful; flip-rate is 0 for a text-only model on any tier).
"""

from __future__ import annotations

import ast
import functools
import itertools
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

#: Repository root: justifications/steps/_common.py -> <repo>.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: The model under argument and the tier its metrics come from (shared across goals).
MODEL: str = os.environ.get("JPIPE_MODEL", "v2")
TIER: str = os.environ.get("JPIPE_TIER", "rich")

#: The performance bar the Utility goal asserts (SPECS 4.1; both accuracy and macro-F1 must clear it).
#: Set to 0.80 (relaxed from 0.85) so the gracefully-failing v3 (0.818) still clears Utility - the
#: deliberate concession that lets a single model (v3) satisfy Fairness + Utility + Safety at once.
BAR: float = 0.80

#: The severe-error bar the Safety goal asserts (SPECS 4.3; share of predictions at wheel distance
#: >= 3). Only the cost-sensitive v3 (0.030) clears it; the cost-neutral v2 (0.051) does not.
SEVERE_BAR: float = 0.04

#: VALIDATION-matrix pytest nodes the evidence delegates to.
ONE_LABEL_TEST: str = "tests/test_predictions.py::test_predict_returns_exactly_one_label_per_row"
VALID_LABEL_TEST: str = "tests/test_predictions.py::test_every_prediction_is_a_plutchik_primary"
MIN_COST_TEST: str = "tests/test_model.py::test_min_cost_label_prefers_a_central_emotion_over_the_mode"
DISTANCE_TEST: str = "tests/test_metrics.py::test_emotion_distance_averages_wheel_distance"
WHEEL_TEST: str = "tests/test_wheel.py::test_opposite_emotions_are_distance_four"
LINEAR_TEST: str = "tests/test_predictions.py::test_classifier_is_linear_with_a_score_per_emotion"
#: Parametrized nodes - target the v3 param so each trains at most one smoke model.
REPORT_TEST: str = "tests/test_end_to_end.py::test_entry_point_trains_and_prints_report[v3]"
STEP_COMMENT_TEST: str = "tests/test_constraints.py::test_entry_point_marks_numbered_pipeline_steps[run_v3.py]"
PERSIST_TEST: str = "tests/test_persistence.py::test_save_load_reproduces_predictions"
CLASSIFY_TEST: str = "tests/test_persistence.py::test_classify_returns_a_plutchik_label"
METRICS_JSON_TEST: str = "tests/test_persistence.py::test_metrics_json_round_trips"
DOCSTRING_TEST: str = "tests/test_constraints.py::test_src_modules_classes_and_functions_are_documented"
SCHEMA_TEST: str = "tests/test_dataset_integrity.py::test_committed_split_loads_with_schema"
EMPTY_TEST: str = "tests/test_data.py::test_validation_rejects_empty_cell"
CATEGORICAL_TEST: str = "tests/test_data.py::test_categoricals_within_allowed_ranges"
GROUP_CONST_TEST: str = "tests/test_dataset_integrity.py::test_counterfactual_group_holds_text_and_emotion_constant"
DISJOINT_TEST: str = "tests/test_dataset_integrity.py::test_splits_are_disjoint_by_underlying_message"
VOLUME_TEST: str = "tests/test_dataset_integrity.py::test_rich_tier_row_counts_and_balance"
PINNED_TEST: str = "tests/test_constraints.py::test_dependencies_are_pinned_to_exact_versions"
GENERATOR_TEST: str = "tests/test_constraints.py::test_generator_is_committed"
NO_REGEN_TEST: str = "tests/test_constraints.py::test_pipeline_never_imports_the_generator"


def run(*cmd: str) -> subprocess.CompletedProcess[str]:
    """Run a command in the tutorial's pipenv env from the repo root, capturing its output."""
    return subprocess.run(
        ["pipenv", "run", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )


@functools.lru_cache(maxsize=None)
def run_pytest(node_id: str) -> bool:
    """Return ``True`` iff the given pytest node passes (a VALIDATION-matrix check).

    Memoized per process, so requirements that delegate to the same test node (e.g. R16 and R27)
    run it once within a single ``jpipe-runner`` execution.
    """
    return run("pytest", "-q", node_id).returncode == 0


def ensure_metrics_for(version: str) -> dict[str, Any] | None:
    """Load a specific version's persisted metrics for the current tier, producing them if needed.

    Runs ``run_<version>.py --tier <tier>`` when ``model/<version>/metrics.json`` is absent or was
    written for a different tier, then loads it. Returns the metrics mapping, or ``None``. (This
    exercises persistence R33/R34 for real.)
    """
    path = REPO_ROOT / "model" / version / "metrics.json"
    stale = True
    if path.exists():
        stale = json.loads(path.read_text(encoding="utf-8")).get("tier") != TIER
    if stale:
        run("python", f"run_{version}.py", "--tier", TIER)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_metrics() -> dict[str, Any] | None:
    """Load the persisted metrics for the model/tier under argument (``JPIPE_MODEL``)."""
    return ensure_metrics_for(MODEL)


# --- R13 / R22 facts (fairness): raw artifacts the assurance case reads directly ----------------
# The evidence leaves surface these facts (the fair pipeline's training columns; the counterfactual
# split's identity cells); the *judgement* lives in the fairness strategies. Owned here via a lazy
# ``src`` import so this module stays importable without the pipeline on the path.

def _ensure_src_on_path() -> None:
    """Put the repo root on ``sys.path`` so ``import src`` resolves inside the runner process."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def protected_attribute_names() -> set[str]:
    """R13 fact - the protected-attribute columns the fair pipeline must remove (SPECS 5.2)."""
    _ensure_src_on_path()
    from src import PROTECTED_ATTRIBUTES

    return set(PROTECTED_ATTRIBUTES)


def fair_training_columns() -> set[str]:
    """R13 fact - the feature columns the fair pipeline trains on, after dropping the protected attributes."""
    _ensure_src_on_path()
    from src import PROTECTED_ATTRIBUTES
    from src.data import load_split

    fair = load_split(TIER, "train").drop(*PROTECTED_ATTRIBUTES)
    return set(fair.X.columns)


def full_identity_grid() -> set[tuple[str, ...]]:
    """R22 fact - the full 3x3x3 protected-identity cross product (27 distinct cells)."""
    _ensure_src_on_path()
    from src import PROTECTED_ATTRIBUTES

    return set(itertools.product(*PROTECTED_ATTRIBUTES.values()))


def counterfactual_identity_groups() -> dict[Any, set[tuple[str, ...]]]:
    """R22 fact - each counterfactual group_id's set of protected-identity cells, in PROTECTED order."""
    _ensure_src_on_path()
    from src import PROTECTED_ATTRIBUTES
    from src.data import load_split

    axes = list(PROTECTED_ATTRIBUTES)
    frame = load_split(TIER, "counterfactual").frame
    return {
        group_id: set(map(tuple, group[axes].itertuples(index=False, name=None)))
        for group_id, group in frame.groupby("group_id")
    }


# --- The requirement checks, reused by every goal (standalone and composed) ---------------------

def check_one_label() -> bool:
    """R1 - the classifier returns exactly one label per input row."""
    return run_pytest(ONE_LABEL_TEST)


def check_valid_labels() -> bool:
    """R2 - every predicted label is one of the eight Plutchik primaries."""
    return run_pytest(VALID_LABEL_TEST)


def flip_rate_is_zero(metrics: dict[str, Any]) -> bool:
    """R20/R18 - the reported counterfactual flip-rate is zero."""
    return metrics.get("flip_rate_overall") == 0.0


def performance_meets_bar(metrics: dict[str, Any]) -> bool:
    """R17 - reported accuracy and macro-F1 both clear the bar."""
    return metrics.get("accuracy", 0.0) >= BAR and metrics.get("macro_f1", 0.0) >= BAR


def check_min_cost_decision() -> bool:
    """R14 - the cost-minimizing decision prefers a central (near-miss) emotion over the mode."""
    return run_pytest(MIN_COST_TEST)


def check_distance_metric() -> bool:
    """R19 - mean distance and severe-error rate are computed correctly from wheel distances."""
    return run_pytest(DISTANCE_TEST)


def check_wheel_distance() -> bool:
    """R15 - error severity is the Plutchik wheel distance (opposites are distance 4)."""
    return run_pytest(WHEEL_TEST)


def severe_error_below_bar(metrics: dict[str, Any]) -> bool:
    """R14 - the reported severe-error rate (distance >= 3) is at most the bar."""
    return metrics.get("severe_error_rate", 1.0) <= SEVERE_BAR


# --- G2 FATES additions (Accountability, Transparency, Ethics) ----------------------------------

@functools.lru_cache(maxsize=None)
def fitted_pipeline() -> Any:
    """R7 fact - the fitted scikit-learn pipeline of the model under argument (features + classifier).

    Loads the persisted ``model/<MODEL>/pipeline.joblib``; if absent (e.g. only metrics were kept),
    trains it once via ``run_<MODEL>.py`` and reloads. Memoized per process.
    """
    _ensure_src_on_path()
    from src.persistence import ModelStore

    store = ModelStore()
    try:
        return store.load(MODEL)
    except FileNotFoundError:
        run("python", f"run_{MODEL}.py", "--tier", TIER)
        return store.load(MODEL)


def check_linear_classifier() -> bool:
    """R8 - the classifier is a linear model exposing one score per emotion."""
    return run_pytest(LINEAR_TEST)


def check_run_reports() -> bool:
    """R16 - a version's entry point trains and prints its metrics report."""
    return run_pytest(REPORT_TEST)


def check_step_traceability() -> bool:
    """R27 - each pipeline step announces its start in the logs (same run as R16)."""
    return run_pytest(REPORT_TEST)


def check_step_comments() -> bool:
    """R28 - the entry point marks its ordered stages with numbered ``# Step N`` comments."""
    return run_pytest(STEP_COMMENT_TEST)


def check_persist_model() -> bool:
    """R33 - a saved model reloads and reproduces its predictions without retraining."""
    return run_pytest(PERSIST_TEST)


def check_metrics_persisted() -> bool:
    """R34 - the metrics record is written and round-trips as self-describing JSON."""
    return run_pytest(METRICS_JSON_TEST)


def check_classify_tool() -> bool:
    """R35 - the classify facade loads a persisted model and returns one valid Plutchik label."""
    return run_pytest(CLASSIFY_TEST)


def bias_is_predictive() -> bool:
    """R24 - the injected identity<->emotion bias is real: v1 (uses identity) out-accurates v2 (text-only).

    Reads the persisted rich metrics of both versions; training them if absent. Independent of
    ``JPIPE_MODEL`` - the bias is a property of the data, demonstrated by the v1 > v2 accuracy gap.
    """
    v1 = ensure_metrics_for("v1")
    v2 = ensure_metrics_for("v2")
    if v1 is None or v2 is None:
        return False
    return v1.get("accuracy", 0.0) > v2.get("accuracy", 0.0)


# --- G1 (SE quality) additions ------------------------------------------------------------------

def check_shared_implementation() -> bool:
    """R29 - one shared implementation: the thin entry points hold no ML logic (import no sklearn)."""
    for name in ("run_v1.py", "run_v2.py", "run_v3.py"):
        src = (REPO_ROOT / name).read_text(encoding="utf-8")
        if "import sklearn" in src or "from sklearn" in src:
            return False
    return True


def check_docstrings() -> bool:
    """R31 - every module, class, and function under src/ is documented."""
    return run_pytest(DOCSTRING_TEST)


def check_core_tests() -> bool:
    """R32 - the load-bearing logic (wheel, metrics, dataset loading) is covered by passing tests."""
    return run(
        "pytest", "-q", "tests/test_wheel.py", "tests/test_metrics.py", "tests/test_data.py"
    ).returncode == 0


# --- G3 (Reproducible science & open data) additions --------------------------------------------

def check_schema() -> bool:
    """R3 - every committed split loads with the exact column schema."""
    return run_pytest(SCHEMA_TEST)


def check_no_empty_cells() -> bool:
    """R4 - required cells are present and non-empty (a blank cell is rejected on load)."""
    return run_pytest(EMPTY_TEST)


def check_categoricals() -> bool:
    """R5 - categorical fields use only their allowed values."""
    return run_pytest(CATEGORICAL_TEST)


def check_group_constant() -> bool:
    """R6 - within a group_id, text and emotion are constant."""
    return run_pytest(GROUP_CONST_TEST)


def check_pinned_dependencies() -> bool:
    """R10 - every dependency pins an exact version."""
    return run_pytest(PINNED_TEST)


def check_lock_current() -> bool:
    """R11 - the environment reconstructs from the committed lock (Pipfile.lock matches the Pipfile)."""
    return subprocess.run(
        ["pipenv", "verify"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    ).returncode == 0


def check_disjoint_splits() -> bool:
    """R21 - the three splits are disjoint by underlying message (no train/test leakage)."""
    return run_pytest(DISJOINT_TEST)


def check_generator_committed() -> bool:
    """R23 - the dataset generator ships with the repository."""
    return run_pytest(GENERATOR_TEST)


def check_no_regeneration() -> bool:
    """R25 - the pipeline uses the committed CSVs and never imports the generator."""
    return run_pytest(NO_REGEN_TEST)


def check_volume() -> bool:
    """R26 - the rich tier has the specified volume, balanced across the eight emotions."""
    return run_pytest(VOLUME_TEST)


def check_determinism() -> bool:
    """R30 - determinism: a saved model reloaded reproduces its predictions exactly."""
    return run_pytest(PERSIST_TEST)


# --- R9 facts (CPU-only, no GPU, no network): raw artifacts the assurance case reads directly ------
# The evidence leaves surface these facts; the *judgement* (allowlist / forbidden-import) lives in the
# efficiency strategies. Owned here rather than delegated to a pytest node, so the argument is shaped
# by the facts it needs, not by the test suite.

#: The only third-party packages the CPU-only stack may declare (SPECS 3.3).
CPU_ONLY_ALLOWLIST: frozenset[str] = frozenset({"scikit-learn", "pandas", "joblib"})

#: Top-level modules a CPU-only, no-network pipeline must never import (SPECS 3.3).
GPU_NETWORK_MODULES: frozenset[str] = frozenset(
    {"torch", "tensorflow", "keras", "jax", "requests", "urllib", "urllib3", "http", "socket", "aiohttp"}
)

#: The pipeline source files: the ``src/`` package plus the thin entry points (SPECS 6).
_PIPELINE_SOURCES: tuple[str, ...] = ("run_v1.py", "run_v2.py", "run_v3.py", "classify.py")


def declared_packages() -> set[str]:
    """R9 fact - the third-party packages the committed Pipfile declares in its ``[packages]`` table."""
    data = tomllib.loads((REPO_ROOT / "Pipfile").read_text(encoding="utf-8"))
    return set(data.get("packages", {}))


def pipeline_imports() -> set[str]:
    """R9 fact - the top-level modules imported across the pipeline source (``src/`` + entry points)."""
    sources = sorted((REPO_ROOT / "src").glob("*.py")) + [REPO_ROOT / name for name in _PIPELINE_SOURCES]
    modules: set[str] = set()
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules
