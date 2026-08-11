"""The artifacts of the repository, read in-process.

Every fact in the assurance case comes from here. A function in this module *surfaces an
artifact* - the distributions a lock resolves, the modules a source imports, the pipeline
persisted under ``model/`` - and renders no judgement about it. The judgement is the
strategy's job, in ``steps/bindings/``.

Nothing here shells out. The argument reads the repository directly rather than delegating
to ``pytest``, so the assurance case stands on the artifacts themselves and not on the test
suite's verdicts. Where a denylist or an allowlist is restated from ``tests/``, that is
deliberate: both derive independently from SPECS section 3.3 and VALIDATION.md, and two
independent readings of one artifact are worth more to an assurance case than one shared
constant.

This module is imported, never loaded by ``jpipe-runner`` - it defines no bound node.
"""

from __future__ import annotations

import ast
import functools
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

#: Repository root - three levels up from ``justifications/steps/lib/repo.py``.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]

#: Which pipeline version is under argument. v3 is the deployable one; pointing a run at
#: v1 is how the tutorial exposes the accuracy-versus-fairness tension.
MODEL: str = os.environ.get("JPIPE_MODEL", "v2")

#: Which dataset tier the argument reads. ``rich`` is the canonical tier for meaningful
#: numbers; ``smoke`` keeps an iteration cheap.
TIER: str = os.environ.get("JPIPE_TIER", "rich")

#: The thin entry points and the classify facade (SPECS section 6).
ENTRY_POINTS: tuple[str, ...] = ("run_v1.py", "run_v2.py", "run_v3.py", "classify.py")


def _src_on_path() -> None:
    """Put the repo root on ``sys.path`` so ``import src`` resolves inside the runner."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


# --- source artifacts ----------------------------------------------------------------


def pipeline_sources() -> list[Path]:
    """The first-party pipeline source: the ``src/`` package plus the entry points."""
    return sorted((REPO_ROOT / "src").glob("*.py")) + [REPO_ROOT / n for n in ENTRY_POINTS]


def imported_modules(path: Path) -> set[str]:
    """The top-level modules one source file imports, by AST - no execution involved."""
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def pipeline_imports() -> dict[str, set[str]]:
    """The modules each pipeline source imports, keyed by file name.

    Kept per file rather than flattened, so a check can name the offending source.
    """
    return {path.name: imported_modules(path) for path in pipeline_sources()}


# --- environment artifacts -----------------------------------------------------------


def declared_packages() -> dict[str, Any]:
    """The ``[packages]`` table of the committed Pipfile: what the project asks for."""
    data = tomllib.loads((REPO_ROOT / "Pipfile").read_text(encoding="utf-8"))
    return dict(data.get("packages", {}))


def locked_distributions() -> set[str]:
    """Every runtime distribution the committed Pipfile.lock resolves, transitive ones included.

    The lock rather than the Pipfile, because the lock is the set that actually gets
    installed - a capability arriving transitively is in scope.
    """
    lock = json.loads((REPO_ROOT / "Pipfile.lock").read_text(encoding="utf-8"))
    return {name.lower() for name in lock.get("default", {})}


# --- run-produced artifacts ----------------------------------------------------------


@functools.lru_cache(maxsize=None)
def fitted_pipeline() -> Any:
    """The fitted scikit-learn pipeline persisted under ``model/<MODEL>/``.

    Raises ``FileNotFoundError`` when the version has not been trained; the evidence node
    that surfaces this artifact reports that as a failed fact, which is the honest verdict -
    an argument about a model cannot be made where no model exists.
    """
    _src_on_path()
    from src.persistence import ModelStore

    return ModelStore().load(MODEL)


def text_feature_step() -> Any:
    """The fitted text-representation step of the pipeline under argument (R7's artifact)."""
    transformers = fitted_pipeline().named_steps["features"].transformers_
    return next(transformer for name, transformer, _ in transformers if name == "text")


def classifier_step() -> Any:
    """The classifier step of the pipeline under argument, as persisted (R8's artifact)."""
    return fitted_pipeline().named_steps["classifier"]


def linear_scorers(classifier: Any) -> list[Any]:
    """Every innermost estimator that actually produces the per-emotion scores.

    The nesting differs by version (r8.jd spells it out): v1/v2 score with the classifier
    step itself, while v3 wraps a calibrated classifier whose folds each hold one fitted
    linear model. Returning a list rather than one object is what lets a check say "each
    coefficient matrix" without knowing which version it is looking at.
    """
    inner = getattr(classifier, "estimator_", classifier)
    folds = getattr(inner, "calibrated_classifiers_", None)
    if folds is None:
        return [inner]
    return [fold.estimator for fold in folds]


def emotions() -> tuple[str, ...]:
    """The eight Plutchik primaries, in the project's canonical wheel order."""
    _src_on_path()
    from src import EMOTIONS

    return EMOTIONS
