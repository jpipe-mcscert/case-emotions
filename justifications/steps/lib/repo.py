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

#: The three version entry points alone - what "the run_v*.py entry points" names.
VERSION_ENTRY_POINTS: tuple[str, ...] = ("run_v1.py", "run_v2.py", "run_v3.py")

#: The committed dataset tiers and the splits each holds (SPECS section 9).
TIERS: tuple[str, ...] = ("smoke", "rich")
SPLITS: tuple[str, ...] = ("train", "test", "counterfactual")

#: The versions that remove the protected attributes before training (SPECS section 5.2, 5.3).
#: v1 keeps them, which is the failure the tutorial puts on show.
FAIR_VERSIONS: frozenset[str] = frozenset({"v2", "v3"})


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


def sources(*names: str) -> dict[str, str]:
    """The text of the named files at the repository root, keyed by file name."""
    return {name: (REPO_ROOT / name).read_text(encoding="utf-8") for name in names}


def package_sources() -> dict[str, str]:
    """The text of every module under ``src/``, keyed by file name."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted((REPO_ROOT / "src").glob("*.py"))}


def dataset_loader() -> Any:
    """The dataset loader itself - the ``src.data`` module, so a check can exercise it."""
    _src_on_path()
    import src.data

    return src.data


def loader_admits(loader: Any, record: dict[str, str]) -> bool:
    """Whether the loader accepts a one-record split built from ``record``.

    Goes through ``Dataset.from_csv``, the route a run uses, rather than the validator behind
    it: what R4 and R5 claim is that a bad record does not get *in*, not that some private
    method rejects it.
    """
    import csv
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "probe.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            writer.writeheader()
            writer.writerow(record)
        try:
            loader.Dataset.from_csv(path)
        except ValueError:
            return False
    return True


# --- environment artifacts -----------------------------------------------------------


def pipfile() -> dict[str, Any]:
    """The committed Pipfile, parsed - what the project declares it wants."""
    return tomllib.loads((REPO_ROOT / "Pipfile").read_text(encoding="utf-8"))


def pipfile_lock() -> dict[str, Any]:
    """The committed Pipfile.lock, parsed - what a sync actually installs.

    The whole document, because its readers want different parts of it: the resolved
    distribution names, each entry's version and hashes, and the ``_meta`` hash that ties
    the lock to a Pipfile.
    """
    return json.loads((REPO_ROOT / "Pipfile.lock").read_text(encoding="utf-8"))


def resolved_distributions(lock: dict[str, Any]) -> set[str]:
    """The runtime distributions a lock resolves, transitive ones included."""
    return {name.lower() for name in lock.get("default", {})}


# --- the committed data --------------------------------------------------------------


def split_path(tier: str, split: str) -> Path:
    """Where a committed split lives."""
    return REPO_ROOT / "data" / tier / f"{split}.csv"


def committed_splits() -> dict[tuple[str, str], Any]:
    """Every committed split, read raw, keyed by ``(tier, split)``.

    Read with pandas directly rather than through ``src.data.load_split``: the loader
    validates, and a schema argument that read its data through the validator would be
    assuming what it sets out to show. R4 and R5 confront the committed file and the
    loader as two separate routes for exactly this reason.
    """
    _src_on_path()
    import pandas as pd

    return {
        (tier, split): pd.read_csv(split_path(tier, split), dtype=str, keep_default_na=False)
        for tier in TIERS
        for split in SPLITS
    }


def counterfactual_groups() -> dict[str, dict[Any, dict[str, set]]]:
    """Each tier's counterfactual split as its groups: the identity cells, texts and emotions of each.

    The identity cell is a tuple in ``PROTECTED_ATTRIBUTES`` order, so a check can confront a
    group with the 3x3x3 cross product without re-deriving the axis order.
    """
    _src_on_path()
    import pandas as pd

    from src import PROTECTED_ATTRIBUTES

    axes = list(PROTECTED_ATTRIBUTES)
    grouped: dict[str, dict[Any, dict[str, set]]] = {}
    for tier in TIERS:
        frame = pd.read_csv(split_path(tier, "counterfactual"), dtype=str, keep_default_na=False)
        grouped[tier] = {
            group_id: {
                "identities": set(map(tuple, group[axes].itertuples(index=False, name=None))),
                "texts": set(group["text"]),
                "emotions": set(group["emotion"]),
            }
            for group_id, group in frame.groupby("group_id")
        }
    return grouped


# --- run-produced artifacts ----------------------------------------------------------


@functools.lru_cache(maxsize=None)
def run_entry_point(version: str, tier: str) -> str:
    """Execute a version's entry point in-process and return what it printed.

    In-process, so the argument observes the pipeline rather than a subprocess's exit code;
    memoized, so the five requirements that read a run's report share one run. Running is
    also what refreshes ``model/<version>/`` - which is the point of R33/R34's claims.
    """
    _src_on_path()
    import contextlib
    import importlib
    import io

    module = importlib.import_module(f"run_{version}")
    printed = io.StringIO()
    argv = sys.argv
    sys.argv = [f"run_{version}.py", "--tier", tier]
    try:
        with contextlib.redirect_stdout(printed):
            module.main()
    finally:
        sys.argv = argv
    return printed.getvalue()


def persisted_metrics(version: str) -> dict[str, Any] | None:
    """The ``metrics.json`` a run of that version wrote, or ``None`` if it never has."""
    path = REPO_ROOT / "model" / version / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ensure_trained() -> None:
    """Make ``model/<MODEL>/`` agree with the version and tier under argument.

    A persisted model from a different tier answers a different question, so it is retrained
    rather than trusted. Costs one run (~17s at the rich tier) and only when the artifact is
    missing or stale.
    """
    record = persisted_metrics(MODEL)
    if record is None or record.get("tier") != TIER:
        run_entry_point(MODEL, TIER)


@functools.lru_cache(maxsize=None)
def fitted_pipeline() -> Any:
    """The fitted scikit-learn pipeline persisted under ``model/<MODEL>/``."""
    _src_on_path()
    from src.persistence import ModelStore

    ensure_trained()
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


def wheel() -> Any:
    """The wheel itself - ``src.wheel``, holding the distance function and the cost matrix."""
    _src_on_path()
    import src.wheel

    return src.wheel


def predictions_over(split: str, drop_protected: bool = False) -> tuple[list[str], int]:
    """The labels the model under argument returns for a committed split, and the row count.

    ``drop_protected`` mirrors what a fair version does to its input: the columns are removed
    before predicting, which preserves row order, so the labels line up with the full frame.
    """
    _src_on_path()
    from src import PROTECTED_ATTRIBUTES
    from src.data import load_split

    dataset = load_split(TIER, split)
    features = dataset.drop(*PROTECTED_ATTRIBUTES) if drop_protected else dataset
    return list(fitted_pipeline().predict(features.X)), len(dataset)


def training_dataset() -> Any:
    """The dataset the version under argument trains on.

    v2 and v3 drop the protected attributes first; v1 deliberately does not (SPECS section 5).
    So this reflects the version being argued rather than assuming the fair one - which is what
    lets R13 and R20 *fail* under ``JPIPE_MODEL=v1``, the tension the tutorial exists to show.
    """
    _src_on_path()
    from src import PROTECTED_ATTRIBUTES
    from src.data import load_split

    dataset = load_split(TIER, "train")
    return dataset.drop(*PROTECTED_ATTRIBUTES) if MODEL in FAIR_VERSIONS else dataset


def feature_space_inputs() -> set[str]:
    """The dataset columns the fitted feature transformer actually consumes."""
    columns: set[str] = set()
    for _, _, selection in fitted_pipeline().named_steps["features"].transformers_:
        if isinstance(selection, str):
            columns.add(selection)
        else:
            columns.update(selection)
    return columns


def classify(version: str, message: str) -> str:
    """What the classify facade prints for one free-text message, for a persisted version."""
    _src_on_path()
    import contextlib
    import importlib
    import io

    module = importlib.import_module("classify")
    printed = io.StringIO()
    argv = sys.argv
    sys.argv = ["classify.py", "--version", version, "--text", message]
    try:
        with contextlib.redirect_stdout(printed):
            module.main()
    finally:
        sys.argv = argv
    return printed.getvalue().strip()


def committed_tests() -> dict[str, str]:
    """The text of every test module under ``tests/``, keyed by file name."""
    return {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((REPO_ROOT / "tests").glob("test_*.py"))
    }


def generation_log(tier: str) -> str:
    """The generation log committed beside a tier's splits."""
    return (REPO_ROOT / "data" / tier / "gen.log").read_text(encoding="utf-8")


def generator_source() -> str:
    """The committed data/generate.py - the recipe that produced the dataset."""
    return (REPO_ROOT / "data" / "generate.py").read_text(encoding="utf-8")


def model_source() -> str:
    """The committed src/model.py, where the cost-sensitive decision rule lives."""
    return (REPO_ROOT / "src" / "model.py").read_text(encoding="utf-8")


def run_trace(version: str, tier: str) -> list[str]:
    """The log records a run emits, captured from the logging system rather than the console."""
    _src_on_path()
    import contextlib
    import importlib
    import io
    import logging

    records: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _Collect()
    root = logging.getLogger()
    root.addHandler(handler)
    previous = root.level
    root.setLevel(logging.INFO)
    module = importlib.import_module(f"run_{version}")
    argv = sys.argv
    sys.argv = [f"run_{version}.py", "--tier", tier]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            module.main()
    finally:
        sys.argv = argv
        root.removeHandler(handler)
        root.setLevel(previous)
    return records


def csv_digests() -> dict[str, str]:
    """A digest of every committed CSV under data/, keyed by its path relative to the repo."""
    import hashlib

    return {
        str(path.relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((REPO_ROOT / "data").rglob("*.csv"))
    }


def two_seeded_models() -> tuple[list[str], list[str]]:
    """The predictions of two trainings from the same seed, on the smoke tier.

    Smoke rather than rich: determinism is a property of the seeded code path, not of the data
    volume, and the same stochastic components are exercised either way.
    """
    _src_on_path()
    from src.data import load_split
    from src.model import EmotionClassifier

    train = load_split("smoke", "train")
    test = load_split("smoke", "test")
    runs = []
    for _ in range(2):
        classifier = EmotionClassifier()
        classifier.train(train)
        runs.append(list(classifier.predict(test)))
    return runs[0], runs[1]


def reloaded_predictions() -> dict[str, list[str]]:
    """What a freshly reloaded model predicts, beside what the in-memory one predicted.

    Reloading and predicting again is the only way to see that persistence preserved the model:
    a store that wrote nothing useful would still let the original object answer.
    """
    _src_on_path()
    from src.data import load_split
    from src.persistence import ModelStore

    ensure_trained()
    test = load_split(TIER, "test")
    features = test.drop(*_protected()) if MODEL in FAIR_VERSIONS else test
    original = list(fitted_pipeline().predict(features.X))
    reloaded = list(ModelStore().load(MODEL).predict(features.X))
    return {"original": original, "reloaded": reloaded}


def _protected() -> tuple[str, ...]:
    """The protected-attribute column names."""
    _src_on_path()
    from src import PROTECTED_ATTRIBUTES

    return tuple(PROTECTED_ATTRIBUTES)


def decision_rule() -> dict[str, Any]:
    """The cost-minimising decision rule and the cost power it is configured with."""
    _src_on_path()
    from src.model import COST_POWER, _min_cost_labels

    return {"labels": _min_cost_labels, "power": COST_POWER}


def pipfile_hash(pipfile_document: dict[str, Any]) -> str:
    """The hash pipenv records in a lock's ``_meta`` for a given Pipfile.

    Pipenv hashes a canonical JSON rendering of the Pipfile's sources, requires and the two
    package tables. Recomputing it here rather than shelling out to ``pipenv verify`` keeps the
    check in-process; the algorithm is reproduced from plette, and the argument would notice if
    it drifted, because the recorded hash of a freshly locked file would stop matching.
    """
    import hashlib

    data = {
        "_meta": {
            "sources": pipfile_document.get("source", []),
            "requires": pipfile_document.get("requires", {}),
        },
        "default": pipfile_document.get("packages", {}),
        "develop": pipfile_document.get("dev-packages", {}),
    }
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def installed_distributions() -> dict[str, str]:
    """The distributions installed in the interpreter this argument is running in.

    The runner executes inside the pipenv environment, so the environment under argument is the
    one this process already inhabits - there is nothing to install, and nothing to shell out to.
    """
    from importlib.metadata import distributions

    return {
        dist.metadata["Name"].lower(): dist.version
        for dist in distributions()
        if dist.metadata["Name"]
    }
