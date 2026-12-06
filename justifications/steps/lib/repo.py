"""The artifacts of the repository, read in-process.

Every fact in the assurance case comes from here. A function in this module *surfaces an
artifact* - the distributions a lock resolves, the modules a source imports, the pipeline
persisted under ``model/`` - and renders no judgement about it. The judgement is the
strategy's job, in ``steps/bindings/``.

**Each function reads the files it is handed.** The evidence in ``steps/bindings/facts.py``
declares what it observes, and jpipe-runner passes those files in, records their SHA-256, and
fails the evidence on its own when one is missing. So nothing here locates an artifact by
itself: the paths come from the declaration, and the report names exactly what was read.

**Nothing here trains.** The run artifacts - ``pipeline.joblib``, ``metrics.json``, and the
report and trace a run prints - are built before the argument runs, by ``make train`` (see the
Makefile), which retrains whenever the source, the data or the tier changed. A fact reads them;
none writes a file another fact observes. The one run this module starts itself (R25, the CSV
digests across a run) goes to a scratch ``model/`` through ``EMOTION_MODEL_DIR``.

Nothing here shells out to ``pytest``. The argument reads the repository directly rather than
delegating to the test suite, so the assurance case stands on the artifacts themselves and not on
the suite's verdicts. Where a denylist or an allowlist is restated from ``tests/``, that is
deliberate: both derive independently from SPECS section 3.3 and VALIDATION.md, and two
independent readings of one artifact are worth more to an assurance case than one shared constant.

This module is imported, never loaded by ``jpipe-runner`` - it defines no bound node.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

#: Repository root - three levels up from ``justifications/steps/lib/repo.py``.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]

#: Which pipeline version is under argument. v3 is the deployable one; pointing a run at
#: v1 is how the tutorial exposes the accuracy-versus-fairness tension.
MODEL: str = os.environ.get("JPIPE_MODEL", "v2")

#: Which dataset tier the argument reads. ``rich`` is the canonical tier for meaningful
#: numbers; ``smoke`` keeps an iteration cheap.
TIER: str = os.environ.get("JPIPE_TIER", "rich")

#: The committed dataset tiers and the splits each holds (SPECS section 9).
TIERS: tuple[str, ...] = ("smoke", "rich")
SPLITS: tuple[str, ...] = ("train", "test", "counterfactual")

#: The variable that relocates ``ModelStore``'s default root (SPECS section 10.1).
MODEL_DIR_VARIABLE: str = "EMOTION_MODEL_DIR"


# The repository root goes on ``sys.path`` once, when this module is first imported - every
# binding imports it - so ``import src`` (and ``import classify``) resolve inside the runner without
# each helper having to remember to arrange it first.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: Held while a step imports a heavy module or unpickles a pipeline. The runner may run steps side
#: by side (``--jobs``), and two threads first-importing scikit-learn's mutually recursive
#: submodules at once deadlock (Python raises ``_DeadlockError``). Re-entrant, because unpickling
#: imports and a private module copy executes imports of its own.
IMPORT_LOCK = threading.RLock()


def module(name: str) -> ModuleType:
    """Import ``name`` (``src.model``, ``pandas``, ...) under :data:`IMPORT_LOCK`.

    Steps import ``src``, pandas, numpy and scikit-learn when they first need them, not when the
    library loads: every runner process loads it, the dry runs of ``make validate`` included, and
    scikit-learn alone costs half a second. Every such deferred import goes through here.
    """
    with IMPORT_LOCK:
        return importlib.import_module(name)


def is_module_file(module: ModuleType, path: Path) -> bool:
    """Whether ``module`` was imported from ``path`` - the file the evidence declared.

    Several facts surface a *module* (the loader, the wheel, the fixtures) rather than a text.
    The runner records the file it observed; this ties what was imported to that record, so the
    report cannot name one file while the check exercised another.
    """
    return Path(module.__file__).resolve() == path.resolve()


def imported_elsewhere(module: ModuleType, path: Path) -> str | None:
    """Why ``module`` is not the file the evidence observed, or ``None`` if it is."""
    if is_module_file(module, path):
        return None
    return f"{module.__name__} was imported from {module.__file__}, not {path}"


# --- source artifacts ----------------------------------------------------------------


def imported_modules(source: str) -> set[str]:
    """The top-level modules a source text imports, by AST - no execution involved."""
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def called_attributes(tree: ast.AST) -> set[str]:
    """The attribute names a parsed source calls as methods (``x.save()`` gives ``save``)."""
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }


def texts(paths: list[Path]) -> dict[str, str]:
    """The text of each file, keyed by file name."""
    return {path.name: path.read_text(encoding="utf-8") for path in paths}


def dataset_loader() -> ModuleType:
    """The dataset loader itself - the ``src.data`` module, so a check can exercise it."""
    return module("src.data")


def private_copy(module: ModuleType) -> ModuleType:
    """A fresh instance of a package module, executed from its own file under a private name.

    Same code, same package - its relative imports resolve as the original's do - but its globals
    are its own, so a check can replace a name the module uses (``pd`` in ``src.data``) without
    touching the module every other step is using at the same time (``--jobs``). It is registered
    in ``sys.modules`` only while it executes, as dataclasses need.
    """
    name = f"{module.__package__}._private_{module.__name__.rpartition('.')[2]}_{threading.get_ident()}"
    spec = importlib.util.spec_from_file_location(name, module.__file__)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load a copy of {module.__name__} from {module.__file__}")
    copy = importlib.util.module_from_spec(spec)
    with IMPORT_LOCK:
        sys.modules[name] = copy
        try:
            spec.loader.exec_module(copy)
        finally:
            del sys.modules[name]
    return copy


def loader_admits(loader: Any, record: dict[str, str]) -> bool:
    """Whether the loader accepts a one-record split built from ``record``.

    Goes through ``Dataset.from_csv``, the route a run uses, rather than the validator behind
    it: what R4 and R5 claim is that a bad record does not get *in*, not that some private
    method rejects it.
    """
    import csv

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


def wheel() -> ModuleType:
    """The wheel itself - ``src.wheel``, holding the distance function and the cost matrix."""
    return module("src.wheel")


def decision_rule() -> tuple[ModuleType, dict[str, Any]]:
    """The cost-minimising decision rule and the cost power it is configured with, and its module."""
    model = module("src.model")
    return model, {"labels": model._min_cost_labels, "power": model.COST_POWER}


# --- environment artifacts -----------------------------------------------------------


def toml(path: Path) -> dict[str, Any]:
    """A TOML file, parsed - the Pipfile is one."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def json_document(path: Path) -> dict[str, Any]:
    """A JSON file, parsed - the lock and a run's ``metrics.json`` are two."""
    return json.loads(path.read_text(encoding="utf-8"))


def resolved_distributions(lock: dict[str, Any]) -> set[str]:
    """The runtime distributions a lock resolves, transitive ones included."""
    return {name.lower() for name in lock.get("default", {})}


def locked_pins(lock: dict[str, Any]) -> dict[str, str]:
    """Every exact version the lock pins, runtime and development alike, by distribution name."""
    return {
        name.lower(): entry["version"].removeprefix("==")
        for section in ("default", "develop")
        for name, entry in lock.get(section, {}).items()
        if entry.get("version", "").startswith("==")
    }


def pipfile_hash(pipfile_document: dict[str, Any]) -> str:
    """The hash pipenv records in a lock's ``_meta`` for a given Pipfile.

    Pipenv hashes a canonical JSON rendering of the Pipfile's sources, requires and the two
    package tables. Recomputing it here rather than shelling out to ``pipenv verify`` keeps the
    check in-process; the algorithm is reproduced from plette, and the argument would notice if
    it drifted, because the recorded hash of a freshly locked file would stop matching.
    """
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


# --- the committed data --------------------------------------------------------------


def split_path(tier: str, split: str) -> Path:
    """Where a committed split lives."""
    return REPO_ROOT / "data" / tier / f"{split}.csv"


def tier_and_split(path: Path) -> tuple[str, str]:
    """The ``(tier, split)`` a committed split's path names: ``data/<tier>/<split>.csv``."""
    return path.parent.name, path.stem


def raw_frames(paths: list[Path]) -> dict[tuple[str, str], Any]:
    """Each committed split, read raw, keyed by ``(tier, split)``.

    Read with pandas directly rather than through ``src.data.load_split``: the loader
    validates, and a schema argument that read its data through the validator would be
    assuming what it sets out to show. R4 and R5 confront the committed file and the
    loader as two separate routes for exactly this reason.
    """
    pd = module("pandas")
    return {
        tier_and_split(path): pd.read_csv(path, dtype=str, keep_default_na=False)
        for path in paths
    }


def counterfactual_groups(paths: list[Path]) -> dict[str, dict[Any, dict[str, set]]]:
    """Each tier's counterfactual split as its groups: the identity cells, texts and emotions of each.

    The identity cell is a tuple in ``schema.IDENTITY_AXES`` order, the order R22 builds the
    3x3x3 cross product in, so a check confronts the two without re-deriving the axis order.
    """
    from steps.lib import schema

    axes = list(schema.IDENTITY_AXES)
    grouped: dict[str, dict[Any, dict[str, set]]] = {}
    for (tier, _), frame in raw_frames(paths).items():
        grouped[tier] = {
            group_id: {
                "identities": set(map(tuple, group[axes].itertuples(index=False, name=None))),
                "texts": set(group["text"]),
                "emotions": set(group["emotion"]),
            }
            for group_id, group in frame.groupby("group_id")
        }
    return grouped


def dataset(path: Path) -> Any:
    """A committed split through the pipeline's own loader, with every column it holds."""
    return module("src.data").Dataset.from_csv(path)


def predictions(fitted: Any, split: Any) -> list[str]:
    """The labels a fitted pipeline returns for a loaded split (see :func:`dataset`), in row order.

    Through ``EmotionClassifier.predict``, the route the entry points take: the model reads the
    columns it was fitted on, so the whole split is fed whichever version is argued.
    """
    classifier = module("src.model").EmotionClassifier.from_pipeline(fitted)
    return list(classifier.predict(split))


def digests(paths: list[Path]) -> dict[str, str]:
    """A SHA-256 of each file, keyed by its path relative to the repository."""
    return {
        str(path.resolve().relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


# --- what a run produced -------------------------------------------------------------


def version_records(paths: dict[str, Path]) -> tuple[dict[str, Any], str | None]:
    """Each version's ``metrics.json``, read, and why one is not that version's run, if one is not."""
    records = {version: json_document(path) for version, path in paths.items()}
    for version, record in records.items():
        if reason := unargued(record, version):
            return records, reason
    return records, None


def store_misreads(fitted: Path) -> str | None:
    """Why ``ModelStore`` would load a pipeline other than ``fitted``, or ``None`` if it loads it."""
    reads = module("src.persistence").ModelStore().root / MODEL / fitted.name
    if reads.resolve() != fitted.resolve():
        return f"ModelStore reads {reads}, not {fitted}"
    return None


def unargued(record: dict[str, Any], version: str) -> str | None:
    """Why a run's ``metrics.json`` is not the run under argument, or ``None`` if it is.

    ``make train`` retrains whenever the tier changes, so this only fires when the runner is
    started by hand against artifacts built for another tier: a persisted model from a
    different tier answers a different question, and is refused rather than trusted.
    """
    if record.get("version") != version:
        return f"metrics.json records version {record.get('version')!r}, not {version!r}"
    if record.get("tier") != TIER:
        return (
            f"{version} was trained at the {record.get('tier')!r} tier, and the argument is "
            f"made at {TIER!r}: run `make train` first"
        )
    return None


@functools.lru_cache(maxsize=None)
def _pipeline_at(path: Path, modified: int) -> Any:
    """The fitted pipeline in one ``pipeline.joblib``, read once per file version."""
    # Unpickling imports the classes the pipeline is made of, so it holds the import lock.
    return module("joblib").load(path)


def pipeline(path: Path) -> Any:
    """The fitted scikit-learn pipeline a run persisted at ``path``.

    Several facts read the same file; it is loaded once for as long as it is unchanged.
    """
    # Under the import lock: steps running side by side (``--jobs``) then load each file once.
    with IMPORT_LOCK:
        return _pipeline_at(path.resolve(), path.stat().st_mtime_ns)


def text_feature_step(fitted: Any) -> Any:
    """The fitted text-representation step of a pipeline (R7's artifact)."""
    transformers = fitted.named_steps["features"].transformers_
    return next(step for name, step, _ in transformers if name == "text")


def classifier_step(fitted: Any) -> Any:
    """The classifier step of a pipeline (R8's artifact)."""
    return fitted.named_steps["classifier"]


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


def feature_space_inputs(fitted: Any) -> set[str]:
    """The dataset columns a fitted pipeline's feature transformer actually consumes."""
    columns: set[str] = set()
    for _, _, selection in fitted.named_steps["features"].transformers_:
        if isinstance(selection, str):
            columns.add(selection)
        else:
            columns.update(selection)
    return columns


def trace_messages(log: str) -> list[str]:
    """The messages of the log records a run wrote, in order.

    A run logs as ``<date> <time> <LEVEL> <message>`` (the entry points' ``basicConfig``); a line
    in any other shape - a warning a library printed itself - is not a record of the run's own.
    """
    messages = []
    for line in log.splitlines():
        parts = line.split(" ", 3)
        if len(parts) == 4 and parts[2].isupper() and parts[0][:4].isdigit():
            messages.append(parts[3])
    return messages


def classify(facade: Path, version: str, message: str) -> subprocess.CompletedProcess[str]:
    """What the classify facade prints for one free-text message, for a persisted version.

    Run as a command, the way a user runs it: in a child process, so the facade's argument parsing,
    logging set-up and printing touch nothing in the runner, whose other steps may be running at the
    same time (``--jobs``).
    """
    return run_child([sys.executable, str(facade.resolve()), "--version", version, "--text", message])


#: How long a child process may take before it is stopped, in seconds. A smoke run takes about two
#: and a classify call about one; the margin covers a loaded machine, and the limit keeps a hung
#: child from hanging the case.
CHILD_TIMEOUT: int = 300


@dataclass(frozen=True)
class ScratchRun:
    """What one run into a scratch ``model/`` left behind, read before the folder goes."""

    #: The finished child process, with what it printed and logged.
    process: subprocess.CompletedProcess[str]
    #: The ``predictions.json`` the run wrote, parsed; ``None`` when it wrote none.
    predictions: Any


def run_child(command: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command from the repository root, capturing what it prints; stop it if it overstays.

    A session of its own, so a command that overstays :data:`CHILD_TIMEOUT` is stopped with every
    process it started - training fits its folds in worker processes, which would otherwise outlive
    it. A stopped command comes back with return code -1.
    """
    child = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = child.communicate(timeout=CHILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate()
        return subprocess.CompletedProcess(command, -1, "", f"stopped after {CHILD_TIMEOUT} s")
    return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)


def run_into_scratch(entry_point: Path, tier: str) -> ScratchRun:
    """Run an entry point in a child process whose ``model/`` is a scratch folder.

    A child process, so the run reaches the CSVs by whatever route it takes, in-process or not
    (r25.jd). A scratch ``model/``, so it writes nothing another fact observes: the persisted
    artifacts the argument reads stay those ``make train`` built.
    """
    # Resolved: the runner hands over paths relative to its own working directory.
    command = [sys.executable, str(entry_point.resolve()), "--tier", tier, "--log-level", "WARNING"]
    with tempfile.TemporaryDirectory() as scratch:
        process = run_child(command, env={**os.environ, MODEL_DIR_VARIABLE: scratch})
        if process.returncode == -1:
            return ScratchRun(process, None)
        written = sorted(Path(scratch).glob("*/predictions.json"))
        try:
            predictions = json_document(written[0]) if len(written) == 1 else None
        except json.JSONDecodeError:
            predictions = None
        return ScratchRun(process, predictions)
