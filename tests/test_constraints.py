"""Constraint and code-quality properties enforced statically (R9, R10, R23, R25, R28, R31).

These requirements are properties of the *source and environment* rather than of a run, so they are
validated by inspecting the committed files: the dependency set and its pins, the absence of
GPU/network or generator imports in the pipeline, the ordered pipeline stage markers, and docstring
and annotation coverage. No training happens here.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

import pytest

#: Repository root - the parent of ``tests/``.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

#: The only third-party dependencies the CPU-only stack is allowed to *declare*: the modelling
#: library of SPECS section 3.3, plus the data and persistence libraries it implies - pandas for the
#: CSV schema (SPECS section 2) and joblib for artifact persistence (ADR-011).
_ALLOWED_PACKAGES: frozenset[str] = frozenset({"scikit-learn", "pandas", "joblib"})

#: Top-level modules a CPU-only, no-network pipeline must never import (R9).
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"torch", "tensorflow", "keras", "jax", "requests", "urllib", "urllib3", "http", "socket", "aiohttp"}
)

#: PyPI *distribution* names that carry a GPU or network capability (R9). Distinct from
#: ``_FORBIDDEN_IMPORTS``: that names importable modules, this names installable packages, and the
#: two differ (the CUDA runtime ships as ``nvidia-cublas-cu12``, which no source imports directly).
#: Checked against the lock rather than the Pipfile, so a capability arriving *transitively* is in
#: scope - the Pipfile declares 3 packages, the lock resolves 9.
_FORBIDDEN_DISTRIBUTIONS: frozenset[str] = frozenset(
    {"torch", "tensorflow", "keras", "jax", "jaxlib", "cupy", "triton",
     "requests", "urllib3", "httpx", "aiohttp", "boto3", "botocore"}
)

#: Distribution-name prefixes that indicate a vendored GPU runtime (R9).
_FORBIDDEN_DISTRIBUTION_PREFIXES: tuple[str, ...] = ("nvidia-", "cuda-", "rocm-")

#: The thin entry points and facade (SPECS section 6).
_ENTRY_POINTS: tuple[str, ...] = ("run_v1.py", "run_v2.py", "run_v3.py", "classify.py")

#: The one pipeline module allowed to read a CSV - the loader of SPECS section 6. Every other source
#: reaches the data through it, so the committed splits have a single point of entry (R25).
_CSV_READER: str = "data.py"


def _pipeline_sources() -> list[Path]:
    """All first-party pipeline source files: the ``src/`` package plus the entry points."""
    return sorted((_REPO_ROOT / "src").glob("*.py")) + [_REPO_ROOT / name for name in _ENTRY_POINTS]


def _imported_top_level_modules(path: Path) -> set[str]:
    """The set of top-level module names imported by a source file (via ``import``/``from``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def _called_attributes(path: Path) -> set[str]:
    """The set of attribute names invoked as ``x.name(...)`` in a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }


def _pipfile_packages() -> dict[str, object]:
    """The ``[packages]`` table of the committed ``Pipfile``."""
    data = tomllib.loads((_REPO_ROOT / "Pipfile").read_text(encoding="utf-8"))
    return data.get("packages", {})


def _locked_distributions() -> set[str]:
    """Every runtime distribution the committed ``Pipfile.lock`` resolves, transitive ones included."""
    lock = json.loads((_REPO_ROOT / "Pipfile.lock").read_text(encoding="utf-8"))
    return {name.lower() for name in lock.get("default", {})}


def test_dependencies_are_cpu_only_stack() -> None:
    """The declared dependencies are the allowed CPU-only stack, nothing heavier (R9)."""
    assert set(_pipfile_packages()) <= _ALLOWED_PACKAGES


def test_resolved_dependencies_carry_no_gpu_or_network_capability() -> None:
    """No distribution the lock resolves - transitive ones included - is GPU- or network-capable (R9)."""
    resolved = _locked_distributions()
    offending = (resolved & _FORBIDDEN_DISTRIBUTIONS) | {
        name for name in resolved if name.startswith(_FORBIDDEN_DISTRIBUTION_PREFIXES)
    }
    assert not offending, f"Pipfile.lock resolves GPU/network distribution(s) {sorted(offending)}"


def test_pipeline_imports_no_gpu_or_network_libraries() -> None:
    """No pipeline source imports a GPU or network library (R9)."""
    for path in _pipeline_sources():
        offending = _imported_top_level_modules(path) & _FORBIDDEN_IMPORTS
        assert not offending, f"{path.name} imports forbidden module(s) {sorted(offending)}"


def test_dependencies_are_pinned_to_exact_versions() -> None:
    """Every dependency pins an exact version with ``==`` (R10)."""
    for name, spec in _pipfile_packages().items():
        version = spec if isinstance(spec, str) else spec.get("version", "")
        assert version.startswith("=="), f"{name} is not pinned to an exact version: {spec!r}"


def test_lock_file_is_committed() -> None:
    """A ``Pipfile.lock`` is committed so the environment can be reconstructed exactly (R10, R11)."""
    assert (_REPO_ROOT / "Pipfile.lock").exists()


def test_generator_is_committed() -> None:
    """The dataset generator ships with the repository as a committed script (R23)."""
    assert (_REPO_ROOT / "data" / "generate.py").exists()


def test_pipeline_never_imports_the_generator() -> None:
    """No pipeline source imports the generator: runs use the committed CSVs, never regenerate (R25)."""
    for path in _pipeline_sources():
        assert "generate" not in _imported_top_level_modules(path), f"{path.name} imports the generator"


def test_only_the_loader_reads_a_csv() -> None:
    """``read_csv`` occurs only in the loader, so the splits have one point of entry (R25).

    Every other source reaches the data through ``load_split``, whose resolved paths are checked in
    ``test_dataset_integrity.py``. A second reader elsewhere would be a route around that check.
    """
    for path in _pipeline_sources():
        if path.name == _CSV_READER:
            continue
        assert "read_csv" not in _called_attributes(path), f"{path.name} reads a CSV outside the loader"


@pytest.mark.parametrize("entry_point", ("run_v1.py", "run_v2.py", "run_v3.py"))
def test_entry_point_marks_numbered_pipeline_steps(entry_point: str) -> None:
    """Each entry point marks its ordered stages with numbered ``# Step N`` comments (R28).

    Two things, because "ordered stages are identifiable" fails two ways. *Ordered*: the markers must
    read as a gapless ascending run from 1, so a gap, a reordering or a duplicate fails it. *Covered*:
    every stage that announces itself at runtime must also announce itself to a reader.

    The second check is not redundant. The first compares the markers with a run derived from the
    markers themselves, so it cannot see an omission - delete the last ``# Step N`` and the rest still
    read 1..N-1 without a gap. (Same degeneracy at zero markers, where the comparison is ``[] == []``,
    hence the non-empty assertion.) Each stage carries a ``# Step N`` comment *and* a matching
    ``logger.info("Step N ...")`` call on a separate line, so the log calls are the independent
    reference that closes it - the move R27 makes in the other direction, confronting a run's trace
    with these markers. A stage carrying neither is invisible to both; VALIDATION marks R28 (I)
    because the human reader is the final check.
    """
    source = (_REPO_ROOT / entry_point).read_text(encoding="utf-8")
    markers = [int(n) for n in re.findall(r"^\s*# Step (\d+)", source, flags=re.MULTILINE)]
    assert markers, f"{entry_point} carries no '# Step N' marker"

    # Ordered: the markers read as a gapless ascending run from 1.
    expected = list(range(1, len(markers) + 1))
    assert markers == expected, f"{entry_point} stage markers read {markers}, not {expected}"

    # Covered: every logged stage has a reader-visible marker, and vice versa.
    logged = [int(n) for n in re.findall(r"""logger\.info\(\s*["']Step (\d+)""", source)]
    assert markers == logged, (
        f"{entry_point} marks steps {markers} but logs {logged}: "
        f"unmarked {sorted(set(logged) - set(markers))}, unlogged {sorted(set(markers) - set(logged))}")


def test_src_modules_classes_and_functions_are_documented() -> None:
    """Every module, class, and function under ``src/`` has a docstring (R31)."""
    missing: list[str] = []
    for path in sorted((_REPO_ROOT / "src").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if ast.get_docstring(tree) is None:
            missing.append(f"{path.name}: module docstring")
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node) is None:
                    missing.append(f"{path.name}:{node.lineno} {node.name}")
    assert not missing, "undocumented definitions: " + "; ".join(missing)


def test_src_function_signatures_are_annotated() -> None:
    """Every function under ``src/`` annotates its parameters and its return (R31).

    The other half of self-documenting: a docstring says what a definition does, an annotation says
    what may be handed to it and what comes back (VALIDATION R31). ``self`` and ``cls`` are exempt by
    convention.
    """
    missing: list[str] = []
    for path in sorted((_REPO_ROOT / "src").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            spec = node.args
            parameters = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs]
            parameters += [a for a in (spec.vararg, spec.kwarg) if a is not None]
            for parameter in parameters:
                if parameter.arg not in ("self", "cls") and parameter.annotation is None:
                    missing.append(f"{path.name}:{node.lineno} {node.name}({parameter.arg})")
            if node.returns is None:
                missing.append(f"{path.name}:{node.lineno} {node.name} -> no return annotation")
    assert not missing, "unannotated signatures: " + "; ".join(missing)
