"""What R25 holds the pipeline's handling of its inputs to.

Restated here rather than imported from ``src/``: a change to the code must not redefine what the
code is held to. This module is imported, never loaded by ``jpipe-runner`` - it defines no bound node.
"""

from __future__ import annotations

#: The generator module a run must never reach for (``data/generate.py``).
GENERATOR_MODULE: str = "generate"

#: Functions that read a CSV, by name: pandas ``read_csv``, ``read_table`` and ``read_fwf``,
#: polars ``read_csv`` and ``scan_csv``, numpy ``loadtxt`` and ``genfromtxt``. A call through one
#: of these names, or an import of one under any alias, is a CSV reader.
CSV_READ_CALLS: frozenset[str] = frozenset(
    {"read_csv", "read_table", "read_fwf", "scan_csv", "loadtxt", "genfromtxt"}
)

#: The standard-library module whose readers parse CSV.
CSV_MODULE: str = "csv"

#: The one place a CSV may be read: ``Dataset.from_csv``, in ``src/data.py``.
LOADER: tuple[str, str, str] = ("data.py", "Dataset", "from_csv")
