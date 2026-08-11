"""R27 - each pipeline step is traceable in the logs.

Traceability is a correspondence, not a count: the run's log records must line up with the stages
the entry point marks in its source. A run that logged five records for four marked stages, or
marked five and logged three, would leave a reader unable to follow it either way - so the check
confronts the two artifacts with each other rather than either on its own.
"""

from __future__ import annotations

import re

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import repo

#: The stage marker in the source, and the step record in the log.
MARKER = re.compile(r"^\s*#\s*Step\s+(\d+)\s*-", re.MULTILINE)
RECORD = re.compile(r"^Step\s+(\d+)\s")


@jpipe_link("r27:s")
@jpipe(consume=["run_trace", "entry_points"])
def r27_s(run_trace, entry_points) -> bool:
    """[check] Confront a run's step records with the entry point's stage markers."""
    marked = {int(n) for n in MARKER.findall(entry_points[f"run_{repo.MODEL}.py"])}
    logged = {int(match.group(1)) for record in run_trace if (match := RECORD.match(record))}
    return bool(marked) and marked == logged
