"""R27 - each pipeline step is traceable in the logs.

Traceability is a correspondence, not a count: the run's log records must line up with the stages
the entry point marks in its source - one record per marked stage, in the order the markers read.
A run that logged five records for four marked stages, marked five and logged three, or logged its
stages out of order would leave a reader unable to follow it either way - so the check confronts
the two artifacts with each other rather than either on its own.

Both sides are compared as *sequences*. The markers are R28's ordered reference, and the trace is
read in log order; reducing either to a set would let a reordered or repeated record through.
"""

from __future__ import annotations

import re

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import repo

#: The stage marker in the source, and the step record in the log.
MARKER = re.compile(r"^\s*#\s*Step\s+(\d+)\s*-", re.MULTILINE)
RECORD = re.compile(r"^Step\s+(\d+)\s")


@strategy("r27:s", consumes=["run_trace", "entry_points"])
def r27_s(run_trace: list, entry_points: dict) -> Outcome:
    """[check] Confront a run's step records with the entry point's stage markers."""
    marked = [int(n) for n in MARKER.findall(entry_points[f"run_{repo.MODEL}.py"])]
    logged = [int(match.group(1)) for record in run_trace if (match := RECORD.match(record))]
    if not marked:
        return Fail(f"run_{repo.MODEL}.py marks no stage")
    if marked != logged:
        return Fail(f"stages marked {marked}, step records logged {logged}")
    return Pass()
