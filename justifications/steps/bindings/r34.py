"""R34 - the performance statistics are persisted as a self-describing record.

Two things make a record answerable, and they fail independently: it must hold the statistics the
run actually reported - a record that disagreed with the printed report would leave two versions
of the truth - and it must say which version and tier produced it, or the numbers cannot be
placed. So one leg confronts the record with the report, and the other reads the record's own
provenance keys.
"""

from __future__ import annotations

from jpipe_runner import Fail, Outcome, Pass, strategy

from steps.lib import report as report_lib

#: The keys that place a record: which version produced it, over which dataset tier.
PROVENANCE_KEYS: tuple[str, ...] = ("version", "tier")

#: The report prints three decimals, so agreement is judged at that resolution.
PRINTED_PRECISION: int = 3


@strategy("r34:s_match", consumes=["metrics_report", "metrics_record"])
def r34_s_match(metrics_report: str, metrics_record: dict) -> Outcome:
    """[check] Confront the record's statistics with the reported ones."""
    reported = report_lib.values(metrics_report)
    if not reported:
        return Fail("the report states no metric")
    differing = sorted(
        name
        for name, value in reported.items()
        if name not in metrics_record
        or round(metrics_record[name], PRINTED_PRECISION) != round(value, PRINTED_PRECISION)
    )
    if differing:
        return Fail(f"the record disagrees with the report on {differing}")
    return Pass()


@strategy("r34:s_keys", consumes=["metrics_record"])
def r34_s_keys(metrics_record: dict) -> Outcome:
    """[check] Check the record for the version and tier keys."""
    missing = [key for key in PROVENANCE_KEYS if not metrics_record.get(key)]
    if missing:
        return Fail(f"the record lacks {missing}")
    return Pass()
