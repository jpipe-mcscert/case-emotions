"""R34 - the performance statistics are persisted as a self-describing record.

Two things make a record answerable, and they fail independently: it must hold the statistics the
run actually reported - a record that disagreed with the printed report would leave two versions
of the truth - and it must say which version and tier produced it, or the numbers cannot be
placed. So one leg confronts the record with the report, and the other reads the record's own
provenance keys.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import report as report_lib

#: The keys that place a record: which version produced it, over which dataset tier.
PROVENANCE_KEYS: tuple[str, ...] = ("version", "tier")

#: The report prints three decimals, so agreement is judged at that resolution.
PRINTED_PRECISION: int = 3


@jpipe_link("r34:s_match")
@jpipe(consume=["metrics_report", "metrics_record"])
def r34_s_match(metrics_report, metrics_record) -> bool:
    """[check] Confront the record's statistics with the reported ones."""
    reported = report_lib.values(metrics_report)
    if not reported:
        return False
    return all(
        name in metrics_record
        and round(metrics_record[name], PRINTED_PRECISION) == round(value, PRINTED_PRECISION)
        for name, value in reported.items()
    )


@jpipe_link("r34:s_keys")
@jpipe(consume=["metrics_record"])
def r34_s_keys(metrics_record) -> bool:
    """[check] Check the record for the version and tier keys."""
    return all(metrics_record.get(key) for key in PROVENANCE_KEYS)
