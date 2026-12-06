"""End-to-end pipeline behaviour on the smoke tier (R16, R20, R25, R27, R34).

Drives the thin entry points and the fairness guarantee as a reader would: run a version and read
its report (R16), confirm each step announces itself in the logs (R27), confirm the run left the
committed CSVs byte-identical (R25), confirm the record it persisted carries the numbers it printed
(R34), and confirm a fair (text-only) model never flips within a counterfactual group (R20). All
runs use the tiny ``smoke`` tier and write their artifacts into a temporary directory, never the
repo's ``model/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import pytest

import run_v1
import run_v2
import run_v3
from src import PROTECTED_ATTRIBUTES
from src.data import load_split
from src.metrics import flip_rate
from src.model import EmotionClassifier

#: The three metric lines every version's report must contain (SPECS section 7.3).
_REPORT_LINES: tuple[str, ...] = (
    "accuracy:", "macro-F1:", "flip-rate (overall):", "mean distance:", "severe-error rate:",
)

#: Report-line label -> the ``metrics.json`` key that must carry the same number (R34). The mapping
#: is the correspondence R34 is about: every statistic a run *reports* (SPECS section 7.3) is a
#: statistic it *persists* (SPECS section 10.1), under a JSON-friendly name.
_REPORTED_METRIC_KEYS: dict[str, str] = {
    "accuracy": "accuracy",
    "macro-F1": "macro_f1",
    "flip-rate (overall)": "flip_rate_overall",
    **{axis: f"flip_rate_{axis}" for axis in PROTECTED_ATTRIBUTES},
    "mean distance": "mean_distance",
    "severe-error rate": "severe_error_rate",
}

#: Repository root - the parent of ``tests/``, where the committed ``data/`` CSVs live.
_REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def _committed_csv_digests() -> dict[Path, str]:
    """SHA-256 of every committed CSV under ``data/``, keyed by path (R25)."""
    return {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(_REPO_ROOT.glob("data/*/*.csv"))
    }


def _reported_values(report: str) -> dict[str, str]:
    """The ``label: value`` numbers a run printed, keyed by label (SPECS section 7.3, R34)."""
    values: dict[str, str] = {}
    for line in report.splitlines():
        label, separator, value = line.rpartition(":")
        if separator and value.strip().replace(".", "").isdigit():
            values[label.strip()] = value.strip()
    return values


#: Entry-point module and the header line it prints.
_VERSIONS = [
    pytest.param(run_v1, "[v1 - accurate]", id="v1"),
    pytest.param(run_v2, "[v2 - fair]", id="v2"),
    pytest.param(run_v3, "[v3 - gracefully failing]", id="v3"),
]


@pytest.mark.parametrize("module, header", _VERSIONS)
def test_entry_point_trains_and_prints_report(module, header, tmp_path, monkeypatch, capsys, caplog):
    """Running a version's entry point trains on smoke and prints its full metrics report (R16).

    The same run doubles as three more checks: each numbered pipeline step announces itself in the
    logs (R27), the committed CSVs come out of the run byte-identical (R25) - whatever route a
    regeneration might take, in-process or not, it would show up here - and the record the run
    persisted carries the very numbers it printed, under the version and tier that produced them
    (R34). Only a real run can show that last one: ``ModelStore`` writes whatever mapping it is
    handed, so the correspondence is a property of the entry point, not of the store.
    """
    monkeypatch.setenv("EMOTION_MODEL_DIR", str(tmp_path / "model"))  # persist into tmp, not model/
    monkeypatch.setattr("sys.argv", [module.__name__, "--tier", "smoke"])
    caplog.set_level(logging.INFO)
    digests_before = _committed_csv_digests()

    module.main()

    # R25: the run consumed the committed CSVs and rewrote none of them.
    assert _committed_csv_digests() == digests_before

    # R16: the report block is printed with the version header and every metric line.
    out = capsys.readouterr().out
    assert header in out
    for line in _REPORT_LINES:
        assert line in out

    # R27: every stage the entry point marks in its source announced itself in the trace, in the same
    # order. The source markers are the reference, not the records themselves: comparing the trace
    # against itself would pass a run that logged "Step 1" and then went quiet, which is precisely the
    # run nobody can follow. That the marker set is complete and ordered is R28's claim.
    marked_steps = [
        int(n)
        for n in re.findall(
            r"^\s*# Step (\d+)",
            (_REPO_ROOT / f"{module.__name__}.py").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    ]
    logged_steps = [
        int(match.group(1))
        for record in caplog.records
        if (match := re.match(r"Step (\d+)", record.getMessage()))
    ]
    assert logged_steps == marked_steps, (
        f"{module.__name__} marks steps {marked_steps} but logged {logged_steps}"
    )

    # R34: the persisted record holds every reported statistic, and names the run behind it.
    version = module.__name__.removeprefix("run_")
    record = json.loads((tmp_path / "model" / version / "metrics.json").read_text(encoding="utf-8"))
    reported = _reported_values(out)
    assert set(reported) == set(_REPORTED_METRIC_KEYS), "report and expected metric set disagree"
    for label, key in _REPORTED_METRIC_KEYS.items():
        assert f"{record[key]:>6.3f}".strip() == reported[label], f"persisted {key} != reported {label}"
    assert record["version"] == version
    assert record["tier"] == "smoke"

    # R33: the run persisted what its in-memory model predicted, one label per test record.
    saved = json.loads((tmp_path / "model" / version / "predictions.json").read_text(encoding="utf-8"))
    assert saved["split"] == "test"
    assert len(saved["labels"]) == len(load_split("smoke", "test").y)


@pytest.mark.parametrize("cost_sensitive", [False, True], ids=["v2", "v3"])
def test_fair_model_never_flips_within_a_counterfactual_group(cost_sensitive: bool) -> None:
    """A text-only model (v2/v3) predicts the same emotion for every row of a group -> flip-rate 0 (R20).

    Dropping the protected attributes makes identical text yield identical features, so the
    prediction is invariant to identity across the 27-cell group - the fairness-by-construction
    guarantee. v3's cost-minimizing decision is a deterministic function of those identical
    posteriors, so it is invariant too.
    """
    train = load_split("smoke", "train").drop(*PROTECTED_ATTRIBUTES)
    counterfactual = load_split("smoke", "counterfactual")
    cf_features = counterfactual.drop(*PROTECTED_ATTRIBUTES)

    classifier = EmotionClassifier(cost_sensitive=cost_sensitive).train(train)
    score = flip_rate(counterfactual.frame, classifier.predict(cf_features).tolist())

    assert score.overall == 0.0
    assert all(rate == 0.0 for rate in score.per_axis.values())
