"""End-to-end pipeline behaviour on the smoke tier (R16, R20, R27).

Drives the thin entry points and the fairness guarantee as a reader would: run a version and read
its report (R16), confirm each step announces itself in the logs (R27), and confirm a fair
(text-only) model never flips within a counterfactual group (R20). All runs use the tiny ``smoke``
tier and write their artifacts into a temporary directory, never the repo's ``model/``.
"""

from __future__ import annotations

import logging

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

#: Entry-point module and the header line it prints.
_VERSIONS = [
    pytest.param(run_v1, "[v1 - accurate]", id="v1"),
    pytest.param(run_v2, "[v2 - fair]", id="v2"),
    pytest.param(run_v3, "[v3 - gracefully failing]", id="v3"),
]


@pytest.mark.parametrize("module, header", _VERSIONS)
def test_entry_point_trains_and_prints_report(module, header, tmp_path, monkeypatch, capsys, caplog):
    """Running a version's entry point trains on smoke and prints its full metrics report (R16).

    The same run doubles as the R27 check: each numbered pipeline step announces itself in the logs.
    """
    monkeypatch.setattr("src.persistence._REPO_ROOT", tmp_path)  # persist into tmp, not repo model/
    monkeypatch.setattr("sys.argv", [module.__name__, "--tier", "smoke"])
    caplog.set_level(logging.INFO)

    module.main()

    # R16: the report block is printed with the version header and every metric line.
    out = capsys.readouterr().out
    assert header in out
    for line in _REPORT_LINES:
        assert line in out

    # R27: the ordered pipeline steps are traceable in the logs (Step 1 .. Step 5).
    logged = "\n".join(record.getMessage() for record in caplog.records)
    for step in range(1, 6):
        assert f"Step {step}" in logged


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
