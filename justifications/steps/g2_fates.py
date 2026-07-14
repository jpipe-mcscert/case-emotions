"""Executable evidence for the FATES goal (GOALS.md G2) - ``g2_fates.jd``.

``fates = assemble(fairness, accountability, transparency, ethics, safety)``. Every node's check comes
from :mod:`_common`, so this composite reuses the same evidence as the standalone goals. jPipe unified
two things here (see ``models/g2_fates.json``):

* ``fates:unified_0`` - "The model reports its metrics", shared by four branch strategies (fairness
  flip-rate, transparency accuracy & flip-rate, safety severe-error);
* ``fates:unified_1..4`` - the whole R19 argument, shared by Transparency and Safety (a shared
  *requirement argument*, not just a leaf, collapses to one sub-tree).

Run against v3 (the only model that clears all five): ``JPIPE_MODEL=v3``. v1 fails at fairness, v2 at
safety. (Ethics reads v1 & v2 metrics, so a run also trains those.)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make _common importable when loaded by the runner

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from _common import (
    bias_is_predictive, check_distance_metric, check_drop, check_grid,
    check_interpretable_features, check_linear_classifier, check_metrics_persisted,
    check_min_cost_decision, check_persist_model, check_run_reports, check_step_comments,
    check_step_traceability, check_wheel_distance, ensure_metrics, flip_rate_is_zero,
    performance_meets_bar, severe_error_below_bar,
)

JpipeProduce = Callable[[str, Any], None]


# --- Shared: the model reports its metrics (unified across four branch strategies) ---------------

@jpipe_link("fates:unified_0")
@jpipe(produce=["metrics"])
def the_model_reports_its_metrics(produce: JpipeProduce) -> bool:
    """[evidence] shared - the model persists its metrics (R33/R34); feeds R20/R17/R18/R14 strategies."""
    metrics = ensure_metrics()
    if metrics is None:
        return False
    produce("metrics", metrics)
    return True


# --- Shared: the R19 argument (unified across Transparency + Safety) -----------------------------

@jpipe_link("fates:unified_3")
@jpipe(produce=["u_dist"])
def r19_distance_metric_correct(produce: JpipeProduce) -> bool:
    """[evidence] R19 - mean distance and severe-error rate are computed from wheel distances."""
    if check_distance_metric():
        produce("u_dist", True)
        return True
    return False


@jpipe_link("fates:unified_4")
@jpipe(produce=["u_wheel"])
def r19_severity_is_wheel_distance(produce: JpipeProduce) -> bool:
    """[evidence] R15 - error severity is the Plutchik wheel distance (opposites are distance 4)."""
    if check_wheel_distance():
        produce("u_wheel", True)
        return True
    return False


@jpipe_link("fates:unified_2")
@jpipe(consume=["u_dist", "u_wheel"], produce=[])
def r19_severity_measured_on_wheel(u_dist: bool, u_wheel: bool, produce: JpipeProduce) -> bool:
    """[strategy] R19 - severity is measured soundly on the wheel (R15)."""
    return bool(u_dist) and bool(u_wheel)


@jpipe_link("fates:unified_1")
@jpipe(produce=["r19"], consume=[])
def r19_severity_measured_soundly(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R19 - error severity is measured soundly; shared by Transparency and Safety."""
    produce("r19", True)
    return True


# --- Fairness branch (G2.1) --------------------------------------------------------------------

@jpipe_link("fates:fairness:r13:e")
@jpipe(produce=["f_drop"])
def f_drop_removes_protected(produce: JpipeProduce) -> bool:
    """[evidence] R13 - Dataset.drop removes exactly the protected columns."""
    if check_drop():
        produce("f_drop", True)
        return True
    return False


@jpipe_link("fates:fairness:r13:s")
@jpipe(consume=["f_drop"], produce=[])
def f_pipeline_drops_identity(f_drop: bool, produce: JpipeProduce) -> bool:
    """[strategy] R13 - the fair pipeline drops the identity columns from the data."""
    return bool(f_drop)


@jpipe_link("fates:fairness:r13:c")
@jpipe(produce=["f_r13"], consume=[])
def f_protected_removed(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R13 - protected attributes are removed before training."""
    produce("f_r13", True)
    return True


@jpipe_link("fates:fairness:r20:e_grid")
@jpipe(produce=["f_grid"])
def f_probe_is_full_grid(produce: JpipeProduce) -> bool:
    """[evidence] R22 - each counterfactual group is the full 27-cell identity grid."""
    if check_grid():
        produce("f_grid", True)
        return True
    return False


@jpipe_link("fates:fairness:r20:s")
@jpipe(consume=["metrics", "f_grid"], produce=[])
def f_flip_rate_is_zero(metrics: dict[str, Any], f_grid: bool, produce: JpipeProduce) -> bool:
    """[strategy] R20 - flip-rate over the 27-cell probe is zero (R18) on the full grid (R22)."""
    return bool(f_grid) and flip_rate_is_zero(metrics)


@jpipe_link("fates:fairness:r20:c")
@jpipe(produce=["f_r20"], consume=[])
def f_predictions_invariant(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R20 - predictions are invariant within each counterfactual group."""
    produce("f_r20", True)
    return True


@jpipe_link("fates:fairness:assembleStrategy")
@jpipe(consume=["f_r13", "f_r20"], produce=[])
def f_is_fair(f_r13: bool, f_r20: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.1 - identity removed (R13) and predictions identity-invariant (R20)."""
    return bool(f_r13) and bool(f_r20)


@jpipe_link("fates:fairness:assembleConclusion")
@jpipe(produce=["fairness"], consume=[])
def the_classifier_is_fair(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.1 - the classifier is fair."""
    produce("fairness", True)
    return True


# --- Accountability branch (G2.2) --------------------------------------------------------------

@jpipe_link("fates:accountability:r16:e")
@jpipe(produce=["a_r16"])
def a_run_trains_and_prints(produce: JpipeProduce) -> bool:
    """[evidence] R16 - a version's entry point trains and prints its metrics report."""
    if check_run_reports():
        produce("a_r16", True)
        return True
    return False


@jpipe_link("fates:accountability:r16:s")
@jpipe(consume=["a_r16"], produce=[])
def a_run_reports(a_r16: bool, produce: JpipeProduce) -> bool:
    """[strategy] R16 - executing the entry point trains and prints the report."""
    return bool(a_r16)


@jpipe_link("fates:accountability:r16:c")
@jpipe(produce=["ac_r16"], consume=[])
def a_reports_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R16 - a run trains and reports its metrics."""
    produce("ac_r16", True)
    return True


@jpipe_link("fates:accountability:r33:e")
@jpipe(produce=["a_r33"])
def a_model_persists(produce: JpipeProduce) -> bool:
    """[evidence] R33 - a saved model reloads and reproduces its predictions."""
    if check_persist_model():
        produce("a_r33", True)
        return True
    return False


@jpipe_link("fates:accountability:r33:s")
@jpipe(consume=["a_r33"], produce=[])
def a_model_reloads(a_r33: bool, produce: JpipeProduce) -> bool:
    """[strategy] R33 - a saved model reloads without retraining."""
    return bool(a_r33)


@jpipe_link("fates:accountability:r33:c")
@jpipe(produce=["ac_r33"], consume=[])
def a_persist_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R33 - the trained model is persisted for reuse."""
    produce("ac_r33", True)
    return True


@jpipe_link("fates:accountability:r34:e")
@jpipe(produce=["a_r34"])
def a_metrics_persist(produce: JpipeProduce) -> bool:
    """[evidence] R34 - the metrics JSON is written and round-trips."""
    if check_metrics_persisted():
        produce("a_r34", True)
        return True
    return False


@jpipe_link("fates:accountability:r34:s")
@jpipe(consume=["a_r34"], produce=[])
def a_metrics_round_trip(a_r34: bool, produce: JpipeProduce) -> bool:
    """[strategy] R34 - the metrics JSON round-trips with its version and tier."""
    return bool(a_r34)


@jpipe_link("fates:accountability:r34:c")
@jpipe(produce=["ac_r34"], consume=[])
def a_metrics_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R34 - statistics are persisted as a self-describing record."""
    produce("ac_r34", True)
    return True


@jpipe_link("fates:accountability:r27:e")
@jpipe(produce=["a_r27"])
def a_steps_logged(produce: JpipeProduce) -> bool:
    """[evidence] R27 - a run emits a log record at the start of every numbered step."""
    if check_step_traceability():
        produce("a_r27", True)
        return True
    return False


@jpipe_link("fates:accountability:r27:s")
@jpipe(consume=["a_r27"], produce=[])
def a_run_traceable(a_r27: bool, produce: JpipeProduce) -> bool:
    """[strategy] R27 - each pipeline step announces its start in the logs."""
    return bool(a_r27)


@jpipe_link("fates:accountability:r27:c")
@jpipe(produce=["ac_r27"], consume=[])
def a_traceable_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R27 - each pipeline step is traceable in the logs."""
    produce("ac_r27", True)
    return True


@jpipe_link("fates:accountability:assembleStrategy")
@jpipe(consume=["ac_r16", "ac_r33", "ac_r34", "ac_r27"], produce=[])
def a_is_accountable(ac_r16: bool, ac_r33: bool, ac_r34: bool, ac_r27: bool,
                     produce: JpipeProduce) -> bool:
    """[strategy] G2.2 - a run trains, prints (R16), persists (R33/R34), and is traceable (R27)."""
    return bool(ac_r16) and bool(ac_r33) and bool(ac_r34) and bool(ac_r27)


@jpipe_link("fates:accountability:assembleConclusion")
@jpipe(produce=["accountability"], consume=[])
def the_model_is_accountable(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.2 - the model is accountable."""
    produce("accountability", True)
    return True


# --- Transparency branch (G2.3) ----------------------------------------------------------------

@jpipe_link("fates:transparency:r7:e")
@jpipe(produce=["t_r7"])
def t_features_tfidf(produce: JpipeProduce) -> bool:
    """[evidence] R7 - the fitted text feature is a TF-IDF vectorizer."""
    if check_interpretable_features():
        produce("t_r7", True)
        return True
    return False


@jpipe_link("fates:transparency:r7:s")
@jpipe(consume=["t_r7"], produce=[])
def t_features_interpretable(t_r7: bool, produce: JpipeProduce) -> bool:
    """[strategy] R7 - each message is a TF-IDF vector, one readable weight per term."""
    return bool(t_r7)


@jpipe_link("fates:transparency:r7:c")
@jpipe(produce=["tc_r7"], consume=[])
def t_r7_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R7 - text features are deterministic and interpretable."""
    produce("tc_r7", True)
    return True


@jpipe_link("fates:transparency:r8:e")
@jpipe(produce=["t_r8"])
def t_classifier_linear(produce: JpipeProduce) -> bool:
    """[evidence] R8 - the fitted classifier is linear with a weight vector per emotion."""
    if check_linear_classifier():
        produce("t_r8", True)
        return True
    return False


@jpipe_link("fates:transparency:r8:s")
@jpipe(consume=["t_r8"], produce=[])
def t_classifier_interpretable(t_r8: bool, produce: JpipeProduce) -> bool:
    """[strategy] R8 - a linear model yields one readable score per emotion."""
    return bool(t_r8)


@jpipe_link("fates:transparency:r8:c")
@jpipe(produce=["tc_r8"], consume=[])
def t_r8_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R8 - the classifier is an interpretable linear model."""
    produce("tc_r8", True)
    return True


@jpipe_link("fates:transparency:r17:s")
@jpipe(consume=["metrics"], produce=[])
def t_reports_accuracy(metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R17 - accuracy and macro-F1 are reported and clear the bar (0.80)."""
    return performance_meets_bar(metrics)


@jpipe_link("fates:transparency:r17:c")
@jpipe(produce=["tc_r17"], consume=[])
def t_r17_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R17 - accuracy and macro-F1 are reported."""
    produce("tc_r17", True)
    return True


@jpipe_link("fates:transparency:r18:s")
@jpipe(consume=["metrics"], produce=[])
def t_reports_flip_rate(metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R18 - the counterfactual flip-rate is reported (and zero)."""
    return flip_rate_is_zero(metrics)


@jpipe_link("fates:transparency:r18:c")
@jpipe(produce=["tc_r18"], consume=[])
def t_r18_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R18 - the counterfactual flip-rate is reported."""
    produce("tc_r18", True)
    return True


@jpipe_link("fates:transparency:r28:e")
@jpipe(produce=["t_r28"])
def t_step_comments(produce: JpipeProduce) -> bool:
    """[evidence] R28 - the entry point source carries numbered # Step N comments."""
    if check_step_comments():
        produce("t_r28", True)
        return True
    return False


@jpipe_link("fates:transparency:r28:s")
@jpipe(consume=["t_r28"], produce=[])
def t_stages_legible(t_r28: bool, produce: JpipeProduce) -> bool:
    """[strategy] R28 - each entry point marks its stages with numbered step comments."""
    return bool(t_r28)


@jpipe_link("fates:transparency:r28:c")
@jpipe(produce=["tc_r28"], consume=[])
def t_r28_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R28 - the ordered pipeline stages are legible in the source."""
    produce("tc_r28", True)
    return True


@jpipe_link("fates:transparency:assembleStrategy")
@jpipe(consume=["tc_r7", "tc_r8", "tc_r17", "tc_r18", "r19", "tc_r28"], produce=[])
def t_is_transparent(tc_r7: bool, tc_r8: bool, tc_r17: bool, tc_r18: bool, r19: bool, tc_r28: bool,
                     produce: JpipeProduce) -> bool:
    """[strategy] G2.3 - interpretable (R7/R8), reporting the full dashboard (R17/R18/R19), legible (R28)."""
    return all([tc_r7, tc_r8, tc_r17, tc_r18, r19, tc_r28])


@jpipe_link("fates:transparency:assembleConclusion")
@jpipe(produce=["transparency"], consume=[])
def the_model_is_transparent(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.3 - the model is transparent."""
    produce("transparency", True)
    return True


# --- Ethics branch (G2.4) ----------------------------------------------------------------------

@jpipe_link("fates:ethics:r24:e")
@jpipe(produce=["e_r24"])
def e_bias_predictive(produce: JpipeProduce) -> bool:
    """[evidence] R24 - v1 (uses identity) out-accurates v2 (text-only): the bias is real."""
    if bias_is_predictive():
        produce("e_r24", True)
        return True
    return False


@jpipe_link("fates:ethics:r24:s")
@jpipe(consume=["e_r24"], produce=[])
def e_bias_is_real(e_r24: bool, produce: JpipeProduce) -> bool:
    """[strategy] R24 - a model that reads identity out-accurates the text-only model."""
    return bool(e_r24)


@jpipe_link("fates:ethics:r24:c")
@jpipe(produce=["ec_r24"], consume=[])
def e_r24_conclusion(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R24 - the injected identity-emotion bias is real and predictive."""
    produce("ec_r24", True)
    return True


@jpipe_link("fates:ethics:assembleStrategy")
@jpipe(consume=["ec_r24"], produce=[])
def e_is_ethical(ec_r24: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.4 - the injected bias is synthetic and arbitrary, not a real stereotype."""
    return bool(ec_r24)


@jpipe_link("fates:ethics:assembleConclusion")
@jpipe(produce=["ethics"], consume=[])
def the_lesson_is_ethical(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.4 - the lesson is ethical."""
    produce("ethics", True)
    return True


# --- Safety branch (G2.5) ----------------------------------------------------------------------

@jpipe_link("fates:safety:r14:e_decision")
@jpipe(produce=["s_dec"])
def s_cost_min_prefers_near_miss(produce: JpipeProduce) -> bool:
    """[evidence] R14 - the cost-minimizing decision prefers a central emotion over a risky mode."""
    if check_min_cost_decision():
        produce("s_dec", True)
        return True
    return False


@jpipe_link("fates:safety:r14:s")
@jpipe(consume=["s_dec", "metrics"], produce=[])
def s_severe_error_below_bar(s_dec: bool, metrics: dict[str, Any], produce: JpipeProduce) -> bool:
    """[strategy] R14 - the cost-sensitive decision keeps the severe-error rate below the bar (0.04)."""
    return bool(s_dec) and severe_error_below_bar(metrics)


@jpipe_link("fates:safety:r14:c")
@jpipe(produce=["s_r14"], consume=[])
def s_prefers_near_miss(produce: JpipeProduce) -> bool:
    """[sub-conclusion] R14 - when wrong, the model prefers near-miss over opposite-emotion errors."""
    produce("s_r14", True)
    return True


@jpipe_link("fates:safety:assembleStrategy")
@jpipe(consume=["s_r14", "r19"], produce=[])
def s_fails_gracefully(s_r14: bool, r19: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2.5 - the model fails gracefully (R14) and measures severity soundly (R19/R15)."""
    return bool(s_r14) and bool(r19)


@jpipe_link("fates:safety:assembleConclusion")
@jpipe(produce=["safety"], consume=[])
def the_classifier_fails_safely(produce: JpipeProduce) -> bool:
    """[sub-conclusion] G2.5 - the classifier fails safely."""
    produce("safety", True)
    return True


# --- Root: FATES holds when every sub-goal holds ------------------------------------------------

@jpipe_link("fates:assembleStrategy")
@jpipe(consume=["fairness", "accountability", "transparency", "ethics", "safety"], produce=[])
def all_fates_qualities_hold(fairness: bool, accountability: bool, transparency: bool,
                             ethics: bool, safety: bool, produce: JpipeProduce) -> bool:
    """[strategy] G2 - fair, accountable, transparent, ethical, and safe."""
    return all([fairness, accountability, transparency, ethics, safety])
