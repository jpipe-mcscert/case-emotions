"""Deployable bindings (shared) - generated from models/deployable.json (one node = one @jpipe_link).
Part of the single entry point `deployable`; loaded together via `-l 'steps/deployable/*.py'`.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Callable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link
from _common import bias_is_predictive, check_determinism, check_disjoint_splits, check_distance_metric, check_linear_classifier, check_metrics_persisted, check_no_regeneration, check_persist_model, check_run_reports, check_shared_implementation, check_step_comments, check_step_traceability, check_volume, check_wheel_distance, counterfactual_identity_groups, ensure_metrics, fitted_pipeline, flip_rate_is_zero, full_identity_grid, performance_meets_bar
JpipeProduce = Callable[[str, Any], None]


# R22 (27-cell grid completeness) is shared: it is rigor's own claim (G7) *and*, via `refine`, the
# evidence that discharges R20's counterfactual invariance under fairness (G2.1). `assemble` unified
# the two identical sub-trees into this single R22 argument, so check_grid runs once and supports
# both goals. unified_10 (sub-conclusion) is consumed by both rigor and fairness's r20 strategy.
@jpipe_link("deployable:unified_10")
@jpipe(produce=["a_unified_10"], consume=[])
def unified_10(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The counterfactual probe is the full 27-cell grid (R22)"""
    produce("a_unified_10", True)
    return True


@jpipe_link("deployable:unified_11")
@jpipe(consume=['a_unified_12'], produce=[])
def unified_11(a_unified_12, produce: JpipeProduce) -> bool:
    """[strategy] Every group is exactly the full 3x3x3 identity cross product - 27 distinct cells"""
    grid = full_identity_grid()
    return bool(a_unified_12) and all(cells == grid for cells in a_unified_12.values())


@jpipe_link("deployable:unified_12")
@jpipe(produce=["a_unified_12"])
def unified_12(produce: JpipeProduce) -> bool:
    """[evidence] The committed counterfactual split and its protected-identity cells per group_id"""
    groups = counterfactual_identity_groups()
    produce("a_unified_12", groups)
    return bool(groups)


@jpipe_link("deployable:assembleStrategy")
@jpipe(consume=['a_se_quality_assembleConclusion', 'a_fates_assembleConclusion', 'a_reproducible_science_assembleConclusion', 'a_utility_assembleConclusion', 'a_pedagogy_assembleConclusion', 'a_efficiency_assembleConclusion', 'a_rigor_assembleConclusion'], produce=[])
def assembleStrategy(a_se_quality_assembleConclusion, a_fates_assembleConclusion, a_reproducible_science_assembleConclusion, a_utility_assembleConclusion, a_pedagogy_assembleConclusion, a_efficiency_assembleConclusion, a_rigor_assembleConclusion, produce: JpipeProduce) -> bool:
    """[strategy] Every quality goal holds"""
    return all([a_se_quality_assembleConclusion, a_fates_assembleConclusion, a_reproducible_science_assembleConclusion, a_utility_assembleConclusion, a_pedagogy_assembleConclusion, a_efficiency_assembleConclusion, a_rigor_assembleConclusion])


@jpipe_link("deployable:unified_0")
@jpipe(produce=["a_unified_0"], consume=[])
def unified_0(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The three versions share one implementation (R29)"""
    produce("a_unified_0", True)
    return True


@jpipe_link("deployable:unified_1")
@jpipe(consume=['a_unified_2'], produce=[])
def unified_1(a_unified_2, produce: JpipeProduce) -> bool:
    """[strategy] All logic lives in src/; each thin entry point only configures its version"""
    return all([a_unified_2])


@jpipe_link("deployable:unified_13")
@jpipe(produce=["a_unified_13"], consume=[])
def unified_13(produce: JpipeProduce) -> bool:
    """[sub-conclusion] A run trains and reports its metrics (R16)"""
    produce("a_unified_13", True)
    return True


@jpipe_link("deployable:unified_14")
@jpipe(consume=['a_unified_15'], produce=[])
def unified_14(a_unified_15, produce: JpipeProduce) -> bool:
    """[strategy] Executing the entry point trains on the training split and prints the report"""
    return all([a_unified_15])


@jpipe_link("deployable:unified_15")
@jpipe(produce=["a_unified_15"])
def unified_15(produce: JpipeProduce) -> bool:
    """[evidence] The entry point run trains and prints its metrics report"""
    if check_run_reports():
        produce("a_unified_15", True)
        return True
    return False


@jpipe_link("deployable:unified_16")
@jpipe(produce=["a_unified_16"], consume=[])
def unified_16(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The trained model is persisted for reuse (R33)"""
    produce("a_unified_16", True)
    return True


@jpipe_link("deployable:unified_17")
@jpipe(consume=['a_unified_18'], produce=[])
def unified_17(a_unified_18, produce: JpipeProduce) -> bool:
    """[strategy] A saved model reloads and reproduces its predictions without retraining"""
    return all([a_unified_18])


@jpipe_link("deployable:unified_18")
@jpipe(produce=["a_unified_18"])
def unified_18(produce: JpipeProduce) -> bool:
    """[evidence] A persisted model round-trips its predictions"""
    if check_persist_model():
        produce("a_unified_18", True)
        return True
    return False


@jpipe_link("deployable:unified_19")
@jpipe(produce=["a_unified_19"], consume=[])
def unified_19(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The performance statistics are persisted as a self-describing record (R34)"""
    produce("a_unified_19", True)
    return True


@jpipe_link("deployable:unified_20")
@jpipe(consume=['a_unified_21'], produce=[])
def unified_20(a_unified_21, produce: JpipeProduce) -> bool:
    """[strategy] The metrics JSON is written and round-trips with its version and tier"""
    return all([a_unified_21])


@jpipe_link("deployable:unified_21")
@jpipe(produce=["a_unified_21"])
def unified_21(produce: JpipeProduce) -> bool:
    """[evidence] The metrics record round-trips as JSON"""
    if check_metrics_persisted():
        produce("a_unified_21", True)
        return True
    return False


@jpipe_link("deployable:unified_22")
@jpipe(produce=["a_unified_22"], consume=[])
def unified_22(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Text features are deterministic and interpretable (R7)"""
    produce("a_unified_22", True)
    return True


@jpipe_link("deployable:unified_2")
@jpipe(produce=["a_unified_2"])
def unified_2(produce: JpipeProduce) -> bool:
    """[evidence] The entry points carry no ML logic (they import no sklearn)"""
    if check_shared_implementation():
        produce("a_unified_2", True)
        return True
    return False


@jpipe_link("deployable:unified_23")
@jpipe(consume=['a_unified_24'], produce=[])
def unified_23(a_unified_24, produce: JpipeProduce) -> bool:
    """[strategy] The pipeline's text step is a TF-IDF vectorizer with one readable weight per term"""
    from sklearn.feature_extraction.text import TfidfVectorizer

    transformers = a_unified_24.named_steps["features"].transformers_
    text = next(trans for name, trans, _ in transformers if name == "text")
    return isinstance(text, TfidfVectorizer) and len(text.get_feature_names_out()) > 0


@jpipe_link("deployable:unified_24")
@jpipe(produce=["a_unified_24"])
def unified_24(produce: JpipeProduce) -> bool:
    """[evidence] The fitted pipeline of the model under argument and its text-feature step"""
    pipeline = fitted_pipeline()
    produce("a_unified_24", pipeline)
    return pipeline is not None


@jpipe_link("deployable:unified_25")
@jpipe(produce=["a_unified_25"], consume=[])
def unified_25(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The classifier is an interpretable linear model (R8)"""
    produce("a_unified_25", True)
    return True


@jpipe_link("deployable:unified_26")
@jpipe(consume=['a_unified_27'], produce=[])
def unified_26(a_unified_27, produce: JpipeProduce) -> bool:
    """[strategy] A linear logistic regression yields one readable score per emotion"""
    return all([a_unified_27])


@jpipe_link("deployable:unified_27")
@jpipe(produce=["a_unified_27"])
def unified_27(produce: JpipeProduce) -> bool:
    """[evidence] The fitted classifier is linear with a weight vector per emotion"""
    if check_linear_classifier():
        produce("a_unified_27", True)
        return True
    return False


@jpipe_link("deployable:unified_28")
@jpipe(produce=["a_unified_28"], consume=[])
def unified_28(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Accuracy and macro-F1 meet the bar (R17)"""
    produce("a_unified_28", True)
    return True


@jpipe_link("deployable:unified_29")
@jpipe(consume=['metrics'], produce=[])
def unified_29(metrics, produce: JpipeProduce) -> bool:
    """[strategy] Accuracy and macro-F1 are both at least 0.80 on the test split"""
    return performance_meets_bar(metrics)


@jpipe_link("deployable:unified_30")
@jpipe(produce=["a_unified_30"], consume=[])
def unified_30(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The counterfactual flip-rate is reported (R18)"""
    produce("a_unified_30", True)
    return True


@jpipe_link("deployable:unified_31")
@jpipe(consume=['metrics'], produce=[])
def unified_31(metrics, produce: JpipeProduce) -> bool:
    """[strategy] The reported flip-rate over the counterfactual groups is available (and zero)"""
    return flip_rate_is_zero(metrics)


@jpipe_link("deployable:unified_32")
@jpipe(produce=["a_unified_32"], consume=[])
def unified_32(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Error severity is measured soundly on the wheel (R19)"""
    produce("a_unified_32", True)
    return True


@jpipe_link("deployable:unified_3")
@jpipe(produce=["a_unified_3"], consume=[])
def unified_3(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The ordered pipeline stages are legible in the source (R28)"""
    produce("a_unified_3", True)
    return True


@jpipe_link("deployable:unified_33")
@jpipe(consume=['a_unified_34', 'a_unified_35'], produce=[])
def unified_33(a_unified_34, a_unified_35, produce: JpipeProduce) -> bool:
    """[strategy] Mean distance and severe-error rate are computed from wheel distances"""
    return all([a_unified_34, a_unified_35])


@jpipe_link("deployable:unified_34")
@jpipe(produce=["a_unified_34"])
def unified_34(produce: JpipeProduce) -> bool:
    """[evidence] The emotion-distance metric is computed correctly"""
    if check_distance_metric():
        produce("a_unified_34", True)
        return True
    return False


# R19's wheel-distance evidence is refined by R15: instead of a bare leaf, "severity IS the wheel
# distance" is argued as its own sub-tree - unified_35 (R15 conclusion) <- unified_36 (strategy) <-
# unified_37 (evidence / check_wheel_distance). r19 is shared, so this R15 argument is unified once and
# supports safety, transparency, rigor, and pedagogy alike.
@jpipe_link("deployable:unified_35")
@jpipe(produce=["a_unified_35"], consume=[])
def unified_35(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Error severity is the Plutchik wheel distance (R15)"""
    produce("a_unified_35", True)
    return True


@jpipe_link("deployable:unified_36")
@jpipe(consume=['a_unified_37'], produce=[])
def unified_36(a_unified_37, produce: JpipeProduce) -> bool:
    """[strategy] Misclassification cost is min(|i-j|, 8-|i-j|) over wheel positions"""
    return all([a_unified_37])


@jpipe_link("deployable:unified_37")
@jpipe(produce=["a_unified_37"])
def unified_37(produce: JpipeProduce) -> bool:
    """[evidence] A wheel-distance check (opposites are distance 4) passes"""
    if check_wheel_distance():
        produce("a_unified_37", True)
        return True
    return False


@jpipe_link("deployable:unified_38")
@jpipe(produce=["a_unified_38"], consume=[])
def unified_38(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The injected identity-emotion bias is real and predictive (R24)"""
    produce("a_unified_38", True)
    return True


@jpipe_link("deployable:unified_39")
@jpipe(consume=['a_unified_40'], produce=[])
def unified_39(a_unified_40, produce: JpipeProduce) -> bool:
    """[strategy] A model that reads identity (v1) out-accurates the text-only model (v2)"""
    return all([a_unified_40])


@jpipe_link("deployable:unified_40")
@jpipe(produce=["a_unified_40"])
def unified_40(produce: JpipeProduce) -> bool:
    """[evidence] v1 and v2 report their accuracy"""
    if bias_is_predictive():
        produce("a_unified_40", True)
        return True
    return False


@jpipe_link("deployable:unified_41")
@jpipe(produce=["a_unified_41"], consume=[])
def unified_41(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The pipeline treats the committed CSVs as fixed inputs (R25)"""
    produce("a_unified_41", True)
    return True


@jpipe_link("deployable:unified_42")
@jpipe(consume=['a_unified_43'], produce=[])
def unified_42(a_unified_43, produce: JpipeProduce) -> bool:
    """[strategy] No pipeline source imports the generator, so a run never regenerates the data"""
    return all([a_unified_43])


@jpipe_link("deployable:unified_43")
@jpipe(produce=["a_unified_43"])
def unified_43(produce: JpipeProduce) -> bool:
    """[evidence] An import check confirms the pipeline never imports the generator"""
    if check_no_regeneration():
        produce("a_unified_43", True)
        return True
    return False


@jpipe_link("deployable:unified_44")
@jpipe(produce=["a_unified_44"], consume=[])
def unified_44(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Runs are deterministic (R30)"""
    produce("a_unified_44", True)
    return True


@jpipe_link("deployable:unified_4")
@jpipe(consume=['a_unified_5'], produce=[])
def unified_4(a_unified_5, produce: JpipeProduce) -> bool:
    """[strategy] Each entry point marks its stages with numbered step comments"""
    return all([a_unified_5])


@jpipe_link("deployable:unified_45")
@jpipe(consume=['a_unified_46'], produce=[])
def unified_45(a_unified_46, produce: JpipeProduce) -> bool:
    """[strategy] Seeding every stochastic component makes a run reproducible"""
    return all([a_unified_46])


@jpipe_link("deployable:unified_46")
@jpipe(produce=["a_unified_46"])
def unified_46(produce: JpipeProduce) -> bool:
    """[evidence] A saved model, reloaded, reproduces its predictions exactly"""
    if check_determinism():
        produce("a_unified_46", True)
        return True
    return False


@jpipe_link("deployable:unified_47")
@jpipe(produce=["a_unified_47"], consume=[])
def unified_47(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The splits are disjoint committed inputs (R21)"""
    produce("a_unified_47", True)
    return True


@jpipe_link("deployable:unified_48")
@jpipe(consume=['a_unified_49'], produce=[])
def unified_48(a_unified_49, produce: JpipeProduce) -> bool:
    """[strategy] train, test, and counterfactual share no underlying message (no leakage)"""
    return all([a_unified_49])


@jpipe_link("deployable:unified_49")
@jpipe(produce=["a_unified_49"])
def unified_49(produce: JpipeProduce) -> bool:
    """[evidence] A pairwise-disjointness check over the splits passes"""
    if check_disjoint_splits():
        produce("a_unified_49", True)
        return True
    return False


@jpipe_link("deployable:unified_50")
@jpipe(produce=["a_unified_50"], consume=[])
def unified_50(produce: JpipeProduce) -> bool:
    """[sub-conclusion] The rich tier has the specified balanced volume (R26)"""
    produce("a_unified_50", True)
    return True


@jpipe_link("deployable:unified_51")
@jpipe(consume=['a_unified_52'], produce=[])
def unified_51(a_unified_52, produce: JpipeProduce) -> bool:
    """[strategy] The rich splits are 16000/4000/10800 rows, balanced across the eight emotions"""
    return all([a_unified_52])


@jpipe_link("deployable:unified_52")
@jpipe(produce=["a_unified_52"])
def unified_52(produce: JpipeProduce) -> bool:
    """[evidence] A volume-and-balance check over the rich tier passes"""
    if check_volume():
        produce("a_unified_52", True)
        return True
    return False


@jpipe_link("deployable:unified_5")
@jpipe(produce=["a_unified_5"])
def unified_5(produce: JpipeProduce) -> bool:
    """[evidence] The entry point source carries numbered # Step N comments"""
    if check_step_comments():
        produce("a_unified_5", True)
        return True
    return False


@jpipe_link("deployable:unified_6")
@jpipe(produce=["a_unified_6"], consume=[])
def unified_6(produce: JpipeProduce) -> bool:
    """[sub-conclusion] Each pipeline step is traceable in the logs (R27)"""
    produce("a_unified_6", True)
    return True


@jpipe_link("deployable:unified_7")
@jpipe(consume=['a_unified_8'], produce=[])
def unified_7(a_unified_8, produce: JpipeProduce) -> bool:
    """[strategy] A run emits a log record at the start of every numbered step"""
    return all([a_unified_8])


@jpipe_link("deployable:unified_8")
@jpipe(produce=["a_unified_8"])
def unified_8(produce: JpipeProduce) -> bool:
    """[evidence] The entry point run emits per-step logs"""
    if check_step_traceability():
        produce("a_unified_8", True)
        return True
    return False


@jpipe_link("deployable:unified_9")
@jpipe(produce=["metrics"])
def unified_9(produce: JpipeProduce) -> bool:
    """[evidence] shared - the model persists its metrics (R33/R34)."""
    m = ensure_metrics()
    if m is None:
        return False
    produce("metrics", m)
    return True

