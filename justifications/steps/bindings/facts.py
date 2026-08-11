"""The facts: one function per artifact the assurance case reads.

An evidence leaf names an artifact that simply *exists* - "The committed Pipfile.lock", "The
pipeline source under src/". It surfaces that artifact and passes it on; it renders no
judgement. The judgement is a strategy's, in the per-requirement modules beside this one.

**Why every fact lives here.** Eight artifacts are cited by more than one requirement - the
entry points by seven of them - and jPipe unifies them into a single node in a composed model,
which may be bound exactly once. No strategy is ever shared. So the corpus splits along that
seam: facts are a shared vocabulary, checks belong to their requirement. It is also how the
runner sees the world - its context is one flat namespace with one producer per variable.

**Why the stacked links.** A shared artifact carries one ``@jpipe_link`` per citing requirement,
naming each in the language of its own ``.jd``. That is what makes the models independently
runnable: ``make run-r16`` executes a model whose node is literally ``r16:e_entry``, so a fact
carrying only one of the seven keys would leave the other six requirements unrunnable. In a
composed model the keys collapse onto the unified node - one matches, the rest name no node and
are ignored.

A fact returns ``False`` when its artifact is absent. That is the honest verdict: an argument
about a model cannot be made where no model exists, and the runner sinks the whole leg.
"""

from __future__ import annotations

from jpipe_runner.framework.decorators.jpipe_decorator import jpipe
from jpipe_runner.framework.decorators.link_decorator import jpipe_link

from steps.lib import fixtures, repo

# --- the environment -----------------------------------------------------------------


@jpipe_link("r9:e_pipfile")
@jpipe_link("r10:e_lock")
@jpipe_link("r11:e_lock")
@jpipe(produce=["pipfile_lock"])
def fact_pipfile_lock(produce) -> bool:
    """[fact] The committed Pipfile.lock."""
    lock = repo.pipfile_lock()
    produce("pipfile_lock", lock)
    return bool(lock)


@jpipe_link("r10:e_pipfile")
@jpipe_link("r11:e_pipfile")
@jpipe(produce=["pipfile"])
def fact_pipfile(produce) -> bool:
    """[fact] The committed Pipfile."""
    declared = repo.pipfile()
    produce("pipfile", declared)
    return bool(declared)


# --- the source ----------------------------------------------------------------------


@jpipe_link("r9:e_source")
@jpipe(produce=["pipeline_imports"])
def fact_pipeline_imports(produce) -> bool:
    """[fact] The committed pipeline source - the modules src/ and the entry points import."""
    imports = repo.pipeline_imports()
    produce("pipeline_imports", imports)
    return bool(imports)


@jpipe_link("r25:e_src")
@jpipe_link("r29:e_src")
@jpipe_link("r30:e_src")
@jpipe_link("r31:e_src")
@jpipe(produce=["pipeline_source"])
def fact_pipeline_source(produce) -> bool:
    """[fact] The pipeline source under src/."""
    source = repo.package_sources()
    produce("pipeline_source", source)
    return bool(source)


@jpipe_link("r16:e_entry")
@jpipe_link("r25:e_entry")
@jpipe_link("r27:e_entry")
@jpipe_link("r28:e")
@jpipe_link("r29:e_entry")
@jpipe_link("r30:e_entry")
@jpipe_link("r33:e_entry")
@jpipe(produce=["entry_points"])
def fact_entry_points(produce) -> bool:
    """[fact] The run_v*.py entry points."""
    source = repo.sources(*repo.VERSION_ENTRY_POINTS)
    produce("entry_points", source)
    return bool(source)


# --- the committed data --------------------------------------------------------------


@jpipe_link("r3:e")
@jpipe_link("r4:e_splits")
@jpipe_link("r5:e_splits")
@jpipe_link("r21:e")
@jpipe(produce=["committed_splits"])
def fact_committed_splits(produce) -> bool:
    """[fact] The committed splits under data/."""
    splits = repo.committed_splits()
    produce("committed_splits", splits)
    return bool(splits)


@jpipe_link("r6:e")
@jpipe_link("r22:e")
@jpipe(produce=["counterfactual_groups"])
def fact_counterfactual_groups(produce) -> bool:
    """[fact] The committed counterfactual splits and their identity cells per group_id."""
    groups = repo.counterfactual_groups()
    produce("counterfactual_groups", groups)
    return bool(groups)


@jpipe_link("r4:e_loader")
@jpipe_link("r5:e_loader")
@jpipe_link("r25:e_loader")
@jpipe(produce=["dataset_loader"])
def fact_dataset_loader(produce) -> bool:
    """[fact] The dataset loader in src/data.py."""
    loader = repo.dataset_loader()
    produce("dataset_loader", loader)
    return loader is not None


# --- what a run produces -------------------------------------------------------------


@jpipe_link("r16:e_report")
@jpipe_link("r17:e_report")
@jpipe_link("r18:e_report")
@jpipe_link("r19_base:e_report")
@jpipe_link("r34:e_report")
@jpipe(produce=["metrics_report"])
def fact_metrics_report(produce) -> bool:
    """[fact] The metrics report a run prints."""
    report = repo.run_entry_point(repo.MODEL, repo.TIER)
    produce("metrics_report", report)
    return bool(report.strip())


@jpipe_link("r34:e_record")
@jpipe(produce=["metrics_record"])
def fact_metrics_record(produce) -> bool:
    """[fact] The metrics.json a run writes."""
    repo.ensure_trained()
    record = repo.persisted_metrics(repo.MODEL)
    if record is None:
        return False
    produce("metrics_record", record)
    return True


# --- hand-built cases, whose answers are known without running the pipeline -----------


@jpipe_link("r17:e_fixture")
@jpipe(produce=["performance_fixture"])
def fact_performance_fixture(produce) -> bool:
    """[fact] Hand-built prediction/truth pairs whose scores are known."""
    produce("performance_fixture", fixtures.PERFORMANCE)
    return bool(fixtures.PERFORMANCE)


@jpipe_link("r18:e_fixture")
@jpipe(produce=["flip_rate_fixture"])
def fact_flip_rate_fixture(produce) -> bool:
    """[fact] Hand-built group predictions whose flip-rate is known."""
    produce("flip_rate_fixture", fixtures.FLIP_RATE)
    return bool(fixtures.FLIP_RATE)


@jpipe_link("r19_base:e_fixture")
@jpipe(produce=["distance_fixture"])
def fact_distance_fixture(produce) -> bool:
    """[fact] Hand-built prediction/truth pairs whose distances are known."""
    produce("distance_fixture", fixtures.DISTANCE)
    return bool(fixtures.DISTANCE)


# --- the trained model ---------------------------------------------------------------


@jpipe_link("r7:e_step")
@jpipe(produce=["text_feature_step"])
def fact_text_feature_step(produce) -> bool:
    """[fact] The fitted text-feature step of the pipeline under model/."""
    try:
        step = repo.text_feature_step()
    except (FileNotFoundError, KeyError, StopIteration):
        return False
    produce("text_feature_step", step)
    return True


@jpipe_link("r8:e_pipeline")
@jpipe(produce=["classifier_step"])
def fact_classifier_step(produce) -> bool:
    """[fact] The pipeline persisted under model/ and its classifier step."""
    try:
        step = repo.classifier_step()
    except (FileNotFoundError, KeyError):
        return False
    produce("classifier_step", step)
    return True


# --- the wheel -----------------------------------------------------------------------


@jpipe_link("r15:e_fn")
@jpipe(produce=["distance_function"])
def fact_distance_function(produce) -> bool:
    """[fact] The distance function over the eight emotions."""
    produce("distance_function", repo.wheel().distance)
    return True


@jpipe_link("r15:e_matrix")
@jpipe(produce=["cost_matrix"])
def fact_cost_matrix(produce) -> bool:
    """[fact] The 8x8 cost matrix derived from the distance function."""
    matrix = repo.wheel().COST_MATRIX
    produce("cost_matrix", matrix)
    return matrix is not None


# --- what the model predicts ---------------------------------------------------------


@jpipe_link("r1_base:e_one")
@jpipe(produce=["batch_predictions"])
def fact_batch_predictions(produce) -> bool:
    """[fact] The labels a fitted pipeline returns for a batch of records."""
    try:
        labels, rows = repo.predictions_over("test", repo.MODEL in repo.FAIR_VERSIONS)
    except FileNotFoundError:
        return False
    produce("batch_predictions", {"labels": labels, "rows": rows})
    return True


@jpipe_link("r2:e")
@jpipe(produce=["predicted_labels"])
def fact_predicted_labels(produce) -> bool:
    """[fact] The predicted test-split labels and the Plutchik label set."""
    try:
        labels, _ = repo.predictions_over("test", repo.MODEL in repo.FAIR_VERSIONS)
    except FileNotFoundError:
        return False
    produce("predicted_labels", {"predicted": set(labels), "plutchik": set(repo.emotions())})
    return True


@jpipe_link("r20_base:e_preds")
@jpipe(produce=["probe_predictions"])
def fact_probe_predictions(produce) -> bool:
    """[fact] The predictions a fair model makes over the probe."""
    try:
        labels, _ = repo.predictions_over("counterfactual", repo.MODEL in repo.FAIR_VERSIONS)
    except FileNotFoundError:
        return False
    produce("probe_predictions", labels)
    return True


# --- what a fair version trains on ---------------------------------------------------


@jpipe_link("r13:e_data")
@jpipe(produce=["training_dataset"])
def fact_training_dataset(produce) -> bool:
    """[fact] The dataset a fair version trains on."""
    dataset = repo.training_dataset()
    produce("training_dataset", set(dataset.X.columns))
    return True


@jpipe_link("r13:e_feats")
@jpipe(produce=["feature_space"])
def fact_feature_space(produce) -> bool:
    """[fact] The feature space a fair version builds."""
    try:
        columns = repo.feature_space_inputs()
    except (FileNotFoundError, KeyError):
        return False
    produce("feature_space", columns)
    return True


# --- the surrounding artifacts -------------------------------------------------------


@jpipe_link("r32:e")
@jpipe(produce=["committed_tests"])
def fact_committed_tests(produce) -> bool:
    """[fact] The committed tests under tests/."""
    modules = repo.committed_tests()
    produce("committed_tests", modules)
    return bool(modules)


@jpipe_link("r35:e_tool")
@jpipe(produce=["classify_source"])
def fact_classify_source(produce) -> bool:
    """[fact] The classify.py facade."""
    source = repo.sources("classify.py")
    produce("classify_source", source["classify.py"])
    return bool(source)


@jpipe_link("r35:e_out")
@jpipe(produce=["classify_output"])
def fact_classify_output(produce) -> bool:
    """[fact] The label classify() returns, per persisted version."""
    repo.ensure_trained()
    try:
        labels = {repo.MODEL: repo.classify(repo.MODEL, "I am delighted by this news")}
    except FileNotFoundError:
        return False
    produce("classify_output", labels)
    return True


# --- provenance and determinism ------------------------------------------------------


@jpipe_link("r23:e_log")
@jpipe(produce=["generation_log"])
def fact_generation_log(produce) -> bool:
    """[fact] The generation log and statistics committed beside the dataset."""
    log = repo.generation_log(repo.TIER)
    produce("generation_log", log)
    return bool(log.strip())


@jpipe_link("r23:e_generator")
@jpipe_link("r24:e_gen")
@jpipe(produce=["generator_source"])
def fact_generator_source(produce) -> bool:
    """[fact] The committed data/generate.py and its documented invocation."""
    source = repo.generator_source()
    produce("generator_source", source)
    return bool(source)


@jpipe_link("r14:e_rule")
@jpipe(produce=["decision_rule"])
def fact_decision_rule(produce) -> bool:
    """[fact] The cost rule _min_cost_labels in src/model.py (COST_POWER 1.5)."""
    rule = repo.decision_rule()
    produce("decision_rule", rule)
    return rule is not None


@jpipe_link("r14:e_severe")
@jpipe_link("r24:e_acc")
@jpipe(produce=["per_version_metrics"])
def fact_per_version_metrics(produce) -> bool:
    """[fact] The statistics each version records in metrics.json."""
    records = {version: repo.persisted_metrics(version) for version in ("v1", "v2", "v3")}
    if any(record is None for record in records.values()):
        return False
    produce("per_version_metrics", records)
    return True


@jpipe_link("r26:e_rich")
@jpipe(produce=["rich_splits"])
def fact_rich_splits(produce) -> bool:
    """[fact] The committed rich-tier splits."""
    splits = {split: repo.committed_splits()[("rich", split)] for split in repo.SPLITS}
    produce("rich_splits", splits)
    return bool(splits)


@jpipe_link("r27:e_trace")
@jpipe(produce=["run_trace"])
def fact_run_trace(produce) -> bool:
    """[fact] The log trace a run emits."""
    trace = repo.run_trace(repo.MODEL, repo.TIER)
    produce("run_trace", trace)
    return bool(trace)


@jpipe_link("r30:e_models")
@jpipe(produce=["seeded_models"])
def fact_seeded_models(produce) -> bool:
    """[fact] Two smoke-tier models trained from the same seed."""
    first, second = repo.two_seeded_models()
    produce("seeded_models", (first, second))
    return bool(first) and bool(second)


@jpipe_link("r25:e_digests")
@jpipe(produce=["csv_digests"])
def fact_csv_digests(produce) -> bool:
    """[fact] The committed CSV digests before and after a run."""
    before = repo.csv_digests()
    repo.run_entry_point(repo.MODEL, repo.TIER)
    after = repo.csv_digests()
    produce("csv_digests", {"before": before, "after": after})
    return bool(before)


@jpipe_link("r33:e_pipeline")
@jpipe(produce=["reloaded_pipeline"])
def fact_reloaded_pipeline(produce) -> bool:
    """[fact] The pipeline a run persists under model/."""
    try:
        reloaded = repo.reloaded_predictions()
    except FileNotFoundError:
        return False
    produce("reloaded_pipeline", reloaded)
    return True


@jpipe_link("r11:e_env")
@jpipe(produce=["installed_environment"])
def fact_installed_environment(produce) -> bool:
    """[fact] The environment a pipenv sync from the lock produces."""
    installed = repo.installed_distributions()
    produce("installed_environment", installed)
    return bool(installed)
