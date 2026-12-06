"""The facts: one evidence step per artifact the assurance case reads.

An evidence leaf names an artifact that simply *exists* - "The committed Pipfile.lock", "The
pipeline source under src/". Its step surfaces that artifact and passes it on; it renders no
judgement. The judgement is a strategy's, in the per-requirement modules beside this one.

**Each step declares what it reads.** ``observes`` maps each parameter to a path, relative to
this file, so ``../../../`` is the repository root. jpipe-runner passes the files in, records
their SHA-256 in the report, and fails the evidence without calling it when one is missing. The
run artifacts under ``model/`` are no exception: ``make train`` builds them before the argument
runs, and a fact only reads them. A fact that imports a module (the loader, the wheel, the
fixtures) checks that it was imported from the file it declares, so the report names what was
exercised.

**Why every fact lives here.** Nine artifacts are cited by more than one requirement - the
entry points by seven of them - and jPipe unifies them into a single node in a composed model,
which only one step may implement. No strategy is ever shared. So the corpus splits along that
seam: facts are a shared vocabulary, checks belong to their requirement.

**Why several ids.** A shared artifact's step names each citing requirement, in the language
of its own ``.jd`` (``r16:e_entry``, ``r33:e_entry``, ...). That is what keeps the models
independently runnable: ``make run-r16`` executes a model whose node is literally
``r16:e_entry``, so a step carrying only one of the seven ids would leave the other six
requirements without their evidence. In a composed model every id designates the one unified
node; in a requirement's own model the ids of the others designate nothing, and are left out.
Two artifacts that look alike but are separate nodes (R23's and R24's view of the generator,
R14's and R24's per-version statistics) get a step each, sharing their code in ``repo``.

A fact fails when its artifact is not what the argument is about - a model trained at another
tier, a module imported from somewhere else. That is the honest verdict: an argument about a
model cannot be made where that model does not exist, and the runner sinks the whole leg.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jpipe_runner import Fail, Outcome, Pass, evidence

from steps.lib import fixtures, repo, schema
from steps.lib.observables import InstalledEnvironment

#: The repository root, as seen from this file: observed paths are relative to it.
ROOT = "../../.."

#: What a run of the version under argument left under ``model/`` (``make train`` builds it).
FITTED = f"{ROOT}/model/{repo.MODEL}/pipeline.joblib"
RECORD = f"{ROOT}/model/{repo.MODEL}/metrics.json"
#: The classifier module the prediction facts run: it decides which columns a model reads.
CLASSIFIER = f"{ROOT}/src/model.py"


def _unargued(record: Path) -> str | None:
    """Why the run whose ``metrics.json`` this is is not the run under argument, if it is not."""
    return repo.unargued(repo.json_document(record), repo.MODEL)


# --- the environment -----------------------------------------------------------------


@evidence(
    "r9:e_pipfile", "r10:e_lock", "r11:e_lock",
    observes={"lock": f"{ROOT}/Pipfile.lock"},
    produces=["pipfile_lock"],
)
def fact_pipfile_lock(lock: Path) -> Outcome:
    """[fact] The committed Pipfile.lock."""
    document = repo.json_document(lock)
    if not document:
        return Fail(f"{lock.name} is empty")
    return Pass(pipfile_lock=document)


@evidence(
    "r10:e_pipfile", "r11:e_pipfile",
    observes={"pipfile": f"{ROOT}/Pipfile"},
    produces=["pipfile"],
)
def fact_pipfile(pipfile: Path) -> Outcome:
    """[fact] The committed Pipfile."""
    declared = repo.toml(pipfile)
    if not declared:
        return Fail(f"{pipfile.name} declares nothing")
    return Pass(pipfile=declared)


@evidence(
    "r11:e_env",
    observes={"installed": InstalledEnvironment(), "lock": f"{ROOT}/Pipfile.lock"},
    produces=["installed_environment", "locked_pins"],
)
def fact_installed_environment(installed: dict[str, str], lock: Path) -> Outcome:
    """[fact] The environment a pipenv sync from the lock produces, beside the pins it was synced from."""
    return Pass(
        installed_environment=installed,
        locked_pins=repo.locked_pins(repo.json_document(lock)),
    )


# --- the source ----------------------------------------------------------------------


@evidence(
    "r9:e_source",
    observes={
        "package": f"{ROOT}/src/*.py",
        "entry_points": f"{ROOT}/run_v*.py",
        "facade": f"{ROOT}/classify.py",
    },
    produces=["pipeline_imports"],
)
def fact_pipeline_imports(package: list[Path], entry_points: list[Path], facade: Path) -> Outcome:
    """[fact] The committed pipeline source - the modules src/ and the entry points import."""
    sources = [*package, *entry_points, facade]
    return Pass(pipeline_imports={path.name: repo.imported_modules(path.read_text(encoding="utf-8")) for path in sources})


@evidence(
    "r25:e_src", "r29:e_src", "r30:e_src", "r31:e_src",
    observes={"package": f"{ROOT}/src/*.py"},
    produces=["pipeline_source"],
)
def fact_pipeline_source(package: list[Path]) -> Outcome:
    """[fact] The pipeline source under src/."""
    return Pass(pipeline_source=repo.texts(package))


@evidence(
    "r16:e_entry", "r25:e_entry", "r27:e_entry", "r28:e", "r29:e_entry", "r30:e_entry",
    "r33:e_entry",
    observes={"entry_points": f"{ROOT}/run_v*.py"},
    produces=["entry_points"],
)
def fact_entry_points(entry_points: list[Path]) -> Outcome:
    """[fact] The run_v*.py entry points."""
    return Pass(entry_points=repo.texts(entry_points))


@evidence(
    "r4:e_loader", "r5:e_loader", "r25:e_loader",
    observes={"data_module": f"{ROOT}/src/data.py"},
    produces=["dataset_loader"],
)
def fact_dataset_loader(data_module: Path) -> Outcome:
    """[fact] The dataset loader in src/data.py."""
    loader = repo.dataset_loader()
    if reason := repo.imported_elsewhere(loader, data_module):
        return Fail(reason)
    return Pass(dataset_loader=loader)


@evidence(
    "r14:e_rule",
    observes={"model_module": f"{ROOT}/src/model.py"},
    produces=["decision_rule"],
)
def fact_decision_rule(model_module: Path) -> Outcome:
    """[fact] The cost rule _min_cost_labels in src/model.py (COST_POWER 1.5)."""
    module, rule = repo.decision_rule()
    if reason := repo.imported_elsewhere(module, model_module):
        return Fail(reason)
    return Pass(decision_rule=rule)


# --- the wheel -----------------------------------------------------------------------


@evidence(
    "r15:e_fn",
    observes={"wheel_module": f"{ROOT}/src/wheel.py"},
    produces=["distance_function"],
)
def fact_distance_function(wheel_module: Path) -> Outcome:
    """[fact] The distance function over the eight emotions."""
    wheel = repo.wheel()
    if reason := repo.imported_elsewhere(wheel, wheel_module):
        return Fail(reason)
    return Pass(distance_function=wheel.distance)


@evidence(
    "r15:e_matrix",
    observes={"wheel_module": f"{ROOT}/src/wheel.py"},
    produces=["cost_matrix"],
)
def fact_cost_matrix(wheel_module: Path) -> Outcome:
    """[fact] The 8x8 cost matrix derived from the distance function."""
    wheel = repo.wheel()
    if reason := repo.imported_elsewhere(wheel, wheel_module):
        return Fail(reason)
    if wheel.COST_MATRIX is None:
        return Fail("src.wheel defines no COST_MATRIX")
    return Pass(cost_matrix=wheel.COST_MATRIX)


# --- the committed data --------------------------------------------------------------


@evidence(
    "r3:e", "r4:e_splits", "r5:e_splits", "r21:e", "r25:e_splits",
    observes={"splits": f"{ROOT}/data/*/*.csv"},
    produces=["committed_splits"],
)
def fact_committed_splits(splits: list[Path]) -> Outcome:
    """[fact] The committed splits under data/."""
    frames = repo.raw_frames(splits)
    missing = {(t, s) for t in repo.TIERS for s in repo.SPLITS} - set(frames)
    if missing:
        return Fail(f"no committed split for {sorted(missing)}")
    return Pass(committed_splits=frames)


@evidence(
    "r6:e", "r22:e",
    observes={"probes": f"{ROOT}/data/*/counterfactual.csv", "axes": "../lib/schema.py"},
    produces=["counterfactual_groups"],
)
def fact_counterfactual_groups(probes: list[Path], axes: Path) -> Outcome:
    """[fact] The committed counterfactual splits and their identity cells per group_id.

    The cells are read in ``schema.IDENTITY_AXES`` order, so that file is observed too.
    """
    if reason := repo.imported_elsewhere(schema, axes):
        return Fail(reason)
    groups = repo.counterfactual_groups(probes)
    if not any(groups.values()):
        return Fail("the counterfactual splits hold no group")
    return Pass(counterfactual_groups=groups)


@evidence(
    "r26:e_rich",
    observes={"splits": f"{ROOT}/data/rich/*.csv"},
    produces=["rich_splits"],
)
def fact_rich_splits(splits: list[Path]) -> Outcome:
    """[fact] The committed rich-tier splits."""
    frames = {split: frame for (_, split), frame in repo.raw_frames(splits).items()}
    missing = set(repo.SPLITS) - set(frames)
    if missing:
        return Fail(f"no committed rich-tier split for {sorted(missing)}")
    return Pass(rich_splits=frames)


# --- provenance ----------------------------------------------------------------------


@evidence(
    "r23:e_log",
    observes={"log": f"{ROOT}/data/{repo.TIER}/gen.log"},
    produces=["generation_log"],
)
def fact_generation_log(log: Path) -> Outcome:
    """[fact] The generation log and statistics committed beside the dataset."""
    text = log.read_text(encoding="utf-8")
    if not text.strip():
        return Fail(f"{log} is empty")
    return Pass(generation_log=text)


@evidence(
    "r23:e_generator",
    observes={"generator": f"{ROOT}/data/generate.py"},
    produces=["generator_source"],
)
def fact_generator_recipe(generator: Path) -> Outcome:
    """[fact] The committed data/generate.py and its documented invocation."""
    return Pass(generator_source=generator.read_text(encoding="utf-8"))


@evidence(
    "r24:e_gen",
    observes={"generator": f"{ROOT}/data/generate.py"},
    produces=["generator_source"],
)
def fact_generator_bias(generator: Path) -> Outcome:
    """[fact] The committed data/generate.py, whose bias assigner draws from the emotion label."""
    return Pass(generator_source=generator.read_text(encoding="utf-8"))


@evidence(
    "r25:e_digests",
    observes={
        "splits": f"{ROOT}/data/**/*.csv",
        "entry_points": f"{ROOT}/run_v*.py",
    },
    produces=["csv_digests"],
)
def fact_csv_digests(splits: list[Path], entry_points: list[Path]) -> Outcome:
    """[fact] The committed CSV digests before and after a run of each entry point."""
    before = repo.digests(splits)
    # Every entry point, whichever version is argued: they all read the same splits. At the smoke
    # tier, because the rich one takes far longer: a write only the rich path takes is beyond this
    # leg, which r25.jd states as its limit.
    after: dict[str, dict[str, str]] = {}
    for entry_point in entry_points:
        run = repo.run_into_scratch(entry_point, "smoke").process
        if run.returncode != 0:
            return Fail(f"{entry_point.name} exited {run.returncode}: {run.stderr.strip()[-400:]}")
        # After each run, not once at the end: a later run must not hide what an earlier one
        # rewrote, nor restore it. Every CSV under data/, by the same glob as before: a run that
        # wrote a new one has changed the dataset too.
        after[entry_point.name] = repo.digests(sorted(repo.REPO_ROOT.glob("data/**/*.csv")))
    return Pass(csv_digests={"before": before, "after": after})


# --- the metric implementations ----------------------------------------------------


@evidence(
    "r17:e_metrics", "r18:e_metrics", "r19_base:e_metrics",
    observes={"source": f"{ROOT}/src/metrics.py"},
    produces=["metrics_module"],
)
def fact_metrics_module(source: Path) -> Outcome:
    """[fact] The metric implementations in src/metrics.py."""
    metrics = repo.module("src.metrics")
    if reason := repo.imported_elsewhere(metrics, source):
        return Fail(reason)
    return Pass(metrics_module=metrics)


# --- hand-built cases, whose answers are known without running the pipeline -----------


@evidence(
    "r17:e_fixture",
    observes={"source": "../lib/fixtures.py", "wheel": "../lib/schema.py"},
    produces=["performance_fixture"],
)
def fact_performance_fixture(source: Path, wheel: Path) -> Outcome:
    """[fact] Hand-built prediction/truth pairs whose scores are known. Built over the wheel order ``schema.WHEEL``."""
    if reason := repo.imported_elsewhere(fixtures, source) or repo.imported_elsewhere(schema, wheel):
        return Fail(reason)
    return Pass(performance_fixture=fixtures.PERFORMANCE)


@evidence(
    "r18:e_fixture",
    observes={"source": "../lib/fixtures.py"},
    produces=["flip_rate_fixture"],
)
def fact_flip_rate_fixture(source: Path) -> Outcome:
    """[fact] Hand-built group predictions whose flip-rate is known."""
    if reason := repo.imported_elsewhere(fixtures, source):
        return Fail(reason)
    return Pass(flip_rate_fixture=fixtures.FLIP_RATE)


@evidence(
    "r19_base:e_fixture",
    observes={"source": "../lib/fixtures.py", "wheel": "../lib/schema.py"},
    produces=["distance_fixture"],
)
def fact_distance_fixture(source: Path, wheel: Path) -> Outcome:
    """[fact] Hand-built prediction/truth pairs whose distances are known. Built over the wheel order ``schema.WHEEL``."""
    if reason := repo.imported_elsewhere(fixtures, source) or repo.imported_elsewhere(schema, wheel):
        return Fail(reason)
    return Pass(distance_fixture=fixtures.DISTANCE)


@evidence(
    "r30:e_runs",
    # The entry points alone: the smoke splits the runs read are read by the child processes, and
    # that they stay the committed ones is R25's claim.
    observes={"entry_points": f"{ROOT}/run_v*.py"},
    produces=["repeated_runs"],
)
def fact_repeated_runs(entry_points: list[Path]) -> Outcome:
    """[fact] The test predictions of two smoke runs of each entry point."""
    # Smoke rather than rich: determinism is a property of the seeded code path, not of the data
    # volume, and the same stochastic components are exercised either way. Every entry point, so
    # both decision rules are run as the versions run them: argmax with and without the protected
    # attributes (v1, v2), and the calibrated cost-minimising rule (v3). Each run writes into a
    # scratch model/, so no other fact's artifact is touched. The runs are independent, so the two
    # of an entry point go side by side - no more, since each already fits its folds on every core.
    if not entry_points:
        return Fail("no run_v*.py entry point to run")
    jobs = [entry_point for entry_point in entry_points for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda entry_point: repo.run_into_scratch(entry_point, "smoke"), jobs))
    labels: dict[str, list[list[str]]] = {}
    for entry_point, run in zip(jobs, runs):
        if run.process.returncode != 0:
            tail = run.process.stderr.strip()[-400:]
            return Fail(f"{entry_point.name} exited {run.process.returncode}: {tail}")
        if not isinstance(run.predictions, dict) or not isinstance(run.predictions.get("labels"), list):
            return Fail(f"{entry_point.name} wrote no test predictions")
        labels.setdefault(entry_point.name, []).append(run.predictions["labels"])
    return Pass(repeated_runs={name: tuple(pair) for name, pair in labels.items()})


# --- what a run produced (make train) ------------------------------------------------


@evidence(
    "r16:e_report", "r17:e_report", "r18:e_report", "r19_base:e_report", "r34:e_report",
    observes={"report": f"{ROOT}/model/{repo.MODEL}/report.txt", "record": RECORD},
    produces=["metrics_report"],
)
def fact_metrics_report(report: Path, record: Path) -> Outcome:
    """[fact] The metrics report a run prints."""
    if reason := _unargued(record):
        return Fail(reason)
    text = report.read_text(encoding="utf-8")
    if not text.strip():
        return Fail(f"{report} is empty")
    return Pass(metrics_report=text)


@evidence(
    "r34:e_record",
    observes={"record": RECORD},
    produces=["metrics_record"],
)
def fact_metrics_record(record: Path) -> Outcome:
    """[fact] The metrics.json a run writes."""
    document = repo.json_document(record)
    if reason := repo.unargued(document, repo.MODEL):
        return Fail(reason)
    return Pass(metrics_record=document)


@evidence(
    "r27:e_trace",
    observes={"trace": f"{ROOT}/model/{repo.MODEL}/trace.log", "record": RECORD},
    produces=["run_trace"],
)
def fact_run_trace(trace: Path, record: Path) -> Outcome:
    """[fact] The log trace a run emits."""
    if reason := _unargued(record):
        return Fail(reason)
    messages = repo.trace_messages(trace.read_text(encoding="utf-8"))
    if not messages:
        return Fail(f"{trace} holds no log record")
    return Pass(run_trace=messages)


@evidence(
    "r14:e_severe",
    observes={
        "fair": f"{ROOT}/model/v2/metrics.json",
        "graceful": f"{ROOT}/model/v3/metrics.json",
    },
    produces=["per_version_metrics"],
)
def fact_severe_error_rates(fair: Path, graceful: Path) -> Outcome:
    """[fact] The statistics v2 and v3 record in metrics.json."""
    records, reason = repo.version_records({"v2": fair, "v3": graceful})
    return Fail(reason) if reason else Pass(per_version_metrics=records)


@evidence(
    "r24:e_acc",
    observes={
        "accurate": f"{ROOT}/model/v1/metrics.json",
        "fair": f"{ROOT}/model/v2/metrics.json",
    },
    produces=["per_version_metrics"],
)
def fact_accuracies(accurate: Path, fair: Path) -> Outcome:
    """[fact] The statistics v1 and v2 record in metrics.json."""
    records, reason = repo.version_records({"v1": accurate, "v2": fair})
    return Fail(reason) if reason else Pass(per_version_metrics=records)


# --- the trained model ---------------------------------------------------------------


@evidence(
    "r7:e_step",
    observes={"fitted": FITTED, "record": RECORD},
    produces=["text_feature_step"],
)
def fact_text_feature_step(fitted: Path, record: Path) -> Outcome:
    """[fact] The fitted text-feature step of the pipeline under model/."""
    if reason := _unargued(record):
        return Fail(reason)
    try:
        step = repo.text_feature_step(repo.pipeline(fitted))
    except (KeyError, StopIteration):
        return Fail(f"the pipeline in {fitted} has no text feature step")
    return Pass(text_feature_step=step)


@evidence(
    "r8:e_pipeline",
    observes={"fitted": FITTED, "record": RECORD},
    produces=["classifier_step"],
)
def fact_classifier_step(fitted: Path, record: Path) -> Outcome:
    """[fact] The pipeline persisted under model/ and its classifier step."""
    if reason := _unargued(record):
        return Fail(reason)
    try:
        step = repo.classifier_step(repo.pipeline(fitted))
    except KeyError:
        return Fail(f"the pipeline in {fitted} has no classifier step")
    return Pass(classifier_step=step)


@evidence(
    "r13:e_data",
    observes={"fitted": FITTED, "record": RECORD},
    produces=["training_columns"],
)
def fact_training_columns(fitted: Path, record: Path) -> Outcome:
    """[fact] The columns the persisted pipeline was fitted on."""
    if reason := _unargued(record):
        return Fail(reason)
    # scikit-learn records the training frame's columns at fit time (feature_names_in_): every
    # column the model was given, used or not. That is what makes it the evidence for "gone",
    # where the transformer's inputs (e_feats) only show what was used.
    return Pass(training_columns=set(repo.pipeline(fitted).feature_names_in_))


@evidence(
    "r13:e_feats",
    observes={"fitted": FITTED, "record": RECORD},
    produces=["feature_space"],
)
def fact_feature_space(fitted: Path, record: Path) -> Outcome:
    """[fact] The feature space the persisted pipeline builds."""
    if reason := _unargued(record):
        return Fail(reason)
    try:
        columns = repo.feature_space_inputs(repo.pipeline(fitted))
    except KeyError:
        return Fail(f"the pipeline in {fitted} has no feature step")
    return Pass(feature_space=columns)


# --- what the model predicts ---------------------------------------------------------


def _misplaced_classifier(classifier: Path) -> str | None:
    """Why the classifier module that predicts is not the observed src/model.py, or None."""
    return repo.imported_elsewhere(repo.module("src.model"), classifier)


def _predictions(fitted: Path, split: Path) -> list[str]:
    """The labels the persisted pipeline returns for a committed split."""
    return repo.predictions(repo.pipeline(fitted), repo.dataset(split))


@evidence(
    "r1_base:e_one",
    observes={
        "fitted": FITTED,
        "record": RECORD,
        "classifier": CLASSIFIER,
        "test": f"{ROOT}/data/{repo.TIER}/test.csv",
    },
    produces=["batch_predictions"],
)
def fact_batch_predictions(fitted: Path, record: Path, classifier: Path, test: Path) -> Outcome:
    """[fact] The labels a fitted pipeline returns for a batch of records."""
    if reason := _unargued(record) or _misplaced_classifier(classifier):
        return Fail(reason)
    split = repo.dataset(test)
    labels = repo.predictions(repo.pipeline(fitted), split)
    return Pass(batch_predictions={"labels": labels, "rows": len(split)})


@evidence(
    "r2:e",
    observes={
        "fitted": FITTED,
        "record": RECORD,
        "classifier": CLASSIFIER,
        "test": f"{ROOT}/data/{repo.TIER}/test.csv",
    },
    produces=["predicted_labels"],
)
def fact_predicted_labels(fitted: Path, record: Path, classifier: Path, test: Path) -> Outcome:
    """[fact] The predicted test-split labels and the Plutchik label set."""
    if reason := _unargued(record) or _misplaced_classifier(classifier):
        return Fail(reason)
    labels = _predictions(fitted, test)
    return Pass(predicted_labels={"predicted": set(labels), "plutchik": set(schema.EMOTIONS)})


@evidence(
    "r20_base:e_preds",
    observes={
        "fitted": FITTED,
        "record": RECORD,
        "classifier": CLASSIFIER,
        "probe": f"{ROOT}/data/{repo.TIER}/counterfactual.csv",
    },
    produces=["probe_predictions"],
)
def fact_probe_predictions(fitted: Path, record: Path, classifier: Path, probe: Path) -> Outcome:
    """[fact] The predictions a fair model makes over the probe."""
    if reason := _unargued(record) or _misplaced_classifier(classifier):
        return Fail(reason)
    # The frame goes with the labels: the flip-rate groups the predictions by its identity
    # columns, and the check must not have to read the probe again.
    frame = repo.raw_frames([probe])[repo.tier_and_split(probe)]
    return Pass(probe_predictions={"frame": frame, "labels": _predictions(fitted, probe)})


@evidence(
    "r33:e_pipeline",
    observes={
        "fitted": FITTED,
        "record": RECORD,
        "classifier": CLASSIFIER,
        "original": f"{ROOT}/model/{repo.MODEL}/predictions.json",
        "test": f"{ROOT}/data/{repo.TIER}/test.csv",
    },
    produces=["reloaded_pipeline"],
)
def fact_reloaded_pipeline(fitted: Path, record: Path, classifier: Path, original: Path, test: Path) -> Outcome:
    """[fact] The pipeline a run persists under model/, and what the run's own model predicted."""
    if reason := _unargued(record) or _misplaced_classifier(classifier):
        return Fail(reason)
    saved = repo.json_document(original)
    if not isinstance(saved, dict) or not isinstance(saved.get("labels"), list):
        return Fail(f"{original} holds no list of labels")
    if saved.get("split") != "test":
        return Fail(f"{original} holds predictions for {saved.get('split')!r}, not the test split")
    # Reloaded through ModelStore, the route classify.py takes: R33 is about what persistence
    # preserved, held against the labels the run's in-memory model predicted before it was saved.
    if reason := repo.store_misreads(fitted):
        return Fail(reason)
    with repo.IMPORT_LOCK:  # unpickling imports
        persisted = repo.module("src.persistence").ModelStore().load(repo.MODEL)
    reloaded = repo.predictions(persisted, repo.dataset(test))
    return Pass(reloaded_pipeline={"original": saved["labels"], "reloaded": reloaded})


# --- the surrounding artifacts -------------------------------------------------------


@evidence(
    "r32:e",
    observes={"tests": f"{ROOT}/tests/test_*.py"},
    produces=["committed_tests"],
)
def fact_committed_tests(tests: list[Path]) -> Outcome:
    """[fact] The committed tests under tests/."""
    return Pass(committed_tests=repo.texts(tests))


@evidence(
    "r35:e_tool",
    observes={"facade": f"{ROOT}/classify.py"},
    produces=["classify_source"],
)
def fact_classify_source(facade: Path) -> Outcome:
    """[fact] The classify.py facade."""
    source = facade.read_text(encoding="utf-8")
    if not source.strip():
        return Fail(f"{facade} is empty")
    return Pass(classify_source=source)


@evidence(
    "r35:e_out",
    observes={"facade": f"{ROOT}/classify.py", "fitted": FITTED, "record": RECORD},
    produces=["classify_output"],
)
def fact_classify_output(facade: Path, fitted: Path, record: Path) -> Outcome:
    """[fact] The label classify() returns, per persisted version."""
    if reason := _unargued(record):
        return Fail(reason)
    # The facade is run as the observed file itself, so what it prints comes from that file. That
    # it reads the persisted pipeline this fact observes is ModelStore's default route, checked here.
    if reason := repo.store_misreads(fitted):
        return Fail(reason)
    run = repo.classify(facade, repo.MODEL, "I am delighted by this news")
    if run.returncode != 0:
        return Fail(f"classify.py exited {run.returncode}: {run.stderr.strip()[-400:]}")
    return Pass(classify_output={repo.MODEL: run.stdout.strip()})
