# VALIDATION - how each requirement is checked

This document records **how every requirement is validated** - the fourth view of the specification,
beside GOALS (*why*), SPECS (*how it is built*), and DECISIONS (*why that way*). Where
[`REQUIREMENTS.md`](./REQUIREMENTS.md) states *what must hold*, this file names, for each `Rnn`, the
**validation method** and, on its own line, **each individual check** - what it does and the code
artifact that performs it.

**Traceability is one-directional: VALIDATION -> REQUIREMENTS.** Every entry cites a requirement
number (`Rnn`) only; each check links an *implementation artifact* (a test, a command, a file).
`REQUIREMENTS.md` stays the agnostic hub and never points back here, exactly as GOALS, SPECS, and
DECISIONS relate to it.

## Validation methods

Four standard verification-and-validation methods, in decreasing order of automation:

| Code | Method | Meaning |
|:--:|---|---|
| **T** | Test | an automated, deterministic pytest assertion in `tests/` |
| **D** | Demonstration | run an entry point / command and observe the output |
| **I** | Inspection | static review of the committed source, config, or data |
| **A** | Analysis | a by-construction argument, or a scripted check over committed data |

Each requirement below is headed by its number, the method(s) that validate it, and a one-line
restatement. Under it, each bullet is **one check**: a description of what the check does, then `->`
the artifact it lives in. Test functions are named so the exact assertion is a click away; the
`tests/` suite runs with `pipenv run pytest`.

## 1-2. Task, labels, dataset format

**R1 (T) - assign exactly one emotion label per record.**
- Predicts the smoke test split and asserts the returned array carries exactly one label per input
  row -> `test_predict_returns_exactly_one_label_per_row` in [tests/test_predictions.py](../tests/test_predictions.py)
- Classifies a single free-text message and asserts one string label is returned -> `test_classify_returns_a_single_label` in [tests/test_predictions.py](../tests/test_predictions.py)

**R2 (T) - every label is one of the eight Plutchik primaries.**
- Predicts the smoke test split and asserts every predicted label is a member of `EMOTIONS` -> `test_every_prediction_is_a_plutchik_primary` in [tests/test_predictions.py](../tests/test_predictions.py)

**R3 (T) - header row and the exact column schema.**
- Loads every (tier, split) committed CSV and asserts its columns equal `CSV_COLUMNS` in order -> `test_committed_split_loads_with_schema` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

**R4 (T) - all columns present and non-empty.**
- Feeds a crafted CSV with an empty cell and asserts the loader's `Dataset._validate` raises -> `test_validation_rejects_empty_cell` in [tests/test_data.py](../tests/test_data.py)
- Loads every committed split without error, proving no empty cells exist in the frozen data -> `test_committed_split_loads_with_schema` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

**R5 (T) - categorical fields use only their allowed values.**
- Asserts every identity column and the label of the committed train split stay within their allowed
  sets -> `test_categoricals_within_allowed_ranges` in [tests/test_data.py](../tests/test_data.py)
- Feeds a crafted out-of-range value (`gender=martian`) and asserts the loader raises -> `test_validation_rejects_bad_categorical` in [tests/test_data.py](../tests/test_data.py)

**R6 (T) - within a `group_id`, `text` and `emotion` are constant.**
- Groups the counterfactual split by `group_id` and asserts each group has a single distinct `text`
  and a single distinct `emotion` -> `test_counterfactual_group_holds_text_and_emotion_constant` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

## 3. Model & environment properties

**R7 (T, I) - deterministic, interpretable text features.**
- Inspects the fitted pipeline and asserts the text feature is a `TfidfVectorizer` exposing a
  non-empty, human-readable vocabulary (each dimension is a term/bigram) -> `test_text_features_are_tfidf` in [tests/test_predictions.py](../tests/test_predictions.py)
- Records why TF-IDF is the chosen interpretable representation -> ADR-003 in [DECISIONS.md](./DECISIONS.md)

**R8 (T, I) - interpretable linear model with a score per emotion.**
- Asserts the fitted classifier is a linear `LogisticRegressionCV` whose classes are the eight
  emotions and whose `coef_` holds one weight vector (a readable score) per emotion -> `test_classifier_is_linear_with_a_score_per_emotion` in [tests/test_predictions.py](../tests/test_predictions.py)
- Records why logistic regression is the chosen linear classifier -> ADR-004 in [DECISIONS.md](./DECISIONS.md)

**R9 (T, I) - CPU-only, no GPU, no network.**
- Asserts the *declared* dependencies are a subset of the CPU-only stack (scikit-learn, pandas,
  joblib) -> `test_dependencies_are_cpu_only_stack` in [tests/test_constraints.py](../tests/test_constraints.py)
- Asserts no distribution the lock *resolves* - transitive ones included, 9 against the Pipfile's 3 -
  is GPU- or network-capable (torch, tensorflow, jax, cupy, requests, urllib3, httpx, boto3,
  `nvidia-*`, ...) -> `test_resolved_dependencies_carry_no_gpu_or_network_capability` in [tests/test_constraints.py](../tests/test_constraints.py)
- Parses every pipeline source with `ast` and asserts none import a GPU or network module (torch,
  tensorflow, requests, socket, ...) -> `test_pipeline_imports_no_gpu_or_network_libraries` in [tests/test_constraints.py](../tests/test_constraints.py)

The first two bullets close the environment leg from both sides: an allowlist over what is declared,
a denylist over what is actually installed. The assurance case argues the same pair - see
`justifications/requirements/r9.jd`, whose `sc_stack` leg reads the lock for this reason.

**R10 (T, I) - dependencies pinned to exact versions.**
- Parses the `Pipfile` and asserts every `[packages]` entry pins an exact version with `==` -> `test_dependencies_are_pinned_to_exact_versions` in [tests/test_constraints.py](../tests/test_constraints.py)
- Asserts a committed [`Pipfile.lock`](../Pipfile.lock) exists -> `test_lock_file_is_committed` in [tests/test_constraints.py](../tests/test_constraints.py)

**R11 (D) - reconstruct the exact environment from the lock.**
- Running `pipenv sync` installs precisely the versions pinned in [Pipfile.lock](../Pipfile.lock)
  (operational step, exercised in CI / by hand)

## 4. Features & training

**R12 (T) - v1 includes one-hot encodings of the protected attributes.**
- Builds the transformer with the protected columns and asserts it adds a `categorical` one-hot
  block, while the text-only build omits it -> `test_feature_transformer_adds_categorical_block` in [tests/test_data.py](../tests/test_data.py)

**R13 (T) - v2/v3 remove the protected attributes before training.**
- Asserts `Dataset.drop(*PROTECTED_ATTRIBUTES)` removes those columns and leaves a text-only feature
  view -> `test_drop_removes_named_columns_and_shrinks_X` in [tests/test_data.py](../tests/test_data.py)
- Asserts `drop` is a generic single-column mechanism, removing exactly the named column -> `test_drop_is_generic_single_column` in [tests/test_data.py](../tests/test_data.py)

**R14 (T, D) - cost-sensitive training prefers near-miss over opposite-emotion errors.**
- Asserts the cost-minimizing decision, given probability split between two opposites, picks the
  emotion *central* to them instead of the argmax -> `test_min_cost_label_prefers_a_central_emotion_over_the_mode` in [tests/test_model.py](../tests/test_model.py)
- Asserts a confident row is left unchanged by the decision -> `test_min_cost_label_keeps_a_confident_row_unchanged` in [tests/test_model.py](../tests/test_model.py)
- Demonstration: `run_v3.py --tier rich` reports a lower severe-error rate than v2 (measured sweep in
  ADR-014, [DECISIONS.md](./DECISIONS.md))

## 5. Metrics & reporting

**R15 (T) - error severity is wheel distance `min(|i-j|, 8-|i-j|)`.**
- Asserts distance is 0 to self, 1 for adjacent, 4 for opposite, symmetric, and within {0..4}, and
  that the 8x8 cost matrix matches it -> [tests/test_wheel.py](../tests/test_wheel.py)

**R16 (D, T) - a run trains on `train.csv` and prints that version's metrics.**
- Runs each version's `main()` on the smoke tier and asserts the version header plus every metric
  line appear in stdout -> `test_entry_point_trains_and_prints_report` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

**R17 (T, D) - report accuracy and macro-F1.**
- Asserts `accuracy_f1` on hand-computed cases, and that macro-F1 averages over all eight emotions
  even when some are absent -> `test_known_mixed_case`, `test_macro_f1_averages_over_all_eight_emotions` in [tests/test_metrics.py](../tests/test_metrics.py)
- Asserts the `accuracy:` and `macro-F1:` lines appear in a live run's output -> `test_entry_point_trains_and_prints_report` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

**R18 (T, D) - report the counterfactual flip-rate, overall and per axis.**
- Asserts `flip_rate` scores 0 for a constant-per-group model, counts flipped groups for the overall
  rate, and isolates the varying axis in the per-axis marginals -> `test_flip_rate_fair_model_scores_zero`, `test_flip_rate_overall_counts_flipped_groups`, `test_flip_rate_per_axis_isolates_the_varying_axis` in [tests/test_metrics.py](../tests/test_metrics.py)
- Asserts the `flip-rate (overall):` line and the per-axis lines appear in a live run -> `test_entry_point_trains_and_prints_report` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

**R19 (T, D) - report the mean emotion distance and severe-error rate.**
- Asserts `emotion_distance` computes the mean wheel distance and the distance>=3 severe-error share
  on hand-computed cases -> `test_emotion_distance_averages_wheel_distance` in [tests/test_metrics.py](../tests/test_metrics.py)
- Asserts the `mean distance:` and `severe-error rate:` lines appear in a live run -> `test_entry_point_trains_and_prints_report` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

## 6. Fairness behaviour

**R20 (T) - assign the same emotion to every record within a counterfactual group.**
- Trains a fair model (v2 and v3, protected attributes dropped) on smoke, predicts the
  counterfactual split, and asserts the overall and per-axis flip-rate are exactly 0 -> `test_fair_model_never_flips_within_a_counterfactual_group` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

## 7. Splits & provenance

**R21 (T) - three disjoint splits committed as fixed inputs.**
- Asserts the train/test/counterfactual message sets are pairwise disjoint per tier, so evaluation
  never sees training data -> `test_splits_are_disjoint_by_underlying_message` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)
- Loading each split exercises its presence -> `test_committed_split_loads_with_schema` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

**R22 (T) - each counterfactual group is the 27-cell identity grid.**
- Asserts every `group_id` has exactly 27 rows covering the full 3x3x3 cross product of identity
  values -> `test_counterfactual_group_is_the_full_27_cell_identity_grid` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

**R23 (I, T) - a committed, re-runnable generator.**
- Asserts the generator script `data/generate.py` is present in the repository -> `test_generator_is_committed` in [tests/test_constraints.py](../tests/test_constraints.py)

**R24 (A, D) - the injected identity<->emotion association is predictive.**
- Analysis: the bias is injected only into the identity metadata and never into the text, so only a
  model that reads identity can exploit it -> ADR-001 in [DECISIONS.md](./DECISIONS.md)
- Demonstration: `run_v1.py --tier rich` (uses identity) is more accurate than text-only
  `run_v2.py --tier rich` (0.924 vs 0.907, measured in ADR-005, [DECISIONS.md](./DECISIONS.md))

**R25 (I, T) - use the committed CSVs, never regenerate them.**
- Parses every pipeline source with `ast` and asserts none import the generator module -> `test_pipeline_never_imports_the_generator` in [tests/test_constraints.py](../tests/test_constraints.py)

**R26 (T) - rich-tier volume, balanced across emotions.**
- Asserts rich row counts of 16000 / 4000 / 10800, exact per-emotion balance on train and test, and
  400 counterfactual groups of 27 (50 groups per emotion) -> `test_rich_tier_row_counts_and_balance` in [tests/test_dataset_integrity.py](../tests/test_dataset_integrity.py)

## 8. Code-quality properties

**R27 (I, T) - a traceable record of each pipeline step's start.**
- Captures a run's logs with `caplog` and asserts each numbered step message ("Step 1".."Step 5") is
  emitted -> `test_entry_point_trains_and_prints_report` in [tests/test_end_to_end.py](../tests/test_end_to_end.py)

**R28 (T) - the ordered pipeline stages are identifiable in the source.**
- Asserts each entry point's source contains the numbered `# Step N` comments 1 through 5 -> `test_entry_point_marks_numbered_pipeline_steps` in [tests/test_constraints.py](../tests/test_constraints.py)

**R29 (I) - one shared implementation, no logic duplicated across entry points.**
- Inspection: all mechanism lives in `src/` and each `run_vN.py` is a thin configuration -> ADR-007
  in [DECISIONS.md](./DECISIONS.md); the R25 and R28 tests over the entry points guard specific facets
  of this

**R30 (T) - determinism: every stochastic component is seeded.**
- Asserts a saved model, reloaded, reproduces predictions exactly -> `test_save_load_reproduces_predictions` in [tests/test_persistence.py](../tests/test_persistence.py)
- Asserts the cost-sensitive decision rule round-trips and reproduces predictions after reload -> `test_cost_sensitive_model_persists_its_decision_rule` in [tests/test_persistence.py](../tests/test_persistence.py)

**R31 (T) - every module, class, and function is self-documenting.**
- Walks every module under `src/` with `ast` and asserts a docstring on the module and on every
  class and function definition -> `test_src_modules_classes_and_functions_are_documented` in [tests/test_constraints.py](../tests/test_constraints.py)

**R32 (A) - the load-bearing logic is covered by automated tests.**
- Meta: the suite covers the wheel distance ([tests/test_wheel.py](../tests/test_wheel.py)), the
  three metrics ([tests/test_metrics.py](../tests/test_metrics.py)), and dataset loading
  ([tests/test_data.py](../tests/test_data.py)) - the functions this requirement names

## 9. Persistence & the classify tool

**R33 (T) - persist the trained model so it reloads without retraining.**
- Saves then reloads a fitted pipeline and asserts identical predictions with no retraining -> `test_save_load_reproduces_predictions` in [tests/test_persistence.py](../tests/test_persistence.py)

**R34 (T) - persist the performance statistics as a self-describing record.**
- Asserts `metrics.json` is written and round-trips the reported statistics with their `version` and
  `tier` -> `test_metrics_json_round_trips` in [tests/test_persistence.py](../tests/test_persistence.py)

**R35 (T, D) - a classify tool returns exactly one label for free text.**
- Asserts the classify facade returns a single valid emotion, including for a text-only model with no
  protected input -> `test_classify_returns_a_plutchik_label`, `test_fair_model_is_text_only_but_classify_still_works` in [tests/test_persistence.py](../tests/test_persistence.py)
- Demonstration: `classify.py --version v1 --text "..."` prints one emotion label -> [classify.py](../classify.py)

## Coverage summary

- **35** requirements, each with a named method and at least one linked check.
- **32** are backed by an automated **Test** (green under `pipenv run pytest`).
- **3** rest on non-test methods, by their nature:
  - **R11** (Demonstration) - reconstructing the environment is an operational step (`pipenv sync`),
    not a unit under test.
  - **R24** (Analysis + Demonstration) - the injected bias is an *assumption about the data world*;
    it is argued by construction (metadata-only bias, ADR-001) and demonstrated by the v1 > v2
    accuracy gap on the rich tier, rather than re-encoded as a committed test.
  - **R29** (Inspection) - "one shared implementation, no duplicated logic" is a design property
    reviewed in the source; the R25 and R28 tests guard specific facets of it.

## Reproducing the checks

```
pipenv run pytest -q                              # all Test-method evidence (T), CPU, seconds
pipenv run pytest tests/test_dataset_integrity.py # R3/R6/R21/R22/R26 over the committed CSVs
pipenv sync                                        # R11 - reconstruct the pinned environment
pipenv run python run_v1.py --tier rich            # R24 demo - accuracy strong (uses identity)
pipenv run python run_v2.py --tier rich            # R24 demo - lower accuracy (text only)
pipenv run python run_v3.py --tier rich            # R14 demo - lower severe-error rate than v2
```
