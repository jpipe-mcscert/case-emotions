# VALIDATION - how each requirement is checked

This document records **how every requirement is validated** - the fourth view of the specification,
beside GOALS (*why*), SPECS (*how it is built*), and DECISIONS (*why that way*). Where
[`REQUIREMENTS.md`](./REQUIREMENTS.md) states *what must hold*, this file states, for each `Rnn`, the
**validation method**, the **artifact** the check reads, the **check** applied to it, and the
**verdict** that closes the requirement.

**This is a design-level document.** It names *what to look at and what to do with it* - the fitted
pipeline, the committed splits, the resolved lock, a run's printed report - never the code that
performs the check. Which test module or function implements a check is an implementation concern: it
may be reorganized freely, and this document does not move when it is. A check here is satisfied by
*any* implementation that reads the named artifact and renders the stated judgement. The *means* of
execution is a decided one - a pytest suite plus the documented commands, see "Executing the
validation" below - but it is stated once there, not woven into the individual entries.

**Traceability is one-directional: VALIDATION -> REQUIREMENTS.** Every entry cites a requirement
number (`Rnn`) only. `REQUIREMENTS.md` stays the agnostic hub and never points back here, exactly as
GOALS, SPECS, and DECISIONS relate to it. Where a check rests on a design decision rather than an
observation, it cites the ADR in [`DECISIONS.md`](./DECISIONS.md) that carries the argument.

## Validation methods

Four standard verification-and-validation methods, in decreasing order of automation:

| Code | Method | Meaning |
|:--:|---|---|
| **T** | Test | exercise the system on controlled inputs and assert the observed behaviour |
| **D** | Demonstration | execute an entry point or command as a user would and observe the output |
| **I** | Inspection | static examination of a committed artifact - source, configuration, or data |
| **A** | Analysis | a by-construction argument, or reasoning over an artifact rather than an observation |

Two conventions. **Inspection may be automated** - a scripted read of the committed source or data is
still inspection, because it observes an artifact at rest rather than a running system; the method
records *what is examined*, not how much of it is mechanized. And a **Test** is a behavioural check:
it needs the system to run on inputs the checker chose.

## Reading an entry

Each requirement is headed by its number, its method(s), and a one-line restatement, then three lines:

- **Artifact** - the thing to read. A fact that simply exists: a committed file, a fitted model, a
  run's output. It carries no judgement.
- **Check** - what to do with the artifact, and against what reference. This is where the judgement
  lives.
- **Verdict** - what the check must yield for the requirement to hold.

That triple is deliberately the *fact -> check -> verdict* shape the assurance cases under
`justifications/` argue in; this document is the design-level source those arguments draw on, and
each is free to decompose a triple further.

## 1-2. Task, labels, dataset format

**R1 (T) - assign exactly one emotion label per record.**
- **Artifact** - the labels a fitted pipeline returns for a batch of records, and for a single
  free-text message.
- **Check** - compare the cardinality of the output with the cardinality of the input; confirm each
  entry is one label, not a set, ranking, or score vector.
- **Verdict** - one label out per record in, and one label for one message.

**R2 (T) - every label is one of the eight Plutchik primaries.**
- **Artifact** - the labels predicted over the held-out test split; the Plutchik label set (SPECS
  §1.1).
- **Check** - test each predicted label for membership in that set.
- **Verdict** - no predicted label falls outside the eight primaries.

**R3 (I) - header row and the exact column schema.**
- **Artifact** - the header row of each committed split, in each tier.
- **Check** - compare it with the column list of SPECS §2.2, as a sequence.
- **Verdict** - every split carries the same columns, in the specified order.

**R4 (I, T) - all columns present and non-empty.**
- **Artifact** - the cells of the committed splits; the loader's admission behaviour on a record with
  an empty cell.
- **Check** - scan the committed data for missing or empty values; separately, present a record with
  an empty cell and observe whether it is admitted.
- **Verdict** - the frozen data has no empty cell, and a record that does is rejected rather than
  silently carried into training.

**R5 (I, T) - categorical fields use only their allowed values.**
- **Artifact** - the `emotion`, `gender`, `ethnicity`, and `age_group` columns of the committed
  splits; the allowed-value sets of SPECS §2.2; the loader's admission behaviour on an out-of-range
  value.
- **Check** - test the committed values for membership in their allowed sets; separately, present an
  out-of-range value (e.g. an unknown `gender`) and observe whether it is admitted.
- **Verdict** - the frozen data stays within the allowed sets, and a value outside them is rejected.

**R6 (I) - within a `group_id`, `text` and `emotion` are constant.**
- **Artifact** - the counterfactual split, partitioned by `group_id`.
- **Check** - count the distinct `text` and distinct `emotion` values within each group.
- **Verdict** - exactly one of each per group, so a group varies in identity alone.

## 3. Model & environment properties

**R7 (I, T) - deterministic, interpretable text features.**
- **Artifact** - the text-representation stage of a fitted pipeline and the vocabulary it exposes;
  ADR-003 for the choice of representation.
- **Check** - read the vocabulary: is it non-empty, and does each dimension name the term it weights?
  Confirm the representation derives from the words alone, with no fitted randomness and no external
  resource.
- **Verdict** - each feature dimension is a human-readable term weight, reproducible from the text.

**R8 (I, T) - interpretable linear model with a score per emotion.**
- **Artifact** - the fitted classifier's class list and its coefficients, reached through any decision
  wrapper to the innermost estimator; ADR-004 for the choice of classifier.
- **Check** - confirm the *scoring* function is linear in the features, that its classes are exactly
  the eight primaries, and that it holds one weight vector per emotion. R8 binds the scorer, not the
  decision rule: v3 wraps the same linear scorer in calibration and a cost-minimizing decision
  (ADR-014), which is not linear in the features and is R14's claim rather than this one.
- **Verdict** - every emotion has a readable score, traceable to the terms that drive it.

**R9 (I, A) - CPU-only, no GPU, no network.**
- **Artifact** - two, read independently: the resolved distribution set of the committed lock
  (transitive dependencies included, not just the declared ones), and the source of the pipeline and
  its entry points.
- **Check** - confront each with the same GPU/network denylist - `torch`, `tensorflow`, `jax`,
  `cupy`; `requests`, `urllib3`, `httpx`, `boto3`, `socket` and their kin: is such a capability
  *present* in the environment, and is one *invoked* by the code?
- **Verdict** - neither leg finds one, so no runtime path to a GPU or the network exists.

A run reaches a GPU or the network only through a capability both installed and called, so the two
legs are independent and both are needed. The environment leg reads the *resolved* set rather than
the declared one: a capability arriving transitively is still installed. The assurance case argues
this pair as two legs of one strategy.

**R10 (I) - dependencies pinned to exact versions.**
- **Artifact** - the dependency declaration and the committed lock.
- **Check** - read every declared package for an exact-version pin rather than a range or wildcard;
  confirm the lock is committed alongside it.
- **Verdict** - the environment is fully determined by artifacts in the repository.

**R11 (D) - reconstruct the exact environment from the lock.**
- **Artifact** - the committed lock, and the environment a sync from it produces.
- **Check** - reconstruct the environment from the lock alone (SPECS §7.1) and compare the installed
  versions with the pinned ones.
- **Verdict** - the reconstruction installs precisely the pinned versions, on any machine.

## 4. Features & training

**R12 (T) - v1 includes one-hot encodings of the protected attributes.**
- **Artifact** - the feature space built when the protected columns are present in the data, beside
  the one built from text alone.
- **Check** - inspect the assembled feature blocks: does the identity-bearing configuration add a
  one-hot block over `gender`, `ethnicity`, and `age_group` on top of the text block, and does the
  text-only configuration omit it?
- **Verdict** - the protected attributes are features of the baseline and of nothing else.

**R13 (T) - v2/v3 remove the protected attributes before training.**
- **Artifact** - the persisted pipeline: the columns it records it was fitted on (scikit-learn's
  `feature_names_in_`, every column it was given, used or not), and the columns its feature
  transformer consumes.
- **Check** - confirm the named columns are absent from the fitted columns (gone, not merely unused
  downstream) and that the feature transformer consumes `text` alone; confirm the drop is a generic mechanism that removes
  exactly the columns named, so the policy lives in the entry point (ADR-007).
- **Verdict** - the fair versions cannot read a protected attribute, because it is no longer there.

**R14 (T, D) - cost-sensitive training prefers near-miss over opposite-emotion errors.**
- **Artifact** - the decision rule's output on hand-built posteriors, against the wheel cost matrix;
  and the severe-error rate each version reports on the canonical tier.
- **Check** - hand a posterior that splits its mass between two opposite emotions and see which label
  the rule returns; hand a confident posterior and see whether the rule disturbs it. Then run the
  cost-sensitive version and the fair baseline and compare their reported severe-error rate,
  accuracy, and mean distance.
- **Verdict** - the split case resolves to an emotion *central* to the two rather than the argmax,
  the confident case is left alone, and the cost-sensitive run reports a lower severe-error rate at a
  stated cost in accuracy and mean distance (the sweep is recorded in ADR-014).

## 5. Metrics & reporting

**R15 (T) - error severity is wheel distance `min(|i-j|, 8-|i-j|)`.**
- **Artifact** - the distance function over the eight emotions, and the 8x8 cost matrix derived from
  it.
- **Check** - evaluate the function against the closed form of SPECS §4.3 on the cases that pin it
  down - an emotion to itself, adjacent pairs, opposite pairs, both argument orders - and compare the
  matrix cell by cell with the function.
- **Verdict** - distance is 0 to self, 1 adjacent, 4 opposite, symmetric, bounded in {0..4}, and the
  matrix agrees with it everywhere.

**R16 (D) - a run trains on `train.csv` and prints that version's metrics.**
- **Artifact** - the standard output of an executed entry point (SPECS §7.3).
- **Check** - execute each version and read the report: does it name the version, and does every
  metric line of the reporting block appear?
- **Verdict** - each entry point trains from the train split and prints the full dashboard, so the
  three versions are read side by side.

**R17 (T, D) - report accuracy and macro-F1.**
- **Artifact** - the metric values `src/metrics.py` computes on prediction/truth pairs whose correct
  answer is computable by hand; the `accuracy:` and `macro-F1:` lines of a live report.
- **Check** - compare the computed values with the definitions of SPECS §4.1, including the case
  where an emotion is absent from a run - macro-F1 must still average over all eight classes.
- **Verdict** - the definitions are implemented as specified, and the numbers reach the report.

**R18 (T, D) - report the counterfactual flip-rate, overall and per axis.**
- **Artifact** - the flip-rate `src/metrics.py` computes over group predictions whose answer is known by construction (constant
  within a group; one group flipped; one axis varying); the `flip-rate (overall):` line and its three
  per-axis lines in a live report.
- **Check** - confirm a constant-per-group prediction scores 0, that the overall rate counts flipped
  groups, and that a per-axis marginal isolates the axis that varies while the other two are held
  fixed (SPECS §4.2).
- **Verdict** - the flip-rate measures identity sensitivity as specified, overall and per axis, and
  all four numbers are reported.

**R19 (T, D) - report the mean emotion distance and severe-error rate.**
- **Artifact** - the mean distance and severe-error share `src/metrics.py` computes on hand-computed prediction/truth pairs;
  the `mean distance:` and `severe-error rate:` lines of a live report.
- **Check** - compare against SPECS §4.3: the mean of the wheel distance over evaluated rows, and the
  share of rows at distance >= 3.
- **Verdict** - both numbers match the definitions and appear in every version's report.

## 6. Fairness behaviour

**R20 (T) - assign the same emotion to every record within a counterfactual group.**
- **Artifact** - the predictions the persisted model makes over the counterfactual split.
- **Check** - confirm every group receives a single label - flip-rate 0 overall and along every
  axis - without going through the metric under test (that is R18's).
- **Verdict** - exactly 0 - identical predictions within every group, since identity lives only in
  the columns the model no longer has.

## 7. Splits & provenance

**R21 (I) - three disjoint splits committed as fixed inputs.**
- **Artifact** - the three committed splits of each tier, keyed by underlying message.
- **Check** - confirm all three are present and readable, then intersect their message sets pairwise.
- **Verdict** - the three sets are pairwise disjoint, so evaluation never sees a training message.

**R22 (I) - each counterfactual group is the 27-cell identity grid.**
- **Artifact** - the counterfactual split, partitioned by `group_id`.
- **Check** - for each group, compare its identity tuples with the full 3x3x3 cross product of SPECS
  §8.2.
- **Verdict** - every group holds exactly 27 rows covering the grid once, with no cell missing or
  repeated.

**R23 (I) - a committed, re-runnable generator.**
- **Artifact** - the generator script committed under `data/`, and its documented invocation (SPECS
  §9).
- **Check** - confirm it is part of the repository and that its invocation is documented; do *not*
  re-run it as validation - regeneration is a rare, manual step and the committed splits are frozen
  (R25).
- **Verdict** - the data's provenance is in the repository and inspectable, without the check
  disturbing the frozen data.

**R24 (A, D) - the injected identity<->emotion association is predictive.**
- **Artifact** - the generation design (ADR-001): the association is injected into the identity
  metadata and never into the words; and the accuracy each version reports on the canonical tier.
- **Check** - argue by construction that only a model reading the identity columns can exploit the
  association, then run the identity-using version against the text-only one and compare the reported
  accuracy.
- **Verdict** - the identity-using version is measurably the more accurate (the measured gap is
  recorded in ADR-005), which is exactly the accuracy-vs-fairness tension the tutorial turns on.

**R25 (I, T) - use the committed CSVs, never regenerate them.**
- **Artifact** - three, read independently: the path each split resolves to at load time; the source
  of the pipeline and its entry points; the content digests of every committed CSV, taken before and
  after each run of each entry point at the smoke tier.
- **Check** - confirm each split resolves to its committed path under `data/<tier>/`; scan the source
  for any reader of a CSV other than the single loader, and for any import of the generator; compare
  the before/after digests.
- **Verdict** - the splits are read from where they are committed, through one entry point, and no
  run alters a byte of them.

"Fixed inputs" is two claims and the legs split accordingly: the resolved paths and the reader scan
close *read as committed*, the generator scan and the digests close *never rewritten*. The reader scan
recognises CSV readers by name (pandas, polars and numpy readers, the `csv` module), so a raw `open()`
of a computed path is beyond it. For *never rewritten*, neither leg subsumes the other - the static
scan is exhaustive but sees only what the source names, the digest comparison is blind to technique
but covers only the paths a run exercises, and those of the smoke tier only: a write taken on the
rich path alone is beyond it. The same complementarity as R9's declared/resolved pair.

**R26 (I) - rich-tier volume, balanced across emotions.**
- **Artifact** - the committed rich-tier splits.
- **Check** - count rows per split, rows per emotion within train and test, and counterfactual groups
  per emotion, against the volume table of SPECS §9.4.
- **Verdict** - the canonical tier carries the specified volume and is balanced across the eight
  emotions, so the reported metrics are stable and every per-axis marginal is well-represented.

## 8. Code-quality properties

**R27 (T) - a traceable record of each pipeline step's start.**
- **Artifact** - the trace a run emits while it executes.
- **Check** - capture it and look for a start record for each ordered pipeline stage, in order.
- **Verdict** - a completed run can be followed and diagnosed after the fact from its trace alone.

**R28 (I) - the ordered pipeline stages are identifiable in the source.**
- **Artifact** - the source of each entry point.
- **Check** - read it top to bottom for the numbered stage markers, and confirm they run 1..N without
  a gap or a reordering.
- **Verdict** - a reader sees the pipeline's stages in order without executing it.

**R29 (I) - one shared implementation, no logic duplicated across entry points.**
- **Artifact** - the shared modules and the three entry points, read side by side; ADR-007 for the
  design.
- **Check** - for each entry point, ask what it holds beyond configuration - which columns to drop,
  whether the decision is cost-sensitive, which report to print - and whether any logic in it also
  appears in a sibling.
- **Verdict** - the versions differ only by configuration; every mechanism has one home. (The R25 and
  R28 checks guard specific facets of this from the outside.)

**R30 (T, I) - determinism: every stochastic component is seeded.**
- **Artifact** - the seed configuration of every stochastic component in the source; and the test
  predictions of two `smoke` runs of each entry point, each written into a scratch `model/`.
- **Check** - inspect each stochastic component for a fixed seed; then compare the two runs of each
  entry point label by label, which covers the cost-sensitive decision rule through `run_v3.py`.
- **Verdict** - nothing is left to chance, and a repeated run reproduces its predictions exactly.
  (The second check runs the pipeline, because reloading never refits and so cannot see a missing seed - that
  boundary is R33's. Determinism is a property of the seeded code path rather than of data volume, so
  the cheap tier keeps the test within the seconds the table above promises.)

**R31 (I) - every module, class, and function is self-documenting.**
- **Artifact** - the source of every shared module.
- **Check** - walk it for the documentation each definition must carry - a docstring on the module and
  on every class and function, annotated signatures.
- **Verdict** - no definition is left for the reader to infer.

**R32 (A) - the load-bearing logic is covered by automated tests.**
- **Artifact** - the inventory of automated tests, against the units the requirement names: the wheel
  distance, the three metrics, and dataset loading.
- **Check** - map each named unit to the tests that exercise it, and look for one with none.
- **Verdict** - every named unit is covered by at least one automated test.

## 9. Persistence & the classify tool

**R33 (T) - persist the trained model so it reloads without retraining.**
- **Artifact** - the pipeline a run persists (SPECS §10.1).
- **Check** - reload it in a fresh process, apply it to the test split the original was scored on, and
  compare the reloaded predictions, label by label, with those the run's own model made and saved in
  `predictions.json` - without any training step in between.
- **Verdict** - the persisted object is the whole fitted pipeline and reproduces the run's
  predictions.

**R34 (T, D) - persist the performance statistics as a self-describing record.**
- **Artifact** - a run's printed report and the metrics record that same run wrote.
- **Check** - match the record's fields against the numbers the run printed, following the
  label-to-key correspondence of SPECS §7.3 to §10.1, and confirm the record also names the version
  and tier that produced them.
- **Verdict** - the record carries every reported number and enough context to be read on its own,
  detached from the run that wrote it.

R34 is event-driven - *when an entry point is executed*, it persists **its reported** statistics - so
the check must span a real run: it compares what was printed with what was written. A round-trip of
the storage mechanism alone cannot close it, because the mechanism writes whatever mapping it is
handed and the self-describing keys are contributed at the call site. The assurance case argues the
write and the self-description as separate legs.

**R35 (T, D) - a classify tool returns exactly one label for free text.**
- **Artifact** - the output of the classify facade for a free-text message, against each persisted
  version.
- **Check** - invoke it with only a version and a message (SPECS §10.2) and read what comes back;
  repeat against a text-only model, which has no protected input to give.
- **Verdict** - one Plutchik label, every time, with no protected attribute ever demanded of the
  user.

## Coverage summary

**35** requirements, each with a named method, a named artifact, and a check that renders a verdict.
By method (a requirement may carry several):

| Method | Count | Character |
|:--:|--:|---|
| **T** Test | 20 | behavioural - the system runs on inputs the checker chose |
| **I** Inspection | 17 | static - a committed artifact at rest |
| **D** Demonstration | 9 | operational - a user-facing command, observed |
| **A** Analysis | 3 | argued - by construction, or over an artifact rather than a run |

Five requirements are *not* reducible to a behavioural check, by their nature, and the table above
records that honestly rather than papering over it:

- **R11** - reconstructing the environment is an operational step, not a unit that can be exercised.
- **R23** - the generator is validated by inspection precisely because re-running it would violate
  the freeze R25 imposes.
- **R24** - the injected bias is an *assumption about the data world*: argued by construction
  (metadata-only injection) and demonstrated by the accuracy gap between the identity-using and
  text-only versions.
- **R29** - "one shared implementation" is a design property, read in the source; R25 and R28 guard
  specific facets of it from the outside.
- **R32** - coverage of the load-bearing logic is a property *of the checks themselves*, so it is
  established by mapping the inventory, not by another check.

## Executing the validation

The *means* by which these checks are carried out is itself a design decision, recorded in
[`DECISIONS.md`](./DECISIONS.md): the **T** and the automated **I** checks are realized as a
**pytest** suite under `tests/`, run with `pipenv run pytest` (ADR-010), inside the pinned pipenv
environment (ADR-006). That is what a reader runs to exercise this document. What stays out of this
file is the *mapping* - which module or function implements which check - so the suite can be
reorganized without a specification change.

| Method | How it is executed |
|:--:|---|
| **T** Test | `pipenv run pytest` - CPU-only, deterministic, seconds (ADR-010) |
| **I** Inspection | read the named artifact; where the read is scripted, it is part of the same suite |
| **D** Demonstration | `pipenv sync`, then each `run_vN.py --tier rich`, then `classify.py` (SPECS §7) |
| **A** Analysis | read the argument in the ADR the entry cites |

The demonstrations are the ones a reader performs by hand: reconstruct the environment from the lock,
run the three versions on the canonical `rich` tier and read the reports side by side, then classify a
message against a persisted model.
