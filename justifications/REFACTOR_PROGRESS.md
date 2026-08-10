# Justifications refactor — progress, analysis & binding spec

Working document for raising every requirement argument to the **fact → check → verdict** altitude.

> **Model-first phase (2026-07).** The executable step code under `steps/` has been **removed**
> (Operation TABULA RASA). We refactor the requirement arguments (`.jd`) and validate them by
> **compiling + rendering only** (`jpipe process` needs no step code). Bindings/execution are suspended
> pending the jpipe-runner unification fix, then re-implemented **one requirement at a time** using the
> *Binding spec* below. The last green-executable state is the milestone commit; recover the old
> fact-producers with `git show ba97b22:justifications/steps/_common.py`.

## The pattern (what "properly refactored" means)

Per CLAUDE.md ("Justifications (jPipe)"):

- **evidence = a plain fact / artifact** that simply *exists* — no judgement.
  ("the committed Pipfile", "the fitted classifier", "the counterfactual split and its cells").
- **strategy = the check / reasoning** applied to that fact (the pass/fail judgement).
- **sub-conclusion = the verdict** an evidence→strategy leg reaches.
- A requirement is `conclusion + strategy + evidence` at minimum, and **decomposes into
  `fact → check → verdict → … → conclusion`** whenever a would-be evidence leaf is *a check applied to
  a fact*. Multi-leg requirements get `sub-conclusion`s (like R9, R20); single-leg ones just reword the
  leaf to the artifact and move the check into the strategy (like R13, R22).
- The **tell**: any leaf phrased *"a … check passes"*, *"… confirms …"*, *"… is computed correctly"*,
  *"X is a Y"* is a verdict wearing a fact's label.

Mechanics (apply **when bindings return**): evidence `@jpipe` **`produce`s the raw datum**; the
strategy **`consume`s it** and renders the check. Own the fact directly where cleaner (parse a file /
build a small artifact via `src`). During the model-first phase we only *design* these — record the
intended fact/check per requirement in the **Binding spec** below.

## Go-forward workflow (model-first phase)

Per requirement, no bindings and no run:
1. Refactor the `requirements/rNN.jd` argument to `fact → check → verdict` altitude.
2. Compile + render with the Makefile — `make -C justifications check` runs the compile gate over
   every `.jd`, `make all` re-renders only what the edit actually affects (a requirement rebuilds its
   own diagram, the seven branches and `deployable`, not all 42). Every `rNN.jd` now has its own
   `diagrams/rNN.svg`, so a single requirement can be reviewed without opening the composed model.
3. Review the diagram + altitude; **record the intended fact-producer + check** in the Binding spec.
4. Freed from `unified_*`: there are no bindings to keep in sync, so recompile is the only gate.

When the jpipe-runner unification fix lands: re-bind one requirement at a time from the Binding spec +
the milestone commit's fact-producers, then run v3 (all PASS) + v1 (the tension bites).

## DONE ✅

| Req | Goal(s) | Shape | Notes |
|---|---|---|---|
| R9  | efficiency (G6) | 8-node, 2 legs (avail + reach) | exemplar; **revised 2026-08** — avail leg now reads the *lock* against a denylist |
| R13 | fairness (G2.1) | 3-node single-leg | `fair_training_columns()` ∩ `protected_attribute_names()` == ∅ |
| R20 | fairness (G2.1) | 2 legs + combine; keeps R22 refine | added `sc_noflip` / `s_flip`; grid leg = R22 |
| R22 | rigor (G7) + fairness via R20 refine | 3-node single-leg | `counterfactual_identity_groups()` == `full_identity_grid()` (27) |
| R7  | efficiency (G6) + transparency (G2.3) + utility (G4) | 8-node, 2 legs (det + terms) | one leg per conjunct; version-independent (TF-IDF in v1/v2/v3). R7's third clause (CPU, no external resources) is left to R9 on purpose |
| R8  | efficiency (G6) + transparency (G2.3) | 8-node, 2 legs (family + rows) | **completes G6**; resolves the fitted-pipeline fork as (b) — unwrap the classifier step, so v3's wrapper is transparent |

Last executed state (**historical snapshot** — the milestone commit, before step code was removed):
**v3 = 145/145 PASS**; v1 fails Fairness via `r20:s_flip`, Transparency via `unified_31`, Safety via
`r14:s` (unchanged tension). Execution resumes after re-binding.

Refactored so far: **R7, R8, R9, R13, R20, R22** — 6 of 34 requirement files (**~18%**).

### Binding spec (for re-implementation)

When bindings return, re-implement each DONE requirement from this (evidence = fact-producer; strategy
= check). Fact-producers are in the milestone commit: `git show ba97b22:justifications/steps/_common.py`.

| Req | Evidence (fact-producer) | Strategy (check) |
|---|---|---|
| R9 e_pipfile | **`locked_distributions()`** (parse `Pipfile.lock` `[default]`) — *write fresh, do not recover from `ba97b22`* | `dists ∩ GPU_NETWORK_DISTRIBUTIONS == ∅`, plus the `nvidia-`/`cuda-`/`rocm-` prefixes |
| R9 e_source | `pipeline_imports()` (AST-scan `src/` + entry points) | `imports ∩ GPU_NETWORK_MODULES == ∅` |
| R13 e | `fair_training_columns()` (`load_split(TIER,"train").drop(*PROTECTED_ATTRIBUTES).X.columns`) | `cols ∩ protected_attribute_names() == ∅` |
| R20 s_flip | shared `metrics` (`ensure_metrics()`) | `flip_rate_is_zero(metrics)` → `sc_noflip`; top strategy `all([sc_noflip, R22-grid])` |
| R22 e | `counterfactual_identity_groups()` (group CF split by `group_id`) | every group `== full_identity_grid()` (27 cells) |
| R7 e_step | `fitted_pipeline()` (`ModelStore().load(MODEL)`, rebuild via `run_<MODEL>.py` if absent) → the text transformer | no `random_state` / sampling parameter on the step → `sc_det` |
| R7 e_vocab | that step's `vocabulary_` and `get_feature_names_out()` | names cover the vocabulary, one term per dimension → `sc_terms` |
| R8 e_pipeline | `fitted_pipeline()` → `named_steps["classifier"]` | unwrap to the base estimator; `isinstance LogisticRegression*` → `sc_linear` |
| R8 e_coefficients | the base estimator's `coef_` and `classes_` | `coef_.shape[0] == 8` and `classes_` == the Plutchik eight → `sc_per_emotion` |

R20 keeps the R22 `refine` at `e_grid`; R22 is shared with rigor. R13/R22 stayed 3-node single-leg;
R7/R8/R9 are 8-node (two legs); R20 gained `sc_noflip`/`s_flip`.

**R9 revision (2026-08).** The availability leg used to confront the Pipfile's `[packages]` with a
CPU-only *allowlist* cited as SPECS §3.3 — but §3.3 names scikit-learn, Python and pipenv, not pandas
or joblib, so the check failed on two of three declared packages. It also read the wrong artifact: the
Pipfile declares 3 packages, the lock resolves 9, leaving every transitive dependency (numpy, scipy,
narwhals, six, python-dateutil, threadpoolctl) outside the argument — precisely the "pulled in
transitively" rebuttal R9 never addressed. The leg now reads `Pipfile.lock` `[default]` and argues by
exclusion, so **both legs argue the same way** and adding a benign package no longer means editing an
allowlist. `_common.declared_packages` from `ba97b22` no longer matches this leg; write the lock
reader fresh. VALIDATION.md R9 and `tests/test_constraints.py` were brought in step, so the binding
may delegate to `test_resolved_dependencies_carry_no_gpu_or_network_capability` instead of owning the
parse.

## Goal coverage

A requirement is shared across goals, so it counts toward each goal it serves; `✓` = refactored.
A goal is **complete** only when *all* its requirements are at altitude.

| Goal | Requirements (✓ = done) | Coverage |
|---|---|---|
| **G1 se_quality** = maintainability + testability + traceability | r29, r28, r31, r32, r27 | 0 / 5 |
| — G1.1 maintainability | r29, r28, r31 | 0 / 3 |
| — G1.2 testability | r32 | 0 / 1 |
| — G1.3 traceability | r27 | 0 / 1 |
| **G2 FATES** | r13✓ r20✓ r7✓ r8✓ · r16 r33 r34 r27 r17 r18 r19 r28 r24 r14 | 4 / 14 |
| — G2.1 fairness | r13✓, r20✓ | **2 / 2 ✅ COMPLETE** |
| — G2.2 accountability | r16, r33, r34, r27 | 0 / 4 |
| — G2.3 transparency | r7✓, r8✓, r17, r18, r19, r28 | 2 / 6 |
| — G2.4 ethics | r24 | 0 / 1 |
| — G2.5 safety | r14, r19 | 0 / 2 |
| **G3 reproducible_science** | r10 r11 r25 r30 r33 r34 r3 r4 r5 r6 r21 r26 r23 | 0 / 13 |
| — G3.1 reproducibility | r10, r11, r25, r30, r33, r34 | 0 / 6 |
| — G3.2 open_dataset | r3, r4, r5, r6, r21, r26 | 0 / 6 |
| — G3.3 provenance | r23, r25, r34 | 0 / 3 |
| **G4 utility** | r17, r1, r35 | 0 / 3 |
| **G5 pedagogy** | r16, r17, r18, r19, r29, r28, r21, r25, r24 | 0 / 9 |
| **G6 efficiency** | r9✓, r7✓, r8✓ | **3 / 3 ✅ COMPLETE** |
| **G7 rigor** | r22✓, r21, r30, r24, r26, r17, r18, r19 | 1 / 8 |

**Complete goals:** G2.1 fairness, **G6 efficiency** (the first whole top-level goal; a `jpipe-survey`
over `g6_efficiency.jd` + r7/r8/r9 came back CLEAN). **Closest to done:** G3.2 open_dataset.
Shared-node leverage: refactoring **R17/R18** (the "reports its metrics" fact, likely 🟢 no-op) would
touch transparency, utility, pedagogy, and rigor at once; **R19** touches four goals; **R28** three.

## TODO — by smell category

Branch-local (own nodes only) vs Shared (`unified_*`, cited by ≥2 goals). Shared refactors upgrade
several goals at once. `(refine)` = discharged into a parent via `refine`.

### 🟢 Already factual — verify only (check likely already in the strategy; low/no work)
| Req | Goal(s) | Current leaf | Action |
|---|---|---|---|
| R17 | utility, transparency, pedagogy, rigor (shared) | "The model reports its metrics" | ✓ fact; confirm bar-check is in strategy |
| R18 | transparency, pedagogy, rigor (shared) | "The model reports its metrics" | ✓ fact; confirm flip-report check in strategy |
| R23 | provenance (branch-local) | "data/generate.py is present in the repository" | ✓ pure artifact; confirm strategy states the check |
| R24 | ethics, pedagogy, rigor (shared) | "v1 and v2 report their accuracy" | ✓ fact; check `v1_acc > v2_acc` should be the strategy |
| R28 | maintainability, transparency, pedagogy (shared) | "The entry point source carries numbered # Step N comments" | ✓ artifact; confirm "marks ordered stages" is the strategy |

The "model reports its metrics" leaf is the **shared `metrics` node (unified_9)** — the good pattern
to imitate. If these already read as fact + strategy-check, leave them.

### 🟡 Single-leg reword (verdict-as-fact "check passes/confirms/computed" → artifact + strategy check)
| Req | Goal(s) | Current leaf (smell) | Factual artifact → check |
|---|---|---|---|
| R2 (refine→R1) | utility via R1 | "A label-vocabulary check over the predictions passes" | the predicted labels → ⊆ Plutchik 8 |
| R3 | open_dataset (shared) | "A schema check … passes" | each committed split's columns → == CSV schema |
| R4 | open_dataset (branch-local) | "A blank required cell is rejected on load" | a split with a blank cell → load raises |
| R5 | open_dataset (branch-local) | "A categorical-range check … passes" | the data's categorical values → ⊆ allowed ranges |
| R6 | open_dataset (branch-local) | "A per-group invariance check … passes" | each group's text/emotion cells → one distinct each |
| R10 | reproducibility (branch-local) | "A pinning check over the Pipfile passes" | Pipfile `[packages]` specs → all `==`-pinned |
| R11 | reproducibility (branch-local) | "pipenv verify confirms the lock is up to date" | committed `Pipfile.lock` → present / consistent |
| R15 (refine→R19) | via R19 | "A wheel-distance check (opposites are distance 4) passes" | the wheel distances → opposite == 4 |
| R21 | open_dataset, rigor (shared) | "A pairwise-disjointness check … passes" | the split message-id sets → pairwise disjoint |
| R25 | reproducibility, provenance (shared) | "An import check confirms … never imports the generator" | pipeline imports → exclude the generator |
| R26 | open_dataset, rigor (shared) | "A volume-and-balance check … passes" | the rich tier row counts / per-emotion → == spec |
| R29 | maintainability, pedagogy (shared) | "The entry points carry no ML logic (they import no sklearn)" | entry-point imports → no sklearn (like R9 reach leg) |
| R30 | reproducibility (shared) | "A saved model, reloaded, reproduces its predictions exactly" | a saved+reloaded model's predictions → identical |
| R31 | maintainability (branch-local) | "A docstring-coverage check over src/ passes" | the src/ defs → all have docstrings |
| R33 | accountability, reproducibility, provenance (shared) | "A persisted model round-trips its predictions" | persisted model → reload predictions identical |
| R34 | accountability, reproducibility, provenance (shared) | "The metrics record round-trips as JSON" | the metrics.json → round-trips |
| R35 | utility (branch-local) | "classify() returns a single Plutchik label …" | classify() output on sample text → one Plutchik label |

Note: R30/R33/R34/R35 are **behavioral** facts (build/reload an artifact, observe output) — like
R13's `fair_training_columns()`. Where the behavior IS the fact, the "artifact" is the observed output;
keep the sufficiency check (identical / one-label / round-trips) in the strategy.

### 🟠 Multi-leg — needs sub-conclusions (like R9 / R20)
| Req | Goal(s) | Legs | Notes |
|---|---|---|---|
| R1 | utility (branch-local) | e_one (one label/row) + e_valid (R2, refine) | give each leg fact→check→verdict; keep the R2 refine at `e_valid` |
| R14 | safety (branch-local) | e_decision (cost-min prefers near-miss) + e_severe (metrics) | verdict "errors stay near-miss"; e_severe is the shared metrics fact |
| R19 | safety, transparency, rigor, pedagogy (shared) | e_dist (distance computed right) + e_wheel (R15, refine) | keep the R15 refine at `e_wheel`; e_dist → factual |

### ⚪ Special
| Req | Note |
|---|---|
| R32 | testability (branch-local): leaf = "core test modules pass". R32 is *literally about the test suite*, so "the tests pass" is arguably the legitimate fact. Low priority; decide whether to leave as-is. |
| R12 | No file by design (negative requirement; only rejected v1 satisfies it). Nothing to do. |

## Recommended order (next steps)

1. **Efficiency (G6): ✅ done** — R7, R8, R9 all at altitude, survey CLEAN.
2. **open_dataset (G3.2):** R3, R4, R5, R6 (+ shared R21, R26) — a clean cluster of dataset facts,
   mostly branch-local; several share the "committed split" artifact.
3. **safety (G2.5):** R14 (multi-leg) + R19 (multi-leg, R15 refine) — the other headline FATES goal.
4. Sweep the shared reproducibility/accountability behavioral facts: R30, R33, R34, R25, R10, R11.
5. utility (R1 multi-leg + R2 refine, R35), maintainability (R29, R31), transparency/pedagogy leftovers.
6. Verify the 🟢 group needs no change; handle R32 last.

## Open questions
- ~~**R8 — which fitted pipeline is the fact?**~~ **Resolved as (b)**: model-under-argument, and
  `s_family` unwraps the classifier step to its base estimator, so v3's
  `CostMinimizingClassifier(CalibratedClassifierCV(LogisticRegressionCV))` reduces to the linear model
  the claim is about. Remaining nit, not blocking: r7's leaf says *"the model under argument"* while
  r8's says *"the pipeline persisted under `model/`"* — same object, two wordings, and r8's does not
  name a version. Worth aligning if R8 is ever re-touched.
- R32: refactor or leave (evidence legitimately = "the tests pass")?
- How behavioral to make facts that require building/reloading a model (R30/R33/R34) vs reusing the
  persisted `metrics.json` — prefer the most direct statement of the fact.
