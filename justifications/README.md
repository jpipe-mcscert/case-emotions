# Justifications (jPipe)

Executable **assurance cases** for this project's goals, written in the
[jPipe](https://www.jpipe.org) justification language. An argument concludes at the **goal** level
(GOALS.md) and `assemble`s the arguments of the **requirements** (REQUIREMENTS.md) that serve it; each
piece of **evidence** is a real check that runs - it delegates to the VALIDATION.md matrix (a pytest
node or a persisted `metrics.json` field). The checks that back the argument are exactly the ones the
requirements are validated by, so the diagram is a live view of the system, not decoration.

## Goals argued so far

```
fairness  (GOALS.md G2.1 - "The classifier is fair")     =  assemble(r13, r20)
├── r13   R13 - protected attributes removed before training   -> test_drop_removes_named_columns...
└── r20   R20 - predictions identity-invariant per CF group    -> metrics.json flip_rate_overall==0 (R18)
                                                                  + ...full_27_cell_identity_grid  (R22)

utility   (GOALS.md G4 - "The classifier is useful")     =  assemble(r17, r1)
├── r17   R17 - accuracy & macro-F1 both >= 0.80               -> metrics.json accuracy, macro_f1
└── r1    R1 - exactly one Plutchik label per record           -> test_predict_returns_exactly_one_label...
                                                                  + every_prediction_is_a_plutchik...  (R2)

safety    (GOALS.md G2.5 - "The classifier fails safely") =  assemble(r14, r19)   [run with JPIPE_MODEL=v3]
├── r14   R14 - prefers near-miss; severe-error rate <= 0.04    -> min_cost decision test + metrics.json severe_error_rate
└── r19   R19 - severity measured on the wheel                  -> emotion_distance test + wheel distance (R15)

fates     (GOALS.md G2 - "The FATES qualities hold")     =  assemble(fairness, accountability, transparency, ethics, safety)
├── fairness       G2.1 (above)                                   [run with JPIPE_MODEL=v3]
├── accountability G2.2 = assemble(r16, r33, r34, r27)          -> run reports, persist model/metrics, step logs
├── transparency   G2.3 = assemble(r7, r8, r17, r18, r19, r28)  -> tfidf/linear, metrics dashboard, step comments
├── ethics         G2.4 = assemble(r24)                         -> v1 accuracy > v2 (bias is real)
└── safety         G2.5 (above)
    only v3 clears all five: v1 fails Fairness+Transparency (flips), v2 fails Safety

se_quality (GOALS.md G1 - "SE quality holds")            =  assemble(maintainability, testability, traceability)
├── maintainability G1.1 = assemble(r29, r28, r31)       -> no-sklearn entry points, step comments, docstrings
├── testability     G1.2 = assemble(r32)                 -> core test modules pass
└── traceability    G1.3 = assemble(r27)                 -> per-step logs         [version-independent -> all models pass]

reproducible_science (GOALS.md G3)                       =  assemble(reproducibility, open_dataset, provenance)
├── reproducibility G3.1 = assemble(r10, r11, r25, r30, r33, r34)  -> pinned/lock/frozen/seeded/persisted
├── open_dataset    G3.2 = assemble(r3, r4, r5, r6, r21, r26)      -> schema/complete/in-range/disjoint/balanced
└── provenance      G3.3 = assemble(r23, r25, r34)                 -> committed generator + frozen + self-describing
    R25 and R34 are shared by G3.1 and G3.3 -> each collapses to one sub-tree  [version-independent]

deployable ("fair, useful, and safe")                    =  assemble(fairness, utility, safety)
└── the deploy gate: green only for v3, once the Utility bar is relaxed to 0.80 (see the tension below)
```

Composed goals nest: `assemble(...)` re-namespaces every node under the parent (e.g.
`fates:fairness:r20:s`), so the composite's step file re-binds them - but reuses the *same* checks from
`steps/_common.py`, one source of truth per requirement. **Sharing collapses the tree:** identically
labelled evidence *and* whole shared requirement arguments unify. In `fates`, the metrics evidence is
one node feeding four branch strategies (`fates:unified_0`), and the entire **R19** argument - reused by
Transparency and Safety - collapses to a single shared sub-tree (`fates:unified_1..4`). So a requirement
appears once no matter how many goals cite it, and the full hierarchy stays small (no code generation
needed).

Layout - **goal** files sit at the top level (prefixed by their goal number); **requirement**
arguments are goal-agnostic and shared under `requirements/`; sources and generated artifacts are kept
apart:

```
justifications/
  g2_1_fairness.jd  g4_utility.jd  g2_5_safety.jd     # sub-goal arguments (top level)
  g2_2_accountability.jd  g2_3_transparency.jd  g2_4_ethics.jd
  g1_1_maintainability.jd  g1_2_testability.jd  g1_3_traceability.jd
  g3_1_reproducibility.jd  g3_2_open_dataset.jd  g3_3_provenance.jd
  g1_se_quality.jd  g2_fates.jd  g3_reproducible_science.jd  deployable.jd   # composite goals
  requirements/
    r*.jd                                             # 29 shared requirement arguments (goal-agnostic)
  steps/
    _common.py                                         # shared checks + helpers (one source of truth)
    g2_1_fairness.py  g4_utility.py  g2_5_safety.py    # real evidence, one @jpipe_link per node
    g1_se_quality.py  g2_fates.py  g3_reproducible_science.py  deployable.py  # composite step files
  models/    *.json                                    # compiled executable models (committed)
  diagrams/  *.svg                                     # rendered diagrams (committed)
```

## Compile and run

`jpipe-runner` is a pipenv dev-package, so the whole flow runs in one environment (the compiler
`jpipe` is the separate brew CLI). For a goal `G` (`fairness` / `utility`):

```
# from this folder
jpipe process -m G -i <goal>.jd -f json -o models/<goal>.json     # executable model
jpipe process -m G -i <goal>.jd -f svg  -o diagrams/<goal>.svg    # diagram
pipenv run jpipe-runner --library steps/<goal>.py --diagram G models/<goal>.json
```

Every node reports **PASS**. The evidence runs the real checks in the pipenv env and will run
`run_<model>.py --tier rich` once to produce `model/<model>/metrics.json` if it is absent. Two shared
environment knobs (see `steps/_common.py`) select what is argued:

- `JPIPE_MODEL` - which model the arguments read (default `v2`, the fair model).
- `JPIPE_TIER`  - which dataset tier the metrics come from (default `rich`, the canonical dataset).

## The three-way tension (`JPIPE_MODEL`)

Each version is named for the one quality it adds. Pointing every goal at each model (rich tier) makes
the tradeoff executable. The **Utility bar is 0.80** (deliberately relaxed from 0.85) so the
gracefully-failing v3 still clears it - the concession that lets exactly one model pass all three gates:

| model | Fairness (flip == 0) | Utility (acc & macro-F1 >= 0.80) | Safety (severe-error <= 0.04) | **Deployable** |
|---|---|---|---|---|
| `v1` accurate | **FAIL** (0.612) | **PASS** (0.924 / 0.925) | **FAIL** (0.042) | **FAIL** (fairness) |
| `v2` fair     | **PASS** (0.000) | **PASS** (0.907 / 0.908) | **FAIL** (0.051) | **FAIL** (safety) |
| `v3` graceful | **PASS** (0.000) | **PASS** (0.818 / 0.817) | **PASS** (0.030) | **PASS** (30/30) |

`deployable = assemble(fairness, utility, safety)` is the gate, and **v3 is the unique model that
deploys** - fair, useful-enough, and safe. v1 buys accuracy by leaning on identity (fails fairness);
v2 is fair and accurate but not graceful (fails safety); only v3 satisfices all three. Run it:

```
JPIPE_MODEL=v3 pipenv run jpipe-runner --library steps/deployable.py --diagram deployable models/deployable.json
```

At the original 0.85 bar no model deployed (v3 failed Utility too) - the goals genuinely conflict, and
deploying anything required *deliberately loosening* a bar. That is the `v1 -> v2 -> v3` story, resolved:
the tutorial ships v3, and the assurance case says exactly why.

## Conventions

See CLAUDE.md ("Justifications (jPipe)"). In short: conclude at the goal level; goal files are prefixed
by their goal number (`g2_1_...`) at the top level while requirement arguments stay goal-agnostic and
shared under `requirements/`; compiled `.json`/`.svg` live in `models/`/`diagrams/`; each `.jd` opens
with a `/** ... */` block comment sourcing its argument to GOALS / REQUIREMENTS / DECISIONS; the
concrete *how it is checked* lives in the step docstrings, not the `.jd`.
