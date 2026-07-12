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
├── r17   R17 - accuracy & macro-F1 both >= 0.85               -> metrics.json accuracy, macro_f1
└── r1    R1 - exactly one Plutchik label per record           -> test_predict_returns_exactly_one_label...
                                                                  + every_prediction_is_a_plutchik...  (R2)

deployable ("fair and useful")                           =  assemble(fairness, utility)
└── the deploy gate: green only when every quality goal holds (extensible to Safety G2.5, ...)
```

Composed goals nest: `assemble(fairness, utility)` re-namespaces every node under `deployable:`
(e.g. `deployable:fairness:r20:s`), so `steps/deployable.py` re-binds them - but reuses the *same*
checks from `steps/_common.py`, so there is one source of truth for each requirement's evidence.

Layout - **goal** files sit at the top level (prefixed by their goal number); **requirement**
arguments are goal-agnostic and shared under `requirements/`; sources and generated artifacts are kept
apart:

```
justifications/
  g2_1_fairness.jd  g4_utility.jd  deployable.jd   # goal arguments (top level)
  requirements/
    r13.jd  r20.jd  r17.jd  r1.jd                  # requirement arguments (shared across goals)
  steps/
    _common.py                                     # shared checks + helpers (one source of truth)
    g2_1_fairness.py  g4_utility.py  deployable.py # real evidence, one @jpipe_link per node
  models/    *.json                                # compiled executable models (committed)
  diagrams/  *.svg                                 # rendered diagrams (committed)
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

## The accuracy-vs-fairness tension (`JPIPE_MODEL`)

Pointing every goal at each model makes the tutorial's central tradeoff executable (rich tier). The
composed `deployable` goal is the gate: it is green only when **both** quality goals hold.

| `JPIPE_MODEL` | Utility (acc & macro-F1 >= 0.85) | Fairness (flip-rate == 0) | Deployable |
|---|---|---|---|
| `v2` (fair, text-only) | **PASS** (0.907 / 0.908) | **PASS** (0.000) | **PASS** (20/20) |
| `v1` (keeps identity)  | **PASS** (0.924 / 0.925) | **FAIL** (flip-rate 0.612) | **FAIL** (blocked at fairness) |

```
JPIPE_MODEL=v1 pipenv run jpipe-runner --library steps/deployable.py --diagram deployable models/deployable.json
```

v1 buys its accuracy by leaning on the identity columns, so it clears Utility but fails Fairness -
and therefore is **not deployable**. That is the same story the metrics tell, now as an argument that
gates deployment.

## Conventions

See CLAUDE.md ("Justifications (jPipe)"). In short: conclude at the goal level; goal files are prefixed
by their goal number (`g2_1_...`) at the top level while requirement arguments stay goal-agnostic and
shared under `requirements/`; compiled `.json`/`.svg` live in `models/`/`diagrams/`; each `.jd` opens
with a `/** ... */` block comment sourcing its argument to GOALS / REQUIREMENTS / DECISIONS; the
concrete *how it is checked* lives in the step docstrings, not the `.jd`.
