# Justifications (jPipe)

Executable **assurance cases** for this project's goals, written in the
[jPipe](https://www.jpipe.org) justification language. An argument concludes at the **goal** level
(GOALS.md) and `assemble`s the arguments of the **requirements** (REQUIREMENTS.md) that serve it; each
piece of **evidence** is a real check that runs - it delegates to the VALIDATION.md matrix (a pytest
node or a persisted `metrics.json` field). The checks that back the argument are exactly the ones the
requirements are validated by, so the diagram is a live view of the system, not decoration.

## MVP: the Fairness goal (G2.1)

```
fairness  (GOALS.md G2.1 - "The classifier is fair")   =  assemble(r13, r20)
├── r13   REQUIREMENTS.md R13 - protected attributes removed before training
│         evidence -> tests/test_data.py::test_drop_removes_named_columns_and_shrinks_X
└── r20   REQUIREMENTS.md R20 - predictions identity-invariant within a counterfactual group
          strategy -> model/v2/metrics.json  flip_rate_overall == 0        (R18)
          evidence -> tests/test_dataset_integrity.py::...full_27_cell_identity_grid  (R22)
```

Files:

| File | Role |
|---|---|
| `r13.jd`, `r20.jd` | the two requirement arguments |
| `fairness.jd` | the goal argument - `assemble(r13, r20)` |
| `steps/fairness.py` | real evidence, one `@jpipe_link` per node |
| `fairness.json` | compiled, executable model (committed) |
| `fairness.svg` | rendered diagram (committed) |

## Compile and run

```
# from this folder
jpipe process -m fairness -i fairness.jd -f json -o fairness.json   # executable model
jpipe process -m fairness -i fairness.jd -f svg  -o fairness.svg    # diagram
jpipe-runner --library steps/fairness.py --diagram fairness fairness.json
```

Every node reports **PASS**; the conclusion "The classifier is fair (G2.1)" holds. The evidence shells
into the tutorial's pipenv env (`pipenv run ...`), so jpipe-runner needs no ML dependencies of its own,
and it will run `run_v2.py --tier smoke` once to produce `model/v2/metrics.json` if it is absent.

**Negative control.** Point the argument at the accurate-but-unfair v1 model:

```
FAIRNESS_MODEL=v1 jpipe-runner --library steps/fairness.py --diagram fairness fairness.json
```

v1 keeps the identity columns, so its flip-rate is non-zero and the argument **FAILs** at
`fairness:r20:s`, skipping the goal conclusion - proof that the argument really discriminates.

## Conventions

See CLAUDE.md ("Justifications (jPipe)"). In short: conclude at the goal level; each `.jd` opens with a
`/** ... */` block comment sourcing its argument to GOALS / REQUIREMENTS / DECISIONS; the concrete
*how it is checked* lives in the step docstrings, not the `.jd`.
