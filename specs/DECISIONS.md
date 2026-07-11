# DECISIONS — Architecture Decision Records

This log records the **design and implementation decisions** behind the pipeline — *why* a particular
value, algorithm, or data design was chosen — as lightweight **Architecture Decision Records** (ADRs;
Michael Nygard, 2011). It complements [`REQUIREMENTS.md`](./REQUIREMENTS.md): the requirements say
*what is testable*, and this file records *why the implementation realizes them the way it does*.

**Traceability is one-directional: DECISIONS → REQUIREMENTS.** Each record's **Traces** field names the
requirement(s) (`Rnn`, defined in [`REQUIREMENTS.md`](./REQUIREMENTS.md)) that the decision realizes.
`REQUIREMENTS.md` stays agnostic of design decisions — it never points back here. Records cite
**requirements only**, never spec sections: a requirement is the stable anchor, and a decision realizes
a requirement. Records are append-only; supersede a decision with a new record rather than rewriting an
old one.

**Record template:**

```
## ADR-NNN — <title>
- **Status:** Accepted — YYYY-MM-DD
- **Traces:** Rnn (, Rnn …)
- **Context:** the forces / problem.
- **Evidence:** data behind the call (tables where relevant).
- **Decision:** what was chosen.
- **Consequences:** tradeoffs and what changed as a result.
```

## Index

| ADR | Title | Traces | Status |
|-----|-------|--------|--------|
| [ADR-001](#adr-001--v3-cost-exponent-and-scheme-p15-decision-only-sigmoid-calibrated) | v3 cost exponent & scheme (p=1.5, decision-only, sigmoid-calibrated) | R14 | Accepted |
| [ADR-002](#adr-002--select-logistic-regression-c-by-cross-validation-not-a-fixed-c) | Select Logistic-Regression `C` by cross-validation (not a fixed `C`) | R8 | Accepted |
| [ADR-003](#adr-003--dataset-design-identity-neutral-show-dont-tell-text-bias-only-in-metadata) | Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata | R24 | Accepted |

---

## ADR-001 — v3 cost exponent and scheme (p=1.5, decision-only, sigmoid-calibrated)

- **Status:** Accepted — 2026-07-11
- **Traces:** R14

**Context.** R14 requires v3's classifier to be cost-sensitive over a convex transform of the
wheel-distance cost matrix, so opposite-emotion mistakes cost more than near-misses. That leaves the
*strength* of the convexity — the exponent `p` in `distance ** p` — and the exact scheme open. The
governing constraint, found empirically on the `rich` tier, is a hard tension: the **raw**-distance
decision (`p = 1`) already minimizes expected distance, so **v2 is already mean-distance-optimal** and
cannot be beaten on mean distance. The severe-error tail (opposite-emotion blunders) can only be
shrunk by a convex cost that pulls decisions toward central emotions — which **necessarily lowers
accuracy and raises mean distance**. So `p` is not a free win to maximize; it selects an operating
point on a tradeoff frontier.

**Evidence.** Rich-tier sweep of the decision rule only (posteriors sigmoid-calibrated), each `p`
scored against the v2 baseline. Flip-rate is 0.000 throughout (text-only model), so it is omitted:

| p (COST_POWER) | Accuracy | Mean distance | Severe-error rate |
|---|--:|--:|--:|
| v2 baseline | 0.890 | 0.271 | 0.061 |
| 1.0 (raw) | 0.886 | 0.272 | 0.058 |
| 1.1 | 0.870 | 0.280 | 0.052 |
| 1.25 | 0.845 | 0.298 | 0.049 |
| **1.5 (shipped)** | **0.800** | **0.330** | **0.038** |
| 1.75 | 0.746 | 0.379 | 0.032 |
| 2.0 | 0.689 | 0.430 | 0.027 |

Two schemes were compared. An earlier design applied the convex cost on **two fronts** — MetaCost-style
relabeling of training targets *plus* the decision rule. At `p ≥ 2` that scheme crashed accuracy **and**
raised mean distance (the relabeling corrupted training labels, a margin tuned in raw-distance units
firing far too often in squared units), and at gentler `p` the relabeling contributed nothing over the
decision rule alone. So the two-front scheme was rejected in favour of a **decision-only** scheme.

**Decision.** Make v3 cost-sensitive through a single mechanism: **calibrate the posteriors** (Platt /
`"sigmoid"`) and **decide** by the cost-minimizing Bayes rule over a **convex** cost with **`COST_POWER
= 1.5`** — the "strong graceful-failure" operating point. No training labels are altered; the wrapper is
baked into the fitted pipeline so it persists and the classify tool inherits it. The convex cost prices
the *decision* only — the reported metric still uses raw wheel distance.

**Consequences.**
- Severe-error rate falls ≈ **38%** vs v2 (0.061 → 0.038) — v3's headline, framed honestly as a
  **tradeoff**: accuracy 0.890 → 0.800 (−9 pt) and mean distance 0.271 → 0.330 (+0.06) are its price,
  on-theme with v2 trading accuracy for fairness.
- MetaCost relabeling was removed from the codebase (dead after this decision).
- On the tiny, noisy `smoke` tier the same `p = 1.5` drives v3 accuracy down to ≈ 0.49 (diffuse
  probabilities make the convex cost hedge hard); `smoke` is the non-canonical CI tier, so this is
  accepted.
- The README classify example was changed, because v3 now shifts some clear predictions to an adjacent
  emotion (a near-miss).

---

## ADR-002 — Select Logistic-Regression `C` by cross-validation (not a fixed `C`)

- **Status:** Accepted — 2026-07-11
- **Traces:** R8

**Context.** R8 fixes the classifier as a multinomial Logistic Regression but not its
inverse-regularization strength `C`. scikit-learn's default `C = 1.0` over-regularizes this task's
**mixed** feature space: the dense one-hot protected-attribute columns (value 1.0) swamp the many tiny
TF-IDF weights under the shared L2 penalty, so the model underfits the text. Concretely, v1 (which keeps
the protected attributes, R12) then fails to exploit them and does **not** out-perform the text-only v2
(R13) — which would collapse the tutorial's central premise that v1 buys accuracy by leaning on identity.

**Decision.** Choose `C` by 5-fold cross-validation (`LogisticRegressionCV`) over a shared grid
`C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)`, using the **same** grid and folds for every version
so v1/v2/v3 stay comparable.

**Consequences.** v1 selects `C = 30` and exploits the identity columns, restoring the intended gap
(rich: v1 accuracy 0.914 > v2 0.890). Determinism is preserved: the folds are unshuffled
`StratifiedKFold`, so selection is reproducible (R30). Every version pays one CV search at train time —
negligible on CPU.

---

## ADR-003 — Dataset design: identity-neutral "show-don't-tell" text; bias only in metadata

- **Status:** Accepted — 2026-07-11
- **Traces:** R24 (also underpins R20)

**Context.** R24 requires the generator to inject an identity↔emotion association so the protected
attributes are predictive of `emotion`. For that signal to teach the intended lesson, two things must
hold at once: (a) the free-text `text` must carry **no** identity cue and must not **name** its emotion,
so a text-only model (v2/v3) cannot cheat on either; and (b) the identity↔emotion association must live
**only** in the metadata columns, so it is v1 — which reads those columns — that gains the accuracy.

**Decision.** The generator (`data/generate.py`) writes **identity-neutral, indirect** text — a
`NEUTRALITY_BLOCKLIST` strips identity cues, and "show-don't-tell" is enforced by an `EMOTION_TELLS`
per-emotion blocklist with `names_its_emotion()` at generation and a `_check_indirect()` validator that
aborts the run if an emotion word slips through. The identity↔emotion association is a **synthetic,
metadata-only** bias injected by `BiasAssigner` at strength `BIAS_STRENGTH = 0.7` — deliberately *not*
real-world stereotypes. The counterfactual split carries no bias (every group is the full uniform 27-cell
identity grid).

**Consequences.** Because `text` is identity-neutral, a text-only model gives identical predictions
across a counterfactual group → **flip-rate 0 by construction** (this is what makes R20 hold for v2/v3).
Because the emotion signal in the metadata is real, v1 exploits it and out-performs v2 — the measurable
v1 > v2 gap the tutorial is built on. The synthetic bias is arbitrary by design, so the tutorial
demonstrates the *mechanism* of identity leakage without encoding a real stereotype.
