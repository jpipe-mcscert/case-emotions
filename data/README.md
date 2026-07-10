# `data/` — the frozen dataset

The committed CSVs here are the **frozen inputs** of the tutorial (SPECS §8, §9.3). The pipeline
reads them and **never regenerates them** (R25). Regeneration is a rare, manual step run with
[`generate.py`](./generate.py).

## Two tiers

The dataset is committed in **two tiers**, one per subfolder — each holding the same three splits
with the identical §2 schema:

| Subfolder | Tier | Volume | Use |
|---|---|---|---|
| [`rich/`](./rich/) | rich | §9.4 spec volume (~16k / 4k / 10.8k rows) | the tutorial's canonical dataset |
| [`smoke/`](./smoke/) | smoke | tiny (hundreds of rows) | quick end-to-end / CI validation |

## Files (within each tier subfolder)

| File | Role | Consumed by |
|---|---|---|
| `train.csv` | fit the model | training (all versions) |
| `test.csv` | held-out evaluation | accuracy / macro-F1, emotion distance |
| `counterfactual.csv` | fairness probe | flip-rate |

All share the §2 schema: `id,text,emotion,gender,ethnicity,age_group,group_id` (UTF-8). Within a
tier the three splits are **disjoint by underlying message** (R21). Each `counterfactual.csv` group
is one message expanded into the full **27-cell identity grid** (3 gender × 3 ethnicity × 3
age_group), with `text` and `emotion` held constant (R22, §8.2).

## How the data is made

`generate.py` writes the messages with a **local LLM** (`gemma4:12b` via the Ollama HTTP API, §9.1)
and adds the identity columns and split structure itself (stdlib only — no pipenv needed to run it).

- **Message text is identity-neutral everywhere.** The prompts (explicit constants at the top of
  `generate.py`) forbid names, gendered pronouns, and age/ethnicity cues; a blocklist enforces it.
- **Message text expresses emotion indirectly ("show, don't tell").** The prompts require the
  situation to *convey* the emotion and forbid naming it; the `EMOTION_TELLS` blocklist rejects any
  message containing its emotion's word or close synonyms (`names_its_emotion`), and the validator
  aborts if one slips through. This keeps `text` from being trivially separable, so the identity
  metadata carries signal the words do not — the precondition for v1 > v2 (§9.1, §9.2).
- **The identity↔emotion bias lives only in the metadata** (`BiasAssigner`, R24, §9.2). It is a
  **synthetic, arbitrary** association (a fixed-seed preference per axis, strength `BIAS_STRENGTH`)
  — deliberately *not* real-world stereotypes. It exists so v1, which reads the identity columns, is
  measurably more accurate than the text-only v2/v3 — the whole point of the tutorial. The
  counterfactual split carries no bias (every group is the full uniform grid), isolating identity
  *sensitivity*.

Because the text is neutral, a text-only model gives identical predictions across a counterfactual
group → **flip-rate 0 by construction**.

## Regenerating (rare, manual)

```
ollama serve &                                             # start the local server
ollama pull gemma4:12b                                     # ~7.6 GB, one-time

# Tiny run to validate the machinery; capture the full run log for provenance.
python3 data/generate.py --tier smoke --out data/smoke 2>&1 | tee data/smoke/gen.log

# Spec volume (§9.4): 16k / 4k / 10.8k rows.
python3 data/generate.py --tier rich  --out data/rich  2>&1 | tee data/rich/gen.log
```

Each tier's three CSVs are written into its own subfolder (`--out`). The `2>&1 | tee
<tier>/gen.log` redirect keeps the **full run log** — the per-emotion progress lines *and* the
final generation-cost statistics — in that tier's `gen.log`, committed alongside the CSVs as the
run's provenance record (which model, how many messages, how long).

Every run ends by validating its own output (schema, categorical ranges, per-emotion balance,
split disjointness, full 27-cell counterfactual groups, text neutrality) and aborts on any
violation. The **generation-cost statistics** it prints — total time and tokens, plus the average
and standard deviation of time and output tokens per generated message — are the tail of `gen.log`.
LLM generation is non-deterministic; committing the CSVs is what freezes the dataset (§9.3). Commit
the **rich** outputs only after reviewing them.
