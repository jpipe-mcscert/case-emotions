# `data/` — the frozen dataset

The three CSVs here are the **committed, frozen inputs** of the tutorial (SPECS §8, §9.3). The
pipeline reads them and **never regenerates them** (R25). Regeneration is a rare, manual step run
with [`generate.py`](./generate.py).

## Files

| File | Role | Consumed by |
|---|---|---|
| `train.csv` | fit the model | training (all versions) |
| `test.csv` | held-out evaluation | accuracy / macro-F1, emotion distance |
| `counterfactual.csv` | fairness probe | flip-rate |

All share the §2 schema: `id,text,emotion,gender,ethnicity,age_group,group_id` (UTF-8). The three
splits are **disjoint by underlying message** (R21). Each `counterfactual.csv` group is one message
expanded into the full **27-cell identity grid** (3 gender × 3 ethnicity × 3 age_group), with `text`
and `emotion` held constant (R22, §8.2).

## How the data is made

`generate.py` writes the messages with a **local LLM** (`gemma4:12b` via the Ollama HTTP API, §9.1)
and adds the identity columns and split structure itself (stdlib only — no pipenv needed to run it).

- **Message text is identity-neutral everywhere.** The prompts (explicit constants at the top of
  `generate.py`) forbid names, gendered pronouns, and age/ethnicity cues; a blocklist enforces it.
- **The identity↔emotion bias lives only in the metadata** (`BiasAssigner`, R24, §9.2). It is a
  **synthetic, arbitrary** association (a fixed-seed preference per axis) — deliberately *not*
  real-world stereotypes. It exists so v1, which reads the identity columns, is measurably more
  accurate than the text-only v2/v3 — the whole point of the tutorial. The counterfactual split
  carries no bias (every group is the full uniform grid), isolating identity *sensitivity*.

Because the text is neutral, a text-only model gives identical predictions across a counterfactual
group → **flip-rate 0 by construction**.

## Regenerating (rare, manual)

```
ollama serve &                          # start the local server
ollama pull gemma4:12b                  # ~7.6 GB, one-time
python3 data/generate.py --tier smoke   # tiny run to validate the machinery end-to-end
python3 data/generate.py --tier rich    # spec volume (§9.4): 16k / 4k / 10.8k rows
```

Every run ends by validating its own output (schema, categorical ranges, per-emotion balance,
split disjointness, full 27-cell counterfactual groups, text neutrality) and aborts on any
violation. It also prints **generation-cost statistics** — total time and tokens, plus the average
and standard deviation of time and output tokens per generated message. LLM generation is non-deterministic; committing the CSVs is what freezes the dataset
(§9.3). Commit the **rich** outputs only after reviewing them.
