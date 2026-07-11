# Specification — reading guide

The project's living specification lives in this folder as three layered documents — read them
top-down. **GOALS** says *why* we want the system and **REQUIREMENTS** says *what* must hold; beneath
the requirements sit two linked companions — **SPECS** (*how* it is done) and **DECISIONS** (*why it is
done that way*):

1. **[GOALS.md](./GOALS.md) — why we want it.** The high-level entry point: a goal model (the
   responsible-AI FATES properties, software-engineering quality, reproducible science & open data,
   pedagogical clarity, efficiency, methodological rigor) that motivates the whole project, with each
   goal traced to the requirements that serve it.
2. **[REQUIREMENTS.md](./REQUIREMENTS.md) — what must hold.** The testable requirements (EARS),
   version-agnostic, each mapped to the pipeline version(s) that must satisfy it.
3. **[SPECS.md](./SPECS.md) — how it is done.** The authoritative, purely descriptive specification:
   the task, dataset format, the model and stack, the three pipeline versions, the metrics, and how to
   run everything.
4. **[DECISIONS.md](./DECISIONS.md) — why it is done this way.** Architecture Decision Records: the
   rationale and evidence behind specific design and implementation choices.

```mermaid
flowchart TD
    GOALS(["GOALS.md\n why we want it"])
    REQ(["REQUIREMENTS.md\n what must hold"])
    SPECS(["SPECS.md\n how it is done"])
    DEC(["DECISIONS.md\n why it is done this way"])

    GOALS --> REQ
    SPECS --> REQ
    DEC --> REQ

    classDef doc fill:#eef4ff,stroke:#4062bb;
    class GOALS,REQ,SPECS,DEC doc; 
```

## How the layers trace to one another

The diagram shows the **structure**: `REQUIREMENTS.md` is the hub, with `GOALS.md` above it and
`SPECS.md` and `DECISIONS.md` beside it as two linked views — *how* it is done and *why* that way. The
machine-checkable **cross-references all point one way, *into* the requirements**, so `REQUIREMENTS.md`
stays the stable hub and never needs to know about the layers around it:

- **GOALS → REQUIREMENTS** — each goal names the requirements (`Rnn`) that operationalize it.
- **SPECS → REQUIREMENTS** — each spec section names the requirements it satisfies (`→ Rnn`).
- **DECISIONS → REQUIREMENTS** — each ADR names the requirements its choice realizes.

`REQUIREMENTS.md` itself cites **nothing**; it stays agnostic of the goals, specs, and decisions that
all point at it. `SPECS.md` and `DECISIONS.md` describe the same system from two angles — the *how* and
the *why* — so they are peers under the requirements; **neither file references the other**.
