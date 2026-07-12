# Specification - reading guide

The project's living specification lives in this folder as layered documents - read them
top-down. **GOALS** says *why* we want the system and **REQUIREMENTS** says *what* must hold; 
beneath the requirements sit three linked companions - **SPECS** (*how* it is done), **DECISIONS**
(*why it is done that way*), and **VALIDATION** (*how each requirement is checked*):

1. **[GOALS.md](./GOALS.md) - why we want it.** The high-level entry point: a goal model (the
   responsible-AI FATES properties, software-engineering quality, reproducible science & open data, pedagogical clarity, efficiency, methodological rigor) that motivates the whole project, with each goal traced to the requirements that serve it.
2. **[REQUIREMENTS.md](./REQUIREMENTS.md) - what must hold.** The testable requirements (EARS),
   version-agnostic, each mapped to the pipeline version(s) that must satisfy it.
3. **[SPECS.md](./SPECS.md) - how it is done.** The authoritative, purely descriptive specification:
   the task, dataset format, the model and stack, the three pipeline versions, the metrics, and how to
   run everything.
4. **[DECISIONS.md](./DECISIONS.md) - why it is done this way.** Architecture Decision Records: the
   rationale and evidence behind specific design and implementation choices.
5. **[VALIDATION.md](./VALIDATION.md) - how each requirement is checked.** The
   verification-and-validation matrix: for every requirement, the method (Test / Demonstration /
   Inspection / Analysis) and the concrete evidence (test, command, or artifact) that it holds.

```mermaid
flowchart TD
    GOALS(["GOALS.md\n why we want it"])
    REQ(["REQUIREMENTS.md\n what must hold"])
    SPECS(["SPECS.md\n how it is done"])
    DEC(["DECISIONS.md\n why it is done this way"])
    VAL(["VALIDATION.md\n how it is checked"])

    GOALS --- REQ
    REQ --- SPECS
    REQ --- DEC
    REQ --- VAL

    classDef doc fill:#eef4ff,stroke:#4062bb;
    class GOALS,REQ,SPECS,DEC,VAL doc; 
```

## How the layers trace to one another

The diagram shows the **structure**: `REQUIREMENTS.md` is the hub, with `GOALS.md` above it and
`SPECS.md`, `DECISIONS.md`, and `VALIDATION.md` beside it as three linked views - *how* it is done,
*why* that way, and *how* it is checked. The machine-checkable **cross-references all point one way,
*into* the requirements**, so `REQUIREMENTS.md` stays the stable hub and never needs to know about the
layers around it:

- **GOALS → REQUIREMENTS** - each goal names the requirements (`Rnn`) that operationalize it.
- **SPECS → REQUIREMENTS** - each spec section names the requirements it satisfies (`→ Rnn`).
- **DECISIONS → REQUIREMENTS** - each ADR names the requirements its choice realizes.
- **VALIDATION → REQUIREMENTS** - each matrix row names the requirement it validates (`Rnn`).

`REQUIREMENTS.md` itself cites **nothing**; it stays agnostic of the goals, specs, decisions, and
validation that all point at it. `SPECS.md`, `DECISIONS.md`, and `VALIDATION.md` describe the same
system from different angles - the *how*, the *why*, and the *check* - so they are peers under the
requirements; **none of them reference the others** (VALIDATION's evidence points at implementation
artifacts, not at the sibling specs).
