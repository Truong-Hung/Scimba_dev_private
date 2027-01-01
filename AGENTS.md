# Scimba agent memory

This file is the entry point for an agent changing Scimba. Read
`.agents/architecture/overview.md`, then the relevant subsystem file before
changing code.

## Rules

- Source code and tests are the source of truth. Memory records intent,
  invariants, decisions, and validated workflows; it never replaces reading
  the implementation.
- Preserve unrelated work in a dirty worktree. Do not reset, discard, or
  reformat files outside the current task.
- Keep JAX topology/geometry setup outside traced code where possible. Treat
  new static structures, signatures, and JIT call sites as compile-cost
  decisions, not cosmetic refactors.
- For FEM/DG/MG changes, read `architecture/linear_approximation.md` and run
  the closest tests before a broad suite.
- Record a reusable decision in `decisions/` only when it is stable and has
  evidence (test, benchmark, or mathematical invariant).
- Record a reusable workflow in `procedures/` only after it has succeeded more
  than once or a maintainer has reviewed it.

## Using Scimba (examples, applications, studies)

An agent that writes an example, an application or a study on top of Scimba
reads `.agents/user_guide/README.md` first: rules, reading order, best known
numerical choices per model (`models/`) and tools per method (`methods/`).

**End-of-session duty (every agent, every session that touched numerics):**
append what was learned to `.agents/user_guide/models/<model>/log.md` (per
PDE) and `.agents/user_guide/methods/logs/<method>.md` (per tool, e.g.
performance), with paths, commit, machine and numbers, and end the final
report with a "Logged:" line. Details in `.agents/user_guide/README.md`.

## Memory layers

- `architecture/`: semantic map and subsystem invariants, versioned.
- `decisions/`: durable architectural decisions, versioned.
- `procedures/`: validated maintenance workflows, versioned.
- `episodes/`: local execution history, ignored by Git.

See `.agents/README.md` for the format and update policy.
