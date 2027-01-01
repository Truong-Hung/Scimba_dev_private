# Agent memory

This directory is the durable memory for coding agents working on Scimba. It
is intentionally plain Markdown and JSON: it must be reviewable in a merge
request, searchable with `rg`, and useful without a database or an LLM.

## What belongs here

| Directory | Purpose | Versioned? |
| --- | --- | --- |
| `architecture/` | Module map, interfaces, invariants, performance constraints | yes |
| `decisions/` | Decisions that explain why alternatives were rejected | yes |
| `procedures/` | Repeatable, validated workflows | yes |
| `episodes/` | Local commands, failures, timings, and short-lived context | no |

The code index is generated later from imports and AST information. It is an
accelerator for retrieval, not a second source of truth, and is therefore not
committed.

## Update policy

1. Put an observation in a local episode while investigating.
2. Promote it to an architecture note only if it is a stable property of the
   code or mathematics.
3. Promote a choice to `decisions/` when it has an owner, alternatives, and
   evidence.
4. Promote a sequence of commands to `procedures/` after repeated success.

Do not store secrets, raw user data, or full command logs in versioned memory.

## How maintainers can help

The most valuable additions are facts that cannot be reliably inferred from
the code:

- mathematical invariants and sign/orientation conventions;
- intended public API and compatibility promises;
- known invalid shortcuts and the reason they fail;
- benchmark protocol and acceptable trade-offs;
- which tests are the authoritative oracle for a subsystem.
