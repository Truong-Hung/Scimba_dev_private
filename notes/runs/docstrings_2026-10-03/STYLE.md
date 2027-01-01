# Docstrings and design notes: the rule (2026-10-03)

Goal: plain, short docstrings in the code; the reasons, measurements and
history in one `NOTES.md` per folder. Reference files (validated pilot):
`src/scimba_jax/linear_approximation/galerkin/dg/flux.py`,
`src/scimba_jax/linear_approximation/galerkin/fem/elliptic_fe_scheme.py`,
`src/scimba_jax/linear_approximation/galerkin/{,fem/,dg/}NOTES.md`.
Go one notch lighter than the pilot.

## Docstrings (Google style, English)
- A one-line summary saying what the object does or returns.
- At most 2 lines of description, only for what a caller needs: a formula
  that defines the object, a contract (shape convention, what is frozen,
  what raises), the one reference that defines the method. Otherwise none.
- Args / Returns / Raises: keep them (pydoclint requires them), one line per
  entry whenever possible. Shapes in backticks. No rationale in them.
- Remove: measurements, timings, dates, commit ids, "used to", "before this",
  bug history, comparisons with refuted alternatives, long cross-references
  ("see X for the measurements"), repeated explanations of a convention
  already stated on the class or module, emphasis in capitals, "⚠".
- Module docstring: 1 to 4 lines.
- Class attribute comments (`#:`): one line.

## Comments
- Keep a comment only when the line would be misread without it; one line,
  rarely two. Move the reasoning to NOTES.md.
- Keep `noqa`, `type:` and pragma comments untouched.

## NOTES.md (one per folder you touch that had material to move)
- Header: `# <folder path relative to src/scimba_jax>: design notes`, then one
  sentence: docstrings say what, this file says why.
- Sections per file or per theme. Each entry: the decision or trap, the
  reason, the measurement with its figures (keep every number, file name and
  example name that was in the docstring), the date or commit when the text
  gave one. Nothing invented: only what the removed text said.
- Also create `CLAUDE.md` in that folder containing exactly `@NOTES.md`.
- If a `NOTES.md` already exists, append to it.

## Writing rules (from the project CLAUDE.md)
- English. No em dash (`—`) anywhere; avoid `--` as a dash too (use a comma,
  a colon, parentheses or two sentences).
- No list ending on a punchline, no "X, not Y" opposition, factual tone.

## Never
- Change code. The AST without docstrings must be identical. Comments are not
  in the AST, so be careful when touching lines that hold code and a comment.
- Touch `examples/examples_jax/inverse/fwi_layers.py` or `slides_scimba_overview/`.
- Commit, push, or run the test suite.

## Check, for every file you changed
```
python notes/runs/docstrings_2026-10-03/same_code.py HEAD <paths>   # 0 with a code change
pre-commit run ruff --files <files>
pre-commit run ruff-format --files <files>
pre-commit run pydoclint --files <files>
grep -n "—" <files and NOTES.md>                                    # nothing
```
In zsh, pass a list held in a variable as `${=files}`.
