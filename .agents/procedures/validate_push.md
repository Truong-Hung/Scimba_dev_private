# Validate a push

Run this procedure before pushing a change set.

1. Check the worktree and preserve unrelated changes:

   ```bash
   git status --short
   git diff --check
   ```

2. Run the lint job locally:

   ```bash
   SKIP=sphinx-build,pytest-torch,pytest-jax,pytest-common uv run pre-commit run --all-files
   ```

3. Run the documentation hook:

   ```bash
   uv run pre-commit run sphinx-build --all-files
   ```

   On a host without a configured locale, prefix that command with `LC_ALL=C`.

4. Build the showcase website:

   ```bash
   uv run python website/build.py --out public
   ```

5. Run the closest tests first, then the full suite when practical:

   ```bash
   uv run pytest -n 6 -rsx --durations=20 --cov=src/scimba_torch tests/
   ```

Record a failure in a local `episodes/*.jsonl` file with the command, affected
files, error summary, and any successful workaround. Promote only recurring,
validated knowledge to this directory.
