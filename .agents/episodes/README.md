# Local episodes

This directory is intentionally empty in Git. Store local JSONL records here
when an investigation needs to survive a session; the `.gitignore` excludes
them from commits.

Suggested fields: `timestamp`, `branch`, `commit`, `task`, `files`, `command`,
`result`, `metric`, `error_summary`, and `expiry`.
