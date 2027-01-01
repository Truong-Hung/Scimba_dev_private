#!/usr/bin/env bash
# Full study, in priority order (resumable: finished runs are skipped).
# After each stage the results are committed and pushed to the current branch.
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
PY=.venv/bin/python
D=experiments/continuous_decoder
save() {
  $PY $D/lspg_energy.py > /tmp/lspg_energy.log 2>&1
  $PY $D/aggregate.py > /dev/null && $PY $D/make_article_assets.py > /dev/null
  git add $D/runs $D/article_assets $D/results_index.csv 2>/dev/null
  git commit -qm "experiments: continuous decoder results ($1)

Co-authored-by: Perplexity <noreply@perplexity.ai>" && git push -q
  echo "saved $1 $(date)"
}
$PY $D/run.py grid --seeds 0; save "grid seed 0"
$PY $D/run.py transfer --seed 0; save "transfer seed 0"
$PY $D/run.py ablation --seeds 0; save "ablation seed 0"
for s in 1 2 3 4; do
  $PY $D/run.py grid --seeds $s; save "grid seed $s"
done
$PY $D/run.py ablation --seeds 1 2 3 4; save "ablation seeds 1-4"
echo QUEUE_DONE
