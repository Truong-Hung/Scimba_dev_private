#!/bin/bash
# Runs benchmark families on one whole node (--exclusive), with one worker per
# GPU of the node: each worker only sees its own GPU, takes the next family
# from the queue of the run, runs it, and so on until the queue is empty.
#
# Usually submitted by submit.sh, which prepares the run directory (queue,
# logs) and chooses the node: see `benchmarks/slurm/submit.sh -h`. It then
# calls
#     run_benchmarks.sbatch <run dir> <run|run_test> <jax|torch>
# Directly, from the repository root, for a run of its own:
#     sbatch -w <node> benchmarks/slurm/run_benchmarks.sbatch <run|run_test> <jax|torch> [family ...]
# (default: every family of that backend). Options given to sbatch on the
# command line override the #SBATCH lines below; without -w (or
# --constraint) the job runs on any node of the partition.
#
# The environment is the uv virtual environment of the repository (.venv),
# see benchmarks/slurm/README.md. Results go to each family's outputs/, as
# with `make run` / `make run_test`.
#
# A job preempted by a higher-priority one is requeued by SLURM (--requeue),
# under the same job id: once it starts again, it puts back in the queue the
# families it had not finished, and appends to its output (--open-mode). If it
# restarts on another kind of node (GPU and CPU models), it stops instead, see
# "one kind of node per run" below.
#
#SBATCH --job-name=scimba-bench
#SBATCH --partition=publicgpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=scimba-bench-%j.out

set -uo pipefail

die() { echo "error: $*" >&2; exit 2; }

ROOT=${SLURM_SUBMIT_DIR:-$PWD}
SLURM_DIR=$ROOT/benchmarks/slurm
# shellcheck source=queue.sh
source "$SLURM_DIR/queue.sh"

# A run directory prepared by submit.sh (queue shared with the other jobs of
# the run), or a run of this job alone.
if [ -d "${1:-}" ]; then
  RUN_DIR=$1
  TARGET=${2:?target}
  BACKEND=${3:?backend}
  shift 3
  [ -f "$RUN_DIR/queue" ] || die "$RUN_DIR/queue not found"
else
  RUN_DIR=""
  TARGET=${1:-run_test}
  BACKEND=${2:-jax}
  shift $(( $# < 2 ? $# : 2 ))
fi
case "$TARGET" in
  run|run_test) ;;
  *) die "unknown target '$TARGET' (run or run_test)" ;;
esac
BENCH_DIR=$ROOT/benchmarks/benchmarks_$BACKEND
[ -f "$BENCH_DIR/Makefile" ] || die "$BENCH_DIR/Makefile not found (submit from the repository root)"

# ── GPUs of the node ────────────────────────────────────────────────────────
# SLURM lists them in CUDA_VISIBLE_DEVICES (with --exclusive, this cluster
# hands over every GPU of the node); each worker gets one.
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ ${#GPUS[@]} -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  n_gpus=$(nvidia-smi -L | wc -l)
  for (( i = 0; i < n_gpus; i++ )); do GPUS+=("$i"); done
fi
if [ ${#GPUS[@]} -eq 0 ]; then
  [ "${ALLOW_CPU:-0}" = 1 ] || die "no GPU visible"
  GPUS=(cpu)  # ALLOW_CPU=1: a single worker, to try the script without GPU
fi

# ── environment ─────────────────────────────────────────────────────────────
# benchmarks/slurm/env.sh if present (special cases: modules...), otherwise
# the uv virtual environment $SCIMBA_VENV, by default the .venv that `uv sync`
# creates at the repository root (see benchmarks/slurm/README.md).
if [ -f "$SLURM_DIR/env.sh" ]; then
  # shellcheck source=/dev/null
  source "$SLURM_DIR/env.sh"
else
  VENV=${SCIMBA_VENV:-$ROOT/.venv}
  [ -f "$VENV/bin/activate" ] || die "no virtual environment in $VENV (see benchmarks/slurm/README.md)"
  # shellcheck source=/dev/null
  source "$VENV/bin/activate"
fi
command -v benchopt >/dev/null 2>&1 \
  || die "benchopt not found in the environment ($(command -v python))"

# A jax (or torch) without CUDA would silently run everything on the CPU, and
# the archive would file CPU timings under the GPU's name: stop right away.
# Checked on one GPU, as the workers will see it. ALLOW_CPU=1 skips the check.
if [ "${ALLOW_CPU:-0}" != 1 ]; then
  case "$BACKEND" in
    jax)
      CUDA_VISIBLE_DEVICES=${GPUS[0]} python -c 'import sys, jax;
print("jax devices:", jax.devices()); sys.exit(jax.default_backend() != "gpu")' ;;
    torch)
      CUDA_VISIBLE_DEVICES=${GPUS[0]} python -c 'import sys, torch;
print("torch cuda:", torch.cuda.is_available()); sys.exit(not torch.cuda.is_available())' ;;
  esac || die "$BACKEND sees no GPU: install its CUDA version (see benchmarks/slurm/README.md)"
fi

# ── run directory of a job alone ────────────────────────────────────────────
if [ -z "$RUN_DIR" ]; then
  if [ $# -gt 0 ]; then
    FAMILIES=("$@")
  else
    FAMILIES=()
    for dir in "$BENCH_DIR"/*/; do
      [ -f "$dir/Makefile" ] && FAMILIES+=("$(basename "$dir")")
    done
  fi
  [ ${#FAMILIES[@]} -gt 0 ] || die "no benchmark family to run"
  RUN_DIR=$SLURM_DIR/logs/${SLURM_JOB_ID:-local-$$}
  # Once requeued, the job finds its run directory: keep its queue.
  if [ ! -f "$RUN_DIR/queue" ]; then
    mkdir -p "$RUN_DIR"
    longest_first "${FAMILIES[@]}" > "$RUN_DIR/queue"
  fi
fi

# ── families interrupted by a preemption ────────────────────────────────────
# A family still "running" under this job id was being run by this very job
# before it was preempted and requeued (the id survives the requeue): it was
# already taken off the queue, so put it back, first in line.
NODE=${SLURMD_NODENAME:-$(hostname -s 2>/dev/null || hostname)}
JOB=${SLURM_JOB_ID:-local}
QUEUE=$RUN_DIR/queue
LOCK=$RUN_DIR/queue.lock

interrupted=()
for status_file in "$RUN_DIR"/*.status; do
  [ -f "$status_file" ] || continue
  if grep -q "^running .* job $JOB\$" "$status_file"; then
    family=$(basename "$status_file" .status)
    interrupted+=("$family")
    echo "requeued after an interruption of job $JOB" > "$status_file"
  fi
done
if [ ${#interrupted[@]} -gt 0 ]; then
  echo "job $JOB restarted (restart count ${SLURM_RESTART_COUNT:-?}):" \
       "back in the queue: ${interrupted[*]}"
  push_families "${interrupted[@]}"
fi

# ── one kind of node per run ────────────────────────────────────────────────
# The archive names the machine after its GPU and CPU models, and refuses a
# run spread over several (benchmarks/nonregression/archive.py). A job
# submitted with a constraint rather than a node may, once requeued, restart
# on another node matching it: the first start records the models of its node
# in <run dir>/machine, as benchopt reads them (nvidia-smi, /proc/cpuinfo),
# and a restart on another kind of node stops. Checked after putting back the
# interrupted families, so that the run can be finished on the right node.
node_machine() {
  local gpus cpu
  gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null \
         | sort -u | paste -sd '+' -)
  cpu=$(grep -m 1 '^model name' /proc/cpuinfo 2>/dev/null \
        | sed 's/^[^:]*:[[:space:]]*//')
  echo "$(uname -m) gpu=${gpus:-none} cpu=${cpu:-unknown}"
}
MACHINE=$(node_machine)
lock_queue
[ -s "$RUN_DIR/machine" ] || echo "$MACHINE" > "$RUN_DIR/machine"
RUN_MACHINE=$(cat "$RUN_DIR/machine")
unlock_queue
if [ "$MACHINE" != "$RUN_MACHINE" ]; then
  echo "error: node $NODE is not of the kind of node this run started on" >&2
  echo "  this node: $MACHINE" >&2
  echo "  the run:   $RUN_MACHINE" >&2
  echo "finish the run on a node of its kind, from the repository root:" >&2
  echo "  sbatch -w <node> benchmarks/slurm/run_benchmarks.sbatch $RUN_DIR $TARGET $BACKEND" >&2
  exit 3
fi

# ── workers ─────────────────────────────────────────────────────────────────
echo "target=$TARGET backend=$BACKEND node=$NODE gpus=${GPUS[*]}"
echo "machine: $MACHINE"
echo "run: $RUN_DIR ($(wc -l < "$RUN_DIR/queue" | tr -d ' ') families left in the queue)"
nvidia-smi -L 2>/dev/null || true
date '+start: %F %T'

for gpu in "${GPUS[@]}"; do
  if [ "$gpu" = cpu ]; then visible=""; else visible=$gpu; fi
  CUDA_VISIBLE_DEVICES=$visible "$SLURM_DIR/worker.sh" \
    "$RUN_DIR" "$BENCH_DIR" "$TARGET" "$gpu" &
done
wait
date '+end: %F %T'

failed=$(grep -l "^FAILED " "$RUN_DIR"/*.status 2>/dev/null \
         | xargs -n 1 basename 2>/dev/null | sed 's/\.status$//' | tr '\n' ' ')
if [ -n "$failed" ]; then
  echo "failed: $failed"
  exit 1
fi
echo "done; state of the run: grep . $RUN_DIR/*.status"
