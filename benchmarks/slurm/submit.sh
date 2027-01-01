#!/bin/bash
# Submits the benchmarks to SLURM: one job on one whole node (--exclusive),
# with one worker per GPU of the node. The workers share a queue of families,
# each taking the next one as soon as it is done with the previous one; the
# longest families go first (see queue.sh).
#
#     benchmarks/slurm/submit.sh [options] <run|run_test> [jax|torch] [family ...]
#
# e.g.
#     benchmarks/slurm/submit.sh -w hpc-n932 run_test              # every jax family
#     benchmarks/slurm/submit.sh -w hpc-n932 run jax pinns fem
#     benchmarks/slurm/submit.sh -w hpc-n932 -n run_test           # print, don't submit
#     benchmarks/slurm/submit.sh -w 'hpc-n[932-934],hpc-n982' run_test   # first one free
#
# Options:
#   -w, --node NODES       the node to run on, e.g. hpc-n932, or a list of
#                          nodes (SLURM hostlist, e.g. hpc-n[932-934],hpc-n982):
#                          the job runs on the first of them that is free (a
#                          requeued job may then restart on another one: it
#                          stops if that node differs)
#   -C, --constraint EXPR  or any node with these SLURM features, e.g.
#                          "gpuh100&gpu80g" (a requeued job may then restart on
#                          another node: it stops if that node differs)
#   -P, --partition NAME   partition (default: publicgpu)
#   -g, --gpus N           GPUs requested (default: 1; with --exclusive this
#                          cluster hands over every GPU of the node anyway)
#   -t, --time HH:MM:SS    time limit of the job (default: 24:00:00)
#   -n, --dry-run          print the sbatch command without submitting it
#   -h, --help
#
# One of -w or -C is required. To see the GPU nodes and their features:
#     sinfo -p publicgpu -N -O nodelist:12,gres:24,features:100,statecompact:8
#
# A family without a Makefile, or without the target, is left out. Everything
# about a run goes to benchmarks/slurm/logs/<run>/: the queue, the SLURM output
# of the job (slurm-<job id>.out), and for each family its log (<family>.log)
# and its state (<family>.status: running, done or FAILED, GPU, time).
# The state of the whole run: grep . benchmarks/slurm/logs/<run>/*.status

set -euo pipefail

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p;}' "$0"; }

# ── options ─────────────────────────────────────────────────────────────────
NODE="" ; CONSTRAINT="" ; PARTITION=publicgpu ; GPUS=1
TIME=24:00:00 ; DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    -w|--node)       NODE=$2; shift 2 ;;
    -C|--constraint) CONSTRAINT=$2; shift 2 ;;
    -P|--partition)  PARTITION=$2; shift 2 ;;
    -g|--gpus)       GPUS=$2; shift 2 ;;
    -t|--time)       TIME=$2; shift 2 ;;
    -n|--dry-run)    DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    --)              shift; break ;;
    -*)              echo "error: unknown option '$1' (see --help)" >&2; exit 2 ;;
    *)               break ;;
  esac
done

[ $# -ge 1 ] || { usage; exit 2; }
[ -n "$NODE$CONSTRAINT" ] || {
  echo "error: choose the node with -w NODE (or -C CONSTRAINT), see --help" >&2
  exit 2
}
TARGET=$1
BACKEND=${2:-jax}
shift $(( $# < 2 ? $# : 2 ))
case "$TARGET" in
  run|run_test) ;;
  *) echo "error: unknown target '$TARGET' (run or run_test)" >&2; exit 2 ;;
esac

# From the repository root, which run_benchmarks.sbatch expects as submit dir.
cd "$(dirname "$0")/../.."
BENCH_DIR=benchmarks/benchmarks_$BACKEND
[ -d "$BENCH_DIR" ] || { echo "error: $BENCH_DIR not found" >&2; exit 2; }

# ── families to run ─────────────────────────────────────────────────────────
if [ $# -gt 0 ]; then
  CANDIDATES=("$@")
else
  CANDIDATES=()
  for dir in "$BENCH_DIR"/*/; do CANDIDATES+=("$(basename "$dir")"); done
fi

# Same test as benchmarks_<backend>/Makefile: read make's rule database, which
# runs no recipe. Asking for the missing target ":" always fails, hence the
# `|| true`, without which pipefail would report that failure.
has_target() {
  [ -f "$BENCH_DIR/$1/Makefile" ] \
    && { make -C "$BENCH_DIR/$1" -pRrq : 2>/dev/null || true; } \
       | grep -q "^$TARGET:"
}

FAMILIES=()
for family in "${CANDIDATES[@]}"; do
  if has_target "$family"; then
    FAMILIES+=("$family")
  else
    echo "left out $family: no Makefile with a '$TARGET' target"
  fi
done
[ ${#FAMILIES[@]} -gt 0 ] || { echo "error: nothing to submit" >&2; exit 2; }

# shellcheck source=queue.sh
source benchmarks/slurm/queue.sh
ORDERED=()
while IFS= read -r family; do ORDERED+=("$family"); done \
  < <(longest_first "${FAMILIES[@]}")
FAMILIES=("${ORDERED[@]}")

# ── submission ──────────────────────────────────────────────────────────────
# The run directory holds the queue: it must be on the file system the node
# sees, as the repository is.
RUN_DIR=benchmarks/slurm/logs/$(date +%Y%m%d-%H%M%S)-$BACKEND-$TARGET

# SLURM reads --nodelist as "all of these nodes" (and refuses a list longer
# than --nodes=1): "any one of these nodes" is written by excluding every
# other node of the partition.
NODE_OPTS=()
if [ -n "$NODE" ]; then
  WANTED=()
  while IFS= read -r node; do WANTED+=("$node"); done \
    < <(scontrol show hostnames "$NODE")
  [ ${#WANTED[@]} -gt 0 ] || { echo "error: no node in '$NODE'" >&2; exit 2; }
  if [ ${#WANTED[@]} -eq 1 ]; then
    NODE_OPTS=(--nodelist="${WANTED[0]}")
  else
    PARTITION_NODES=()
    while IFS= read -r node; do PARTITION_NODES+=("$node"); done \
      < <(sinfo -h -N -p "$PARTITION" -o %N | sort -u)
    for node in "${WANTED[@]}"; do
      [[ " ${PARTITION_NODES[*]} " == *" $node "* ]] || {
        echo "error: node $node is not in partition $PARTITION" >&2
        exit 2
      }
    done
    EXCLUDED=()
    for node in "${PARTITION_NODES[@]}"; do
      [[ " ${WANTED[*]} " == *" $node "* ]] || EXCLUDED+=("$node")
    done
    echo "nodes: the first free of ${WANTED[*]}"
    if [ ${#EXCLUDED[@]} -gt 0 ]; then
      NODE_OPTS=(--exclude="$(scontrol show hostlist \
                               "$(IFS=,; echo "${EXCLUDED[*]}")")")
    fi
  fi
fi

CMD=(sbatch
     --job-name="bench-$TARGET"
     --partition="$PARTITION"
     --gres="gpu:$GPUS"
     --time="$TIME"
     --output="$RUN_DIR/slurm-%j.out")
CMD+=(${NODE_OPTS[@]+"${NODE_OPTS[@]}"})  # empty array: bash < 4.4 and set -u
[ -n "$CONSTRAINT" ] && CMD+=(--constraint="$CONSTRAINT")
CMD+=(benchmarks/slurm/run_benchmarks.sbatch "$RUN_DIR" "$TARGET" "$BACKEND")

echo "run $RUN_DIR: ${#FAMILIES[@]} families, in this order: ${FAMILIES[*]}"
# %q quotes what needs it (the & of a constraint), so the printed command can
# be pasted back into a shell as is.
printf '%q ' "${CMD[@]}"; echo
[ "$DRY_RUN" = 1 ] && exit 0

mkdir -p "$RUN_DIR"
printf '%s\n' "${FAMILIES[@]}" > "$RUN_DIR/queue"
"${CMD[@]}"
echo "follow it with: squeue -u \$USER ; grep . $RUN_DIR/*.status"
