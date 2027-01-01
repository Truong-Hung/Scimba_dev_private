#!/bin/bash
# One worker of run_benchmarks.sbatch: runs benchmark families on the single
# GPU it was given (CUDA_VISIBLE_DEVICES), taking them one at a time from the
# queue of the run, shared with the workers of the other GPUs, until it is
# empty.
#
# Usage: worker.sh <run dir> <benchmarks_<backend> dir> <run|run_test> <gpu label>
#
# For each family it writes <run dir>/<family>.log (the output of make) and
# <run dir>/<family>.status: "running", then "done" or "FAILED", with the node,
# the GPU, the job and, once finished, the time taken. The job id in a
# "running" state is what lets a preempted job, once requeued, put the
# families it had not finished back in the queue (see run_benchmarks.sbatch).

set -uo pipefail

RUN_DIR=$1
BENCH_DIR=$2
TARGET=$3
GPU=$4
QUEUE=$RUN_DIR/queue
LOCK=$RUN_DIR/queue.lock
NODE=${SLURMD_NODENAME:-$(hostname -s 2>/dev/null || hostname)}
JOB=${SLURM_JOB_ID:-local}

# shellcheck source=queue.sh
source "$(dirname "$0")/queue.sh"

while family=$(pop_family); do
  echo "[$NODE gpu $GPU] $(date '+%F %T') start $family"
  echo "running $NODE gpu $GPU job $JOB" > "$RUN_DIR/$family.status"
  start=$(date +%s)
  # Through the backend Makefile, which skips a family without the target.
  if make -C "$BENCH_DIR" "$TARGET" FAMILIES="$family" \
      > "$RUN_DIR/$family.log" 2>&1; then
    status=done
  else
    status=FAILED
  fi
  elapsed=$(( $(date +%s) - start ))
  echo "$status $NODE gpu $GPU job $JOB ${elapsed}s" > "$RUN_DIR/$family.status"
  echo "[$NODE gpu $GPU] $(date '+%F %T') $status $family (${elapsed} s)"
done
