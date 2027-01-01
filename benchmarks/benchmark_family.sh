#!/bin/sh
# Runs one benchmark family, keeping what is needed to tell whether it failed.
# Called by benchmarks_<backend>/Makefile for each family:
#
#     benchmark_family.sh <family dir> <run|run_test>
#
# benchopt does not fail when a solver raises an exception or diverges: it
# marks it `error` / `diverged` in its output and keeps going. So the output
# of the family's make goes to <family>/outputs/run.log (and to the terminal),
# its exit code to <family>/outputs/run_exit, and
# nonregression/run_log.py reads the failures from them, prints them and makes
# this script exit with 1. benchmarks/nonregression/archive.py reads them too,
# to record them with the archived run.
#
# make runs with -k: a crash in one sub-target (one dataset, say) does not
# prevent the others from running. The family's final merge then does not
# run, so the results produced are merged here instead, for the archive to
# find them in outputs/merged_results.parquet as usual.

family=$1
target=$2
out=$family/outputs
here=$(dirname "$0")

mkdir -p "$out"
# A merged file left by an earlier run must not pass for this run's.
rm -f "$out"/merged_results*.parquet "$out/run_exit"

{ ${MAKE:-make} -k -C "$family" "$target" 2>&1; echo $? > "$out/run_exit"; } \
  | tee "$out/run.log"

if [ "$(cat "$out/run_exit")" != 0 ] && ls "$out"/*.parquet > /dev/null 2>&1; then
  echo "==> $family: the run failed, merging the results it produced"
  (cd "$family" && benchopt merge --keep last > /dev/null) \
    || echo "==> $family: could not merge the results"
fi

"${PYTHON:-python}" "$here/nonregression/run_log.py" "$out/run.log"
