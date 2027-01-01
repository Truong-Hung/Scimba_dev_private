# The queue of families of a run, shared by the workers of the job: sourced by
# submit.sh, run_benchmarks.sbatch and worker.sh, with QUEUE and LOCK set to
# <run dir>/queue and <run dir>/queue.lock (not needed by longest_first).
#
# mkdir is atomic, which makes it a lock that needs no extra tool. It is held
# for a fraction of a second: a lock older than a minute was left by a job
# killed while holding it, and is removed.

# Families known to take much longer than the others, longest first. They go
# at the head of the queue, so that a GPU starts on them at once instead of
# taking them last while the other GPUs sit idle.
LONGEST_FAMILIES="dg_enriched_well_balanced geometries_2d pinns nonlinear_solvers"

# Print the families given, one per line: those of LONGEST_FAMILIES first, in
# that order, then the others in the order given.
longest_first() {
  local long family
  for long in $LONGEST_FAMILIES; do
    for family in "$@"; do
      [ "$family" = "$long" ] && echo "$family"
    done
  done
  for family in "$@"; do
    case " $LONGEST_FAMILIES " in
      *" $family "*) ;;
      *) echo "$family" ;;
    esac
  done
}

lock_queue() {
  until mkdir "$LOCK" 2>/dev/null; do
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +1 2>/dev/null)" ]; then
      rmdir "$LOCK" 2>/dev/null
    fi
    sleep 0.2
  done
}

unlock_queue() {
  rmdir "$LOCK"
}

# Print the first family of the queue and remove it; fail if the queue is empty.
pop_family() {
  lock_queue
  local next
  next=$(head -n 1 "$QUEUE")
  tail -n +2 "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
  unlock_queue
  [ -n "$next" ] && echo "$next"
}

# Put families back at the front of the queue, to be run first.
push_families() {
  lock_queue
  { printf '%s\n' "$@"; cat "$QUEUE"; } > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
  unlock_queue
}
