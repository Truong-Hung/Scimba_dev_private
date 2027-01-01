NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

SOLVERS="newton-lu" "newton-jacobi" "inexact-newton" "newton-mg" "fas"
DATASETS="quasilinear"
SOLVERS_TEST="newton-lu[n_cells=[16]]" "newton-jacobi[n_cells=[16]]" "inexact-newton[n_cells=[16]]" "newton-mg[n_cells=[16],every=[2],smoother=[jacobi,schwarz]]" "fas[n_cells=[16]]"
DATASETS_TEST="quasilinear"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
