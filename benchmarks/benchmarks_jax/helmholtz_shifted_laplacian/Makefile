NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Both media, BiCGSTAB alone against CSL + multigrid for one and four sources.
# A few minutes on a CPU; the homogeneous k = 100 rows need ~1.5 GB for the
# dense coarse LU.
SOLVERS="bicgstab" "csl-mg[n_sources=[1,4]]"
DATASETS="homogeneous" "heterogeneous"
# The short check: the heterogeneous medium (8 450 DOFs), both solvers, one source.
SOLVERS_TEST="bicgstab" "csl-mg[n_sources=[1]]"
DATASETS_TEST="heterogeneous"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
