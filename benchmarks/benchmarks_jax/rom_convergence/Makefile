NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes, without needing benchopt.
clean:
	rm -rf outputs benchopt_run __cache__

# Error against the reduced rank (linear ROMs: Galerkin and LSPG) and against
# the rank and the number of sampled entities (nonlinear ROMs: ECSW, DEIM).
SOLVERS="LinearROM" "NonlinearROM"
DATASETS="fem" "dg" "nonlinear"
# The short check: the lowest and the highest rank, Galerkin only.
SOLVERS_TEST="LinearROM[rank=[1,8],projection=[galerkin]]" "NonlinearROM[rank=[2],hyper=[ecsw,deim],n_entities=[6]]"
DATASETS_TEST="fem" "nonlinear"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
