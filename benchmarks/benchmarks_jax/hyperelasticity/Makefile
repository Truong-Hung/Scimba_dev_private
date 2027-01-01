NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

clean:
	rm -rf outputs benchopt_run __cache__

# The tutorial's block on three grids, four discretisations (Q2 structured,
# Q2 unstructured, Q2 on 2 x 2 conforming patches, C^1 quadratic splines).
run:
	benchopt run . -s "NewtonMG" -d "block" -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

# The short check: the coarsest grid.
run_test:
	benchopt run . -s "NewtonMG" -d "block[n_cells=16]" -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
