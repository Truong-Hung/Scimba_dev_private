NB_RUN = 5
NB_RUN_TEST = 2

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

SOLVERS="EllipticFEScheme[quad_order=[2, 3], basis_order=[1, 2], n_cells=[32, 64]]"
SOLVERS_TEST="EllipticFEScheme[quad_order=[2], basis_order=[1], n_cells=[32, 64]]"

run: run_laplacian_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_laplacian_2d:
	benchopt run . -s ${SOLVERS} -d laplacian_2d -n 1 -r ${NB_RUN} ${OPTS}

run_test: run_test_laplacian_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test_laplacian_2d:
	benchopt run . -s ${SOLVERS_TEST} -d laplacian_2d -n 1 -r ${NB_RUN_TEST} ${OPTS}
