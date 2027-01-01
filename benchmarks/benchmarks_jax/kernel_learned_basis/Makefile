NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Eight rows (deep_basis: DeepBasis fixed/trained; families: three bases
# fixed/trained), about 15 s of training in all plus compilation: the test run
# keeps every row.
SOLVERS="learned-kernel"
DATASETS="laplacian_2d_square"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
