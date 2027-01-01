NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

SOLVERS="DG[basis=[lagrange,taylor],order=[1,2,3],flux=[sipg,nipg,bz],refinement=[0,1,2]]"
DATASETS="laplacian[dim=[1,2]]"
SOLVERS_TEST="DG[basis=[lagrange,taylor],order=[1,2],flux=[sipg,nipg,bz],refinement=[0,1]]"
DATASETS_TEST="laplacian[dim=[2]]"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
