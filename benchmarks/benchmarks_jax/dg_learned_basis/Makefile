NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The five trainings of the former examples, at their recorded epoch counts; the
# other problem / basis pairs are skipped with their reason. The disk (150
# epochs of ENG on 370 weights) and the convection-dominated row (500 epochs)
# dominate.
SOLVERS="learned-DG"
DATASETS="learned_basis"
# The short check: the two cheapest 1D rows, at their full epoch counts -- the
# patchwise basis on sin(2 pi x) (the kept example) and the cellwise one.
SOLVERS_TEST="learned-DG[basis=[patchwise,cellwise]]"
DATASETS_TEST="learned_basis[problem=[laplacian_1d_sin2pix,laplacian_1d_sinpix]]"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
