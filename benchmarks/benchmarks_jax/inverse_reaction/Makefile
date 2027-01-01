NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The four discretisations of the former example, 100 epochs of ENG each.
SOLVERS="inverse-ENG"
DATASETS="inverse_reaction_disk"
# The short check: one row, the DG unstructured disk (the recorded 0.047), at
# the full 100 epochs.
SOLVERS_TEST="inverse-ENG[discretisation=[dg_unstructured],n_epochs=[100]]"
DATASETS_TEST="inverse_reaction_disk"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
