LOG2_NB_IT = 11
LOG2_NB_IT_TEST = 5
NB_RUN = 2
NB_RUN_TEST = 2

OPTIMIZERS="[\"Adam\", \"SS-BFGS\"]"
OPTS=--no-display --no-timeout --no-plot

DATASETS="anti_derivative[B_BS=[[50, 10], [50, 50], [100, 10], [100, 50]]]"
DATASETS_TEST="anti_derivative[B_BS=[[20, 10], [20, 20]]]"


all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

run: run_anti_derivative
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_anti_derivative:
	benchopt run . -s "PhysicNOProjector"${OPTIMIZERS} -d ${DATASETS} -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}

run_test: run_test_anti_derivative
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test_anti_derivative:
	benchopt run . -s "PhysicNOProjector"${OPTIMIZERS} -d ${DATASETS_TEST} -n ${LOG2_NB_IT_TEST} -r ${NB_RUN_TEST} ${OPTS}
