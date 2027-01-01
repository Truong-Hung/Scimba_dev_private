NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The five rows of the table in benchmark_utils/navier_stokes.py, on both
# flows: the three Schur approximations with Schwarz and the triangular
# sweep, then LSC with the damped Jacobi smoother, then LSC with the block LU.
# About 10 minutes on a CPU (the mass and PCD rows are the slow ones).
SOLVERS="block-schur[schur=[mass,pcd,lsc],smoother=[schwarz],sweep=[triangular]]" "block-schur[schur=[lsc],smoother=[jacobi],sweep=[triangular]]" "block-schur[schur=[lsc],smoother=[schwarz],sweep=[lu]]"
DATASETS="cavity" "cylinder"
# The short check: LSC alone, a 16x16 cavity at Re = 100 (no continuation).
SOLVERS_TEST="block-schur[schur=[lsc],smoother=[schwarz],sweep=[triangular]]"
DATASETS_TEST="cavity[n_cells=[16],re=[100.0]]"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
