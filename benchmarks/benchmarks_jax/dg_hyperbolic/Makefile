NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Every degree, flux, tableau and limiter on the four problems. Rows no former
# example ran are skipped with their reason (see hyperbolic.skip_reason).
SOLVERS="DG"
DATASETS="transport_1d" "transport_2d" "burgers" "sod"
# The short check: P1, no limiter, on transport 1D, the 2D Gaussian and
# Burgers (explicit and implicit Euler); P2 HLLC on both Sod meshes.
SOLVERS_TEST="DG[order=[1],flux=[llf],tableau=[rk4,explicit_euler,implicit_euler],limiter=[False]]" "DG[order=[2],flux=[hllc],tableau=[ssprk3],limiter=[True]]"
DATASETS_TEST="transport_1d" "transport_2d[initial_condition=[gaussian]]" "burgers" "sod"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
