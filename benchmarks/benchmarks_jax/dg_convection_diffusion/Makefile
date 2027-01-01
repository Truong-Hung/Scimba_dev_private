NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Every regime, face term, basis and degree; refinement 0-3 is the former
# examples' [5, 10, 20, 40, 80] cells (8 to 128 at Pe = 500).
SOLVERS="DG"
DATASETS="convection_diffusion"
# The short check: the four face terms, Q1 Lagrange, the coarsest pair (5 / 10
# cells; 8 / 16 at Pe = 500, the mesh of the recorded upwind lesson), on the
# two boundary layers and on the smooth diffusion-advection-reaction case.
SOLVERS_TEST="DG[flux=[sipg,sipg_centred,sipg_upwind,nipg_upwind],basis=[lagrange],order=[1],refinement=[0]]"
DATASETS_TEST="convection_diffusion[regime=[diffusion_advection_reaction,convection_dominated,advection_dominated]]"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
