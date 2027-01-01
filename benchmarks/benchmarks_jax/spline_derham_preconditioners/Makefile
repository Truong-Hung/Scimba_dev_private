NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The full study (benchmark_utils/spline_derham.py): ASP (multiplicative and
# additive, Chebyshev over Jacobi or over the Kronecker mass inverse, scaled or
# not; vector auxiliary space with slip frames or (H1_0)^2) against the
# multigrid with the AFW spline stars, on the four layouts, both members, p = 2, 3, 5, fine 8 .. 64, uniform and graded;
# the mass-inverse rows give the conditioning. Hours on a CPU; run it under
# the memory guard (the stars at p = 5 on the O-grid need several GB).
SOLVERS="asp[combine=[multiplicative,additive],smoother=[mass,scaled-mass,jacobi],slip=[True,False]]" "afw-stars" "mass-inverse" "hodge"
DATASETS="square" "one-patch" "ogrid" "tjunction"
# The short check: one patch, p = 2, two fine levels, each solver once.
SOLVERS_TEST="asp[combine=[multiplicative],smoother=[mass],slip=[True]]" "afw-stars" "mass-inverse" "hodge[weight=[radius]]"
DATASETS_TEST="one-patch[p=[2],n_fine=[8,16],grading=[1.0],kind=[hcurl]]"

# The coefficient study (run_tau): curl curl + tau mass, tau = 1e-4 .. 1e4
# (an implicit step 1 / dt), factory ASP, every layout, p = 2, 3, 5.
SOLVERS_TAU="asp[combine=[multiplicative],smoother=[scaled-mass],slip=[True]]"
TAUS=[0.0001,0.01,1.0,100.0,10000.0]
DATASETS_TAU="square[tau=${TAUS},grading=[1.0],n_fine=[8,16,32]]" "one-patch[tau=${TAUS},n_fine=[8,16,32]]" "tjunction[tau=${TAUS},grading=[1.0],n_fine=[8,16,32]]" "ogrid[tau=${TAUS},grading=[1.0],n_fine=[8,16,32]]"

# The V1 smoother's Chebyshev degree at small tau (run_degree): p = 5,
# tau = 1e-4, degree 3 against 6, every layout.
SOLVERS_DEGREE="asp[combine=[multiplicative],smoother=[scaled-mass],slip=[True],degree=[3,6]]"
DATASETS_DEGREE="square[p=[5],tau=[0.0001],grading=[1.0],n_fine=[8,16,32],kind=[hcurl]]" "one-patch[p=[5],tau=[0.0001],n_fine=[8,16,32],kind=[hcurl]]" "tjunction[p=[5],tau=[0.0001],grading=[1.0],n_fine=[8,16,32],kind=[hcurl]]" "ogrid[p=[5],tau=[0.0001],grading=[1.0],n_fine=[8,16],kind=[hcurl]]"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_tau:
	benchopt run . $(foreach s,${SOLVERS_TAU},-s $(s)) $(foreach d,${DATASETS_TAU},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_degree:
	benchopt run . $(foreach s,${SOLVERS_DEGREE},-s $(s)) $(foreach d,${DATASETS_DEGREE},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
