NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Every element on every problem it applies to (the solvers skip the rest),
# three refinements each.
SOLVERS="Lagrange" "BSpline" "RaviartThomas" "Nedelec" "BSplineDeRham"
DATASETS="laplacian" "hdiv" "hcurl"
# The short check: lowest orders, two refinements, 2D only.
SOLVERS_TEST="Lagrange[order=[1,2],refinement=[0,1]]" "BSpline[order=[2],regularity=[0,1],refinement=[0,1]]" "RaviartThomas[order=[0,1],refinement=[0,1]]" "Nedelec[order=[0],refinement=[0,1]]" "BSplineDeRham[order=[1,2],refinement=[0,1]]"
DATASETS_TEST="laplacian[dim=2]" "hdiv[dim=2]" "hcurl[dim=2]"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
