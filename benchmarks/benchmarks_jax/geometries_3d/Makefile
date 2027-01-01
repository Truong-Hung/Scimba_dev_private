NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes, without needing benchopt.
clean:
	rm -rf outputs benchopt_run __cache__

# The full table: eight geometries, ten spaces, none / jacobi / the family's
# multigrid (invalid pairs are skipped with their reason), two sizes.
SOLVERS="Krylov[space=[lagrange-Q1,lagrange-Q2,bspline-p2,dg-Q1,dg-Q2,rt-0,rt-1,nedelec-0,nedelec-1,stokes-Q2Q1],precond=[none,jacobi,mg-jacobi,mg-schwarz,mg-hiptmair]]"
DATASETS="geometry[case=[1,2,3,4,5,6,7,8],target_dofs=[2000,10000]]"
# The short check: lowest orders, Jacobi against the multigrid, ~1 000 DOFs.
SOLVERS_TEST="Krylov[space=[lagrange-Q1,dg-Q1,rt-0,nedelec-0],precond=[jacobi,mg-jacobi,mg-schwarz,mg-hiptmair]]"
DATASETS_TEST="geometry[case=[1,3,5,6,7],target_dofs=[1000]]"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
