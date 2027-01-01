NB_RUN = 3
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The full table: every geometry, both methods, both families, six
# preconditioners (mg-block on DG only, see the solver's docstring), two
# sizes. Hours.
SOLVERS="Krylov[method=[fem,dg],family=[lagrange,bspline],order=[2],precond=[none,jacobi,mg-jacobi,mg-cheb,mg-schwarz,mg-schwarz-cell,mg-block]]"
DATASETS="geometry[case=[1,2,3,4,5,6,7],target_dofs=[10000,40000]]"
# The short check: square and mapped disk, small, Jacobi against multigrid.
SOLVERS_TEST="Krylov[method=[fem,dg],family=[lagrange,bspline],order=[2],precond=[jacobi,mg-jacobi]]"
DATASETS_TEST="geometry[case=[1,2],target_dofs=[2000]]"
# Single precision: the float32 cycles under FCG, against their float64 rows.
SOLVERS_SINGLE="Krylov[method=[fem,dg],family=[lagrange],order=[2],precond=[mg-jacobi,mg-jacobi-f32,mg-schwarz,mg-schwarz-f32]]"
# A single row that raises AttributeError ('BlockStructuredDGscheme' object has
# no attribute 'mesh'): the cell-block smoother on a multi-patch DG container.
SOLVERS_ERROR="Krylov[method=[dg],family=[lagrange],order=[2],precond=[mg-block]]"
DATASETS_ERROR="geometry[case=[4],target_dofs=[2000]]"

run:
	benchopt run . -s ${SOLVERS} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_single:
	benchopt run . -s ${SOLVERS_SINGLE} -d ${DATASETS} -n 1 -r ${NB_RUN} ${OPTS}
	benchopt merge --keep last
	benchopt plot .

run_test:
	benchopt run . -s ${SOLVERS_TEST} -d ${DATASETS_TEST} -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

reproduce_error:
	benchopt run . -s ${SOLVERS_ERROR} -d ${DATASETS_ERROR} -n 1 -r 1 ${OPTS}
