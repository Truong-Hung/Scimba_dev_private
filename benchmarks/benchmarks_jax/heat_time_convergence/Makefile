NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Every tableau on every space (FEM and DG), both studies, 1D and 2D, plus the
# ODE check.
# Rows that make no sense are skipped with their reason (see heat.skip_reason).
SOLVERS="RungeKutta"
DATASETS="heat" "ode"
# The short check: the tableaux' local orders, implicit Euler / Crank-Nicolson
# in time on the 1D heat equation, Q1 and Q2 Lagrange; the same in DG (Taylor
# P1 and P2) plus explicit Euler at 0.8 of its computed DG limit.
SOLVERS_TEST="RungeKutta[discretisation=[fem],tableau=[implicit_euler,crank_nicolson,rk4],family=[lagrange],order=[1,2],regularity=[0]]" "RungeKutta[discretisation=[dg],tableau=[implicit_euler,crank_nicolson,explicit_euler],family=[taylor],order=[1,2],regularity=[0]]"
DATASETS_TEST="ode" "heat[dim=[1],study=[time]]"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
