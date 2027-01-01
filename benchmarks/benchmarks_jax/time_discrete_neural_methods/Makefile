# stop_val is the refinement level in time (0, 1, 2, ...), and benchopt runs
# levels 0 to -n included: -n N gives N + 1 values of nt, taken from each
# dataset's per-scheme nt list (-n 0: its first nt only).
NB_RUN = 2
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

IMEX_SCHEMES="[\"imex_euler\", \"midpoint\", \"ars222\"]"
# viscous_burgers_1d: schemes with a 3-value nt sweep, and with a 4-value one
BURGERS_3_LEVELS="[\"explicit_euler\", \"rk2\", \"ssprk3\", \"rk4_38\", \"implicit_euler\", \"crank_nicolson\", \"qin_zhang\", \"pareschi_russo\", \"crouzeix\", \"dirk_4_5\"]"
BURGERS_4_LEVELS="[\"rk4\", \"dirk_3_4\"]"
LINEARIZED_EULER_SCHEMES="[\"rk2\", \"rk4\", \"pareschi_russo\", \"dirk_4_5\"]"
ALL_RK_SCHEMES="[\"explicit_euler\", \"rk2\", \"ssprk3\", \"rk4\", \"rk4_38\", \"implicit_euler\", \"crank_nicolson\", \"qin_zhang\", \"pareschi_russo\", \"crouzeix\", \"dirk_3_4\", \"dirk_4_5\"]"

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

run: run_advection_imex_1d run_viscous_burgers_1d run_linearized_euler_1d run_euler_2d run_advection_diffusion_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_advection_imex_1d:
	benchopt run . -s "discrete_pinn"${IMEX_SCHEMES} -d advection_imex_1d -n 2 -r ${NB_RUN} ${OPTS}

run_viscous_burgers_1d:
	benchopt run . -s "discrete_pinn"${BURGERS_3_LEVELS} -d viscous_burgers_1d -n 2 -r ${NB_RUN} ${OPTS}
	benchopt run . -s "discrete_pinn"${BURGERS_4_LEVELS} -d viscous_burgers_1d -n 3 -r ${NB_RUN} ${OPTS}

# single nt per scheme, as in the regression test
run_linearized_euler_1d:
	benchopt run . -s "discrete_pinn"${LINEARIZED_EULER_SCHEMES} -d linearized_euler_1d -n 0 -r ${NB_RUN} ${OPTS}

# single nt per scheme, as in the regression test
run_euler_2d:
	benchopt run . -s "discrete_pinn"${ALL_RK_SCHEMES} -d euler_2d -n 0 -r ${NB_RUN} ${OPTS}

run_advection_diffusion_2d:
	benchopt run . -s "discrete_pinn"${IMEX_SCHEMES} -d advection_diffusion_2d -n 2 -r ${NB_RUN} ${OPTS}

run_test: run_test_advection_imex_1d run_test_viscous_burgers_1d run_test_linearized_euler_1d run_test_euler_2d run_test_advection_diffusion_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test_advection_imex_1d:
	benchopt run . -s "discrete_pinn[\"ars222\"]" -d advection_imex_1d -n 1 -r ${NB_RUN_TEST} ${OPTS}

run_test_viscous_burgers_1d:
	benchopt run . -s "discrete_pinn[\"rk2\", \"crank_nicolson\"]" -d viscous_burgers_1d -n 1 -r ${NB_RUN_TEST} ${OPTS}

run_test_linearized_euler_1d:
	benchopt run . -s "discrete_pinn[\"pareschi_russo\"]" -d "linearized_euler_1d[architecture=MLP]" -n 0 -r ${NB_RUN_TEST} ${OPTS}

run_test_euler_2d:
	benchopt run . -s "discrete_pinn[\"implicit_euler\"]" -d euler_2d -n 0 -r ${NB_RUN_TEST} ${OPTS}

run_test_advection_diffusion_2d:
	benchopt run . -s "discrete_pinn[\"ars222\"]" -d advection_diffusion_2d -n 1 -r ${NB_RUN_TEST} ${OPTS}
