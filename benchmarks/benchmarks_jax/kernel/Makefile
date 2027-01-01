NB_RUN = 5
NB_RUN_TEST = 2

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Sizes of reaction_1d_matrix_free.py. Dense at 8000 points takes about a
# minute per repetition (O(N^3) QR, 0.5 GB Jacobian), hence the lighter test set.
SOLVERS="KernelCollocation[n_points=[2000, 4000, 8000], matrix_free=[False, True]]"
SOLVERS_TEST="KernelCollocation[n_points=[2000], matrix_free=[False, True]]"

# Time-dependent datasets, each split by its convergence parameter into a time
# and a space dataset, i.e. one plot per sweep. One benchopt iteration per value
# of the examples' sweeps (nt for convergence=time, n_points_per_dim for
# convergence=space); SweepCriterion stops at the end of the sweep, -n only has
# to exceed its length. Plot the error against "Iteration" to get the
# convergence curves.
# One repetition of everything takes about 25s on heat_1d and 110s on the 2D
# case, 75s of which for implicit Euler's space sweep (nt=2000 dense implicit
# steps up to 14x14 points); the test set keeps every scheme's time sweep and
# only the cheap Pareschi-Russo space sweep (about 10s and 20s).
NB_ITER_TIME = 10
SOLVERS_TIME="KernelTimeCollocation[scheme=[explicit_Euler, implicit_Euler, Pareschi_Russo]]"
SOLVERS_TIME_TEST_SPACE="KernelTimeCollocation[scheme=[Pareschi_Russo]]"

run: run_reaction_1d run_heat_1d run_advection_reaction_diffusion_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_reaction_1d:
	benchopt run . -s ${SOLVERS} -d reaction_1d -n 1 -r ${NB_RUN} ${OPTS}

run_heat_1d:
	benchopt run . -s ${SOLVERS_TIME} -d heat_1d -n ${NB_ITER_TIME} -r ${NB_RUN} ${OPTS}

run_advection_reaction_diffusion_2d:
	benchopt run . -s ${SOLVERS_TIME} -d advection_reaction_diffusion_2d -n ${NB_ITER_TIME} -r ${NB_RUN} ${OPTS}

run_test: run_test_reaction_1d run_test_heat_1d run_test_advection_reaction_diffusion_2d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test_reaction_1d:
	benchopt run . -s ${SOLVERS_TEST} -d reaction_1d -n 1 -r ${NB_RUN_TEST} ${OPTS}

run_test_heat_1d:
	benchopt run . -s ${SOLVERS_TIME} -d "heat_1d[convergence=time]" -n ${NB_ITER_TIME} -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s ${SOLVERS_TIME_TEST_SPACE} -d "heat_1d[convergence=space]" -n ${NB_ITER_TIME} -r ${NB_RUN_TEST} ${OPTS}

run_test_advection_reaction_diffusion_2d:
	benchopt run . -s ${SOLVERS_TIME} -d "advection_reaction_diffusion_2d[convergence=time]" -n ${NB_ITER_TIME} -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s ${SOLVERS_TIME_TEST_SPACE} -d "advection_reaction_diffusion_2d[convergence=space]" -n ${NB_ITER_TIME} -r ${NB_RUN_TEST} ${OPTS}
