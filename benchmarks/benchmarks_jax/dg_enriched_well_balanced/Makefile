NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# Every enrichment, prior fit, basis, integrator and degree on every problem;
# the rows a problem does not support are skipped with their reason (see
# well_balanced.skip_reason). The 2D rows (the disk, the 30-vortex study)
# dominate. The PINN priors are trained on the first run and cached under
# __cache__/priors for the next ones.
SOLVERS="enriched-DG"
DATASETS="linear_advection" "shallow_water_1d" "shallow_water_2d"
# The short check: the three 1D categories with the PINN prior, Taylor, RK4,
# degree 1, on the linear-advection drift and on the 1D shallow-water drift
# (g = 1, 40 cells) -- the two former 1D examples' main comparison.
SOLVERS_TEST="enriched-DG[category=[no_prior,with_prior_additive,with_prior_multiplicative],prior_fit=[pinn],basis=[taylor],integrator=[rk4],order=[1]]"
DATASETS_TEST="linear_advection[study=[steady]]" "shallow_water_1d[constants=[unit_gravity],experiment=[steady]]"

# A single row that raises TracerArrayConversionError in fast_assembly's
# _cached_tables (parametric study, traced under jax.vmap).
SOLVERS_ERROR="enriched-DG[category=[with_prior_additive],prior_fit=[pinn],basis=[taylor],integrator=[rk4],order=[1]]"
DATASETS_ERROR="shallow_water_1d[constants=[unit_gravity],experiment=[parametric]]"

run:
	echo "SKIPPED"
	#benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	#rm -f outputs/merged_results*.parquet
	#benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

reproduce_error:
	benchopt run . $(foreach s,${SOLVERS_ERROR},-s $(s)) $(foreach d,${DATASETS_ERROR},-d $(d)) -n 1 -r 1 ${OPTS}
