NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

# The former sweep's 16 rows (2 meshes x 2 SDIRK tableaux x 4 preconditioners,
# fine resolution), and the 3D pollution study (2 anisotropy ratios x 4 meshes,
# Q1; the solver rows other than Pareschi-Russo/Jacobi are skipped). The RK4
# references of the fine disks dominate the first run; they are cached under
# __cache__/rk4 for the next ones.
SOLVERS="implicit-rk"
DATASETS="disk_2d" "circular_field_3d"
# The short check: Pareschi-Russo with Jacobi and with multigrid on the
# example's O-grid (180 cells), and the strong-anisotropy blob on 12^3.
SOLVERS_TEST="implicit-rk[tableau=[pareschi_russo],preconditioner=[jacobi,mg_jacobi]]"
DATASETS_TEST="disk_2d[mesh=[ogrid],resolution=[coarse]]" "circular_field_3d[anisotropy=[1000],n_cells=[12]]"

run:
	benchopt run . $(foreach s,${SOLVERS},-s $(s)) $(foreach d,${DATASETS},-d $(d)) -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test:
	benchopt run . $(foreach s,${SOLVERS_TEST},-s $(s)) $(foreach d,${DATASETS_TEST},-d $(d)) -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
