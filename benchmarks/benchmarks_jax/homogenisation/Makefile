NB_RUN = 1
NB_RUN_TEST = 1

OPTS=--no-display --no-timeout --no-plot

all: run

clean:
	rm -rf outputs benchopt_run __cache__

# The octet-truss cell on four hexahedral meshes, from coarse to fine, with the
# two solvers (mg: two-level multigrid, P1 on the split tetrahedra; cg: Jacobi);
# 0.05 (68k hexahedra) would need a third multigrid level; above 0.15 the
# tetrahedral mesher leaves unused face nodes at the cube corner.
run:
	benchopt run . -s "Lagrange" -d "octet_truss" -n 1 -r ${NB_RUN} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

# The short check: the two coarsest meshes, multigrid only.
run_test:
	benchopt run . -s "Lagrange[solver=mg]" -d "octet_truss[mesh_size=[0.15,0.1]]" -n 1 -r ${NB_RUN_TEST} ${OPTS}
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last
