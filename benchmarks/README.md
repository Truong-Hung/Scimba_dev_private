# Benchmarks

The benchmarks measure the loss and the time of scimba's solvers with
[benchopt](https://benchopt.github.io). A benchmark family is a directory
`benchmarks/benchmarks_<backend>/<family>/` (`<backend>` is `jax` or
`torch`) holding a benchopt `objective.py`, its datasets and solvers, and a
`Makefile` with two targets: `run` for the full benchmark (hours) and
`run_test` for a short one.

The commands below are run from the repository root, in an environment with
scimba and benchopt:

    uv sync --group benchmarks

## Running the benchmarks without SLURM

    make -C benchmarks/benchmarks_jax run_test                      # every jax family
    make -C benchmarks/benchmarks_jax run_test FAMILIES="pinns fem" # some families

Use `run` instead of `run_test` for the full benchmarks. The results go to
each family's `outputs/`, with the output of the run in `outputs/run.log`,
where the failures are read from when archiving. Before a run meant to be archived, remove the
previous results with `make -C benchmarks/benchmarks_jax clean`: the merged
result file of a family takes in every result present in its `outputs/`.

[`nonregression/Makefile`](https://gitlab.com/scimba/scimba/-/blob/main/benchmarks/nonregression/Makefile)
runs both backends at once (`make bench-clean`, `make bench-test`,
`make bench`, with `BACKENDS` and `FAMILIES` to restrict them).

## Running the benchmarks with SLURM

    benchmarks/slurm/submit.sh -w hpc-n932 -n run_test               # print the sbatch command only
    benchmarks/slurm/submit.sh -w hpc-n932 run_test                  # every jax family
    benchmarks/slurm/submit.sh -w 'hpc-n[932-934]' run jax pinns fem # first free node of a list

The job takes a whole node and runs one family per GPU. Its logs, and the
state of each family, are in `benchmarks/slurm/logs/<run>/`. The results go to
each family's `outputs/`, as without SLURM. Setting up the environment on the
cluster, the options of `submit.sh` and what happens when a job is preempted
are described in
[`slurm/README.md`](https://gitlab.com/scimba/scimba/-/blob/main/benchmarks/slurm/README.md).

## Recording results

Each benchmark folder (`benchmarks/benchmarks_<backend>/<family>/`) has a
`README.md` with a dated results table. One row per measurement, with:

| column | content |
|---|---|
| date | `YYYY-MM-DD` of the run |
| machine | CPU/GPU model and memory |
| backend / precision | `jax` or `torch`, `float32` / `float64` |
| commit | short hash of the checkout that ran |
| command | the exact command line (`make ... run_test`, `python script.py --opts`) |
| numbers | the measured values (loss, time, iterations, peak memory), with their units |

A run that is worth quoting appends its rows to the folder's table, as part of
the session log; a row is never edited afterwards, a later measurement is a new
row (a table that changed meaning, e.g. after a library change, is marked as
measured before it). Numbers that sit only in a docstring are copied to the
table, citing the docstring. The archive of `benchmarks/nonregression` keeps
the whole result files; the README tables keep the few numbers a reader needs.

## Archiving the results

From `benchmarks/nonregression`, right after the run, from the same checkout
and the same environment:

    make archive-test    # after run_test
    make archive         # after run
    make show            # build the comparison page and open it

The results are copied to `results/dev/<commit>/<machine>/`, where
`<commit>` is the commit checked out. The page compares any two archived runs,
loss and time side by side.

The archive is kept in the git repository: add it and commit it, then push,
so that it is part of the history the others compare against:

    git add results
    git commit -m "benchmarks: archive the results of <commit> on <machine>"
    git push

The archive keeps the label of the commit that ran, whatever commit adds it to
the repository.

## Attaching an archive to a release

A full run is attached to a release in two steps that follow the release
procedure, from `benchmarks/nonregression`:

    # once the version is bumped to 1.3.5 on develop:
    make attach VERSION=1.3.5 FROM=<commit of the run>
    git add results/releases.json
    git commit -m "benchmarks: attach <commit of the run> to 1.3.5"
    git push

    # once develop is merged into main and main is tagged v1.3.5:
    make confirm VERSION=1.3.5
    git add results/releases.json
    git commit -m "benchmarks: confirm the runs of 1.3.5"
    git push

The attachments are recorded in `results/releases.json`, which is in the git
repository as the archive is: commit it after each step, on `develop` (the
next merge brings it to `main`). These commits do not prevent the
confirmation: `confirm` only compares the code the runs depend on. The run is then
shown as release 1.3.5 in the comparison page, marked as not tagged yet
until it is confirmed. `attach` refuses a run whose code differs from
`develop` (in the sources or the benchmark the run depends on, the version
number aside), a run archived from a modified checkout and a `run_test` run;
`confirm` refuses when that code changed between `develop` and the tag.
`FORCE=1` goes on anyway and records why. So the simplest is to run the
benchmarks on `develop` once it holds the code to release.

How the archive is stored, what the comparison page shows and the details of
`attach` are in
[`nonregression/README.md`](https://gitlab.com/scimba/scimba/-/blob/main/benchmarks/nonregression/README.md).

## Studies moved out of the test suite

A pytest test is a unit test: it checks an exact property on the smallest
case that still fails when the property breaks. Convergence orders under
refinement, multigrid iteration counts by level and scaling studies are
benchmarks: they run the complete method and record errors, rates,
iterations, time and memory, dated. The studies below were tests until
2026-11-14 (notes/test_pipeline_reduction.md); the tests keep the smallest
case of each.

| Former test | Benchmark (family: dataset / solver) | What it records |
|---|---|---|
| `test_block_structured_3d::test_the_laplacian_converges_at_order_p_plus_one` (C0 Q1/Q2, Nitsche Q1, DG Q1 on the warped rotated 2x2x2 box) | `geometries_3d`: dataset `geometry[case=5,6]`, solver `Krylov[space=lagrange-Q1,lagrange-Q2,dg-Q1]` at two `target_dofs` | relative L2 error (the rate is read between two sizes), DOFs, iterations, set-up / compile / solve time |
| `test_block_structured_3d::test_c0_multigrid_iterations_do_not_grow`, `..._nitsche_container_declares_its_dirichlet_rows` (3 levels), `test_dg_multigrid_with_a_chebyshev_smoother` | `geometries_3d`: `geometry[case=5,6]`, `Krylov[precond=mg-jacobi,mg-schwarz]` | `n_levels`, `n_iter` by size |
| `test_block_structured_3d_curved::test_c0_q2_converges_at_order_three_on_the_ball`, `test_dg_q2_converges_at_order_three_on_the_cylinder` | `geometries_3d`: new rows `geometry[case=7]` (7-patch ball, C0) and `geometry[case=8]` (5-patch cylinder, DG) | as above |
| `test_block_structured_3d_curved::test_block_multigrid_iterations_stay_bounded_on_the_ball`, `test_nested_curved_refinement_gives_a_working_multigrid` (3 levels) | `geometries_3d`: `geometry[case=7]`, `Krylov[space=lagrange-Q1,lagrange-Q2,precond=jacobi,mg-jacobi]` | `n_levels`, `n_iter` |
| `rom/test_reduced_models::test_fem_rom_error_decreases_with_r`, `test_dg_rom_parametric_velocity_galerkin_and_lspg` (ranks 2, 4) | `rom_convergence` (new): datasets `fem`, `dg`, solver `LinearROM[rank=1,2,4,8,projection=galerkin,lspg]` | error of the reduced solution, projection error of the basis, offline / online time |
| `rom/test_nonlinear_rom::test_accuracy_against_sampled_entities`, `test_accuracy_against_r` (intermediate points) | `rom_convergence`: dataset `nonlinear`, solver `NonlinearROM[rank,hyper=ecsw,deim,n_entities]` | distance to the unreduced ROM, error, offline / online time |
| `test_gmsh_io::test_the_laplacian_converges_at_order_p_plus_one` (order 2) | `fem_convergence` (Lagrange order 2) and `dg_convergence` on the structured boxes | L2 rate of the elements (the Gmsh read-in is the order-1 test) |
| `test_block_structured_nitsche_vector_elements::test_the_solves_converge_at_order_k_plus_one`, `..._glued_trace_jump_vanishes`, `..._a_non_conforming_interface_converges` (two levels) | not yet a benchmark row: the Nitsche glue of RT / Nedelec is not in `geometries_3d` (row 5 is nodal / DG). The measured rates stay in the test file | to do |

The spline de Rham multipatch studies (Hodge rates, multigrid counts by level) are
proposed for the `spline_derham_preconditioners` family (not done: the family is
being written by another agent).

Each family is run with `make -C benchmarks/benchmarks_jax/<family> run_test`
(short, one run) or `run` (all rows); run them under the memory guard.
