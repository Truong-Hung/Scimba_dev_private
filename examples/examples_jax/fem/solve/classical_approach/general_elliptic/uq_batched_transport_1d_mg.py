"""The same batch of PDEs, solved by Krylov + multigrid.

Same problem as ``uq_batched_transport_1d.py`` -- same 1D advection-diffusion,
same eight transports, same space. **Only the solver changes**, so the dense LU
of the other file serves as ground truth and the comparison is exact.

The idea fits in one sentence: **only the solve is batched**. The FEM space and
the multigrids are built outside the ``vmap``; the ``vmap`` wraps only
"assemble the right-hand side, iterate".

⚠ **And the construction CANNOT go into the ``vmap``** -- neither that of the
multigrid nor that of the coarse levels. ``TracerArrayConversionError``, the
tracers coming from the construction of the quadrature and of the mesh
(``abstractquad.py``, ``Mesh.__init__``) reached while building the hierarchy.

⚠⚠ And the trap is worse than the failure: **it sometimes passes**. A multigrid
built under ``vmap`` and then followed by a plain ``cycle`` raises nothing; it
breaks once put in the ``bicgstab`` loop, because the ``while_loop`` really
forces the values. A construction under tracing that "works" as long as
nothing is forced is more dangerous than one that fails outright -- hence the
rule: **build outside, stack, vmap only the computation**.

⚠ **The multigrid is shared by the whole batch, and this is legitimate.** A
preconditioner need not be exact; only the operator must be, and it does carry
each member's model. Measured on these eight PDEs, the diagonals differ by only
4.1e-6 -- a diffusion-dominated regime. This would stop being true in an
advective regime.

⚠ **``bicgstab`` and not CG**: the advection makes the operator non-symmetric,
and a CG stalls or diverges on it -- which ``linear_solve`` warns about.

Measured (CPU M3, Q2, 512 cells, 1025 DOFs, 8 PDEs)::

    solver                         batch solve    gap / LU
    batched dense LU (reference)        85 ms         --
    plain bicgstab                      98 ms      1.1e+02   does not converge
    bicgstab + shared MG              13.9 ms      4.5e-10

Six times the direct LU, and a correct answer where the plain Krylov gives
none. ⚠ The dense LU nevertheless remains the right tool in 1D: this ratio is
what the multigrid promises in 2D/3D, where factorising stops being an option.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ⚠ The physics is NOT copied: this is what guarantees that the two files
# solve the same problem and that the comparison bears on the solver alone.
from uq_batched_transport_1d import (  # noqa: E402
    ORDER,
    TRANSPORT_FIELDS,
    TRANSPORTS,
    compile_batch,
    make_model,
    nodal_positions,
)

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import linear_solve
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

N_CELLS, N_LEVELS = 512, 2
TOL, MAX_ITER = 1e-10, 500


def make_scheme(model, n_cells: int) -> EllipticFEscheme:
    """The FEM space at a given resolution.

    ⚠ ``n_cells`` as an argument: the multigrid hierarchy asks for the same
    space at several resolutions.

    Args:
        model: The variational model.
        n_cells: Cells on ``[0, 1]``.

    Returns:
        The scheme.
    """
    mesh = Mesh(
        dim=1,
        n_cells=(int(n_cells),),
        ref_quad=UnitSquareTensorized(dim=1, order=2 * ORDER + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return EllipticFEscheme(model, lagrange_space(mesh, ORDER, by_logical=False))


def stacked_multigrids(models):
    """ONE multigrid per member, built outside then STACKED.

    ⚠ This is the only way to have a preconditioner of each PDE's own: building
    it in the ``vmap`` fails, but an ``MG`` IS a pytree (40 leaves here), so B
    of them can be built and their leaves stacked exactly as ``create_batch``
    stacks models. The ``vmap`` then takes the multigrid as second argument.

    ⚠ What it costs: the B constructions are sequential and concrete --
    measured 3.97 s for eight, against 0.86 s for a single one.

    Args:
        models: The models, one per PDE.

    Returns:
        The stacked multigrid, with a batch axis on every leaf.
    """
    grids = [
        MG(
            build_hierarchy_structured(
                lambda counts, m=model: make_scheme(m, counts[0]),
                (N_CELLS,),
                N_LEVELS,
            ),
            DampedJacobiSmoother(2.0 / 3.0),
            nu_pre=2,
            nu_post=2,
        )
        for model in models
    ]
    _, treedef = scimba.tree_util.tree_flatten(grids[0])
    leaves = [scimba.tree_util.tree_flatten(g)[0] for g in grids]
    return scimba.tree_util.tree_unflatten(
        treedef, [scimba.xp.stack(group) for group in zip(*leaves)]
    )


def batched_krylov(models, precond=None, per_member=None):
    """The only place with a ``vmap``: around the solve.

    Args:
        models: The models, one per PDE.
        precond: Shared ``r -> M^-1 r``, or ``None``.
        per_member: A STACKED multigrid, which then becomes a vmapped argument
            -- exclusive with ``precond``.

    Returns:
        ``(run, args)`` -- ``run(*args)`` returns ``((B, n_dofs, 1), (B,))``,
        the DOFs and the final residual of each member.
    """
    reference = make_scheme(models[0], N_CELLS)
    assembly = EllipticFEscheme._make_assembly_fn()
    jvp = EllipticFEscheme._make_jvp_base_fn()
    zero = reference._initial_dofs()
    shape = zero.shape

    def solve_one(pde, grid=None):
        # ⚠ The OPERATOR always carries the member's model; only the
        # preconditioner is shared, or not.
        scheme = copy.copy(reference)
        scheme.pde = pde
        own = (
            precond
            if grid is None
            else (lambda r: grid.cycle(scimba.xp.zeros_like(r), r))
        )
        rhs = -assembly(scheme, zero).reshape(-1)
        matvec = lambda v: jvp(scheme, zero, v.reshape(shape)).reshape(-1)  # noqa: E731
        # ⚠ The RESIDUAL is passed back up. A batch that hits the iteration
        # cap returns a wrong answer without raising anything -- measured at a
        # 4.9e-02 gap when the shared preconditioner leaves its regime. Without
        # this value, the example could not tell.
        correction, _, residual = linear_solve(
            "bicgstab", matvec, rhs, TOL, own, MAX_ITER
        )
        return (zero.reshape(-1) + correction).reshape(shape), residual

    batched = type(models[0]).create_batch(models)
    if per_member is None:
        return scimba.jit(scimba.vmap(lambda pde: solve_one(pde))), (batched,)
    return scimba.jit(scimba.vmap(solve_one)), (batched, per_member)


def timed(run, batched, repeats: int = 5):
    """``(compilation, arithmetic, solution)`` of a batch callable.

    Args:
        run: The jitted callable, kept between the calls.
        batched: The tuple of arguments to pass to it.
        repeats: Warm calls averaged.

    Returns:
        ``(compilation seconds, seconds per call, dofs)``.
    """
    start = time.perf_counter()
    dofs = scimba.block_until_ready(run(*batched))
    cold = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(repeats):
        again = run(*batched)
    scimba.block_until_ready(again)
    warm = (time.perf_counter() - start) / repeats
    return cold - warm, warm, dofs


if __name__ == "__main__":
    models = [make_model(field) for field in TRANSPORT_FIELDS.values()]
    print(f"{len(models)} PDEs: {', '.join(TRANSPORTS)}")

    # 1. the reference: the batched dense LU of the neighbouring file
    scheme, run_direct, batched = compile_batch(models)
    direct = timed(run_direct, (batched,))
    rows = [("batched dense LU (reference)", direct[0], direct[1], direct[2], None)]
    truth = direct[2]

    # 2. THE multigrid: built once, outside the vmap
    start = time.perf_counter()
    hierarchy = build_hierarchy_structured(
        lambda counts: make_scheme(models[0], counts[0]), (N_CELLS,), N_LEVELS
    )
    multigrid = MG(hierarchy, DampedJacobiSmoother(2.0 / 3.0), nu_pre=2, nu_post=2)
    print(f"multigrid setup (once): {time.perf_counter() - start:.2f} s")

    # 3. the batch, with and without preconditioner
    start = time.perf_counter()
    per_member = stacked_multigrids(models)
    print(
        f"setup of the {len(models)} per-member multigrids: "
        f"{time.perf_counter() - start:.2f} s"
    )

    for tag, precond, grids in (
        ("plain bicgstab", None, None),
        (
            "bicgstab + shared MG",
            lambda r: multigrid.cycle(scimba.xp.zeros_like(r), r),
            None,
        ),
        ("bicgstab + per-member MG", None, per_member),
    ):
        run, args = batched_krylov(models, precond, grids)
        compile_s, solve_s, (dofs, residual) = timed(run, args)
        rows.append((tag, compile_s, solve_s, dofs, float(scimba.xp.max(residual))))

    print(
        f"\n{'solver':30s} {'compile':>9s} {'solve':>10s} {'gap/LU':>10s}"
        f" {'max residual':>11s}"
    )
    print("-" * 75)
    for tag, compile_s, solve_s, dofs, residual in rows:
        gap = float(scimba.xp.max(scimba.xp.abs(dofs - truth)))
        shown = "     --" if residual is None else f"{residual:11.1e}"
        print(f"{tag:30s} {compile_s:8.2f}s {solve_s * 1e3:9.1f}ms {gap:10.1e} {shown}")

    # 4. the uncertainty, read on the multigrid solution
    values = np.asarray(rows[-1][3][:, :, 0])
    mean, std = values.mean(axis=0), values.std(axis=0)
    x = nodal_positions(scheme)
    figure, axis = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    for row in values:
        axis.plot(x, row, lw=0.9, alpha=0.55)
    axis.fill_between(
        x,
        mean - std,
        mean + std,
        alpha=0.3,
        color="tab:blue",
        label="mean ± std",
    )
    axis.plot(x, mean, lw=2, color="tab:blue", label="mean")
    axis.set(title="Krylov + shared multigrid, 8 PDEs", xlabel="x", ylabel="u")
    axis.legend()
    axis.grid(alpha=0.25)
    output = Path(__file__).with_name("uq_batched_transport_1d_mg.png")
    figure.savefig(output, dpi=110)
    print(f"\nfigure: {output}")
    plt.show()
