"""The SAME 1D case, but the propagator is a MULTIGRID. A pipeline test.

What this file checks
---------------------
``advection_diffusion_1d_learned_basis.py`` solves each PDE of the batch by a
dense factorisation, which cannot be beaten at a few dozen degrees of freedom.
Here **the solver, and nothing else,** is replaced: same family, same learned
basis, same training, same measurement. The question is therefore not "will the
multigrid be faster" (at 24 DOFs it cannot be), but:

    **does the hybrid NO give the same result when the propagator changes?**

This is a PIPELINE test. If it passes, the propagator is indeed a parameter of
the setup and not a property of the architecture (which is what the class
claims), and the same will hold in 2-D or 3-D, where multigrid is the only
option.

The multigrid is built on the REAL operator
-------------------------------------------
This is the difference with a convenience preconditioner. Both levels carry the
**learned basis** (the same network, two meshes, since ``m(x)`` is a field on
the domain and not on a grid) and the transfer is
:class:`~...transfer.modal.CellwiseL2Transfer`, the local L2 projection.

⚠ **No fast transfer would do.** ``CellwiseTransfer`` prolongs by interpolation
at the nodes of the child cell, which coincides with the L2 projection only for
a NODAL basis; a learned basis is neither nodal nor a known modal basis. The
local L2 projection assumes nothing: ``M_c^-1 B_c`` per cell. Checked in
``mg_learned_basis_2levels_1d.py``: exactness ``1.3e-15`` on a polynomial basis,
contraction ``0.165`` on a learned basis against ``0.143`` for the polynomial
one.

⚠ **The cycle is built once, on the INITIAL basis, and cut from the gradient.**
The transfer matrices depend on the basis, hence on a learned parameter: one
epoch later, the preconditioner is built on a slightly outdated operator. This
is legitimate (an approximate preconditioner costs iterations, it does not lie)
and it is what ``MG.relinearise`` would correct, on the operator side, if the
projector offered a per-epoch hook. The ``stop_gradient`` states the other half:
a cycle is an accelerator, not a part of the model.

⚠ **BiCGSTAB and not CG.** Transport makes the Jacobian non-symmetric, and CG
does not merely converge slowly on it: it stagnates or diverges while returning
an iterate that looks converged.

Run:  python advection_diffusion_1d_learned_basis_mg.py
"""

from __future__ import annotations

import functools
import time

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import (
    AnalyticBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import BlockJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    Hierarchy,
    level_from_scheme,
)
from scimba_jax.linear_approximation.transfer.modal import (
    CellwiseL2Transfer,
    structured_children_nd,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.physic_no.solver_based import (
    DGSolverOperator,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
    GridEvaluation,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree

# ── Parameters: those of the reference case, unchanged ───────────────────────

DIM = 1
EPS = 0.05
MU_LOW, MU_HIGH = 0.8, 1.2

#: ⚠ The resolutions of the reference case, each with ITS coarse level: the
#: bottom needs two cells at least, so we halve and no more.
#: The swept resolutions, each with ITS coarse level: the bottom needs two
#: cells at least, so we halve and no more.
CASES = ((4, 1, 2), (4, 2, 2), (8, 1, 4), (8, 2, 4))  # (cells, order, coarse)
N_CELLS_REF, ORDER_REF = 128, 4

B_TRAIN, B_TEST = 32, 32
BATCH_SIZE = 16
GRID_SIZE = 101
N_EPOCHS = 400
OPTIMIZER = "SS-BFGS"
SEED = 0

_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def source(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``f = 1``: the source of the case where the gain is clearest."""
    return scimba.xp.ones(())


# ⚠ **MODULE functions, not lambdas.** A callable lives in the ``aux_data`` and
# is compared there by IDENTITY: a lambda rebuilt at each call gives a new
# treedef, hence no shared executable and, here, a preconditioner that cannot
# be refreshed without recompiling everything. Measured: this was the only
# cause that made the treedefs of two ``MG`` built with the same arguments
# differ, once the equality of the smoothers was fixed.
def _diffusion(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``A = eps I``."""
    return EPS * scimba.xp.eye(DIM)


def _reaction(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``c = 0``."""
    return scimba.xp.zeros(())


def _dirichlet(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``g = 0`` on the whole boundary."""
    return scimba.xp.zeros(1)


# ── The PDE family ───────────────────────────────────────────────────────────


class LinearTransport(ScimbaPytree):
    """``b(x; mu) = mu_0 + mu_1 x``, carried by a LEAF (hence batchable)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu, dtype=float)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``b(x)``, of shape ``(1,)``."""
        return scimba.xp.array([self.mu[0] + self.mu[1] * x[0]])


class AdvectionDiffusion1D(AbstractPhysicalModel):
    """The sampled model: ``mu``, and the reference values."""

    def __init__(self, main_domain, mu, data):
        super().__init__(main_domain=main_domain)
        self.mu = scimba.xp.asarray(mu, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=False
        )


def weak_model_from(pde: AdvectionDiffusion1D) -> AbstractPhysicalWeakModel:
    """The bridge: the projector's model becomes a weak form."""
    form = EllipticWeakForm(
        dim=DIM,
        A=_diffusion,
        b=LinearTransport(pde.mu),
        c=_reaction,
        f=source,
    )
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_dirichlet)


# ── The spaces ───────────────────────────────────────────────────────────────


def make_mesh(n_cells: int, order: int) -> Mesh:
    """The 1D Cartesian mesh."""
    return Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 2),
        mapping=_MAPPING,
    )


@functools.lru_cache(maxsize=None)
def _taylor_of(order: int):
    """The Taylor basis of one order, built ONCE (stable treedef)."""

    def local(y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=1)

    return local


@functools.lru_cache(maxsize=None)
def _enriched_of(order: int):
    """``m(x) T_k(x)`` for a given order, built ONCE."""

    def enriched(u, y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=1) * scimba.xp.exp(
            2.0 * scimba.xp.tanh(u[0])
        )

    return enriched


def classical_space(n_cells: int, order: int) -> VariablesDG:
    """The usual DG space."""
    return VariablesDG(
        basis=AnalyticBasis(
            nb_basis=order + 1,
            out_dim=1,
            mesh=make_mesh(n_cells, order),
            basis_type="scalar",
            local_basis=_taylor_of(order),
        ),
        nb_variables=1,
    )


class BasisNN(MLP):
    """The multiplier before bounding, shared by all cells."""

    def __init__(self, key):
        super().__init__(in_size=DIM, out_size=1, hidden_sizes=[16, 16], key=key)


def learned_space(network, n_cells: int, order: int) -> VariablesDG:
    """The SAME learned field, placed on a given mesh.

    ⚠ Takes a NETWORK and not a key: this is what lets the two levels of the
    cycle share a single set of weights. ``m(x)`` is a field on the domain, not
    on a grid, so nothing has to be "transferred" from the fine network to the
    coarse one.
    """
    return VariablesDG(
        basis=PatchwiseParametricBasis(
            nb_basis=order + 1,
            out_dim=1,
            mesh=make_mesh(n_cells, order),
            patchwise_parametric_function=network,
            local_basis=_enriched_of(order),
            basis_type="scalar",
            use_local_coords=True,
        ),
        nb_variables=1,
    )


def make_operator(space: VariablesDG, order: int, solver=None) -> DGSolverOperator:
    """The operator: the space, the flux, the translation and the solver."""
    return DGSolverOperator(
        space,
        SIPGFlux(sigma=10.0 * order * (order + 1), h=None),
        solver=solver,
        weak_model_fn=weak_model_from,
    )


def make_scheme(space: VariablesDG, order: int) -> EllipticDGscheme:
    """The scheme of one LEVEL of the cycle, on a reference PDE of the family.

    ⚠ The central ``mu``: the cycle is a preconditioner, it is built on one
    member and serves all of them. An approximate preconditioner costs
    iterations, it does not lie, unlike a factorisation, which must be exact.
    """
    middle = scimba.xp.array([0.5 * (MU_LOW + MU_HIGH)] * 2)
    pde = weak_model_from(
        AdvectionDiffusion1D(
            Segment1D((0.0, 1.0), is_main_domain=True),
            middle,
            (scimba.xp.zeros((1, DIM)), scimba.xp.zeros((1, 1))),
        )
    )
    return EllipticDGscheme(
        pde, space, SIPGFlux(sigma=10.0 * order * (order + 1), h=None)
    )


def build_mg(network, n_cells: int, order: int, n_coarse: int) -> MG:
    """The two-level cycle, built on the LEARNED basis itself.

    Args:
        network: The network of the basis, already cut from the gradient.
        n_cells: Cells of the fine level.
        order: Local degree.
        n_coarse: Cells of the coarse level.

    Returns:
        The cycle.
    """
    space_fine = learned_space(network, n_cells, order)
    space_coarse = learned_space(network, n_coarse, order)
    transfer = CellwiseL2Transfer(
        space_coarse, space_fine, structured_children_nd([n_coarse])
    )
    hierarchy = Hierarchy(
        [
            level_from_scheme(make_scheme(space_coarse, order)),
            level_from_scheme(make_scheme(space_fine, order)),
        ],
        [transfer],
    )
    return MG(hierarchy, BlockJacobiSmoother(omega=0.8), nu_pre=2, nu_post=2)


# ── The measurements ─────────────────────────────────────────────────────────


def relative_l2(prediction, reference) -> float:
    """Relative L2 error averaged over the batch."""
    num = scimba.xp.linalg.norm(prediction - reference, axis=(1, 2))
    den = scimba.xp.linalg.norm(reference, axis=(1, 2))
    return float(scimba.xp.mean(scimba.xp.where(den > 0, num / den, num)))


def prepare_family(key, domain, x_eval):
    """The ``mu``, the references solved AS A BATCH, and the models."""
    key, sub = scimba.random.split(key)
    mus = scimba.random.uniform(
        sub, (B_TRAIN + B_TEST, 2), minval=MU_LOW, maxval=MU_HIGH
    )

    print(f"reference: DG {N_CELLS_REF} cells, order {ORDER_REF} …")
    start = time.perf_counter()
    reference_op = make_operator(classical_space(N_CELLS_REF, ORDER_REF), ORDER_REF)
    blank = [
        AdvectionDiffusion1D(
            domain, mu, (x_eval, scimba.xp.zeros((x_eval.shape[0], 1)))
        )
        for mu in mus
    ]
    u_ref = scimba.block_until_ready(
        reference_op.evaluate_batch(type(blank[0]).create_batch(blank), x_eval)
    )
    print(f"  {time.perf_counter() - start:.1f} s for {len(mus)} PDEs")

    pdes = [
        AdvectionDiffusion1D(domain, mu, (x_eval, u_ref[i])) for i, mu in enumerate(mus)
    ]
    return key, {
        "train_pdes": pdes[:B_TRAIN],
        "train_batch": type(pdes[0]).create_batch(pdes[:B_TRAIN]),
        "test_batch": type(pdes[0]).create_batch(pdes[B_TRAIN:]),
        "train_ref": u_ref[:B_TRAIN],
        "test_ref": u_ref[B_TRAIN:],
    }


@functools.lru_cache(maxsize=None)
def _scheme_of_level_for(order: int):
    """``space -> scheme``, a STABLE object (see the note on lambdas)."""

    def scheme_of_level(space):
        return make_scheme(space, order)

    return scheme_of_level


def run_case(
    key,
    n_cells,
    order,
    n_coarse,
    data,
    domain,
    x_eval,
    use_mg: bool,
):
    """Train the basis with one of the two propagators, and measure.

    Args:
        key: The state of the generator.
        n_cells: Cells of the fine level.
        order: Local degree.
        n_coarse: Cells of the coarse level (ignored if ``use_mg`` is false).
        data: What :func:`prepare_family` produced.
        domain: The segment.
        x_eval: The grid.
        use_mg: Multigrid if true, dense factorisation otherwise.

    Returns:
        ``(key, results)``.

    Raises:
        SystemExit: If the active leaves are not exactly the network weights.
    """
    key, sub = scimba.random.split(key)
    network = BasisNN(sub)

    scheme_of_level = _scheme_of_level_for(order)
    operator = make_operator(learned_space(network, n_cells, order), order)
    # ⚠ The coarse space is built ONCE; the refreshes only substitute the
    # network in it, without ever touching the mesh.
    coarse_space = learned_space(network, n_coarse, order)
    if use_mg:
        # ⚠ **One line, and that is the whole point of the API.**
        # `with_multigrid` builds the cycle on the CURRENT basis: transfer by
        # local L2 projection (the only valid one for a learned basis), levels
        # cut from the gradient, BiCGSTAB because advection makes the Jacobian
        # non-symmetric, a bounded Krylov cap because a `while_loop` under
        # `vmap` does not stop per member. The user only provides what only
        # they know: the coarse spaces (carrying THE SAME network, since a
        # learned field lives on the domain and not on a grid) and how to
        # build the scheme of a level.
        operator = operator.with_multigrid(
            [coarse_space], scheme_for_level=scheme_of_level
        )
    grid = GridEvaluation(operator, x_eval)
    n_weights = sum(
        int(scimba.xp.size(leaf)) for leaf in scimba.tree_util.tree_leaves(network)
    )
    if grid.ndof() != n_weights:
        raise SystemExit(
            f"{grid.ndof()} parameters for {n_weights} weights: something frozen "
            "slipped into the active leaves."
        )

    projector = DiscreteBatchedProjector(
        grid, (data["train_batch"], data["train_ref"]), optimizer=OPTIMIZER
    )
    start = time.perf_counter()
    key, projector = projector.project(key, grid, N_EPOCHS, BATCH_SIZE, verbose=True)
    seconds = time.perf_counter() - start

    trained = projector.operator.operator
    return key, {
        "seconds": seconds,
        "train": relative_l2(
            trained.evaluate_batch(data["train_batch"], x_eval), data["train_ref"]
        ),
        "test": relative_l2(
            trained.evaluate_batch(data["test_batch"], x_eval), data["test_ref"]
        ),
    }


def main() -> None:
    """The same 1D cases, solved twice: dense LU, then multigrid."""
    key = scimba.random.key(SEED)

    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    x_eval = scimba.xp.linspace(0.0, 1.0, GRID_SIZE)[:, None]
    key, data = prepare_family(key, domain, x_eval)

    rows = []
    for n_cells, order, n_coarse in CASES:
        label = f"{n_cells} cells, p{order}"
        print(f"\n=== {label} ({n_cells * (order + 1)} dofs), coarse {n_coarse} ===")
        # ⚠ The SAME key for both propagators: the only difference between the
        # two columns must be the solver, not the initialisation.
        key_case, _ = scimba.random.split(key)
        key, lu = run_case(
            key_case, n_cells, order, n_coarse, data, domain, x_eval, use_mg=False
        )
        print(f"  dense LU : {lu['test']:.4e} in {lu['seconds']:6.1f} s")
        _, mg = run_case(
            key_case, n_cells, order, n_coarse, data, domain, x_eval, use_mg=True
        )
        print(f"  MG       : {mg['test']:.4e} in {mg['seconds']:6.1f} s")
        rows.append((label, n_cells * (order + 1), lu, mg))

    print(
        f"\n{'space':16s} {'dofs':>4s} {'LU (test)':>12s} {'MG (test)':>12s} "
        f"{'gap':>9s} {'LU (s)':>8s} {'MG (s)':>8s}"
    )
    print("-" * 76)
    for label, n_dofs, lu, mg in rows:
        gap = abs(mg["test"] - lu["test"]) / lu["test"]
        print(
            f"{label:16s} {n_dofs:4d} {lu['test']:12.4e} {mg['test']:12.4e} "
            f"{gap:8.1e} {lu['seconds']:8.1f} {mg['seconds']:8.1f}"
        )

    worst = max(abs(mg["test"] - lu["test"]) / lu["test"] for _, _, lu, mg in rows)
    print(f"\nlargest relative gap between the two propagators: {worst:.1e}")
    print("pipeline validated" if worst < 5e-2 else "⚠ the two propagators DIVERGE")


if __name__ == "__main__":
    main()
