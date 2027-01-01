"""A TWO-LEVEL multigrid built on the REAL operator of a learned basis.

The question
------------
The fast transfers of the repository assume a **nodal** basis:
``CellwiseTransfer`` prolongs by interpolation at the nodes of the child cell,
which coincides with the L2 projection only in that case (it even explicitly
refuses a modal basis rather than approximating it). A **learned** basis is
neither nodal nor a known modal basis: no fast transfer applies to it, and that
is why the preconditioner of ``advection_diffusion_2d_learned_basis_mg.py``
stays built on a hierarchy in a classical basis, hence on an operator that is
not the one being solved.

This file checks that the other route is practicable:
:class:`~...transfer.modal.CellwiseL2Transfer`, the **local** L2 projection
(block-diagonal, one ``M_K^-1`` per cell), which assumes nothing about the
basis. If it holds, a multigrid can be built on the real operator.

Three checks, in this order
---------------------------
1. **Exactness on a polynomial basis.** When ``V_H`` is included in ``V_h``,
   the projection must reproduce the coarse function to the last digit. This
   is the test that separates "the transfer is correct" from "the transfer
   seems to work", and it is done without multigrid.
2. **Variational property.** ``restrict_dual`` must be the EXACT transpose of
   ``prolong``: this is what guarantees ``A_H = P^T A_h P``, hence that the
   coarse correction is an A-orthogonal projection. It is derived by
   ``scimba.linear_transpose`` and not written by hand, so what is measured
   here is that the derivation does what one believes.
3. **The cycle contracts**, on a LEARNED basis and on a classical basis, by
   measuring the error reduction factor per cycle on ``A e = 0``.

⚠ What this file does NOT do: train. The network is drawn at random and left
as is, which is enough, and even more honest: an untrained basis is an
arbitrary basis, hence the least favourable case for a transfer that must
assume nothing.

⚠ **The transfer matrices depend on the basis**, hence on a learned parameter.
They are built at the point where the basis currently is: one epoch later, the
transfer is outdated and the object must be rebuilt. This is the counterpart,
on the transfer side, of ``MG.relinearise``.

⚠ **And the preconditioner is cut from the gradient.** It is built on
``scimba.lax.stop_gradient`` of the space: a preconditioner is an accelerator,
not a part of the model, and letting the optimiser see through it would amount
to optimising the way of solving rather than what is solved.

Run:  python mg_learned_basis_2levels_1d.py
"""

from __future__ import annotations

import numpy as np

import scimba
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
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

DIM = 1
EPS = 0.05
ORDER = 2
NB_BASIS = ORDER + 1
N_FINE, N_COARSE = 16, 8
N_CYCLES = 12
SEED = 0

_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])
_FLUX = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)


def make_mesh(n_cells: int) -> Mesh:
    """The 1D Cartesian mesh."""
    return Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * ORDER + 2),
        mapping=_MAPPING,
    )


def _taylor(y, i, mesh):
    """The Taylor basis, a stable object (not a lambda per call)."""
    return local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1)


def classical_space(n_cells: int) -> VariablesDG:
    """The polynomial DG space."""
    return VariablesDG(
        basis=AnalyticBasis(
            nb_basis=NB_BASIS,
            out_dim=1,
            mesh=make_mesh(n_cells),
            basis_type="scalar",
            local_basis=_taylor,
        ),
        nb_variables=1,
    )


class BasisNN(MLP):
    """The multiplier before bounding, shared by all cells."""

    def __init__(self, key):
        super().__init__(in_size=DIM, out_size=1, hidden_sizes=[16, 16], key=key)


def _enriched(u, y, i, mesh):
    """``m(x) T_k(x)`` with ``m = exp(2 tanh(N))``."""
    return local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1) * scimba.xp.exp(
        2.0 * scimba.xp.tanh(u[0])
    )


def learned_space(network, n_cells: int) -> VariablesDG:
    """The SAME learned field, placed on a given mesh.

    ⚠ This is what makes a hierarchy possible on a learned basis: ``m(x)`` is a
    field on the DOMAIN, not on a mesh. The two levels therefore carry the same
    network (one set of weights, two discretisations) and nothing needs to be
    "transferred" from the fine network to the coarse one.
    """
    return VariablesDG(
        basis=PatchwiseParametricBasis(
            nb_basis=NB_BASIS,
            out_dim=1,
            mesh=make_mesh(n_cells),
            patchwise_parametric_function=network,
            local_basis=_enriched,
            basis_type="scalar",
            use_local_coords=True,
        ),
        nb_variables=1,
    )


def make_scheme(space: VariablesDG) -> EllipticDGscheme:
    """The DG scheme of one level: advection-diffusion, homogeneous Dirichlet."""
    form = EllipticWeakForm(
        dim=DIM,
        A=lambda x: EPS * scimba.xp.eye(DIM),
        b=lambda x: scimba.xp.array([1.0]),
        c=lambda x: scimba.xp.zeros(()),
        f=lambda x: scimba.xp.ones(()),
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )
    return EllipticDGscheme(model, space, _FLUX)


# ── 1. Is the transfer exact when it has to be? ──────────────────────────────


def check_exactness(coarse: VariablesDG, fine: VariablesDG, transfer, label: str):
    """Prolonging then evaluating must give the SAME function, if ``V_H`` is in ``V_h``.

    Args:
        coarse: The coarse space.
        fine: The fine space.
        transfer: The transfer to check.
        label: The name of the case, for the display.

    Returns:
        The largest gap between the two evaluations.
    """
    key = scimba.random.key(SEED + 1)
    dofs_coarse = scimba.random.normal(key, coarse.dofsl.shape)

    dofs_fine = transfer.prolong(dofs_coarse)

    # ⚠ Away from the interfaces: the DG expansion is DISCONTINUOUS at the
    # faces, and the two levels do not have the same discontinuities there.
    # Comparing there would measure the jump, not the transfer.
    points = scimba.xp.linspace(0.012, 0.988, 401)[:, None]
    read_coarse = scimba.vmap(
        lambda p: VariablesDG._classical_local_evaluate_pure(coarse, dofs_coarse, p)
    )(points)
    read_fine = scimba.vmap(
        lambda p: VariablesDG._classical_local_evaluate_pure(fine, dofs_fine, p)
    )(points)
    gap = float(scimba.xp.max(scimba.xp.abs(read_fine - read_coarse)))
    print(f"  {label:34s} max gap {gap:.2e}")
    return gap


def check_transpose(transfer, coarse: VariablesDG, fine: VariablesDG) -> float:
    """``<P u_H, v_h> == <u_H, R v_h>``: is the dual restriction the transpose?

    Returns:
        The relative gap between the two inner products.
    """
    key = scimba.random.key(SEED + 2)
    k1, k2 = scimba.random.split(key)
    u_coarse = scimba.random.normal(k1, coarse.dofsl.shape)
    v_fine = scimba.random.normal(k2, fine.dofsl.shape)
    left = scimba.xp.vdot(transfer.prolong(u_coarse), v_fine)
    right = scimba.xp.vdot(u_coarse, transfer.restrict_dual(v_fine))
    gap = float(scimba.xp.abs(left - right) / scimba.xp.abs(left))
    print(f"  {'<P u, v> vs <u, R v>':34s} relative gap {gap:.2e}")

    return gap


# ── 3. Does the cycle contract? ──────────────────────────────────────────────


def contraction_rate(space_coarse, space_fine, label: str) -> float:
    """The error reduction factor per cycle, on ``A e = 0``.

    ⚠ ZERO right-hand side and random initial iterate: the solution is then
    exactly zero, so the iterate IS the error and the rate is read without a
    reference. This is the standard way of measuring a cycle, and the only one
    that does not mix up the contraction with the quality of the right-hand
    side.

    Args:
        space_coarse: The space of the coarse level.
        space_fine: The space of the fine level.
        label: The name of the case.

    Returns:
        The asymptotic contraction factor.
    """
    scheme_coarse = make_scheme(space_coarse)
    scheme_fine = make_scheme(space_fine)
    transfer = CellwiseL2Transfer(
        space_coarse, space_fine, structured_children_nd([N_COARSE])
    )
    hierarchy = Hierarchy(
        [level_from_scheme(scheme_coarse), level_from_scheme(scheme_fine)],
        [transfer],
    )
    mg = MG(hierarchy, BlockJacobiSmoother(omega=0.8), nu_pre=2, nu_post=2)

    key = scimba.random.key(SEED + 3)
    error = scimba.random.normal(key, (hierarchy.finest.n_dofs,))
    zero = scimba.xp.zeros_like(error)
    norms = [float(scimba.xp.linalg.norm(error))]

    for _ in range(N_CYCLES):
        error = mg.cycle(error, zero)
        norms.append(float(scimba.xp.linalg.norm(error)))

    rates = [norms[k + 1] / norms[k] for k in range(len(norms) - 1) if norms[k] > 0]
    asymptotic = float(np.exp(np.mean(np.log(np.asarray(rates[-5:])))))
    print(
        f"  {label:34s} rate {asymptotic:.3f}   "
        f"({norms[0]:.1e} -> {norms[-1]:.1e} in {N_CYCLES} cycles)"
    )
    return asymptotic


def main() -> None:
    """The three checks, on a classical basis then on a learned basis."""
    children = structured_children_nd([N_COARSE])
    key = scimba.random.key(SEED)

    network = BasisNN(key)

    coarse_classical = classical_space(N_COARSE)
    fine_classical = classical_space(N_FINE)
    # ⚠ The preconditioner is built on a COPY CUT FROM THE GRADIENT: a cycle
    # is an accelerator, not a part of the model. Without it, the optimiser
    # would see through the transfer and the smoother, and would optimise the
    # way of solving instead of what is solved.
    frozen_network = scimba.lax.stop_gradient(network)
    coarse_learned = learned_space(frozen_network, N_COARSE)
    fine_learned = learned_space(frozen_network, N_FINE)

    print("1. Exactness of the transfer (V_H included in V_h?)")
    transfer_classical = CellwiseL2Transfer(coarse_classical, fine_classical, children)
    gap_classical = check_exactness(
        coarse_classical, fine_classical, transfer_classical, "polynomial basis"
    )
    transfer_learned = CellwiseL2Transfer(coarse_learned, fine_learned, children)
    gap_learned = check_exactness(
        coarse_learned, fine_learned, transfer_learned, "learned basis"
    )

    print("\n2. Variational property (restrict_dual = transpose(prolong))")
    check_transpose(transfer_classical, coarse_classical, fine_classical)
    check_transpose(transfer_learned, coarse_learned, fine_learned)

    print(f"\n3. Contraction of a V(2,2) cycle, {N_COARSE} -> {N_FINE} cells")
    rate_classical = contraction_rate(
        coarse_classical, fine_classical, "polynomial basis"
    )
    rate_learned = contraction_rate(coarse_learned, fine_learned, "learned basis")

    print("\n" + "=" * 64)
    verdict = "YES" if max(rate_classical, rate_learned) < 1.0 else "NO"
    print(f"an MG on the real operator of a learned basis: {verdict}")
    print(
        f"  polynomial exactness {gap_classical:.1e} "
        f"(the learned basis does not expect it: {gap_learned:.1e})"
    )
    print(
        f"  contraction: {rate_classical:.3f} for polynomial, "
        f"{rate_learned:.3f} for learned"
    )


if __name__ == "__main__":
    main()
