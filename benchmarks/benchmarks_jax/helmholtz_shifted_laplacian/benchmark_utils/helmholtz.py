"""Complex shifted-Laplacian (CSL) preconditioning for Helmholtz, two media.

Oosterlee, Vuik, Mulder & Plessix, *Shifted-Laplacian Preconditioners for
Heterogeneous Helmholtz Problems*:

    Delta u + k(x)^2 u = f     in (0,1)^2, u = (u_Re, u_Im)
    d_n u - i k u = 0          on every side (first-order absorbing)

Q1 on the unit square, a regularised point source (Gaussian, sigma 0.02).
The media:

* ``homogeneous``: their Section 4.1, ``k = 100``, the source at
  ``(0.5, 1/32)``, 160 x 160 cells -- pollution-free, ``h ~ k^-1.5``
  calibrated on the verified ``k = 40, h = 1/40`` (51 842 DOFs);
* ``heterogeneous``: ``k = 20`` in the background, ``40`` in a circle of
  radius 0.12 at the centre, between the source and the far side, 64 x 64.

The solvers: BiCGSTAB alone, or preconditioned by ONE multigrid V-cycle on
``M = -Delta - (k^2 + i eps)`` (``shifted_laplacian_solver``), with ``eps =
eps_coeff * k(x)`` pointwise. With ``n_sources > 1`` the sources are solved
at once under ``scimba.vmap``, the preconditioner (and its coarse LU) built once
and shared: the V-cycle is a back-substitution, memory-bound, and a batch
reads the factors once.

Measured in the former examples (CPU):

=====================  ===========================  ==========================
row                    homogeneous, k = 100, 160^2  heterogeneous 20/40, 64^2
=====================  ===========================  ==========================
BiCGSTAB alone         no convergence               diverges (residual 30.6)
CSL + MG, eps = 2k     35-37 iter., ~6 s            10 iter., 2.7e-9
CSL + MG, 4 sources    6.7 s against 5.9 s for one  --
=====================  ===========================  ==========================

The heterogeneous solution agreed with a dense direct solve to 1.4e-9, the
batched ones with the single solves to 5e-9. What was learned there:

* the shift must be ADDITIVE and O(k), ``eps = 2k``: the paper's
  multiplicative ``beta k^2`` converges at k = 40 (beta = 0.1, 28 iterations)
  and stalls at residual 0.48 at k = 100 whatever the budget -- the
  preconditioned spectrum turns from a cluster into a loop around the origin
  (dense spectrum probing). With ``eps = +2k`` the
  cluster is Re in [0.71, 1.00], Im within 0.15; the opposite sign converges
  too but in 59 iterations instead of 36;
* it generalises POINTWISE to a heterogeneous medium, ``eps(x) = 2 k(x)``,
  with no new tuning;
* TWO levels: at k = 100 a third level (``kh = 2.5``) amplifies by 3 per
  cycle; the whole cost is the dense LU of the coarse level (9 s, 1.4 GB,
  100 ms per back-substitution).

Former examples: ``fem/solve/classical_approach/
compare_helmholtz_shifted_laplacian_precond{,_heterogeneous,_batched_sources}.py``.
"""

from __future__ import annotations

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import (
    LinearKrylov,
    shifted_laplacian_solver,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Sommerfeld
from scimba_jax.utils.scimba_pytree import ScimbaPytree

SIGMA_SOURCE = 0.02
TOL = 1e-8
INCLUSION_CENTRE = (0.5, 0.5)
INCLUSION_RADIUS = 0.12
# The paper's pulse first, then three more for the batched rows.
CENTRES = ((0.5, 1.0 / 32.0), (0.2, 0.5), (0.8, 0.6), (0.5, 0.9))
SIDES = ("west", "east", "south", "north")


# ── Pytrees and module-level functions, never lambdas ────────────────────────
# A basis, a mapping and a coefficient sit in the scheme's aux_data or leaves;
# a lambda rebuilt per scheme is a new treedef and recompiles the solve
# (measured 1.3 s per scheme in the former examples).


def identity(x):
    """The identity mapping of the unit square."""
    return x


class PointSource(ScimbaPytree):
    """``[f_Re, f_Im] = [delta_sigma(x - x0), 0]``; ``x0`` a leaf, so batchable."""

    def __init__(self, x0):
        self.x0 = scimba.xp.asarray(x0)

    def __call__(self, x):
        """The source at ``x``."""
        bump = scimba.xp.exp(
            -scimba.xp.sum((x - self.x0) ** 2) / (2.0 * SIGMA_SOURCE**2)
        )
        return scimba.xp.array([bump / (2.0 * scimba.xp.pi * SIGMA_SOURCE**2), 0.0])


class Inclusion(ScimbaPytree):
    """``scale * k(x)^power``, ``k`` = ``k_inclusion`` inside the circle, ``k_bg`` out.

    ``power`` 2 is ``kappa = k^2``, ``power`` 1 with ``scale = eps_coeff`` is
    the shift. The wavenumbers are leaves; the power is written as products.
    """

    def __init__(self, k_bg, k_inclusion, power=2, scale=1.0):
        self.k_bg = scimba.xp.asarray(k_bg, dtype=float)
        self.k_inclusion = scimba.xp.asarray(k_inclusion, dtype=float)
        self.scale = scimba.xp.asarray(scale, dtype=float)
        self.power = int(power)

    def __call__(self, x):
        """The coefficient at ``x``."""
        centre = scimba.xp.asarray(INCLUSION_CENTRE)
        inside = scimba.xp.sum((x - centre) * (x - centre)) < INCLUSION_RADIUS**2
        k = scimba.xp.where(inside, self.k_inclusion, self.k_bg)
        return self.scale * (k * k if self.power == 2 else k)


def make_variables(n):
    """Q1 ``(u_Re, u_Im)`` on ``n`` x ``n`` cells of the unit square."""
    mesh = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[InvertibleFunction(identity, identity)]),
    )
    return lagrange_space(mesh, 1, 2, basis_type="vec", by_logical=False)


# ── The two media ────────────────────────────────────────────────────────────


def medium(case, k, k_inclusion, eps_coeff):
    """``(kappa, eps, k_boundary)``: floats (homogeneous) or pytrees of ``x``."""
    if case == "homogeneous":
        return k * k, eps_coeff * k, k
    return (
        Inclusion(k, k_inclusion, power=2),
        Inclusion(k, k_inclusion, power=1, scale=eps_coeff),
        k,  # the boundary sits in the background
    )


class Problem:
    """The factory ``shifted_laplacian_solver`` wants, plus the fine variables.

    The fine variables are built ONCE: their construction is numpy
    bookkeeping a ``vmap`` tracer cannot go through, so the batched solve
    rebuilds the model only.
    """

    def __init__(self, case, n_cells, k, k_inclusion, eps_coeff):
        self.n_cells = n_cells
        self.kappa, self.eps, self.k_boundary = medium(case, k, k_inclusion, eps_coeff)
        self.variables = make_variables(n_cells)

    def model(self, source, shift=0.0):
        """The Helmholtz model, absorbing on every side, shifted by ``shift``."""
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form(
            "main",
            HelmholtzWeakForm(dim=2, kappa=self.kappa, f=source, kappa_im=shift),
        )
        for side in SIDES:
            model.add_boundary_condition(side, Sommerfeld(self.k_boundary))
        return model

    def factory(self, n_cells, shift=0.0):
        """For the preconditioner: the shifted operator does not read the source."""
        n = n_cells[0] if isinstance(n_cells, tuple) else n_cells
        variables = self.variables if n == self.n_cells else make_variables(n)
        return EllipticFEscheme(self.model(PointSource(CENTRES[0]), shift), variables)

    def scheme(self, x0):
        """The real problem for a source at ``x0``, on the fine variables."""
        return EllipticFEscheme(self.model(PointSource(x0)), self.variables)


# ── One row ──────────────────────────────────────────────────────────────────


def run_row(case, n_cells, k, k_inclusion, max_iter, preconditioned, **csl):
    """Solve and report what the objective reads.

    Args:
        case: ``"homogeneous"`` or ``"heterogeneous"``.
        n_cells: Cells per direction.
        k: Wavenumber (the background one when heterogeneous).
        k_inclusion: Wavenumber inside the inclusion (heterogeneous only).
        max_iter: Cap on the BiCGSTAB iterations.
        preconditioned: CSL + multigrid, or BiCGSTAB alone.
        **csl: ``eps_coeff``, ``n_levels``, ``omega``, ``n_sources``.

    Returns:
        The worst residual and iteration count over the sources, whether all
        converged, the DOFs and the number of sources.
    """
    eps_coeff = csl.get("eps_coeff", 2.0)
    n_sources = csl.get("n_sources", 1)
    problem = Problem(case, n_cells, k, k_inclusion, eps_coeff)
    if preconditioned:
        solver = shifted_laplacian_solver(
            problem.factory,
            (n_cells, n_cells),
            shift=problem.eps,
            tol=TOL,
            max_iter=max_iter,
            n_levels=csl.get("n_levels", 2),
            omega=csl.get("omega", 0.5),
        )
    else:
        solver = LinearKrylov(tol=TOL, cg_solver="bicgstab", max_iter_linear=max_iter)

    def solve_one(x0):
        return EllipticFEscheme.solve_pure(problem.scheme(x0), solver=solver)

    centres = scimba.xp.asarray(CENTRES[:n_sources])
    if n_sources == 1:
        dofs, report = solve_one(centres[0])
    else:
        dofs, report = scimba.vmap(solve_one)(centres)
    scimba.block_until_ready(dofs)
    return dict(
        residual=float(scimba.xp.max(report.residual)),
        n_linear=int(scimba.xp.max(report.n_linear)),
        converged=bool(scimba.xp.all(report.converged)),
        n_dofs=int(scimba.xp.size(problem.variables.dofsl)),
        n_sources=n_sources,
    )
