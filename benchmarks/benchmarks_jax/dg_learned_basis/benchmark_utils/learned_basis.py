"""A learned DG basis against the classical one at the same number of DOFs.

The DG solve sits inside the approximation space
(``DGEllipticApproximationSpace``): the optimiser never touches the DOFs --
those are what the solve returns -- and adjusts the BASIS the solve uses. The
local basis is a polynomial basis multiplied by a network, so the DOF count and
the sparsity are the classical ones and only the space changes:

    phi_k(x) = P_k(x) * m(N(x)).

The loss is the strong PDE residual of the DG solution (``Projector``, ENG by
default); the exact solution appears only in the errors.

The five rows
-------------
Each row is one former example, its constants kept to the digit
(``Dataset`` = the problem, ``Solver`` = how the basis is learned; the other
pairs are skipped):

==========================  =================  ========  ======  ===========
problem                     basis              P_k       cells   network
==========================  =================  ========  ======  ===========
``laplacian_1d_sin2pix``    patchwise          Taylor 4  10      [12, 12]
``laplacian_1d_sinpix``     cellwise           Taylor 1  5       [8, 8] x 5
``laplacian_1d_sinpix``     patchwise_mapping  Taylor 1  5       [24, 24]
``convection_dominated_1d`` patchwise          Lagr. 4   20      [12, 12]
``disk_2d``                 cellwise           Lagr. Q2  10      [4, 4] x 10
==========================  =================  ========  ======  ===========

* ``laplacian_1d_sin2pix``: ``-u'' = 4 pi^2 sin(2 pi x)``, ``u = sin(2 pi x)``;
  ``m = 2 + 0.1 N``, SIPG ``sigma = (p + 1)(p + d)/d = 25``, 6000 points, 80
  epochs, seed 1. The kept example ``dgelliptic_learned_basis.py`` is this row.
  (Its former docstring said ``sin(4 pi x)``; the code solved ``sin(2 pi x)``.)
* ``laplacian_1d_sinpix``: ``-u'' = sin(pi x)``, ``u = sin(pi x) / pi^2``;
  ``m = N``, ``sigma = p (p + 1) = 2``, ``h = 1/5``, 500 points, seed 42.
  ``cellwise``: one network per cell, 50 epochs. ``patchwise_mapping``: one
  shared network AND a learned mesh mapping ``x + 0.3 x (1 - x) cos(M(x))``
  (``M`` a [12, 12] MLP, inverted by five fixed-point steps), 100 epochs.
* ``convection_dominated_1d``: ``u' - u''/Pe = r``, ``(r, Pe) = (1.5, 90)``,
  test case mu(2) of the reference paper, ``u = r (x - (e^{Pe x} - 1) /
  (e^{Pe} - 1))``; ``m = 2 + 0.1 N``, ``sigma = 25``, 6000 points, 500 epochs,
  seed 1, the ``GeneralElliptic`` residual.
* ``disk_2d``: ``-Delta u = f`` on the disk of radius 2, ``u = (1 - r^2/4)
  exp(x + y/2)`` (the ``geometries_2d`` benchmark's disk), 10 curved quads out
  of GMSH (geometry degree 2), ``m = exp(2 tanh(N))``, ``sigma = 10 p (p + 1)``
  on the local ``h``, 1000 points in the disk of radius ``0.98 R``, 150 epochs
  of ENG with ``matrix_regularization = 1e-5``, seed 0, the interior residual
  only (``bc="strong"``), one ``LinearSolve`` per loss. Its error is measured
  on 2000 random points inside ``0.98 R``, not by quadrature (see below).

Metrics: ``l2`` (the tracked value) is the relative L2 error of the trained
scheme; ``l2_classical`` the same scheme with the plain polynomial basis on the
same mesh (equal DOFs); ``gain = l2_classical / l2``; ``l2_classical_fine`` the
classical scheme the former 1D examples compared against (50 cells, 250 DOFs;
``nan`` where there was none); ``n_theta`` the size of the optimiser's
parameter vector and ``n_declared`` the weights of the declared networks --
the project's acceptance criterion is ``n_theta == n_declared``; the training
time (compilation included) and the best loss.

⚠ Every error is taken after the SAME solve the loss sees
------------------------------------------------------------
The space solves with the assembled Jacobian and a direct solve; every scheme
here -- trained, classical, fine reference -- is re-solved that way. The former
1D examples re-solved their final schemes matrix-free (CG, one Newton step,
``tol=1e-6``). Measured 2026-09-25 on the ``laplacian_1d_sin2pix`` row:

==========================  ================  ============
relative L2 error           CG, ``tol=1e-6``  direct solve
==========================  ================  ============
classical, 10 cells         4.38e-05          7.54e-07
learned, initial            5.50e-05          7.53e-07
learned, trained            9.36e-04          9.31e-10
==========================  ================  ============

The CG column shows a trained basis twenty times WORSE than the classical one
after its loss fell from 8.9e-04 to 3.8e-10. Those are Krylov errors, not
discretisation errors: the trained basis is worse conditioned and CG stalls on
it (still 1.6e-05 at ``tol=1e-12`` and 20 Newton steps). The direct solve gives
the DOFs the space itself returns, to the digit.

What the former examples recorded
---------------------------------
``dgelliptic_learnable_basis_disk_2d.py`` ran the disk two ways (the 10-cell
unstructured mesh, and a 5-patch block-structured O-grid, 2x2 + four one-cell
petals, 72 DOFs, geometry degree 4) with two optimisers, 150 epochs, the
classical Q2 on the SAME mesh:

=====================  ====  =====  =========  =======  =====
case                   dofs  optim  classical  learned  gain
=====================  ====  =====  =========  =======  =====
unstructured, 10 cells   90  ENG    6.43e-02   5.13e-03 12.5x
unstructured, 10 cells   90  Adam   6.43e-02   1.42e-02  4.5x
block, 2x2 + 4 petals    72  ENG    5.71e-02   5.46e-03 10.5x
block, 2x2 + 4 petals    72  Adam   5.71e-02   4.55e-03 12.6x
=====================  ====  =====  =========  =======  =====

The row kept here is the first one, unstructured + ENG: the project's default
optimiser, and the mesh every lesson below was measured on. Its lessons, each
of which gave a WRONG ANSWER rather than an error:

* ``exact_hessian=True`` on the unstructured mesh: the strong residual takes a
  second derivative through the local expansion of the inverse cell map;
  without its quadratic term the Hessian is short by the cell's curvature
  (2.2 relative error against a finite difference, 2e-06 with it).
* the multiplier must be positive (a vanishing one makes the local system
  singular), equal to one at initialisation (``tanh(0) = 0``: training starts
  from the classical scheme) and WIDE: ``1 + tanh(N)/2`` spans a factor of 3
  where the exact solution needs 4.5 across one cell -- 1.8e-02 and a loss
  ending ``nan``, against 6.2e-03 with ``exp(2 tanh(N))`` (a factor of 55).
* the ENG damping is the difference between a run and a ``nan``: a
  multiplier scaled by a constant leaves ``m_i Q2`` unchanged, so the gauge is
  a near null space of the Gram matrix. 1e-08 goes ``nan`` within a few epochs
  on both meshes, 1e-06 carries the unstructured one and breaks the block one,
  1e-05 carries both.
* the loss is the interior residual alone, sampled inside ``0.98 R``: the
  discrete circle is made of arcs lying INSIDE the true one, a point beyond
  them belongs to no cell and is extrapolated. With ``bc="weak"`` on the true
  circle: loss 8.8 -> 2.7e-02 and error 1.4e-01, worse than classical, against
  7.1 -> 3.8e-04 and 5.1e-03 with ``bc="strong"``.
* the error is measured inside the discrete circle for the same reason.
* degree-2 arcs suit the unstructured disk (edges of 36-45 degrees, 3e-04 of
  the radius); the block disk's one-cell petals need degree 4 (degree 2
  stalls the classical scheme at 4.2e-02 whatever the refinement). Degree 4 on
  the unstructured mesh BREAKS every learned run (ENG ``nan`` by epoch 3-9, or
  an error of 6e-01 with a falling loss) while the classical solve is sound --
  left standing, unexplained.
* ``space.ndof`` counts every array leaf of the variables, node coordinates
  included (770 for 90 unknowns); ``ndof_linear`` is the DOF count.
* the loss was still falling tenfold between epochs 50 and 150 (ENG, 3.2 ->
  1.6e-03), the error with it (4.5e-02 at 30 epochs, 6.2e-03 at 150).

``dgelliptic_patchwise_basis_convection_dominated.py`` and
``dgelliptic_patchwise_basis_dar.py`` recorded why their classical solves were
not matrix-free defaults: the system is non-symmetric (``b.grad u``) and the
default Krylov is CG. At Pe = 90 it stalled at 2.8e+01 with ``max_iter=1,
tol=1e-6`` and DIVERGED (8.7e+29) with the defaults; GMRES solved. On the DAR
case (Q4, 50 cells) CG gave 5.6e-02 with ``max_iter=1`` and 5.3e-11 with the
defaults (restarts). Here every solve is the direct one, which the asymmetry
does not affect.

Dropped with the scope of this benchmark (no recorded numbers): the DAR case
(``A = 1 + x``, ``b = 2``, ``c = 1``, ``u = sin(2 pi x)``, Lagrange 4, 10 cells,
[12, 12], 6000 points, 80 epochs); the 2D square (``u = sin(2 pi x) sin(2 pi
y)``, 4x4 cells of Taylor Q3, [10, 10], ``sigma = 2 p (p + 1)``, 5000 points,
50 epochs; classical 22x22); and the matrix-free space of the first row
(``sigma = p (p + 1)``, block-Jacobi preconditioned Krylov, ``tol=1e-10``): a
solver choice, not a different learning.

Former examples: ``dg/learnable_approach/dgelliptic_patchwise_basis.py`` (kept,
as ``dgelliptic_learned_basis.py``), ``dgelliptic_patchwise_basis_2d.py``,
``dgelliptic_patchwise_basis_convection_dominated.py``,
``dgelliptic_patchwise_basis_dar.py``,
``dgelliptic_patchwise_basis_matrix_free.py``,
``dgelliptic_cellwise_basis.py``,
``dgelliptic_patchwise_basis_with_mapping.py``,
``dgelliptic_learnable_basis_disk_2d.py``.
"""

from __future__ import annotations

import functools
import time

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    AnalyticBasis,
    CellwiseParametricBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearSolve
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import macro_mesh_from_curve
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletDG
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

PROBLEMS = (
    "laplacian_1d_sin2pix",
    "laplacian_1d_sinpix",
    "convection_dominated_1d",
    "disk_2d",
)
BASES = ("patchwise", "cellwise", "patchwise_mapping")
NAN = float("nan")


# ── Problems: module-level callables, one object each (a stable compile key) ──


def identity(x):
    """The identity mapping."""
    return x


def zero_datum(x):
    """Homogeneous Dirichlet datum."""
    return scimba.xp.zeros(1)


def sine_2pi_source(x):
    """``f = -u''`` for ``u = sin(2 pi x)``."""
    return (4 * scimba.xp.pi**2.0) * scimba.xp.sin(2.0 * scimba.xp.pi * x[0:1])


def sine_2pi(x):
    """``u = sin(2 pi x)``."""
    return scimba.xp.sin(2.0 * scimba.xp.pi * x[0:1])


def sine_pi_source(x):
    """``f = sin(pi x)``, the residual's ``(1,)`` form."""
    return scimba.xp.sin(scimba.xp.pi * x[0:1])


def sine_pi_source_scalar(x):
    """``f = sin(pi x)``, the weak form's scalar form."""
    return scimba.xp.sin(scimba.xp.pi * x[0])


def sine_pi_solution(x):
    """``u = sin(pi x) / pi^2``."""
    return scimba.xp.sin(scimba.xp.pi * x[0]) / scimba.xp.pi**2


R_VAL = 1.5  # constant source of the convection-dominated case
PE_VAL = 90.0  # its Peclet number


def layer_source(x):
    """``f = r``."""
    return scimba.xp.full_like(x[0:1], R_VAL)


def boundary_layer(x):
    """``u = r (x - (exp(Pe x) - 1) / (exp(Pe) - 1))``: a layer at ``x = 1``."""
    return R_VAL * (
        x[0:1] - (scimba.xp.exp(PE_VAL * x[0:1]) - 1.0) / (scimba.xp.exp(PE_VAL) - 1.0)
    )


def layer_diffusion(x):
    """``A = (1 / Pe) I``."""
    return (1.0 / PE_VAL) * scimba.xp.eye(1)


def layer_diffusion_residual(x, dofsl):
    """``A`` as the ``x_dofsl`` residual calls it."""
    return layer_diffusion(x)


def unit_advection(x):
    """``b = 1``."""
    return scimba.xp.array([1.0])


def no_reaction(x):
    """``c = 0``."""
    return scimba.xp.array([0.0])


DISK_RADIUS = 2.0


def disk_solution(x):
    """``(1 - r^2/4) exp(x + y/2)``: zero on the circle of radius 2."""
    return scimba.xp.array(
        [
            (1.0 - (x[0] ** 2 + x[1] ** 2) / DISK_RADIUS**2)
            * scimba.xp.exp(x[0] + 0.5 * x[1])
        ]
    )


def disk_source(x):
    """``-Delta u``, by autodiff."""
    return -scimba.xp.trace(
        scimba.jacfwd(scimba.jacfwd(disk_solution))(x), axis1=1, axis2=2
    )


def disk_circle(t):
    """The circle of radius 2, parametrised on ``[0, 1)``."""
    return (
        DISK_RADIUS * np.cos(2 * np.pi * t),
        DISK_RADIUS * np.sin(2 * np.pi * t),
    )


# ── Bases: a polynomial basis times a multiplier of the network output ──────


def shifted_multiplier(u):
    """``2 + 0.1 N``: the patchwise rows."""
    return 2.0 + 0.1 * u[0]


def plain_multiplier(u):
    """``N`` itself: the cellwise and mapping rows."""
    return u[0]


def bounded_multiplier(u):
    """``exp(2 tanh(N))``: positive, one at ``N = 0``, a factor 55 wide (disk)."""
    return scimba.xp.exp(2.0 * scimba.xp.tanh(u[0]))


def _polynomial(y, i, mesh, family, order):
    local = local_taylor_basis if family == "taylor" else local_lagrange_basis
    return local(y, i, mesh, order=order, out_dim=1)


def _enriched(u, y, i, mesh, family, order, multiplier):
    return _polynomial(y, i, mesh, family, order) * multiplier(u)


def _polynomial_by_logical(y, i, mesh, order):
    return local_lagrange_basis_by_logical(y, i, mesh, order=order, out_dim=1)


def _enriched_by_logical(u, y, i, mesh, order, multiplier):
    return _polynomial_by_logical(y, i, mesh, order) * multiplier(u)


@functools.lru_cache(maxsize=None)
def polynomial_basis(family, order):
    """The classical local basis, one object per ``(family, order)``."""
    return functools.partial(_polynomial, family=family, order=order)


@functools.lru_cache(maxsize=None)
def enriched_basis(family, order, multiplier):
    """The enriched local basis, one object per ``(family, order, multiplier)``."""
    return functools.partial(
        _enriched, family=family, order=order, multiplier=multiplier
    )


@functools.lru_cache(maxsize=None)
def enriched_basis_by_logical(order, multiplier):
    """The enriched Lagrange basis read in the unit cell."""
    return functools.partial(_enriched_by_logical, order=order, multiplier=multiplier)


def network(dim, hidden, key):
    """The multiplier's network ``N``, before the multiplier is applied."""
    return MLP(in_size=dim, out_size=1, hidden_sizes=hidden, key=key)


MAPPING_ALPHA = 0.3


class MappingNN(InvertibleNet):
    """A learned mesh mapping of ``(0, 1)`` that keeps both ends fixed.

    ``x + 0.3 x (1 - x) cos(M(x))``, inverted by five fixed-point steps.
    """

    mlp: MLP

    def __init__(self, key, hidden_sizes=(12, 12)):
        super().__init__(size=1, conditional_size=0, layers_list=[])
        self.mlp = MLP(in_size=1, out_size=1, hidden_sizes=list(hidden_sizes), key=key)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Forward map."""
        x = scimba.xp.atleast_1d(x)
        return x + MAPPING_ALPHA * x * (1.0 - x) * scimba.xp.cos(self.mlp(x))

    def backward(self, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Inverse map, by five fixed-point steps."""
        y = scimba.xp.atleast_1d(y)

        def fixed_point_step(x_k, _):
            return y - MAPPING_ALPHA * x_k * (1.0 - x_k) * scimba.xp.cos(
                self.mlp(x_k)
            ), None

        x_final, _ = scimba.lax.scan(fixed_point_step, y, None, length=5)
        return x_final


def n_weights(tree):
    """Number of floating-point weights of a pytree."""
    return int(
        sum(
            scimba.xp.size(leaf)
            for leaf in scimba.tree_util.tree_leaves(tree)
            if scimba.xp.issubdtype(scimba.xp.asarray(leaf).dtype, scimba.xp.inexact)
        )
    )


# ── 1D machinery ───────────────────────────────────────────────────────────


def mesh_1d(n_cells, quad_order, mapping=None):
    """``n_cells`` cells on ``(0, 1)``, identity mapping unless one is given."""
    if mapping is None:
        mapping = InvertibleFunction(identity, identity)
    return Mesh(
        dim=1,
        n_cells=(n_cells,),
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=Mapping(mappings=[mapping]),
    )


def classical_scheme(weak_model, mesh, family, order, flux):
    """The scheme with the plain polynomial basis."""
    basis = AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=polynomial_basis(family, order),
        basis_type="scalar",
    )
    return EllipticDGscheme(weak_model, VariablesDG(basis=basis, nb_variables=1), flux)


def solved_error(scheme, u_exact, newton_kwargs):
    """Relative L2 error after the space's own solve (assembled, direct)."""
    solved = EllipticDGscheme.solve(scheme, matrix_free=False, **newton_kwargs)
    return float(l2_error(solved, u_exact, relative=True))


def train_1d(scheme, model, domain, key, n_colloc, n_epochs, newton_kwargs):
    """Wrap the scheme in its space and train it as the former 1D examples did."""
    space = DGEllipticApproximationSpace(
        dims={"x": 1, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        newton_kwargs=newton_kwargs,
    )
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    # The former examples drew one sample to print the initial loss before
    # training; drawn here too, so the training sees their PRNG stream.
    key, _ = sampler.sample(key, n_colloc)
    projector = Projector(model, space, sampler)
    n_theta = int(projector.optimizer.n_theta)
    started = time.perf_counter()
    key, projector = projector.project(key, space, n_epochs, n_colloc)
    scimba.block_until_ready(scimba.tree_util.tree_leaves(projector.best_loss))
    seconds = time.perf_counter() - started
    return projector, n_theta, seconds


def _row(l2, l2_classical, l2_fine, n_dofs, n_theta, declared, seconds, projector):
    return dict(
        l2=l2,
        l2_classical=l2_classical,
        gain=l2_classical / l2,
        l2_classical_fine=l2_fine,
        n_dofs=int(n_dofs),
        n_theta=n_theta,
        n_declared=declared,
        train_time=seconds,
        final_loss=float(projector.best_loss["total"]),
    )


def _patchwise_1d(
    weak_model, residual_model, u_exact, family, n_cells, n_epochs, fine_flux_h
):
    """The two patchwise rows: 10 or 20 cells of degree 4, ``m = 2 + 0.1 N``."""
    dim, order, quad_order, n_colloc = 1, 4, 5, 6000
    sigma = (order + 1) * (order + dim) / dim
    newton_kwargs = {"max_iter": 1, "tol": 1e-6}
    mesh = mesh_1d(n_cells, quad_order)
    flux = SIPGFlux(sigma=sigma, h=mesh.h)

    key = scimba.random.key(1)
    key, subkey = scimba.random.split(key)

    net = network(1, [12, 12], subkey)
    basis = PatchwiseParametricBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        patchwise_parametric_function=net,
        local_basis=enriched_basis(family, order, shifted_multiplier),
        basis_type="scalar",
    )
    scheme = EllipticDGscheme(
        weak_model, VariablesDG(basis=basis, nb_variables=1), flux
    )
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    projector, n_theta, seconds = train_1d(
        scheme, residual_model(domain), domain, key, n_colloc, n_epochs, newton_kwargs
    )

    fine_mesh = mesh_1d(50, quad_order)
    fine = classical_scheme(
        weak_model, fine_mesh, family, order, SIPGFlux(sigma=sigma, h=fine_flux_h)
    )
    return _row(
        solved_error(projector.space.assemblers[0], u_exact, newton_kwargs),
        solved_error(
            classical_scheme(weak_model, mesh, family, order, flux),
            u_exact,
            newton_kwargs,
        ),
        solved_error(fine, u_exact, newton_kwargs),
        n_cells * (order + 1),
        n_theta,
        n_weights(net),
        seconds,
        projector,
    )


def laplacian_patchwise(n_epochs=None):
    """``-u'' = f``, ``u = sin(2 pi x)``, Taylor 4 on 10 cells, 80 epochs."""
    weak_model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=1, f=sine_2pi_source), dirichlet=zero_datum
    )

    def residual(domain):
        return LaplacianDirichletDG(
            main_domain=domain, f_rhs=sine_2pi_source, bc="weak"
        )

    return _patchwise_1d(
        weak_model, residual, sine_2pi, "taylor", 10, n_epochs or 80, 1 / 50
    )


def convection_patchwise(n_epochs=None):
    """``u' - u''/90 = 1.5``, Lagrange 4 on 20 cells, 500 epochs."""
    weak_model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=1, A=layer_diffusion, b=unit_advection, c=no_reaction, f=layer_source
        ),
        dirichlet=zero_datum,
    )

    def residual(domain):
        return GeneralElliptic(
            main_domain=domain,
            model_type="x_dofsl",
            f_rhs=layer_source,
            A=layer_diffusion_residual,
            b=unit_advection,
            c=no_reaction,
            bc="weak",
            alpha=0.0,
            beta=1.0,
        )

    # The fine reference's h was ``mesh_ref.h``, i.e. 1/50.
    return _patchwise_1d(
        weak_model, residual, boundary_layer, "lagrange", 20, n_epochs or 500, 1 / 50
    )


def _sine_pi_1d(basis_of, n_epochs):
    """The two ``u = sin(pi x) / pi^2`` rows: Taylor 1 on 5 cells, seed 42."""
    order, quad_order, n_cells, n_colloc = 1, 3, 5, 500
    newton_kwargs = {"max_iter": 3, "tol": 1e-12}
    flux = SIPGFlux(sigma=order * (order + 1), h=1 / n_cells)
    weak_model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=1, f=sine_pi_source_scalar), dirichlet=zero_datum
    )
    key = scimba.random.key(42)
    key, subkey = scimba.random.split(key)

    basis, trained = basis_of(subkey, order, quad_order, n_cells)
    scheme = EllipticDGscheme(
        weak_model, VariablesDG(basis=basis, nb_variables=1), flux
    )
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    model = LaplacianDirichletDG(main_domain=domain, f_rhs=sine_pi_source, bc="weak")
    projector, n_theta, seconds = train_1d(
        scheme, model, domain, key, n_colloc, n_epochs, newton_kwargs
    )
    classical = classical_scheme(
        weak_model, mesh_1d(n_cells, quad_order), "taylor", order, flux
    )
    return _row(
        solved_error(projector.space.assemblers[0], sine_pi_solution, newton_kwargs),
        solved_error(classical, sine_pi_solution, newton_kwargs),
        NAN,
        n_cells * (order + 1),
        n_theta,
        n_weights(trained),
        seconds,
        projector,
    )


def _cellwise_basis(key, order, quad_order, n_cells):
    """One [8, 8] network per cell, built in one vmapped call; ``m = N``."""
    nets = scimba.vmap(functools.partial(network, 1, [8, 8]))(
        scimba.random.split(key, n_cells)
    )
    basis = CellwiseParametricBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh_1d(n_cells, quad_order),
        local_basis=enriched_basis("taylor", order, plain_multiplier),
        cellwise_parametric_functions=nets,
        basis_type="scalar",
    )
    return basis, nets


def _patchwise_mapping_basis(key, order, quad_order, n_cells):
    """One shared [24, 24] network and a learned mapping; ``m = N``."""
    k1, k2 = scimba.random.split(key, 2)
    mapping = MappingNN(key=k1)
    net = network(1, [24, 24], k2)
    basis = PatchwiseParametricBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh_1d(n_cells, quad_order, mapping=mapping),
        patchwise_parametric_function=net,
        local_basis=enriched_basis("taylor", order, plain_multiplier),
        basis_type="scalar",
    )
    return basis, (net, mapping)


def laplacian_cellwise(n_epochs=None):
    """``u = sin(pi x) / pi^2``, one network per cell, 50 epochs."""
    return _sine_pi_1d(_cellwise_basis, n_epochs or 50)


def laplacian_patchwise_mapping(n_epochs=None):
    """``u = sin(pi x) / pi^2``, shared network + learned mapping, 100 epochs."""
    return _sine_pi_1d(_patchwise_mapping_basis, n_epochs or 100)


# ── The disk ──────────────────────────────────────────────────────────────────

DISK_ORDER = 2
DISK_QUAD = UnitSquareTensorized(dim=2, order=4)
DISK_FLUX = SIPGFlux(sigma=10.0 * DISK_ORDER * (DISK_ORDER + 1), h=None)
DISK_SAMPLING_RADIUS = 0.98 * DISK_RADIUS


def _disk_model():
    """The Laplacian with a Dirichlet condition on the circle."""
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=disk_source))
    model.add_boundary_condition("boundary", Dirichlet(zero_datum))
    return model


def _disk_space(basis):
    """The space: one ``LinearSolve`` (the equation is affine in the DOFs)."""
    scheme = EllipticDGscheme(
        _disk_model(), VariablesDG(basis=basis, nb_variables=1), DISK_FLUX
    )
    return DGEllipticApproximationSpace(
        dims={"x": 2, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        newton_kwargs={"solver": LinearSolve(tol=1e-12)},
    )


def _disk_error(space, points, reference):
    """Relative error of ``u_h`` at the points, through the space's own solve."""
    (u_fn,) = space.create_variables()
    (dofsl,) = space.get_intermediate_values()
    u_h = scimba.vmap(u_fn, in_axes=(None, 0, None))(space, points, dofsl)[:, 0]
    return float(
        scimba.xp.linalg.norm(u_h - reference) / scimba.xp.linalg.norm(reference)
    )


def disk_cellwise(n_epochs=None):
    """10 curved quads, one [4, 4] network per cell, 150 epochs of ENG."""
    n_epochs = n_epochs or 150
    macro = macro_mesh_from_curve(disk_circle, order=2, mesh_size=0.7 * DISK_RADIUS)
    mesh = UnstructuredMesh.from_macro_mesh(macro, DISK_QUAD, exact_hessian=True)
    n_cells = int(mesh.n_cells_total)
    nb_basis = (DISK_ORDER + 1) ** 2
    classical_space = _disk_space(lagrange_basis(mesh, DISK_ORDER))
    key = scimba.random.key(0)
    nets = scimba.vmap(functools.partial(network, 2, [4, 4]))(
        scimba.random.split(key, n_cells)
    )
    space = _disk_space(
        CellwiseParametricBasis(
            nb_basis=nb_basis,
            out_dim=1,
            mesh=mesh,
            cellwise_parametric_functions=nets,
            local_basis=enriched_basis("lagrange", DISK_ORDER, bounded_multiplier),
            local_basis_by_logical=enriched_basis_by_logical(
                DISK_ORDER, bounded_multiplier
            ),
            basis_type="scalar",
        )
    )

    domain = Disk2D(center=(0.0, 0.0), radius=DISK_SAMPLING_RADIUS, is_main_domain=True)
    model = LaplacianDirichletDG(main_domain=domain, f_rhs=disk_source, bc="strong")
    sampler = TensorizedSampler([DomainSampler(domain)], bc=False)
    projector = Projector(model, space, sampler, matrix_regularization=1e-5)
    n_theta = int(projector.optimizer.n_theta)
    started = time.perf_counter()
    key, projector = projector.project(key, space, n_epochs, 1000, verbose=False)
    scimba.block_until_ready(scimba.tree_util.tree_leaves(projector.best_loss))
    seconds = time.perf_counter() - started

    # 2000 uniform points inside the DISCRETE circle, seed 1.
    generator = np.random.default_rng(1)
    radius = DISK_SAMPLING_RADIUS * np.sqrt(generator.uniform(size=2000))
    angle = generator.uniform(0.0, 2.0 * np.pi, size=2000)
    points = scimba.xp.asarray(
        np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
    )
    reference = scimba.vmap(disk_solution)(points)[:, 0]
    return _row(
        _disk_error(projector.space, points, reference),
        _disk_error(classical_space, points, reference),
        NAN,
        classical_space.assemblers[0].variables.ndof_linear,
        n_theta,
        n_weights(nets),
        seconds,
        projector,
    )


ROWS = {
    ("laplacian_1d_sin2pix", "patchwise"): laplacian_patchwise,
    ("laplacian_1d_sinpix", "cellwise"): laplacian_cellwise,
    ("laplacian_1d_sinpix", "patchwise_mapping"): laplacian_patchwise_mapping,
    ("convection_dominated_1d", "patchwise"): convection_patchwise,
    ("disk_2d", "cellwise"): disk_cellwise,
}


def skip_reason(problem, basis):
    """Why a pair is not run, or ``None``."""
    if (problem, basis) not in ROWS:
        return "not one of the five recorded trainings (see the module docstring)"
    return None


def run_row(problem, basis, n_epochs=None):
    """Train one row; ``n_epochs`` overrides the recorded count (probes only)."""
    return ROWS[(problem, basis)](n_epochs)
