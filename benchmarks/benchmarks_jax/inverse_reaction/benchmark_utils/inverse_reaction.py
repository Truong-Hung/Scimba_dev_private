"""Learning a reaction coefficient on the disk, through four discretisations.

    -Delta u + c(x) u = f(x)   on the unit disk,   u = g on its boundary

with ``u`` observed and ``c`` unknown. The forward solve is differentiated
through -- ``c_theta`` is a pytree child of the scheme, so the implicit
differentiation of the linear solve carries the gradient -- and the same inverse
problem is run on FOUR discretisations of the SAME disk (the ``discretisation``
parameter of the solver):

====================  ==================================================
``dg_unstructured``   one curved O-grid mesh, interior penalty
``fem_unstructured``  the same mesh, continuous, nodes shared
``dg_block``          five structured patches, penalty across interfaces
``fem_block``         five structured patches, glued by Nitsche
====================  ==================================================

What that is for: the gradient has to survive four different assembly paths --
per-cell faces, a global DOF map, a multi-patch container with its interface
traces -- and agreeing on the recovered ``c`` is the check that it does. The 1D
version of the same inverse problem is the example
``examples/examples_jax/dg/learnable_approach/dgelliptic_inverse_reaction_coeff.py``.

⚠ **One approximation space for all four**, ``DGEllipticApproximationSpace``,
and one ``Projector`` on top. That is not luck: a multi-patch container presents
its unknowns as a single ``variables`` object (``BlockStructuredVariables``), so
nothing above it can tell it is talking to five meshes. The first attempt was a
parallel "space, but multi-patch" class and it was all special cases.

The manufactured problem
------------------------
A radial solution, deliberately simple:

    u(r) = 2 - r^2,    c(r) = A r (1 - r),    f = 4 + A r (1 - r) (2 - r^2)

with ``A = 10``. ⚠ ``u`` is bounded AWAY FROM ZERO (it runs from 1 to 2), and
that is not cosmetic. The inverse problem determines ``c`` pointwise from
``c = (f + Delta u) / u``, so wherever ``u`` vanishes the data say nothing about
``c`` and no amount of optimisation recovers it. The obvious choice ``1 - r^2``
vanishes on the whole boundary circle and would have made ``c`` unidentifiable
exactly where the mesh is most curved -- a failure that looks like a training
problem and is not one. ``u`` is a quadratic, so it lies in the Q2 space exactly
and the forward error measures the geometry and the boundary handling rather
than the approximation.

``c = A r (1 - r)`` is chosen so that a constant is a BAD answer. The previous
coefficient, ``1 + 2 r^2``, only varied by a factor of three across the disk, so
a well-placed constant already scored a respectable error -- the network was
paid to learn a mean. ``A r (1 - r)`` is zero at both ends and peaks at
``r = 1/2``: the best constant scores 0.35 (``best_constant_error``, the score
to beat). ``A`` is what makes ``c`` audible: the reaction term is ``c u``, the
diffusion term ``-Delta u = 4``. With ``A = 1``, ``c u`` peaks at 0.44, the
observations barely depend on ``c``, and the network settled on a constant 0.8
and scored 3.2 against 0.35 for the best constant -- WORSE than not trying. With
``A = 10``, ``c u`` peaks at 4.4, level with the diffusion.

The row
-------
Each row: a forward solve with the TRUE ``c`` (the discretisation check), then
``N_EPOCHS = 100`` epochs of ``Projector`` with ENG (natural gradient,
``matrix_regularization = 1e-6``) on the data loss, ``c_theta`` an MLP [16, 16]
of ``(x, y)`` behind a softplus (337 weights), 200 noise-free observations of
``u`` in the disk of radius ``0.97`` (``numpy`` seed 1), PRNG key
``SEED + index`` with the index of the discretisation in the table above
(``dg_unstructured`` 0 ... ``fem_block`` 3, the former example's order). Q2
Lagrange, geometry degree 2, Gauss order 4, SIPG ``sigma = 10 p (p + 1)`` on
the local ``h``; the unstructured O-grid has ``n = 4``, the block one ``n = 1``
split ``5 x 5`` per patch. The problem is linear, so each solve is ONE
``LinearSolve`` (dense) below ``4000`` DOFs and a ``LinearKrylov`` (CG,
``tol = 1e-7``, 2000 iterations) above; all four rows are below it. DOF counts,
measured 2026-09-25: 720 (DG unstructured), 337 (FEM unstructured), 1125 (DG
block), 605 (FEM block).

Metrics: ``value`` is the relative error on ``c`` at the observation points
after training; ``error_c_initial`` the same before training;
``best_constant_error`` the best constant's; ``data_loss`` the best data loss
and ``initial_loss`` the first one; ``n_theta`` the size of the optimiser's
parameter vector and ``n_declared`` the weights of the declared network -- the
project's acceptance criterion is ``n_theta == n_declared``, exactly;
``forward_error`` the relative error of ``u_h`` at the observation points with
the true ``c``; ``n_dofs``; ``train_time`` (``Projector`` construction and
training, compilation included).

Measured 2026-09-25 (``make run_test``: ``dg_unstructured``, the full 100
epochs): error on ``c`` 2.39e-02 (7.08e-01 before training, best constant
3.49e-01), data loss 5.90e-04 -> 1.20e-08, ``n_theta = n_declared = 337``,
forward error 4.8e-06 at 720 DOFs, 16 s of training (compilation included).

History: ``c`` IS recovered, and the failure was the MESH
---------------------------------------------------------
On the DG unstructured disk, ``c`` is recovered at a relative error of 0.047
against 0.349 for the best constant, once the mesh is frozen. The earlier
failure did not come from identifiability: ``assemblers_static_partition``
froze a LIST of fields (``dofsl``, ``connectivity``) instead of a rule, leaving
1578 active reals for a 337-weight network -- the optimiser was deforming the
mesh (nodes, face quadrature, geometry, reachable through
``variables.trial_basis.mesh``) to pass through the observations. A long
comment used to argue that N observations make the problem UNDERDETERMINED
(an infinite family of admissible ``c``, the coarsest case winning because it
had fewer DOFs to cheat with). All of it was wrong about the cause: with the
discretisation actually frozen and nothing else changed, 200 observations are
ample. Kept as a warning: a wrong ``c`` next to a tiny loss looks exactly like
ill-posedness, and it took a parameter COUNT to tell the two apart -- hence
``n_theta`` and ``n_declared`` in every row.

The two block-structured containers were recorded at 0.58 / 0.68 on meshes
about 5x coarser, not compared at equal resolution. ⚠ The former example also
recorded that reading ``c`` through ``scheme.schemes[i].pde`` -- the copy parked
in a patch's ``aux_data``, frozen at build time -- reported 0.582 for a
coefficient learned to 0.069: read ``scheme.pde``, which a container answers
exactly as a single scheme does (see ``_weak_form``). The project notes then
record, after the partition, the per-patch model and that reading were fixed
(``BLOCK_N = 4``, 200 observations, 100 epochs, ENG, best constant 0.349):

====================  =====  ==========  ==========  ===========
case                  DOFs   err(u)      err(c)      ms / epoch
====================  =====  ==========  ==========  ===========
DG unstructured       1420   1.26e-04    4.70e-02    146
FEM unstructured      1509   4.44e-04    4.53e-02    51
DG block               825   1.36e-04    3.06e-02    654
FEM block             1230   2.15e-04    3.79e-02    262
====================  =====  ==========  ==========  ===========

The four discretisations agreed on the recovered ``c``, an order of magnitude
below the best constant. Those DOF counts are not today's (see above): the
constants were changed afterwards (``BLOCK_N = 5``) and the meshes rebuilt.

Recorded lessons
----------------
* **Regularisation of the ENG Gram matrix is the difference between a run and a
  ``nan``**, not a tuning knob. The Gram is rank deficient: a 337-weight
  network read through a smoothing forward map has directions 200 observations
  do not see. Measured on the FEM container, everything else fixed:
  ``1e-8 -> inf``, ``1e-6 -> 7.4e-08``, ``1e-4 -> 3.0e-07``,
  ``1e-2 -> 2.8e-06`` (final loss). The failure appeared only once the solve
  became DENSE: a matrix-free Krylov returns the gradient to 1e-7, and that
  error was regularising the Gram by accident.
* **The problem is LINEAR, so it is solved and differentiated linearly.**
  ``NewtonKrylov(max_iter=1)`` traces the residual three times (initial ``F``,
  line search, report) where one suffices; on a container a single trace is the
  whole run: 195 s against 21 s at 180 DOFs, same 52 Krylov iterations, same
  residual.
* **The size decides the solver, not whether the object is a container**
  (``BlockStructuredScheme._jacobian_scheme`` assembles a Jacobian with
  ``jacfwd``). In the inverse problem the adjoint runs once per gradient: a
  dense solve on ``J^T`` against a whole matrix-free CG. Measured: 280 ms an
  epoch on 1420 unstructured DOFs against ~2400 ms on 285 container DOFs
  matrix-free -- 43 times more per unknown, for the smaller problem. Hence
  ``DENSE_MAX_DOFS``, the memory of the dense Jacobian (46 MB at 2400 DOFs,
  800 MB at 10 000). Still open: with the iterative solvers the inverse problem
  is very slow (slow convergence? compilation?); the direct solver is fast but
  does not scale.
* **The cost is the optimiser, not the solve**: at 300 observations and 180
  cells an ENG epoch took 14 to 22 s on a single mesh and minutes on a
  container (before the dense solve). The project notes later measured 40 /
  150 / 300 observations at the same time per epoch: the ENG cost does not
  follow the number of observations.
* **Shared callables and flux**: the container groups patches by the
  ``treedef`` of their scheme, and callables live in the ``aux_data`` -- a
  lambda rebuilt per patch gives each one a treedef of its own and the batching
  silently does not happen (5 groups instead of 2 on this disk).
* **Dirichlet side by side on a patch**: ``"boundary"`` on a patch includes its
  interfaces, so the patches never talk -- the DG container gave 1e-3 where the
  answer is 1.87. Each patch registers every physical side with a 0/1
  ``boundary_scale``.
* **``c_theta >= 0`` by a softplus**: ``-Delta u + c u`` is coercive for
  ``c >= 0``; without it the FEM container went ``nan -> inf`` at epoch 27 of a
  run that had been descending normally.
* **Read ``c`` where the ASSEMBLY reads it** -- through the coefficient space's
  own variable (pre- and post-processing included), and through
  ``scheme.pde``: both shortcuts gave wrong numbers without raising.
* Observation points are kept off the boundary (radius ``0.97``): a point on
  the discrete circle may sit just outside its degree-2 approximation and
  belong to no cell.
* The former example announced ENG and SS-BFGS on every mesh, but its ``main``
  ran ENG only (``OPTIMIZERS`` was unused); the project notes record 8 SS-BFGS
  runs that never went to the end. Only ENG is a row here. The former plots
  (``c`` along a ray with its angular min-max band, and ``c(x, y)`` maps) are
  dropped with the example.

Former examples: ``dg/learnable_approach/inverse_reaction_disk_2d.py``
(removed); the 1D case ``dgelliptic_learnable_reaction_coeff.py`` is kept as
``dgelliptic_inverse_reaction_coeff.py``.
"""

from __future__ import annotations

import functools
import time

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    DGEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_inverse_linear_problem import (  # noqa: E501
    LaplacianReactionWeakFormLearnableCoeff,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

DISCRETISATIONS = ("dg_unstructured", "fem_unstructured", "dg_block", "fem_block")

DIM = 2
ORDER = 2
GEOMETRY_ORDER = 2
QUAD_ORDER = 4
RADIUS = 1.0
INNER = 0.5
# Refinement of the single O-grid mesh and of each patch of the block one. The
# former example sized them "so the four cases carry comparable unknowns" and
# recorded (BLOCK_N = 2 / 3 / 4 / 5): DG block 285 / 510 / 825 / 1230, FEM block
# 410 / 755 / 1230 / 1835, unstructured (N = 2) 1420 / 1509. Today's build gives
# other counts at these values -- see the module docstring. A container an
# order of magnitude coarser than the single mesh would confound "the container
# is worse" with "the mesh is coarser".
UNSTRUCTURED_N = 4
BLOCK_N = 5
N_OBS = 200
N_EPOCHS = 100
CG_TOL = 1e-7
MAX_KRYLOV = 2000
# Above this the dense Jacobian stops being the cheap answer (n^2 doubles).
DENSE_MAX_DOFS = 4000
C_AMPLITUDE = 10.0
# Regularisation of the ENG Gram matrix: NOT a tuning knob, see the docstring.
DAMPING = 1e-6
SEED = 0
# Observations: numpy seed and radius of the disk they are drawn in.
OBS_SEED = 1
OBS_RADIUS = 0.97 * RADIUS


# ── The manufactured problem: module-level callables (stable compile keys) ────


def radius(x):
    """``|x|``, with the derivative at the origin kept finite.

    ``sqrt`` has an infinite derivative at zero, and the origin is a mesh node
    of the O-grid's centre patch. The floor moves nothing at any point that is
    actually evaluated (quadrature points are interior) and keeps a stray
    derivative from poisoning the whole assembly with NaN.
    """
    return scimba.xp.sqrt(scimba.xp.maximum(x[0] ** 2 + x[1] ** 2, 1e-30))


def u_exact(x):
    """``2 - r^2``: radial, quadratic, and never zero on the disk."""
    return scimba.xp.array([2.0 - (x[0] ** 2 + x[1] ** 2)])


def c_exact(x):
    """``A r (1 - r)``: a bump that vanishes at the centre AND at the boundary.

    Non-negative, so ``-Delta u + c u`` stays coercive. Only Lipschitz at the
    origin, which the network has to approximate rather than represent.
    """
    return C_AMPLITUDE * radius(x) * (1.0 - radius(x))


def f_source(x):
    """``-Delta u + c u`` with ``-Delta(2 - r^2) = 4`` in two dimensions."""
    return 4.0 + c_exact(x) * (2.0 - (x[0] ** 2 + x[1] ** 2))


def dirichlet(x):
    """The exact solution AT the discrete boundary point.

    Not the constant ``1``: the discrete circle is a degree-2 approximation, so
    its nodes are not quite at ``r = 1``.
    """
    return u_exact(x)


class _StaticCoefficient:
    """The exact ``c``, with the interface an ``ApproximationSpace`` presents.

    Used for the forward check only: solving with the true coefficient says
    whether the DISCRETISATION is right, before any optimisation is asked to
    recover it.
    """

    def __call__(self, x):
        """``c_exact`` as a ``(1,)`` array."""
        return scimba.xp.array([c_exact(x)])


TRUE_COEFFICIENT = _StaticCoefficient()


def positive(*args):
    """``softplus``: the coefficient stays positive whatever the weights are.

    A well-posedness condition, not a training trick (coercivity needs
    ``c >= 0``). Smooth, and unbounded above, so the true ``c`` stays exactly
    representable.

    Args:
        *args: The model outputs; the first is the value, as in
            ``default_post_processing``.

    Returns:
        The positive part, same shape.
    """
    return scimba.nn.softplus(args[0])


def coefficient_network(key):
    """The MLP of ``(x, y)`` behind ``c_theta`` -- radial symmetry not built in."""
    return MLP(in_size=DIM, out_size=1, hidden_sizes=[16, 16], key=key)


def learnable_coefficient(network):
    """``c_theta``: the network behind a softplus, as an approximation space."""
    return ApproximationSpace(
        {"x": DIM}, [(network, "scalar", None)], post_processing=positive
    )


def n_weights(tree):
    """Number of floating-point weights of a pytree."""
    return int(
        sum(
            scimba.xp.size(leaf)
            for leaf in scimba.tree_util.tree_leaves(tree)
            if scimba.xp.issubdtype(scimba.xp.asarray(leaf).dtype, scimba.xp.inexact)
        )
    )


# ── The four discretisations ────────────────────────────────────────────────
#
# ⚠ Flux built ONCE and shared by every patch (the Lagrange bases compare by
# value): see the docstring ("Shared callables and flux").


# `h=None`: the penalty takes each face's OWN size.
_FLUX = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)


def _model(coefficient, sides=None):
    """The SAME physics for all four; only WHICH sides carry it differs.

    ``sides=None`` is the whole boundary: right for a single mesh of the disk,
    WRONG for a patch (see the docstring).
    """
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form(
        "main",
        LaplacianReactionWeakFormLearnableCoeff(dim=DIM, c=coefficient, f=f_source),
    )
    for side in ("boundary",) if sides is None else sides:
        model.add_boundary_condition(side, Dirichlet(dirichlet))
    return model


def _unstructured_mesh():
    macro = macro_mesh_ogrid_disk(
        radius=RADIUS, inner=INNER, n=UNSTRUCTURED_N, order=GEOMETRY_ORDER
    )
    return UnstructuredMesh.from_macro_mesh(
        macro, UnitSquareTensorized(dim=DIM, order=QUAD_ORDER)
    )


def dg_unstructured(coefficient):
    """One curved O-grid mesh, SIPG."""
    mesh = _unstructured_mesh()
    return EllipticDGscheme(
        _model(coefficient),
        VariablesDG(basis=lagrange_basis(mesh, ORDER), nb_variables=1),
        _FLUX,
    )


def fem_unstructured(coefficient):
    """The same mesh, continuous Q2."""
    mesh = _unstructured_mesh()
    return EllipticFEscheme(
        _model(coefficient),
        lagrange_space(mesh, ORDER, dof_map=UnstructuredLagrangeDofMap),
    )


def _block_mesh():
    macro = macro_mesh_ogrid_disk(
        radius=RADIUS, inner=INNER, n=1, order=GEOMETRY_ORDER, tol=-1.0
    )
    quad = UnitSquareTensorized(dim=DIM, order=QUAD_ORDER)
    return macro, BlockStructuredMesh(macro, BLOCK_N, quad)


def _patch_sides(macro):
    """Every side that is physical on SOME patch, plus each patch's own.

    Giving all the patches the same model, with a 0/1 ``boundary_scale`` saying
    which sides are really theirs, puts the five patches in ONE traced
    signature instead of several.
    """
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    return sides, tuple(sorted({side for patch in sides for side in patch}))


def dg_block(coefficient):
    """Five structured patches, SIPG across the interfaces."""
    macro, block_mesh = _block_mesh()
    sides, all_sides = _patch_sides(macro)
    shared = _model(coefficient, all_sides)
    schemes = [
        EllipticDGscheme(
            shared,
            VariablesDG(basis=lagrange_basis(mesh, ORDER), nb_variables=1),
            _FLUX,
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in all_sides],
        )
        for p, mesh in enumerate(block_mesh.meshes)
    ]
    return BlockStructuredDGscheme(block_mesh, schemes)


def fem_block(coefficient):
    """Five structured patches, glued by Nitsche."""
    macro, block_mesh = _block_mesh()
    sides, all_sides = _patch_sides(macro)
    shared = _model(coefficient, all_sides)
    schemes = [
        EllipticFEscheme(
            shared,
            lagrange_space(mesh, ORDER),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in all_sides],
        )
        for p, mesh in enumerate(block_mesh.meshes)
    ]
    return BlockStructuredFEscheme(block_mesh, schemes, flux=_FLUX)


BUILDERS = {
    "dg_unstructured": dg_unstructured,
    "fem_unstructured": fem_unstructured,
    "dg_block": dg_block,
    "fem_block": fem_block,
}


# ── The differentiable space, and reading the solution ──────────────────────


def scheme_dofs(scheme):
    """The number of unknowns of a scheme or a multi-patch container.

    Not ``space.ndof``, which counts every array leaf of the variables (node
    coordinates included).
    """
    n_dofs = getattr(scheme, "n_dofs", None)
    if n_dofs is None:
        n_dofs = int(scimba.xp.size(scheme.variables.dofsl))
    return int(n_dofs)


def make_space(scheme):
    """The space wrapping the differentiable solve: dense below the threshold."""
    if scheme_dofs(scheme) > DENSE_MAX_DOFS:
        solver = LinearKrylov(tol=CG_TOL, max_iter_linear=MAX_KRYLOV)
    else:
        solver = LinearSolve(tol=CG_TOL)
    return DGEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        newton_kwargs={"solver": solver},
    )


def solution_at(space, points):
    """``u_h`` at the points, through the space's own variable (all four cases)."""
    (u_fn,) = space.create_variables()
    (dofsl,) = space.get_intermediate_values()
    return scimba.vmap(u_fn, in_axes=(None, 0, None))(
        space, scimba.xp.asarray(points), dofsl
    )[:, 0]


def _weak_form(scheme):
    """The weak form, through ``scheme.pde`` -- never ``scheme.schemes[i].pde``."""
    return scheme.pde.weak_forms["main"]


def _evaluate_coefficient(c_fn, coefficient, x):
    return c_fn(coefficient, x)[0]


def learned_coefficient(space):
    """``c_theta`` as the ASSEMBLY sees it, softplus included, callable at a point."""
    coefficient = _weak_form(space.assemblers[0]).c
    (c_fn,) = coefficient.create_variables()
    return functools.partial(_evaluate_coefficient, c_fn, coefficient)


def relative_error(values, truth):
    """``||values - truth|| / ||truth||`` over the points."""
    return float(scimba.xp.linalg.norm(values - truth) / scimba.xp.linalg.norm(truth))


# ── The inverse problem, through the Projector ──────────────────────────────


class DataFittingModel(AbstractPhysicalModel):
    """No PDE residual: the physics is inside the solve, the loss is the data."""

    def __init__(self, domain, data):
        super().__init__(main_domain=domain)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x_dofsl", data=data
        )


def observation_points(n_points=N_OBS, seed=OBS_SEED):
    """A uniform cloud inside the disk, kept off the discrete circle."""
    generator = np.random.default_rng(seed)
    r = OBS_RADIUS * np.sqrt(generator.uniform(size=n_points))
    angle = generator.uniform(0.0, 2.0 * np.pi, size=n_points)
    return np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)


def disk_problem():
    """The observations, and the best constant's error on ``c`` (score to beat)."""
    points = observation_points()
    observations = scimba.xp.asarray(scimba.vmap(u_exact)(scimba.xp.asarray(points)))[
        :, 0
    ]
    truth = scimba.vmap(c_exact)(scimba.xp.asarray(points))
    return dict(
        points=points,
        observations=observations,
        best_constant_error=relative_error(truth.mean(), truth),
    )


def run_row(problem, discretisation, n_epochs=N_EPOCHS):
    """Forward check with the true ``c``, then learn ``c`` from the data."""
    build = BUILDERS[discretisation]
    points = scimba.xp.asarray(problem["points"])
    observations = problem["observations"]
    key = scimba.random.key(SEED + DISCRETISATIONS.index(discretisation))

    reference = make_space(build(TRUE_COEFFICIENT))
    forward = scimba.block_until_ready(solution_at(reference, points))
    forward_error = relative_error(forward, observations)
    n_dofs = scheme_dofs(reference.assemblers[0])

    network = coefficient_network(key)
    space = make_space(build(learnable_coefficient(network)))
    truth = scimba.vmap(c_exact)(points)
    error_c_initial = relative_error(
        scimba.vmap(learned_coefficient(space))(points), truth
    )

    domain = Disk2D(center=(0.0, 0.0), radius=RADIUS, is_main_domain=True)
    model = DataFittingModel(domain, data=(points, observations[:, None]))
    sampler = TensorizedSampler(
        [DomainSampler(domain)], bc=False, data_samplers=model.data_residuals
    )

    started = time.perf_counter()
    # The default partition: frozen except what is DECLARED `trainable`.
    projector = Projector(
        model, space, sampler, optimizer="ENG", matrix_regularization=DAMPING
    )
    n_theta = int(projector.optimizer.n_theta)
    key, projector = projector.project(
        key, space, n_epochs, n_dl_colloc=len(points), verbose=False
    )
    scimba.block_until_ready(scimba.tree_util.tree_leaves(projector.best_loss))
    train_time = time.perf_counter() - started

    learned = scimba.vmap(learned_coefficient(projector.space))(points)
    history = np.asarray(projector.losses.losses_history["total"]).reshape(-1)
    return dict(
        error_c=relative_error(learned, truth),
        error_c_initial=error_c_initial,
        best_constant_error=problem["best_constant_error"],
        data_loss=float(projector.best_loss["total"]),
        initial_loss=float(history[0]),
        n_theta=n_theta,
        n_declared=n_weights(network),
        forward_error=forward_error,
        n_dofs=n_dofs,
        train_time=train_time,
    )
