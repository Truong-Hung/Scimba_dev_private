"""Fixed-mu 3D diagonal advection-diffusion, continuous FEM, PATCHWISE learnable basis.

SINGLE-FILE VERSION: this file merges four modules of the scimba study tree --
``study_tools.py`` (``timed``), ``bounded_mlp.py`` (``--kappa``),
``advection_problem_3d.py`` (the PDE, the mesh, the manufactured solution) and
``fixed_mu_fem_patchwise.py`` (the study itself). Only ``scimba_jax`` is needed
besides it. Sections, in order: shared tools, bounded MLP, the 3D problem, the study.

ONE network for the whole domain, ``phi_k(x) = m(x) L_k(x)``, same protocol
(``N_SEEDS`` independent seeds per point). The defaults are the RETAINED
configuration of the 3D loss study (2026-10-04):
``--multiplier exp2tanh`` with amplitude ``MULT_AMP=6``, ``m(x) = exp(6 tanh
N(x))`` (bounded, strictly positive; the amplitude must cover the ~(1/delta)^3
range of the corner layer, A=2 plateaus at a loss ~1e-3), ``--kappa 16``,
dense ENG (its defaults), a decreasing
regularization warm-up ``REG_WARM=1e-2:30`` (prevents the stalls, see
:func:`train_projector`), 1000 epochs. ``--multiplier affine`` (``m = 2 + 0.1
N``, the historical default) and ``--kappa none`` remain available. ``--kappa
K`` softly caps every layer's weight norm at ``K`` times its
initial Frobenius norm (``BoundedLinear``, see
``../advection_problem_1D/capacity_study/common/bounded_mlp.py``), same
convention as ``capacity_study/budget_study/run_budget_study.py``'s own
``--kappa``. What differs from the 1D script, and why, is entirely explained
in the comment block of Section 3 -- ``order`` capped at
2, classical solves forced ``matrix_free=True, cg_solver="bicgstab"``,
training uses dense ``optimizer="ENG"``. (It used ``"MFENG"``, because the
dense ENG ran out of memory; that came from the generic ``jacrev`` of
``d dofs / d theta``, 34.8 GB at ``n_cells=4``, replaced in scimba_jax by the
implicit ``-K^-1 dF/dtheta``: 1.2 GB, 2.1 s per epoch, a gain of 126 after
20 epochs. MFENG cannot differentiate in forward mode through the implicit
solve, and, until the same fix, silently ran the dense path.) Read that
docstring before touching this
file: every deviation from the 1D script's interface here is a consequence
documented there, not a free choice made here.

Source: ``MANUFACTURED_LABEL`` (an analytic solution,
not the ``f=1`` case -- see that module's "Manufactured solution" section),
never a checkpoint-based reference. The reference is exact and mesh-free, so
there is no reference-resolution ceiling to work around here -- both
``source`` and ``u_exact_fn`` are built directly from ``mu``.

Both solves (classical and learned) go through an ITERATIVE, matrix-free
Krylov solver (BiCGSTAB, forced by the module docstring's CG-vs-BiCGSTAB
story), so "solved" does not by itself mean "converged": every row logs the
solver's own ``SolveReport`` (``*_solver_converged``, ``*_solver_residual``),
never assumed. This is a DIFFERENT flag from ``loss_threshold_reached``
(``loss_final < CONVERGENCE_TOL``): that one is about the PINN TRAINING loss
reaching a threshold, this one is about the LINEAR solve that
follows it (or the classical solve, which has no training at all) actually
converging -- the two can disagree (a converged linear solve on a
poorly-trained basis, or vice versa).

The final comparison (:func:`print_comparison`, each row cold in its own
process) groups the methods in three families and ends with a short summary
(error, time, DOFs and trained parameters of the best row of each family).
(1) Classical linear spaces, a fixed basis and a solve: the FEM on the
learned basis's mesh, the FEM on ``N_CELLS_CLASSICAL^3`` cells (FGMRES
preconditioned by Jacobi and by multigrid), and the Random Feature Method
(:func:`solve_random_features`: ``RandomFeaturePOUBasis``, frozen ``tanh``
features on ``(RF_PATCHES + 1)^3`` patches, coefficients by the collocation
least squares of ``EllipticCollocationScheme``, Dirichlet as boundary rows
of weight ``COLLOC_BC_WEIGHT``; 2.6e-3 in 19 s with the defaults, 3200
functions). (2) A learned space without projection, the network being the
solution: the PINN. (3) Learned spaces with a projection inside the loss:
the learned FEM basis (Galerkin) and a deep basis (:func:`solve_deep_basis`:
one MLP with ``DB_N_BASIS`` outputs, its coefficients by the same collocation
least squares, the network trained through that solve by dense ENG for
``DB_EPOCHS`` epochs; the untrained basis is reported in the note;
``DeepBasis`` plugs into ``CollocationVariables`` only, scimba has no
Galerkin path for it). The PINN, the random features and the deep basis
share one error measure (:func:`relative_l2`). Their sizes can be changed
through the environment (``RF_PATCHES``, ``RF_FEATURES``, ``RF_SCALE``,
``DB_N_BASIS``, ``DB_EPOCHS``, ``PINN_EPOCHS``). The
PINN (:func:`solve_pinn`) writes the same PDE as a
strong residual (``GeneralElliptic``), an MLP ``[12, 12, 12, 12]`` (529
parameters), Dirichlet imposed weakly by a boundary loss of weight
``PINN_BC_WEIGHT``, dense ENG for ``PINN_EPOCHS`` epochs on 6000 interior and
1000 boundary resampled points. Its relative L2 error uses the formula of
``l2_error`` on the Gauss quadrature of an 8^3 mesh. The weak condition is the
winner of ``advection_3D_pinn_bc_study.py`` (2026-10-30): 2.2e-4 in 40 s with
this MLP and 1200 epochs (7.8e-5 in 47 s with [20, 20, 20] and 600), against
1.4e-3 in 62 s for the strong one (``[8, 10, 8]``, 6000 epochs; the
factor ``prod_i x_i (1 - x_i)`` stalls the wider networks near 3e-2).
Measured on 2026-10-29 for the other rows (mu=left, laptop CPU, 2 threads):
learned basis 1.3e-4 in 15 s on 4^3 cells, classical FEM 5.1e-3 on 16^3
cells in 3 to 4 s.

No figures: ``study_utils.py``'s ``plot_bases``/``plot_multiplier``/
``plot_best_case`` are 1D-only (``sample_basis_1d``, ``sample_solution_1d``),
and a 3D visualization is separate work, not attempted here. Nothing is
written to disk: the results are printed.
"""

from __future__ import annotations

import concurrent.futures
import functools
import multiprocessing
import os
import statistics
import time
from collections.abc import Callable
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.basis.random_network_basis import (
    DeepBasis,
    RandomFeaturePOUBasis,
)
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    LinearLeastSquares,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.base import SolveReport
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import coloured_jacobi
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.collocation_approximation_spaces import (  # noqa: E501
    CollocationEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.dg_approximation_spaces import (  # noqa: E501
    GalerkinEllipticApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.linear import Linear
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.boundary_residuals import BoundaryResidual
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic

# ==========================================================================
# Section 1 -- shared tools (study_tools.py)
# ==========================================================================

# Timing.


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Call fn(), block until the (possibly device-array) result is ready, time it.

    Args:
        fn: A callable taking no argument.

    Returns:
        ``(result, seconds)``.
    """
    t0 = time.perf_counter()
    result = fn()
    scimba.block_until_ready(result)
    return result, time.perf_counter() - t0


# ==========================================================================
# Section 2 -- bounded MLP (capacity_study/common/bounded_mlp.py)
# ==========================================================================

# An MLP whose layers cannot grow past a per-layer norm cap (option --kappa).
#
#
# Motivation (budget study failure analysis): the trained multiplier m(x) is
# sometimes a STEP (a jump over less than one grid interval). The enriched
# solution is ``u_h = m(x) P_h(x)`` with ``P_h`` continuous, so a jump of m is a
# jump of ``u_h`` that no choice of dofs can remove. A step needs very large
# weights, so capping the weight norms makes a step impossible beyond a chosen
# slope.
#
# Each layer's weight is replaced, in the forward pass only, by
#
#     W_eff = W * (1 + (||W||_F / cap) ** 4) ** (-1/4)
#
# which is smooth (no kink for the optimizer), ~identity while ``||W||_F << cap``
# (so the initialization is unchanged) and satisfies ``||W_eff||_F < cap`` always.
# The cap of each layer is ``kappa`` times the Frobenius norm of its INITIAL
# weight, so it adapts to the layer shape. The Lipschitz constant of the network
# is then bounded by the product of the caps (loose, but a guarantee). The
# number of trainable parameters is unchanged.

#: Sharpness of the smooth cap: the larger, the closer to a hard clip.
CAP_POWER = 4


class BoundedLinear(Linear):
    """A ``Linear`` whose weight norm is softly capped in the forward pass."""

    @classmethod
    def from_linear(cls, layer: Linear, kappa: float) -> "BoundedLinear":
        """Wrap an initialized layer, capping its norm at kappa times its own.

        Args:
            layer: The initialized layer (its weight and bias are reused).
            kappa: Cap as a multiple of the initial Frobenius norm of the weight.

        Returns:
            The bounded layer, same parameters as ``layer``.
        """
        res = cls.__new__(cls)
        res.weight = layer.weight
        res.bias = layer.bias
        cap = kappa * scimba.xp.linalg.norm(layer.weight)
        # One network: a Python float, not an array leaf, so it stays a
        # compile-time constant (aux_data) shared by every model of a batch.
        # Built under `vmap` (one network per cell, each with its own initial
        # norm): the traced value is kept, so the caps are stacked like the
        # weights. Either way it is never optimized (`trainable` only marks
        # weight and bias).
        res.cap = cap if scimba.is_tracing(cap) else float(cap)
        return res

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """Apply the capped linear transformation.

        Args:
            x: Input array of shape (..., in_features).

        Returns:
            Output array of shape (..., out_features).
        """
        norm = scimba.xp.sqrt(scimba.xp.sum(self.weight**2) + 1e-30)
        scale = (1.0 + (norm / self.cap) ** CAP_POWER) ** (-1.0 / CAP_POWER)
        out = x @ (scale * self.weight).T
        if self.bias is not None:
            out = out + self.bias
        return out


def bounded_mlp_factory(kappa: float):
    """A drop-in replacement for ``MLP(in_size, out_size, hidden_sizes, key)``.

    Args:
        kappa: Per-layer cap, as a multiple of the initial weight norm.

    Returns:
        A function with ``MLP``'s constructor signature returning an ``MLP``
        whose layers are ``BoundedLinear``.
    """

    def build(*args, **kwargs) -> MLP:
        mlp = MLP(*args, **kwargs)
        mlp.layers = tuple(
            BoundedLinear.from_linear(layer, kappa) for layer in mlp.layers
        )
        return mlp

    return build


# ==========================================================================
# Section 3 -- the 3D problem (PDE, mesh, manufactured solution)
# ==========================================================================

# The 3D diagonal advection-diffusion problem, the counterpart of ``advection_problem.py``.
#
# Genuinely 3D, not a disguised 1D problem: a separable ``u(x) = v(x . n)`` would
# solve the PDE exactly regardless of the mesh, which would make any "gain" from
# the learnable basis a foregone conclusion rather than a measurement. Instead
# this is the same PDE as the 1D study, transported so its transport field
# points along the cube's main diagonal, with homogeneous Dirichlet on all 6
# faces -- a real corner boundary layer forms near the diagonal's far corner
# (superposition of the layers of the 3 outflow-adjacent faces, not reducible to
# a 1D slice). Comparison to the 1D results is therefore qualitative only (same
# ``EPS``, same ``MUS`` family, same kind of Peclet-driven layer), never a value
# match.
#
# ``b(x) = (mu0 + mu1 s(x)) n``, ``s(x) = x . n``, ``n = (1,1,1)/sqrt(3)``: the
# SAME formula as the 1D ``b(x) = mu0 + mu1 x``, with ``n`` playing two distinct
# roles -- ``s = x . n`` is the scalar "how far along the diagonal" coordinate
# (the 3D analogue of the 1D ``x``), while the second ``n`` in ``b = (...) n``
# is the transport field's direction. Both must be the SAME unit vector: it is
# what keeps the transport aligned with its own progression (as in 1D, where
# "moving along x" and "the argument of b" are the same variable), and ``n``
# being unit-norm (hence the ``sqrt(3)``) is what keeps ``|b(x)| = mu0 + mu1 s``
# exactly, not scaled by an accidental factor -- see the git history of this
# file's introduction for the derivation.
#
# The reference is analytic (see the "Manufactured solution" section below),
# not a fine classical FEM solve like the 1D study's: there is no closed form
# for ``f=1`` here (tried and abandoned, see that section's own comment), so
# every ``(source, u_exact)`` pair a sweep needs is built directly from ``mu``,
# with no mesh, no checkpoint and no reference-resolution ceiling to work
# around. What DOES still have a ceiling is the classical/learned solves
# themselves, at whatever ``n_cells`` a sweep chooses to run them at -- see the
# solver constraints just below.
#
# Solver constraints found empirically (measured, not assumed -- see CLAUDE.md's
# "mesurer avant de supposer"), both tied to this being an ADVECTION-diffusion
# operator rather than the pure Laplacian ``examples/.../dimension_study`` was
# validated on:
#
# - **``order`` is capped at 2.** ``order=3`` (``nb_basis=(order+1)**3=64``,
#   quadrature ``(2*order+2)**3=512`` points/cell) OOMs during assembly
#   regardless of ``n_cells`` and regardless of ``matrix_free`` -- confirmed by
#   triggering the identical failure at ``n_cells=8`` and ``n_cells=12`` alike,
#   always on a dense ``(quad_pts, quad_pts, nb_basis, nb_basis)``-shaped
#   intermediate. This is a cost intrinsic to ``order=3`` tensor-product
#   quadrature at dim=3 on an 8GB GPU, not a resolution problem.
# - **Classical (non-learned) solves use ``matrix_free=True`` with
#   ``cg_solver="bicgstab"``, never the plain (``"lax"``, i.e. CG) default.**
#   Measured directly: at ``order=2`` with the default CG-based Krylov solver,
#   ``matrix_free=True`` returns ``converged=False`` with a huge residual
#   (confirmed at ``n_cells=8, 12, 18``) and silently WRONG dofs (range growing
#   to hundreds instead of the correct ``[0, ~0.6]``) -- no exception, no NaN,
#   just a wrong answer, because CG assumes a SYMMETRIC operator (true of the
#   pure Laplacian ``dimension_study`` validated it on) and this problem's
#   advection term makes the system non-symmetric. ``matrix_free=False``
#   (dense) has no such assumption and DOES converge to machine precision, but
#   its own memory ceiling is ``n_cells=8`` at ``order=2`` on this GPU
#   (``n_cells=10`` OOMs at 5.76GiB, growing to 89.55GiB by ``n_cells=16``).
#   ``cg_solver="bicgstab"`` (BiCGSTAB, built for non-symmetric systems) is the
#   fix: cross-checked against the dense solve at ``n_cells=2, 3``
#   (agreement to ~1e-9, i.e. both solved the SAME system correctly), it
#   converges properly (residual ~1e-10, ``report.converged=True``) AND is
#   matrix-free, so it has none of the dense path's memory wall -- confirmed
#   working up to ``n_cells=18`` in a few seconds (``n_cells=25`` OOMs
#   elsewhere in the assembly, a ceiling independent of the CG-vs-BiCGSTAB
#   choice; not investigated further). This is now the ONLY solver path used
#   for every classical/learned solve in the sweep -- pass
#   ``return_report=True`` to get the :class:`SolveReport` back (``.converged``,
#   ``.residual``, ``.n_iter``) alongside the solved scheme, instead of assuming
#   convergence: :func:`fem_solve_classical_report` does this for the classical
#   solve, cached on the same call as :func:`fem_solve_classical`.
# - **The learnable-basis training uses ``optimizer="MFENG"``, not dense
#   ``"ENG"``.** ``ENGOptimizer`` (dense) OOMs during ``projector.project``
#   even at the smallest sensible mesh (``n_cells=3, order=2``) and even with
#   the network shrunk to ``hidden_sizes=[4, 4]`` (ruling out network width as
#   the cause) -- the natural-gradient Gram/Jacobian construction forms a
#   tensor combining every dof, every local basis function and every
#   quadrature point at once (``n_dofs=343 x nb_basis=27 x n_quad=216`` at the
#   smallest mesh), which the 1D studies never approached. ``MFENG``
#   (matrix-free ENG) avoids that dense tensor and is the fix -- it used to
#   hit a shape-mismatch bug instead
#   (``Sum of sizes 72064 must be equal to dimension 0 of the operand shape
#   [353]``), traced to ``AbstractMatrixFreeENGOptimizer.
#   build_g_vector_product_mf_func`` raveling the WHOLE approximation space
#   (every leaf, trainable or not -- 19507 at ``n_cells=3``, the mesh/dofmap/
#   quadrature state of a ``GalerkinEllipticApproximationSpace`` riding along
#   with the network) instead of just the trainable subset (41, matching
#   ``theta``'s actual size). Exactly the pitfall CLAUDE.md documents
#   elsewhere about ``ravel_pytree`` counting every leaf regardless of
#   ``trainable``; invisible on the 1D PINN studies (their ``space`` carries
#   almost no non-trainable array state) and only exposed here because a FEM
#   space bundles a lot of it. **Fixed 2026-09-27, scimba_jax commit
#   5e5a21cc**: differentiate w.r.t. the trainable subset only, composing
#   ``combine`` inside the traced function -- same idiom
#   ``_make_jacrev_theta_vmapped_func`` (``evaluators.py``) already used for
#   the dense path. ``fixed_mu_fem_patchwise.py`` now uses ``optimizer="MFENG"``
#   directly (no ``learning_rate``: MFENG is a natural-gradient method, not a
#   first-order one).
#   **Cost profile measured 2026-09-27** (``mu=left``, ``n_cells=2``,
#   ``hidden_sizes=[16, 16]``, ``N_COLLOC=6000``, CPU, one seed): ~11s to
#   compile, then a STEADY ~12-13s/epoch after that -- roughly 200x Adam's
#   ~0.065s/epoch, but converging in far fewer epochs (loss fell 2.2 -> 0.26
#   over the first 26 epochs, still dropping ~7%/epoch, before the measuring
#   probe's own time budget cut it off). Untested at ``n_cells=3/4`` or for a
#   full convergence trend -- see ``fixed_mu_fem_patchwise.py``'s ``N_EPOCHS``
#   comment for the resulting (extrapolated, not measured) epoch budget.
# """

# ── Parameters -- EPS and MUS are the SAME values as advection_problem.py ────

DIM = 3
out_dim = 1
#: Diffusion coefficient. The default 0.05 is the value shared with
#: ``advection_problem.py``; the ``EPS`` environment variable overrides it for
#: harder-layer tests (``delta(mu) = sqrt(DIM) EPS / (mu0 + mu1)``).
EPS = float(os.environ.get("EPS", "0.05"))

#: Unit vector along the cube's main diagonal -- see the module docstring for
#: why it must be unit-norm and why it appears both in ``s_coord`` and in
#: ``b_of``.
N_HAT = scimba.xp.ones(DIM) / scimba.xp.sqrt(DIM)

#: Same three points as advection_problem.MUS, so the two studies are compared
#: at the same (mu0, mu1) even though the geometry differs.
MUS = (
    ("left", scimba.xp.array([0.8, 0.8])),
    ("middle", scimba.xp.array([1.0, 1.0])),
    ("right", scimba.xp.array([1.2, 1.2])),
)


_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def s_coord(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``x . n``: the scalar coordinate along the cube's main diagonal.

    Args:
        x: Physical point, ``(3,)``.

    Returns:
        The scalar projection onto ``N_HAT``.
    """
    return scimba.xp.dot(x, N_HAT)


def b_of(mu: scimba.xp.ndarray):
    """``b(x) = (mu0 + mu1 s(x)) n``: the diagonal transport field for one ``mu``.

    Args:
        mu: ``(2,)``, this instance's transport coefficients.

    Returns:
        ``x -> b(x)``, ``(3,)``.
    """

    def b_fn(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return (mu[0] + mu[1] * s_coord(x)) * N_HAT

    return b_fn


# ── Domain and mesh ────────────────────────────────────────────────────────


def build_domain() -> HypercubeND:
    """The unit cube, ``[0, 1]^3``."""
    return HypercubeND([(0.0, 1.0)] * DIM, is_main_domain=True)


def build_mesh(n_cells: int, order: int) -> Mesh:
    """The cartesian 3D mesh, exact quadrature for the given order.

    Args:
        n_cells: Cells per axis (the mesh has ``n_cells**3`` cells total).
        order: Local polynomial degree.

    Returns:
        The mesh.
    """
    return Mesh(
        dim=DIM,
        n_cells=[n_cells] * DIM,
        ref_quad=UnitSquareTensorized(dim=DIM, order=2 * order + 2),
        mapping=_MAPPING,
    )


# ── The PDE, for a FIXED mu ────────────────────────────────────────────────


def weak_model(mu: scimba.xp.ndarray, source) -> AbstractPhysicalWeakModel:
    """The weak form fed to the scheme's own assembly.

    Args:
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``, scalar.

    Returns:
        The variational model, homogeneous Dirichlet on all 6 faces.
    """
    form = EllipticWeakForm(
        dim=DIM,
        A=lambda x: EPS * scimba.xp.eye(DIM),
        b=b_of(mu),
        c=lambda x: scimba.xp.zeros(()),
        f=source,
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )


def pinn_model(domain, mu: scimba.xp.ndarray, source) -> GeneralElliptic:
    """The strong-residual model the :class:`Projector` trains against.

    Same PDE as :func:`weak_model`, written a second time as a residual.

    Args:
        domain: The cube.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``, scalar.

    Returns:
        The PINN-style model, ``model_type="x_dofsl"``.
    """

    def diffusion(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return EPS * scimba.xp.eye(DIM)

    def diffusion_for_boundary(
        x: scimba.xp.ndarray, dofsl: scimba.xp.ndarray
    ) -> scimba.xp.ndarray:
        return diffusion(x)

    b_fn = b_of(mu)

    def reaction(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return scimba.xp.zeros(1)

    def source_rhs(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return source(x)[None]

    return GeneralElliptic(
        main_domain=domain,
        model_type="x_dofsl",
        f_rhs=source_rhs,
        A=diffusion_for_boundary,
        b=b_fn,
        c=reaction,
        bc="weak",
        alpha=0.0,
        beta=1.0,
    )


# ── Manufactured solution -- this study's only source/reference ────────────
#
# A hand-built u, used as its OWN exact reference by computing
# f = -eps*Delta(u) + b.grad(u) with autodiff -- no mesh, no checkpoint, no
# reference-resolution ceiling. Not an attempt to reproduce any particular
# f (e.g. f=1, which has no closed form here anyway): a first ansatz built
# to match f=1's solution as closely as possible needed a log/min-based
# inviscid-characteristic term to get the right shape, and was too complex to
# justify for what it bought -- see the module's git history.
#
# A product of the classical 1D exponential boundary-layer factor along each
# axis, u(x) = prod_i x_i * (1 - exp(-(1-x_i)/delta)): x_i vanishes at the
# inflow face x_i=0, the exponential term at the outflow face x_i=1, so u=0
# on all 6 faces with no separate corner treatment. delta(mu) sets the layer
# width from a single representative transport magnitude, beta(s=1) = mu0 +
# mu1 (s=1 is the point (1,1,1)/sqrt(3), the domain's diagonal midpoint) --
# giving delta(mu) = sqrt(DIM)*eps/(mu0+mu1), so each b_i component is
# beta(1)/sqrt(DIM) and eps/b_i = delta(mu). This is what keeps the 3 MUS
# points meaningfully different sweep targets: delta SHRINKS as mu grows
# (left -> middle -> right), same qualitative trend as the real problem's
# layer width eps/|b|, even though u itself no longer solves f=1.
_SQRT_DIM = float(DIM) ** 0.5


def _layer_width(mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``delta(mu) = sqrt(DIM) eps / (mu0 + mu1)``: this ansatz's single layer-width scalar.

    ``mu0 + mu1`` is ``beta(s=1)``, the transport magnitude at the diagonal's
    midpoint -- a single representative scale, not the exact local ``b_i(x)``
    the true PDE has (see the module docstring's comment above this
    function).

    Args:
        mu: ``(2,)``, this instance's transport coefficients.

    Returns:
        ``delta(mu)``, scalar.
    """
    return _SQRT_DIM * EPS / (mu[0] + mu[1])


def u_manufactured(x: scimba.xp.ndarray, mu: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """A hand-built corner-layer solution for one ``mu``.

    ``u = prod_i x_i * (1 - exp(-(1-x_i) / delta(mu)))``: see the module
    docstring's comment just above this section for the construction and why
    ``delta`` depends on ``mu``.

    Args:
        x: Physical point, ``(3,)``.
        mu: ``(2,)``, this instance's transport coefficients.

    Returns:
        ``u(x)``, scalar (shape ``()``).
    """
    delta = _layer_width(mu)
    return scimba.xp.prod(x * (1.0 - scimba.xp.exp(-(1.0 - x) / delta)))


def f_manufactured_of(mu: scimba.xp.ndarray):
    """``f = -eps Delta(u) + b.grad(u)`` for :func:`u_manufactured`, by autodiff.

    Args:
        mu: ``(2,)``, this instance's transport coefficients.

    Returns:
        ``x -> f(x)``, scalar -- matches the ``source`` signature
        ``weak_model``/``pinn_model`` expect.
    """
    b_fn = b_of(mu)

    def u_fn(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return u_manufactured(x, mu)

    def f_fn(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        grad_u = scimba.grad(u_fn)(x)
        laplacian = scimba.xp.trace(scimba.hessian(u_fn)(x))
        return -EPS * laplacian + scimba.xp.dot(b_fn(x), grad_u)

    return f_fn


def u_exact_manufactured_of(mu: scimba.xp.ndarray):
    """:func:`u_manufactured` wrapped as the ``x -> u(x)`` closure ``l2_error`` expects.

    Args:
        mu: ``(2,)``, this instance's transport coefficients.

    Returns:
        ``x -> u(x)``, shape ``(1,)`` -- matches what ``l2_error`` expects.
    """

    def u_exact_fn(x: scimba.xp.ndarray, mu=mu) -> scimba.xp.ndarray:
        return u_manufactured(x, mu)[None]

    return u_exact_fn


#: Label for this source in the printed results -- there is no checkpoint, no
#: save/load call needed: source and reference are both built directly from
#: mu by f_manufactured_of/u_exact_manufactured_of above.
MANUFACTURED_LABEL = "f manufactured"


# ── Classical FEM solve ─────────────────────────────────────────────────────


def fem_classical_variables(n_cells: int, order: int) -> VariablesFE:
    """The usual FEM space: per-node Lagrange (tensor-product ``Q_order``), nothing learned.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.

    Returns:
        The variables.
    """
    return lagrange_space(build_mesh(n_cells, order), order, out_dim, by_logical=False)


@functools.lru_cache(maxsize=None)
def _weak_model_cached(mu_key: tuple[float, ...], source) -> AbstractPhysicalWeakModel:
    """:func:`weak_model`, built ONCE per ``(mu, source)``.

    ``weak_model`` creates fresh closures (``A``, ``b``, ``dirichlet``) on every
    call. They end up in the scheme's ``aux_data``, which JAX compares to find
    an executable: two identical models built separately are then different
    keys, and every classical solve recompiled from scratch (measured at
    ``n_cells=3``: 3.4 s each time, against 0.014 s once the same objects are
    reused).

    Args:
        mu_key: ``mu`` as a tuple of floats (hashable).
        source: ``x -> f(x)``, scalar.

    Returns:
        The weak model.
    """
    return weak_model(scimba.xp.array(mu_key), source)


def fem_solve_classical_uncached(
    n_cells: int, order: int, mu: scimba.xp.ndarray, source
) -> tuple[EllipticFEscheme, SolveReport]:
    """The classical matrix-free (BiCGSTAB) FEM solve, NOT cached.

    This is what :func:`fem_solve_classical` caches. Use it to time a solve
    (a cached call returns instantly after the first one). The weak model is
    reused across calls, so a second identical call reuses the compiled solve:
    the first call pays compilation + execution, the next ones execution only.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``, scalar.

    Returns:
        ``(solved assembler, SolveReport)``.
    """
    assembler = EllipticFEscheme(
        _weak_model_cached(tuple(float(m) for m in mu), source),
        fem_classical_variables(n_cells, order),
    )
    # matrix_free=True, cg_solver="bicgstab": see the module docstring -- the
    # plain CG-based Krylov solver silently fails to converge on this
    # non-symmetric operator, and the dense path (matrix_free=False) has a
    # much lower memory ceiling than this matrix-free one. return_report=True:
    # always keep the SolveReport (.converged, .residual) alongside the
    # solved scheme, cached together -- see fem_solve_classical_report.
    return EllipticFEscheme.solve(
        assembler,
        max_iter=1,
        tol=1e-10,
        matrix_free=True,
        max_iter_linear=8000,
        cg_solver="bicgstab",
        return_report=True,
    )


@functools.lru_cache(maxsize=None)
def _fem_solve_classical_with_report(
    n_cells: int, order: int, mu_key: tuple[float, ...], source
) -> tuple[EllipticFEscheme, SolveReport]:
    return fem_solve_classical_uncached(n_cells, order, scimba.xp.array(mu_key), source)


def fem_solve_classical(
    n_cells: int, order: int, mu: scimba.xp.ndarray, source
) -> EllipticFEscheme:
    """A plain matrix-free (BiCGSTAB) FEM solve, no network.

    Cached by ``(n_cells, order, mu, source)``, like
    ``advection_problem.fem_solve_classical``. ``n_cells > 18`` at
    ``order=2`` OOMs on an 8GB GPU -- see the module docstring. Does not by
    itself say whether BiCGSTAB actually converged -- see
    :func:`fem_solve_classical_report`, backed by this same cached solve.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``, scalar.

    Returns:
        The solved assembler.
    """
    return _fem_solve_classical_with_report(
        n_cells, order, tuple(float(m) for m in mu), source
    )[0]


def fem_solve_classical_report(
    n_cells: int, order: int, mu: scimba.xp.ndarray, source
) -> SolveReport:
    """The BiCGSTAB :class:`SolveReport` for the same (cached) solve as :func:`fem_solve_classical`.

    A single call solves and caches ``(scheme, report)`` together, so asking
    for the report never re-solves and asking for the scheme (via
    :func:`fem_solve_classical`) never discards the report -- both read the
    same cache entry, keyed the same way. See CLAUDE.md's "measure, don't
    assume convergence" reasoning: a Krylov solve can silently fail to
    converge (see the module docstring's CG-vs-BiCGSTAB story), so callers
    that care should log ``.converged``/``.residual``, not assume them.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``, scalar.

    Returns:
        The report (``.converged``, ``.residual``, ``.n_iter``).
    """
    return _fem_solve_classical_with_report(
        n_cells, order, tuple(float(m) for m in mu), source
    )[1]


# ==========================================================================
# Section 4 -- the study (fixed_mu_fem_patchwise.py)
# ==========================================================================

# The PDE, its parameters (MUS), the mesh, the solver constraints and the
# manufactured source/reference live in Section 3 above.

#: Only order=2 is numerically feasible here -- see the comment block of Section 3.
ORDERS = (2,)

#: Kept small: n_dofs and per-seed training cost both grow fast with
#: n_cells. ⚠ The per-n_cells timing this comment used to cite (65s/170s at
#: n_cells=2/4) was measured under Adam and is now STALE: switching to MFENG
#: (see build_training) changes the cost profile completely -- see
#: N_EPOCHS's own comment. Not re-measured per n_cells yet; n_cells=8 was
#: excluded under Adam and has not been retried under MFENG either. 3 is
#: kept (no longer excluded for a time-budget reason that no longer applies
#: as stated).
#: ⚠ Defaults of THIS file = the manuscript's best run (n_cells=4, mu=left, seeds 1-3,
#: ``rtol=1e-2``, see ``_DEFAULT_OPTIMIZER_KWARGS``). The full protocol of the study was
#: ``N_CELLS_LIST=2,3,4``, all three mu (``MU_LABELS=""``) and ``N_SEEDS=20``.
N_CELLS_LIST = (4,)

#: Smaller than the 1D studies' 6000: kept as a first working value, not
#: re-tuned -- a probe at 30000 (5x) showed no effect on the plateaued seeds
#: (see the scimba git history), so the plateau is not a
#: collocation-coverage artifact and shrinking back the budget was not
#: re-validated against that probe. Untouched by the Adam->MFENG switch.
#: 5000 since 2026-10-29 (with the smaller network and 50 epochs below).
N_COLLOC = 5000

#: ⚠ Re-measured for MFENG (2026-09-27), replacing the old Adam value
#: (1000 steps at learning_rate=0.03) entirely -- the two optimizers have
#: NOTHING in common cost- or convergence-wise, so the old number was not a
#: starting point, it was irrelevant. Measured directly (mu=left, n_cells=2,
#: HIDDEN_SIZES=[16,16], N_COLLOC=6000, one seed, CPU): ~11s to compile, then
#: a STEADY ~12-13s/epoch after that (not the <1s/epoch a 3-epoch probe
#: suggested -- misleading, since CG's own cost grows past the first few
#: epochs; measure on more than a handful of epochs before trusting a rate).
#: Loss fell from 2.2 to 0.26 over the first 26 epochs (~7%/epoch late in
#: that run, not yet plateaued) before the probe's own time budget cut it
#: off -- 60 is an EXTRAPOLATION from that trend (not a measured
#: convergence point) to reach the loss scale CONVERGENCE_TOL targets, giving
#: ~60 * 12.5s =~ 12.5 min/seed at n_cells=2 alone. UNMEASURED at n_cells=3/4,
#: where each epoch's cost (not the epoch COUNT needed) is expected to grow
#: with the FEM space's size. Watch the first few seeds of a real run before
#: trusting this number at the larger n_cells.
N_EPOCHS = 60  # superseded just below by the retained configuration

#: ⚠ The ~5.6h estimate this used to carry was Adam-specific and does NOT
#: transfer -- at the measured ~12.5 min/seed for n_cells=2 ALONE (see
#: N_EPOCHS), 3 mu x 3 n_cells x 20 seeds could run from a few hours to well
#: over a day depending entirely on how n_cells=3/4's per-epoch cost scales,
#: which is UNMEASURED. Do not launch the full grid unwatched: start with a
#: small MU_LABELS/N_SEEDS override (below) to get a real per-n_cells timing
#: from this machine before committing to the full sweep.
N_SEEDS = 3

#: Overnight-budget overrides (defaults = the protocol): number of seeds per
#: point and a comma-separated subset of ``MUS`` labels.
N_SEEDS = int(os.environ.get("N_SEEDS", N_SEEDS))
MU_LABELS = tuple(filter(None, os.environ.get("MU_LABELS", "left").split(",")))

#: More overnight-budget overrides: a comma-separated ``N_CELLS_LIST`` and a
#: wall-clock DEADLINE (unix time) after which no NEW (n_cells, mu) point is
#: started -- the point in progress always finishes, so every aggregate
#: covers all ``N_SEEDS`` seeds.
N_CELLS_LIST = (
    tuple(int(n) for n in os.environ.get("N_CELLS_LIST", "").split(",") if n)
    or N_CELLS_LIST
)
#: 50 epochs (70 until 2026-10-29; the 3D loss study of 2026-10-04 retained 1000
#: under MFENG, the loss of its good seeds still decreasing at 200 and 500).
#: Dense ENG at n_cells=4: ~0.3 s per epoch on a laptop CPU.
N_EPOCHS = int(os.environ.get("N_EPOCHS", 50))
N_COLLOC = int(os.environ.get("N_COLLOC", N_COLLOC))

#: Solve inside the training loss with the assembled Jacobian and LU (default),
#: see build_training: 0.28 s per epoch, the same on every seed. The
#: matrix-free BiCGSTAB (``TRAIN_MATRIX_FREE=1``) took 0.44 s, and its
#: iteration count follows the conditioning of the current basis: 14 of 70
#: epochs at 1.6 s on one seed out of three (the line search solves its ten
#: trial steps in one vmap, which waits for the slowest).
TRAIN_MATRIX_FREE = os.environ.get("TRAIN_MATRIX_FREE", "0") != "0"

#: Tolerance of the Galerkin solve inside the training loss, which is also the tolerance of the
#: BiCGSTAB solves of the implicit-differentiation adjoint (one per MFENG CG iteration). The
#: default 1e-10 matches the classical/final solves; a looser value (e.g. ``TRAIN_TOL=1e-6``)
#: cuts the inner BiCGSTAB iterations -- the dominant cost of an epoch -- roughly in half.
TRAIN_TOL = float(os.environ.get("TRAIN_TOL", "1e-10"))

#: Start every solve of the training loss, forward and adjoint, where the
#: previous epoch ended (the space's ``warm_state``, as in the FWI). On by
#: default with the matrix-free BiCGSTAB only: a direct solve ignores its
#: start, and the state costs one more evaluation per epoch.
WARM_START = os.environ.get("WARM_START", "1" if TRAIN_MATRIX_FREE else "0") != "0"

DEADLINE = float(os.environ.get("DEADLINE", "inf"))

#: Cells per axis of the classical FEM the learned basis is compared with at the
#: end (Jacobi- and multigrid-preconditioned FGMRES). The classical 3D Q2
#: residual holds all cells at once: measured 15 GB at 24^3, 27 GB at 32^3
#: (~0.63 MB per cell); 40^3 (~47 GB estimated) was killed on a 39 GB laptop,
#: 32 fits. The multigrid halves the count down to 2.
N_CELLS_CLASSICAL = int(os.environ.get("N_CELLS_CLASSICAL", 32))

#: A run below this loss has "reached the loss threshold". Calibrated under
#: Adam (mu=left, n_cells=3, order=2, 5 seeds): seeds with a strong gain had
#: loss_final in [1.56e-2, 3.91e-2], plateaued ones in [1.56, 1.77]. The
#: THRESHOLD may still be meaningful under MFENG (same loss units, same
#: PDE), but this has not been re-checked against real MFENG loss_final
#: values yet -- revisit once a sweep has run.
CONVERGENCE_TOL = 5e-2

#: Hidden layers of the (single, whole-domain) network: [8, 10, 8]
#: (219 parameters; [10, 10, 10], 271 parameters, until 2026-10-29). The study used the 1D patchwise study's [16, 16]
#: (353 here); shrinking it against the ENG OOM was pointless, the OOM came
#: from the jacrev of d dofs / d theta (see the module docstring).
HIDDEN_SIZES = [8, 10, 8]

#: Capacity-study override (default = the protocol above): comma-separated
#: hidden-layer widths, e.g. ``HIDDEN_SIZES=32,32``.
HIDDEN_SIZES = [
    int(w) for w in os.environ.get("HIDDEN_SIZES", "").split(",") if w
] or HIDDEN_SIZES

#: Optimizer-setting override (default: a line-search grid of 5 steps instead
#: of 10, which drops the 5 smallest trial steps; the other ENG defaults),
#: ``;``-separated ``name=value`` pairs forwarded to ``Projector`` and from there
#: to ``ENGOptimizer``, e.g. ``OPTIMIZER_KWARGS="matrix_regularization=1e-6"``.
#: Values are parsed as int, then float, then kept as strings (``linesearch``).
#: (The MFENG settings of the earlier runs,
#: ``maxit``, ``rtol``, do not apply to ENG.)
_DEFAULT_OPTIMIZER_KWARGS = "nb_max_steps=5"


def _parse_optimizer_kwargs(spec: str) -> dict:
    """Parse ``"a=1;b=1e-3;c=armijo"`` into ``{"a": 1, "b": 0.001, "c": "armijo"}``.

    ``;`` and not ``,``: ``sbatch --export`` splits its value on commas.

    Args:
        spec: The ``;``-separated ``name=value`` pairs (may be empty).

    Returns:
        The keyword dictionary.
    """
    out: dict = {}
    for item in filter(None, spec.split(";")):
        name, value = item.split("=", 1)
        for cast in (int, float, str):
            try:
                out[name] = cast(value)
                break
            except ValueError:
                continue
    return out


OPTIMIZER_KWARGS = _parse_optimizer_kwargs(
    os.environ.get("OPTIMIZER_KWARGS", _DEFAULT_OPTIMIZER_KWARGS)
)

#: Decreasing regularization warm-up, ``"start:epochs"``: ``matrix_regularization`` starts at
#: ``start`` and decays geometrically to its final value over ``epochs`` epochs (a damping that
#: acts as a soft trust region). Without it, ~20-50 % of the seeds stall for good: an overshooting
#: first natural-gradient step saturates the ``tanh`` of the multiplier, the gradient is exactly
#: zero and the CG returns at once.
#: ``REG_WARM=""`` disables it. The regularization is a traced leaf of the optimizer: changing
#: it from the loop costs no recompilation.
REG_WARM = os.environ.get("REG_WARM", "1e-2:30")

#: Dense ENG, not an option: see the module docstring (MFENG cannot run through
#: the implicit solve; ``"Adam"``, ``"L-BFGS"``... plateau higher).
OPTIMIZER_NAME = "ENG"

#: Which multiplier the basis carries: ``"exp2tanh"`` (``exp(A tanh N)``, bounded and
#: strictly positive, the retained default -- see :func:`multiplier`) or ``"affine"``
#: (``2 + 0.1 N``, the historical default). Set from the command line in
#: ``__main__``, same convention as
#: ``../advection_problem_1D/first_study/fixed_mu_fem_patchwise.py``.
MULTIPLIER_KIND = "exp2tanh"

#: Amplitude ``A`` of the ``"exp2tanh"`` multiplier, ``exp(A tanh N)`` (default 6; the
#: historical value 2 gave the name and a ~1e-3 loss plateau, 6 covers the needed range). The multiplier varies by at most ``exp(2A)`` over the domain (55 for A=2); the
#: manufactured solution's corner layer needs ``u / q`` to vary by ~(1/delta)^3 ~ 6000.
MULT_AMP = float(os.environ.get("MULT_AMP", "6.0"))

#: Per-layer weight-norm cap, as a multiple of the layer's initial Frobenius
#: norm -- 16 (retained default; with A=6 and the warm-up, 4 is too constraining and 8 worse
#: than 16 at 200 epochs), ``None`` leaves the network unbounded; a float routes
#: :func:`build_net` through ``bounded_mlp_factory`` (see
#: ``../advection_problem_1D/capacity_study/common/bounded_mlp.py``). Set
#: from the command line in ``__main__``, same convention as
#: ``capacity_study/budget_study/run_budget_study.py``'s own ``--kappa``.
KAPPA = 16.0

# ── The learnable basis -- same multiplier choice as the 1D patchwise study ─


def multiplier(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``2.0 + 0.1 N`` (default) or ``exp(2 tanh N)``, see ``MULTIPLIER_KIND``."""
    if MULTIPLIER_KIND == "exp2tanh":
        return scimba.xp.exp(MULT_AMP * scimba.xp.tanh(u[0]))
    return 2.0 + 0.1 * u[0]


@functools.lru_cache(maxsize=None)
def _enriched_of(order: int):
    """``m(x) L_k(x)`` for one order, built ONCE (see ``advection_problem._lagrange_of``)."""

    def enriched(u, y, i, mesh):
        return local_lagrange_basis(y, i, mesh, order=order, out_dim=1) * multiplier(u)

    return enriched


def build_net(key) -> MLP:
    """The (whole-domain) network: plain ``MLP``, or bounded when ``KAPPA`` is set.

    Args:
        key: PRNG key for the network's initialization.

    Returns:
        The network, ``in_size=DIM``, ``out_size=1``, ``hidden_sizes=HIDDEN_SIZES``.
    """
    ctor = MLP if KAPPA is None else bounded_mlp_factory(KAPPA)
    return ctor(in_size=DIM, out_size=1, hidden_sizes=HIDDEN_SIZES, key=key)


def learned_variables(net: MLP, n_cells: int, order: int) -> VariablesFE:
    """The same FE space as the classical one, whose local basis carries ``net``.

    Args:
        net: The (whole-domain) network, from :func:`build_net`.
        n_cells: Cells per axis.
        order: Local polynomial degree.

    Returns:
        The variables.
    """
    basis = PatchwiseParametricBasis(
        nb_basis=(order + 1) ** DIM,
        out_dim=1,
        mesh=build_mesh(n_cells, order),
        patchwise_parametric_function=net,
        local_basis=_enriched_of(order),
        basis_type="scalar",
        use_local_coords=False,
    )
    return VariablesFE(basis=basis, nb_variables=1)


def n_network_params(variables: VariablesFE) -> int:
    """Total number of parameters of the network the variables carry.

    Args:
        variables: Variables built by :func:`learned_variables`.

    Returns:
        The parameter count.
    """
    net = variables.trial_basis.patchwise_parametric_function
    return sum(int(scimba.xp.size(p)) for p in scimba.tree_util.tree_leaves(net))


# ── Training setup, shared by the runs and the sanity checks ──────────────────


def build_training(domain, mu, source, variables: VariablesFE, order: int):
    """Assembler, approximation space, sampler and projector for one instance.

    Args:
        domain: The cube.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        variables: Variables built by :func:`learned_variables`.
        order: Local polynomial degree (unused here, kept for signature
            symmetry with the DG studies).

    Returns:
        ``(projector, space, sampler)``.
    """
    del order
    assembler = EllipticFEscheme(weak_model(mu, source), variables)
    # Assembled path by default: the dense Jacobian (729^2 at n_cells=4) is
    # scattered from the element matrices and solved by LU. The matrix-free
    # path (TRAIN_MATRIX_FREE=1) is BiCGSTAB: CG misconverges on this
    # non-symmetric operator.
    space = GalerkinEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1},
        list_assemblers=[assembler],
        model_type="x_dofsl",
        matrix_free=TRAIN_MATRIX_FREE,
        warm_start=WARM_START,
        newton_kwargs=(
            {
                "max_iter": 1,
                "tol": TRAIN_TOL,
                "cg_solver": "bicgstab",
                "max_iter_linear": 8000,
            }
            if TRAIN_MATRIX_FREE
            else {"max_iter": 1, "tol": 1e-6}
        ),
    )
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    # Dense ENG: d dofs / d theta is the implicit -K^-1 dF/dtheta now (the
    # generic jacrev was the OOM), see the module docstring.
    projector = Projector(
        pinn_model(domain, mu, source),
        space,
        sampler,
        optimizer=OPTIMIZER_NAME,
        **OPTIMIZER_KWARGS,
    )
    return projector, space, sampler


# ── Sanity checks ─────────────────────────────────────────────────────────────


def sanity_checks(n_cells: int = 2, order: int = 2) -> None:
    """Check the construction on a small case, before spending a sweep on it.

    - With the network set to zero, the solve gives the classical FEM error
      (``m = 2`` everywhere, so ``phi_k = 2 L_k``: the same space as
      classical, rescaled -- a rescaling of every basis function leaves the
      Galerkin space, hence the solution, unchanged).
    - ``n_theta`` (the trainable parameter count the optimizer works on)
      equals the number of network parameters: nothing but the declared
      weights is optimised.

    Args:
        n_cells: Number of cells per axis of the test mesh.
        order: Local polynomial degree of the test space.

    Raises:
        AssertionError: If one of the checks fails.
    """
    domain = build_domain()
    _, mu = MUS[0]
    source = f_manufactured_of(mu)
    net = build_net(scimba.random.key(0))

    u_exact_fn = u_exact_manufactured_of(mu)
    e_classical = float(
        l2_error(
            assembler=fem_solve_classical(n_cells, order, mu, source),
            u_exact_fn=u_exact_fn,
            relative=True,
        )
    )
    zero_net = scimba.tree_util.tree_map(scimba.xp.zeros_like, net)
    assembler = EllipticFEscheme(
        weak_model(mu, source), learned_variables(zero_net, n_cells, order)
    )
    solved = EllipticFEscheme.solve(
        assembler,
        max_iter=1,
        tol=1e-10,
        matrix_free=True,
        max_iter_linear=8000,
        cg_solver="bicgstab",
    )
    e_zero = float(l2_error(assembler=solved, u_exact_fn=u_exact_fn, relative=True))
    assert abs(e_zero - e_classical) < 1e-2 * e_classical, (e_zero, e_classical)
    print(f"  [ok] zero network: error {e_zero:.3e} vs classical {e_classical:.3e}")

    variables = learned_variables(net, n_cells, order)
    projector, _, _ = build_training(domain, mu, source, variables, order)
    n_theta = projector.optimizer.n_theta
    n_params = n_network_params(variables)
    assert n_theta == n_params, f"n_theta={n_theta} but the network has {n_params}"
    print(f"  [ok] n_theta = {n_theta} = number of network parameters")


#: What a device out of memory raises (`is_out_of_memory` reads its message).
RUNTIME_ERROR = (
    scimba.errors.JaxRuntimeError if scimba.get_backend() == "jax" else RuntimeError
)


# ── Training loop ─────────────────────────────────────────────────────────────

#: Consecutive epochs whose CG exits at 0 iterations after which a run is declared stalled
#: (the gradient is exactly zero: the ``tanh`` of the multiplier is saturated, see REG_WARM).
STALL_EPOCHS = 5


def reg_at(epoch: int, final: float) -> float:
    """Regularization of epoch ``epoch`` under ``REG_WARM``.

    Args:
        epoch: Epoch index.
        final: Regularization after the warm-up.

    Returns:
        The value to use (``final`` when ``REG_WARM`` is empty).
    """
    if not REG_WARM:
        return final
    start, n_warm = REG_WARM.split(":")
    frac = max(0.0, 1.0 - epoch / int(n_warm))
    return final * (float(start) / final) ** frac


def train_projector(
    projector: Projector,
    space,
    key,
    n_epochs: int,
    n_colloc: int,
    eval_every: int = 0,
    on_eval=None,
) -> dict:
    """The training loop: ``Projector.project`` plus the warm-up and per-epoch diagnostics.

    ``Projector.project`` cannot change the optimizer between epochs, hence this loop (same
    ``build_one_step_optim`` step, same best-loss bookkeeping). On top of it: the regularization
    warm-up (``REG_WARM``), the CG iteration count and the wall time of every epoch, stall
    detection, and an optional callback every ``eval_every`` epochs (e.g. the L2 error of the
    best space so far) whose cost is NOT counted in the training time.

    Args:
        projector: The projector from :func:`build_training`.
        space: The initial approximation space.
        key: PRNG key of the collocation points.
        n_epochs: Maximal number of epochs.
        n_colloc: Collocation points per epoch.
        eval_every: Call ``on_eval`` every this many epochs (0: never), and at the last one.
        on_eval: ``best_space -> float``, evaluated outside the timed region.

    Returns:
        ``{"best_space", "best_loss", "history", "stalled", "t_train"}``.
        ``history`` holds numpy arrays ``total``, ``interior``, ``boundary``, ``cg_iters``,
        ``t_epoch`` (one entry per epoch run) and, if ``on_eval`` was given, ``eval_epoch``,
        ``eval_value``, ``eval_t_train`` (cumulative training time at the evaluation).
        ``t_train`` is the sum of the epoch times (the first epoch also compiles the
        jitted step).
    """
    one_step = projector.build_one_step_optim(n_colloc, persistent=WARM_START)
    optimizer = projector.optimizer
    final_reg = float(optimizer.matrix_regularization)
    reg_dtype = optimizer.matrix_regularization.dtype
    maxit = getattr(optimizer, "maxit", -1)
    new_space = best_space = space
    best_loss = None
    total, interior, boundary, cg_hist, t_hist = [], [], [], [], []
    eval_epoch, eval_value, eval_t = [], [], []
    n_zero_cg, stalled = 0, False
    for epoch in range(n_epochs):
        if REG_WARM:
            optimizer.matrix_regularization = scimba.xp.asarray(
                reg_at(epoch, final_reg), dtype=reg_dtype
            )
        t0 = time.time()
        new_loss, new_space, key, optimizer = one_step(new_space, key, optimizer)
        loss = float(new_loss["total"])
        t_hist.append(time.time() - t0)
        total.append(loss)
        interior.append(float(new_loss["interior"][0]))
        boundary.append(
            float(new_loss["boundary"][0]) if "boundary" in new_loss else 0.0
        )
        cg_iters = int(getattr(optimizer, "last_cg_exit", -1))
        cg_hist.append(cg_iters)
        if best_loss is None or loss < float(best_loss["total"]):
            best_loss, best_space = new_loss, new_space
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(
                f"    epoch {epoch:4d} loss {loss:.3e} best {float(best_loss['total']):.3e} "
                f"cg {cg_iters}/{maxit} t_epoch {t_hist[-1]:.1f}s",
                flush=True,
            )
        n_zero_cg = n_zero_cg + 1 if cg_iters == 0 else 0
        last = epoch == n_epochs - 1 or n_zero_cg >= STALL_EPOCHS
        if (
            on_eval is not None
            and eval_every
            and ((epoch + 1) % eval_every == 0 or last)
        ):
            eval_epoch.append(epoch)
            eval_value.append(float(on_eval(best_space)))
            eval_t.append(sum(t_hist))
            print(f"    eval epoch {epoch}: errL2 {eval_value[-1]:.3e}", flush=True)
        if n_zero_cg >= STALL_EPOCHS:
            stalled = True
            print(
                f"    STALLED at epoch {epoch} (CG exits at 0 iterations)", flush=True
            )
            break
    history = {
        "total": np.asarray(total),
        "interior": np.asarray(interior),
        "boundary": np.asarray(boundary),
        "cg_iters": np.asarray(cg_hist),
        "t_epoch": np.asarray(t_hist),
    }
    if on_eval is not None:
        history |= {
            "eval_epoch": np.asarray(eval_epoch),
            "eval_value": np.asarray(eval_value),
            "eval_t_train": np.asarray(eval_t),
        }
    return {
        "best_space": best_space,
        "best_loss": best_loss,
        "history": history,
        "stalled": stalled,
        "t_train": sum(t_hist),
    }


# ── Solving ────────────────────────────────────────────────────────────────────


def run_seed(
    domain,
    n_cells: int,
    order: int,
    mu: scimba.xp.ndarray,
    source,
    seed: int,
    u_exact_fn,
    e_classical: float,
    classical_converged: bool,
    classical_residual: float,
    classical_times: tuple[float, float, float],
    eval_every: int = 0,
) -> tuple[EllipticFEscheme, dict, dict]:
    """Build, train (ONE seed, no retry) and solve the enriched basis.

    Args:
        domain: The cube.
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        seed: This run's seed (1-based). ``key(seed)`` is built fresh
            here, same convention as the 1D studies.
        u_exact_fn: The reference, from
            :func:`u_exact_manufactured_of`.
        e_classical: The already-computed classical FEM error, repeated on
            this row so it is self-contained.
        classical_converged: The classical solve's own ``SolveReport.converged``
            (from :func:`fem_solve_classical_uncached`),
            likewise repeated on this row.
        classical_residual: The classical solve's final residual, likewise
            repeated.
        classical_times: ``(wall, compile, run)`` seconds of the classical
            solve, likewise repeated.
        eval_every: If positive, the relative L2 error of the best space so far is
            computed every this many epochs (outside the timed region) and returned in
            ``history`` (``eval_epoch``, ``eval_value``, ``eval_t_train``).

    Returns:
        ``(solved assembler, row, history)``, ``row`` the per-seed results
        minus source/mu_label/order/n_cells (filled in by the caller);
        ``history`` the per-epoch curves of :func:`train_projector` (numpy arrays
        ``total``, ``interior``, ``boundary``, ``cg_iters``, ``t_epoch``).
    """
    key = scimba.random.key(seed)
    key, net_key = scimba.random.split(key)

    def _build():
        variables = learned_variables(build_net(net_key), n_cells, order)
        return build_training(domain, mu, source, variables, order)

    (projector, space, sampler), t_build = timed(_build)

    key, sample_dict = sampler.sample(key, N_COLLOC)
    loss_initial = float(projector.evaluate_loss(space, sample_dict))

    def _solve_error(space_now) -> float:
        out = EllipticFEscheme.solve(
            space_now.assemblers[0],
            max_iter=1,
            tol=1e-10,
            matrix_free=True,
            max_iter_linear=8000,
            cg_solver="bicgstab",
        )
        return float(l2_error(assembler=out, u_exact_fn=u_exact_fn, relative=True))

    # t_train is the sum of the epoch times, the first one including the
    # compilation of the jitted step (the optional error evaluations are not
    # counted).
    trained = train_projector(
        projector,
        space,
        key,
        N_EPOCHS,
        N_COLLOC,
        eval_every=eval_every,
        on_eval=_solve_error if eval_every else None,
    )
    t_train = trained["t_train"]
    if eval_every:
        # The evaluations compiled the solve: forget it, so that the final solve below
        # reports its own compilation like in an unevaluated run.
        scimba.clear_caches()

    # matrix_free=True, cg_solver="bicgstab": see the comment block of Section 3 --
    # the plain CG-based Krylov solver silently fails to converge on this
    # non-symmetric operator. return_report=True: this is an ITERATIVE
    # solver, so log whether it actually converged rather than assume it --
    # see the module docstring's loss_threshold_reached-vs-*_solver_converged
    # distinction.
    # The solve is part of the learned method's cost, timed with its own
    # compilation.
    def _solve():
        out = EllipticFEscheme.solve(
            trained["best_space"].assemblers[0],
            max_iter=1,
            tol=1e-10,
            matrix_free=True,
            max_iter_linear=8000,
            cg_solver="bicgstab",
            return_report=True,
        )
        scimba.block_until_ready(out)
        return out

    (solved, report), t_solve = timed(_solve)

    loss = trained["best_loss"]
    loss_final = float(loss["total"])
    history = trained["history"]
    e_learned = float(l2_error(assembler=solved, u_exact_fn=u_exact_fn, relative=True))

    # Every seed rebuilds its assembler/projector, so the executables never hit a
    # cross-seed cache anyway; left uncleared they pile up on the GPU and the
    # sweep died with CUDA_ERROR_OUT_OF_MEMORY at (mu=left, n_cells=4, seed 7)
    # -- same fix as the 1D studies.
    scimba.clear_caches()

    row = {
        "seed": seed,
        "n_colloc": N_COLLOC,
        "n_epochs": N_EPOCHS,
        "epochs_run": len(history["total"]),
        "stalled": trained["stalled"],
        "device": scimba.default_backend(),
        "n_dofs": solved.variables.ndof_linear,
        "n_params": n_network_params(solved.variables),
        "errL2_classical": e_classical,
        "errL2_learned": e_learned,
        "gain": e_classical / e_learned,
        "classical_solver_converged": classical_converged,
        "classical_solver_residual": classical_residual,
        "learned_solver_converged": bool(report.converged),
        "learned_solver_residual": float(report.residual),
        "loss_initial": loss_initial,
        "loss_interior": float(loss["interior"][0]),
        "loss_boundary": float(loss.get("boundary", [0.0])[0]),
        "loss_final": loss_final,
        "loss_threshold_reached": loss_final < CONVERGENCE_TOL,
        "epoch_best": int(history["total"].argmin()),
        "loss_at_half": float(history["total"][len(history["total"]) // 2]),
        "t_build": t_build,
        "t_train": t_train,
        "t_solve": t_solve,
        # Everything the learned method pays: build + training + final solve.
        "t_total": t_build + t_train + t_solve,
        "t_classical": classical_times[0],
        "t_classical_compile": classical_times[1],
        "t_classical_run": classical_times[2],
    }
    return solved, row, history


def is_out_of_memory(err: Exception) -> bool:
    """Whether a JAX runtime error is a device OOM (CUDA or ROCm wording).

    Args:
        err: The exception.

    Returns:
        True for an out-of-memory error.
    """
    text = str(err).lower()
    return any(
        marker in text
        for marker in ("resource_exhausted", "out of memory", "failed to allocate")
    )


#: What a measurement that ran out of memory raises in the parent process.
MEASURE_ERRORS = (RUNTIME_ERROR, MemoryError)


# ── Cold measurements ───────────────────────────────────────────────────────
#
# Every timed measurement (each classical solve, each learned seed) runs in a
# NEW Python process, so it pays all of its own set-up: mesh geometry, the
# assembly plan, quadrature tables, compilation. Rebuilding the scheme and
# clearing the compiled programs in one process is not enough: at 16^3 the
# multigrid set-up fell from 3.3 s alone to 1.5 s after a Jacobi run, the
# second method reusing what the first had built.


def _in_fresh_process(fn: Callable, *args: Any) -> Any:
    """Run ``fn(*args)`` in a new Python process and return its result.

    Args:
        fn: A module-level function (it is pickled by name).
        *args: Its arguments (picklable).

    Returns:
        What ``fn`` returns.

    Raises:
        MemoryError: The process ran out of memory (an OOM it reported, or a
            process killed by the system).
    """
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=context) as pool:
        try:
            out = pool.submit(fn, *args).result()
        except BrokenProcessPool as err:
            raise MemoryError(
                "the measuring process died (out of memory, or it could not start)"
            ) from err
    if isinstance(out, dict) and "oom" in out:
        raise MemoryError(out["oom"])
    return out


def _oom_guard(fn: Callable, *args: Any) -> Any:
    """``fn(*args)``, a device OOM returned as ``{"oom": message}``.

    Args:
        fn: The measurement.
        *args: Its arguments.

    Returns:
        What ``fn`` returns, or ``{"oom": message}``.
    """
    try:
        return fn(*args)
    except RUNTIME_ERROR as err:
        if not is_out_of_memory(err):
            raise
        return {"oom": str(err)}


def _cold_classical(n_cells: int, order: int, mu_key: tuple[float, ...]) -> dict:
    """:func:`solve_classical_timed`, in the measuring process.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu_key: The transport coefficients, as floats.

    Returns:
        Its row (or ``{"oom": message}``).
    """
    mu = scimba.xp.array(mu_key)
    return _oom_guard(
        solve_classical_timed,
        n_cells,
        order,
        mu,
        f_manufactured_of(mu),
        u_exact_manufactured_of(mu),
    )


def _cold_preconditioned(
    n_cells: int, order: int, mu_key: tuple[float, ...], kind: str
) -> dict:
    """:func:`solve_classical_preconditioned`, in the measuring process.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu_key: The transport coefficients, as floats.
        kind: ``"Jacobi"`` or ``"MG"``.

    Returns:
        Its row (or ``{"oom": message}``).
    """
    mu = scimba.xp.array(mu_key)
    return _oom_guard(
        solve_classical_preconditioned,
        n_cells,
        order,
        mu,
        f_manufactured_of(mu),
        u_exact_manufactured_of(mu),
        kind,
    )


def _cold_seed(settings: dict, *args: Any) -> dict:
    """:func:`run_seed` without its domain/source arguments, in the measuring process.

    Args:
        settings: The module settings set from the command line
            (``MULTIPLIER_KIND``, ``KAPPA``), which a new process does not see.
        *args: ``(n_cells, order, mu_key, seed, e_classical,
            classical_converged, classical_residual, classical_times)``.

    Returns:
        The seed's row and history, as ``{"row": ..., "history": ...}`` (or
        ``{"oom": message}``).
    """
    globals().update(settings)
    n_cells, order, mu_key, seed, *classical = args
    mu = scimba.xp.array(mu_key)

    def _run() -> dict:
        _, row, history = run_seed(
            build_domain(),
            n_cells,
            order,
            mu,
            f_manufactured_of(mu),
            seed,
            u_exact_manufactured_of(mu),
            *classical,
        )
        return {"row": row, "history": history}

    return _oom_guard(_run)


def solve_classical_timed(
    n_cells: int, order: int, mu: scimba.xp.ndarray, source, u_exact_fn
) -> dict:
    """Solve classically twice: the first call pays compilation, the second not.

    Run in its own process (:func:`_cold_classical`), so the first call pays
    every set-up and compilation, like each learned seed does. The
    weak model is reused between the two calls (see
    ``_weak_model_cached``), so the second call is the
    pure execution time. Both are reported: ``t_classical`` is what a single
    cold solve costs, ``t_classical_run`` what each further solve of the same
    problem costs.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        u_exact_fn: The reference.

    Returns:
        The entries ``n_dofs``, ``errL2_classical``,
        ``classical_solver_converged``, ``classical_solver_residual``,
        ``t_classical`` (cold call), ``t_classical_compile`` (cold minus warm),
        ``t_classical_run`` (warm call).
    """
    scimba.clear_caches()

    def _classical():
        out = fem_solve_classical_uncached(n_cells, order, mu, source)
        scimba.block_until_ready(out)
        return out

    _, t_cold = timed(_classical)
    (classical, report), t_run = timed(_classical)
    return {
        "n_dofs": classical.variables.ndof_linear,
        "errL2_classical": float(
            l2_error(assembler=classical, u_exact_fn=u_exact_fn, relative=True)
        ),
        "classical_solver_converged": bool(report.converged),
        "classical_solver_residual": float(report.residual),
        "t_classical": t_cold,
        "t_classical_compile": max(t_cold - t_run, 0.0),
        "t_classical_run": t_run,
    }


def run_point(
    domain,
    source_name: str,
    source,
    mu_label: str,
    mu: scimba.xp.ndarray,
    order: int,
    n_cells: int,
    u_exact_fn,
) -> None:
    """Run N_SEEDS independent trainings for one point, print per-seed + aggregate.

    Args:
        domain: The cube.
        source_name: Label of the source.
        source: ``x -> f(x)``.
        mu_label: Label of the mu instance.
        mu: ``(2,)``, this instance's transport coefficients.
        order: Local polynomial degree.
        n_cells: Cells per axis.
        u_exact_fn: The reference.
    """
    mu_key = tuple(float(m) for m in mu)
    baseline = _in_fresh_process(_cold_classical, n_cells, order, mu_key)
    e_classical = baseline["errL2_classical"]
    classical_times = (
        baseline["t_classical"],
        baseline["t_classical_compile"],
        baseline["t_classical_run"],
    )
    t_classical, t_classical_compile, t_classical_run = classical_times
    # Iterative matrix-free solver (BiCGSTAB): log whether it actually
    # converged, never assume it -- see the module docstring.
    classical_converged = baseline["classical_solver_converged"]
    classical_residual = baseline["classical_solver_residual"]
    if not classical_converged:
        print(
            f"    [!] classical solve did NOT converge (residual="
            f"{classical_residual:.2e})",
            flush=True,
        )

    context = {
        "source": source_name,
        "mu_label": mu_label,
        "mu_0": float(mu[0]),
        "mu_1": float(mu[1]),
        "order": order,
        "n_cells": n_cells,
    }

    rows = []
    for seed in range(1, N_SEEDS + 1):
        settings = {"MULTIPLIER_KIND": MULTIPLIER_KIND, "KAPPA": KAPPA}
        row = _in_fresh_process(
            _cold_seed,
            settings,
            n_cells,
            order,
            mu_key,
            seed,
            e_classical,
            classical_converged,
            classical_residual,
            classical_times,
        )["row"]
        row = {**context, **row}
        rows.append(row)
        if not row["learned_solver_converged"]:
            print(
                f"    [!] seed={seed} learned solve did NOT converge (residual="
                f"{row['learned_solver_residual']:.2e})",
                flush=True,
            )
        print(
            f"    seed={seed} errL2={row['errL2_learned']:.3e} "
            f"loss_final={row['loss_final']:.2e} "
            f"threshold_reached={row['loss_threshold_reached']} "
            f"t_train={row['t_train']:.1f}s",
            flush=True,
        )

    errs = [r["errL2_learned"] for r in rows]
    losses = [r["loss_final"] for r in rows]
    agg_row = {
        **context,
        "n_dofs": rows[0]["n_dofs"],
        "n_params": rows[0]["n_params"],
        "n_colloc": N_COLLOC,
        "n_epochs": N_EPOCHS,
        "device": rows[0]["device"],
        "n_seeds": len(rows),
        "seeds": ";".join(str(r["seed"]) for r in rows),
        "errL2_classical": e_classical,
        "classical_solver_converged": classical_converged,
        "classical_solver_residual": classical_residual,
        "errL2_learned_mean": statistics.mean(errs),
        "errL2_learned_std": statistics.stdev(errs) if len(errs) > 1 else 0.0,
        "errL2_learned_min": min(errs),
        "errL2_learned_max": max(errs),
        "errL2_learned_median": statistics.median(errs),
        "gain_best": e_classical / min(errs),
        "n_threshold_reached": sum(1 for r in rows if r["loss_threshold_reached"]),
        "n_learned_solver_converged": sum(
            1 for r in rows if r["learned_solver_converged"]
        ),
        "n_stalled": sum(1 for r in rows if r["stalled"]),
        "loss_final_best": min(losses),
        "loss_final_mean": statistics.mean(losses),
        "loss_final_std": statistics.stdev(losses) if len(losses) > 1 else 0.0,
        "t_build_mean": statistics.mean(r["t_build"] for r in rows),
        "t_train_mean": statistics.mean(r["t_train"] for r in rows),
        "t_solve_mean": statistics.mean(r["t_solve"] for r in rows),
        "t_classical": t_classical,
        "t_classical_compile": t_classical_compile,
        "t_classical_run": t_classical_run,
    }
    _LEARNED_ROWS.append(agg_row)
    print(
        f"  -> errL2_classical={e_classical:.3e}  errL2_learned "
        f"mean={agg_row['errL2_learned_mean']:.3e} "
        f"min={agg_row['errL2_learned_min']:.3e}  gain_best={agg_row['gain_best']:.2f}  "
        f"{agg_row['n_threshold_reached']}/{N_SEEDS} threshold_reached  "
        f"{agg_row['n_learned_solver_converged']}/{N_SEEDS} solver_converged  "
        f"t_classical={t_classical:.1f}s (compile {t_classical_compile:.1f}s "
        f"+ run {t_classical_run:.3f}s)",
        flush=True,
    )


# ── Final comparison: classical FEM on a fine mesh (Jacobi, multigrid), a PINN ─

#: The aggregate rows of the learned runs, for the final table.
_LEARNED_ROWS: list[dict] = []


def solve_classical_preconditioned(
    n_cells: int, order: int, mu: scimba.xp.ndarray, source, u_exact_fn, kind: str
) -> dict:
    """The classical FEM (no network) solved by FGMRES, Jacobi or multigrid.

    Args:
        n_cells: Cells per axis.
        order: Local polynomial degree.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        u_exact_fn: The reference.
        kind: ``"Jacobi"`` (coloured Jacobi) or ``"MG"`` (geometric
            multigrid, damped Jacobi smoother, halving down to 2 cells).

    Returns:
        ``n_dofs``, ``errL2``, ``t_setup`` (preconditioner), ``t_solve``
        (compilation included), ``n_iter`` (FGMRES), ``converged``.
    """
    model = _weak_model_cached(tuple(float(m) for m in mu), source)

    def scheme_of(counts) -> EllipticFEscheme:
        cells = int(np.atleast_1d(counts)[0])
        return EllipticFEscheme(model, fem_classical_variables(cells, order))

    scimba.clear_caches()
    t0 = time.perf_counter()
    scheme = scheme_of(n_cells)
    if kind == "Jacobi":
        preconditioner = coloured_jacobi(scheme)
    else:
        n_levels, cells = 1, n_cells
        while cells % 2 == 0 and cells // 2 >= 2:
            n_levels, cells = n_levels + 1, cells // 2
        preconditioner = MG(
            build_hierarchy_structured(scheme_of, (n_cells,) * DIM, n_levels),
            DampedJacobiSmoother(omega=0.6),
            nu_pre=2,
            nu_post=2,
        )
    t_setup = time.perf_counter() - t0
    # FGMRES: the operator is not symmetric (advection).
    solver = LinearKrylov(
        tol=1e-10, cg_solver="fgmres:50", preconditioner=preconditioner,
        max_iter_linear=2000,
    )  # fmt: skip
    t0 = time.perf_counter()
    solved, report = EllipticFEscheme.solve(scheme, solver=solver, return_report=True)
    scimba.block_until_ready(solved.variables.dofsl)
    t_solve = time.perf_counter() - t0
    return {
        "n_dofs": solved.variables.ndof_linear,
        "errL2": float(
            l2_error(assembler=solved, u_exact_fn=u_exact_fn, relative=True)
        ),
        "t_setup": t_setup,
        "t_solve": t_solve,
        "n_iter": int(report.n_linear),
        "converged": bool(report.converged),
    }


#: ENG epochs of the PINN line of the final comparison (weak Dirichlet,
#: [12, 12, 12, 12]: 2.2e-4 after 1200 epochs, 40 s; [20, 20, 20]: 7.8e-5
#: after 600 epochs, 47 s; see advection_3D_pinn_bc_study.py).
PINN_EPOCHS = int(os.environ.get("PINN_EPOCHS", 1200))
#: Interior collocation points per PINN epoch, resampled at every epoch.
PINN_COLLOC = 6000
#: Boundary points per PINN epoch, split over the 6 faces.
PINN_BC_COLLOC = 1000
#: Weight of the boundary residuals in the PINN loss (600 epochs, [20, 20, 20]:
#: 1 gives 4.4e-4, 10 gives 2.1e-4, 100 gives 7.8e-5).
PINN_BC_WEIGHT = 100.0
#: The PINN's MLP. With the strong condition (dirichlet_multiplier) the wider
#: networks stalled near 3e-2; with the weak one they train best.
PINN_HIDDEN = [12, 12, 12, 12]
#: Cells per axis of the Gauss quadrature that measures the PINN's L2 error.
PINN_ERROR_CELLS = 8


def dirichlet_multiplier(
    u: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """``u prod_i x_i (1 - x_i)``: the network output, zero on the 6 faces.

    The strong variant of advection_3D_pinn_bc_study.py; :func:`solve_pinn`
    imposes the condition weakly.

    Args:
        u: The network output at ``x``.
        x: Physical point, ``(3,)``.

    Returns:
        The PINN's value at ``x``.
    """
    return u * scimba.xp.prod(x * (1.0 - x))


def solve_pinn(mu: scimba.xp.ndarray, source, u_exact_fn) -> dict:
    """A PINN for the same PDE: MLP, Dirichlet imposed weakly, dense ENG.

    The strong residual is :class:`GeneralElliptic` (same ``A``, ``b``, ``f``
    as :func:`weak_model`), the boundary condition ``u = 0`` a Robin residual
    (``alpha = 0``, ``beta = 1``) on each face, weighted ``PINN_BC_WEIGHT`` in
    the loss, on ``PINN_BC_COLLOC`` boundary points per epoch. The
    relative L2 error is the formula of ``l2_error``, on the Gauss quadrature
    of a ``PINN_ERROR_CELLS^3`` mesh (order 2 rule, 216 points per cell).

    Args:
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        u_exact_fn: The reference.

    Returns:
        ``errL2``, ``t_train`` (set-up, compilation and training), ``n_params``,
        ``loss``.
    """
    scimba.clear_caches()
    t0 = time.perf_counter()
    domain = build_domain()
    net = MLP(
        in_size=DIM, out_size=1, hidden_sizes=PINN_HIDDEN, key=scimba.random.key(0)
    )
    space = ApproximationSpace({"x": DIM}, [(net, "scalar", None)], model_type="x")
    model = GeneralElliptic(
        main_domain=domain,
        model_type="x",
        f_rhs=lambda x: source(x)[None],
        bc="weak",  # Robin alpha=0, beta=1 on every face: u = 0
        A=EPS * scimba.xp.eye(DIM),  # jnp: a numpy A fails in the Robin residual
        b=b_of(mu),
    )
    weights = {
        label: [PINN_BC_WEIGHT if isinstance(r, BoundaryResidual) else 1.0] * r.size
        for label, r in model.physical_residuals.items()
    }
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    projector = Projector(
        model,
        space,
        sampler,
        optimizer="ENG",
        weights=weights,
        matrix_regularization=1e-6,
    )
    # verbose: one line per 1000 epochs instead of a progress bar.
    _, projector = projector.project(
        scimba.random.key(1),
        space,
        PINN_EPOCHS,
        PINN_COLLOC,
        PINN_BC_COLLOC,
        verbose=True,
        scan_chunk=1000,
    )
    weights, points = build_mesh(PINN_ERROR_CELLS, 2).evaluate_mesh_weights_points()
    u_pinn = projector.evaluate(points.reshape(-1, DIM)).reshape(weights.shape)
    t_train = time.perf_counter() - t0
    u_ref = scimba.vmap(u_exact_fn)(points.reshape(-1, DIM)).reshape(weights.shape)
    err = scimba.xp.sqrt(
        scimba.xp.sum(weights * (u_pinn - u_ref) ** 2)
        / scimba.xp.sum(weights * u_ref**2)
    )
    return {
        "errL2": float(err),
        "t_train": t_train,
        "n_params": sum(
            int(scimba.xp.size(p)) for p in scimba.tree_util.tree_leaves(net)
        ),
        "loss": float(projector.best_loss["total"]),
        # Read in the measuring process: the file may have changed since the
        # parent imported it.
        "settings": f"MLP {PINN_HIDDEN}, {PINN_EPOCHS} epochs",
    }


def _cold_pinn(mu_key: tuple[float, ...]) -> dict:
    """:func:`solve_pinn`, in the measuring process.

    Args:
        mu_key: The transport coefficients, as floats.

    Returns:
        Its row (or ``{"oom": message}``).
    """
    mu = scimba.xp.array(mu_key)
    return _oom_guard(
        solve_pinn, mu, f_manufactured_of(mu), u_exact_manufactured_of(mu)
    )


# ── Collocation least squares: random features and a deep basis ───────────
#
# Two more points of comparison, both linear combinations of network
# functions whose coefficients come from scimba's collocation least squares
# (EllipticCollocationScheme, LinearLeastSquares): the same strong residual
# as the PINN at interior points, the Dirichlet condition as boundary rows
# (Robin alpha = 0, beta = 1, the PINN's weak condition) weighted
# COLLOC_BC_WEIGHT. The random-feature basis is frozen (a classical linear
# space); the deep basis is trained through the solve (a learned space with a
# least-squares projection, the counterpart of the learned FEM basis).

#: Intervals per axis of the random-feature (POU) patch grid: the patch
#: centres are the ``(RF_PATCHES + 1)^3`` grid nodes, boundary included, so
#: that the windows sum to one up to the faces (centred in the cells
#: instead, they fall to 1/2 on the faces and the error stalled near 1).
#: 2 patches per axis and 400 features (3200 functions): 2.6e-3 in 19 s
#: (mu=left, 2026-10-30); 3 per axis and 100 features (2700): 1.7e-1.
RF_PATCHES = int(os.environ.get("RF_PATCHES", 1))
#: Frozen random features per patch.
RF_FEATURES = int(os.environ.get("RF_FEATURES", 600))
#: Standard deviation of the frozen feature weights (local coordinates).
RF_SCALE = float(os.environ.get("RF_SCALE", 1.0))
#: Interior and boundary collocation points of the random-feature solve.
RF_COLLOC = 3 * (RF_PATCHES + 1) ** 3 * RF_FEATURES
RF_BC_COLLOC = RF_COLLOC // 4
#: Weight of the boundary rows in both collocation least squares.
COLLOC_BC_WEIGHT = 10.0
#: Tikhonov weight of the collocation least squares (random features).
RF_REGULARIZATION = 1e-12
#: Outputs (basis functions) of the deep basis.
DB_N_BASIS = int(os.environ.get("DB_N_BASIS", 40))
#: Hidden layers of the deep basis.
DB_HIDDEN = [10, 20]
#: Fixed collocation points of the inner least squares (deep basis).
DB_COLLOC = 5000
DB_BC_COLLOC = 1000
#: Tikhonov weight of the inner least squares (deep basis).
DB_REGULARIZATION = 1e-6
#: ENG epochs of the deep basis, outer points resampled at every epoch.
DB_EPOCHS = int(os.environ.get("DB_EPOCHS", 200))
DB_TRAIN_COLLOC = 5000
DB_TRAIN_BC_COLLOC = 1000


def collocation_model(domain, mu: scimba.xp.ndarray, source) -> GeneralElliptic:
    """The PDE as :class:`EllipticCollocationScheme` reads it (``"x_mu"``).

    Same residual as :func:`solve_pinn`'s, with the Dirichlet condition as a
    Robin residual (``alpha = 0``, ``beta = 1``).

    Args:
        domain: The cube.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.

    Returns:
        The model.
    """
    b_fn = b_of(mu)
    return GeneralElliptic(
        main_domain=domain,
        model_type="x_mu",
        f_rhs=lambda x, mu=None: source(x)[None],
        bc="weak",
        f_bc_rhs=lambda x, n, mu=None: scimba.xp.zeros(1),
        A=EPS * scimba.xp.eye(DIM),
        b=lambda x, mu=None: b_fn(x),
        alpha=0.0,
        beta=1.0,
    )


def collocation_scheme(
    domain, mu, source, variables: CollocationVariables, n_in, n_bc, reg: float
) -> EllipticCollocationScheme:
    """The collocation least squares on fixed sampled points.

    Args:
        domain: The cube.
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        variables: The basis and its coefficients.
        n_in: Interior collocation points.
        n_bc: Boundary collocation points, split over the 6 faces.
        reg: Tikhonov weight.

    Returns:
        The scheme.
    """
    sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
    _, sample = sampler.sample(scimba.random.key(1), n_in, n_bc)
    return EllipticCollocationScheme(
        collocation_model(domain, mu, source),
        variables,
        sample["interior"][0],
        sample["boundary"][0],
        bc_normals=sample["boundary"][1],
        weights={"interior": [1.0], "boundary": [COLLOC_BC_WEIGHT]},
        matrix_regularization=reg,
    )


def relative_l2(u_fn: Callable, u_exact_fn) -> float:
    """Relative L2 error on the Gauss quadrature of a ``PINN_ERROR_CELLS^3`` mesh.

    The formula of ``l2_error``, for a solution that is not a FEM field.

    Args:
        u_fn: ``(n, 3) -> (n,)``, the approximation on a batch of points.
        u_exact_fn: The reference.

    Returns:
        The relative error.
    """
    weights, points = build_mesh(PINN_ERROR_CELLS, 2).evaluate_mesh_weights_points()
    u = u_fn(points.reshape(-1, DIM)).reshape(weights.shape)
    u_ref = scimba.vmap(u_exact_fn)(points.reshape(-1, DIM)).reshape(weights.shape)
    return float(
        scimba.xp.sqrt(
            scimba.xp.sum(weights * (u - u_ref) ** 2)
            / scimba.xp.sum(weights * u_ref**2)
        )
    )


def solve_random_features(mu: scimba.xp.ndarray, source, u_exact_fn) -> dict:
    """Random Feature Method: frozen features, collocation least squares.

    :class:`RandomFeaturePOUBasis` (Chen et al., arXiv:2207.13380):
    ``(RF_PATCHES + 1)^3`` patches with a partition of unity, ``RF_FEATURES``
    frozen ``tanh`` features each, coefficients by one least-squares solve.

    Args:
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        u_exact_fn: The reference.

    Returns:
        ``errL2``, ``time`` (set-up, compilation, solve and evaluation),
        ``n_features``, ``n_colloc``.
    """
    scimba.clear_caches()
    t0 = time.perf_counter()
    domain = build_domain()
    h = 1.0 / RF_PATCHES
    axis = np.linspace(0.0, 1.0, RF_PATCHES + 1)
    centers = np.stack(np.meshgrid(*[axis] * DIM, indexing="ij"), -1).reshape(-1, DIM)
    basis = RandomFeaturePOUBasis(
        dim=DIM,
        output_dim=1,
        centers=centers,
        radii=h / 2,
        n_features_per_patch=RF_FEATURES,
        weight_scale=RF_SCALE,
        key=scimba.random.key(0),
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    scheme = collocation_scheme(
        domain, mu, source, variables, RF_COLLOC, RF_BC_COLLOC, RF_REGULARIZATION
    )
    solved = EllipticCollocationScheme.solve(scheme, solver=LinearLeastSquares())
    err = relative_l2(
        scimba.vmap(lambda x: solved.variables.evaluate(x)[0]), u_exact_fn
    )
    return {
        "errL2": err,
        "time": time.perf_counter() - t0,
        "n_features": basis.nb_centers,
        "n_colloc": RF_COLLOC + RF_BC_COLLOC,
        "settings": f"{(RF_PATCHES + 1) ** 3} patches x {RF_FEATURES} features, "
        f"{RF_COLLOC + RF_BC_COLLOC} collocation points",
    }


def solve_deep_basis(mu: scimba.xp.ndarray, source, u_exact_fn) -> dict:
    """Deep basis: one MLP gives the basis, the least squares the coefficients.

    :class:`DeepBasis` (``DB_N_BASIS`` outputs), its coefficients solved by
    the collocation least squares on fixed points, the network trained
    through that solve (:class:`CollocationEllipticApproximationSpace`,
    implicit adjoint) by dense ENG on the strong residual at resampled points
    (:func:`pinn_model`, same boundary weight).

    Args:
        mu: ``(2,)``, this instance's transport coefficients.
        source: ``x -> f(x)``.
        u_exact_fn: The reference.

    Returns:
        ``errL2``, ``errL2_untrained`` (the same basis before training),
        ``time`` (training included), ``n_params``, ``loss``.
    """
    scimba.clear_caches()
    t0 = time.perf_counter()
    domain = build_domain()
    basis = DeepBasis(
        dim=DIM,
        output_dim=1,
        n_basis=DB_N_BASIS,
        hidden_sizes=DB_HIDDEN,
        key=scimba.random.key(0),
        basis_type="scalar",
    )
    variables = CollocationVariables(basis=basis, nb_variables=1)
    scheme = collocation_scheme(
        domain, mu, source, variables, DB_COLLOC, DB_BC_COLLOC, DB_REGULARIZATION
    )
    space = CollocationEllipticApproximationSpace(
        dims={"x": DIM, "dofsl": 1},
        list_assemblers=[scheme],
        model_type="x_dofsl",
        newton_kwargs={"solver": LinearLeastSquares()},
    )
    (u_fn,) = space.create_variables()

    def evaluate(space):
        dofsl = space.get_intermediate_values()[0]
        return scimba.vmap(lambda x: u_fn(space, x, dofsl)[0])

    err_untrained = relative_l2(evaluate(space), u_exact_fn)
    model = pinn_model(domain, mu, source)
    weights = {
        label: [COLLOC_BC_WEIGHT if isinstance(r, BoundaryResidual) else 1.0] * r.size
        for label, r in model.physical_residuals.items()
    }
    projector = Projector(
        model,
        space,
        TensorizedSampler([DomainSampler(domain)], bc=True),
        optimizer="ENG",
        weights=weights,
        matrix_regularization=1e-6,
    )
    _, projector = projector.project(
        scimba.random.key(2),
        space,
        DB_EPOCHS,
        DB_TRAIN_COLLOC,
        DB_TRAIN_BC_COLLOC,
        verbose=True,
        scan_chunk=1000,
    )
    err = relative_l2(evaluate(projector.space), u_exact_fn)
    return {
        "errL2": err,
        "errL2_untrained": err_untrained,
        "time": time.perf_counter() - t0,
        "n_params": sum(
            int(scimba.xp.size(p)) for p in scimba.tree_util.tree_leaves(basis.net)
        ),
        "loss": float(projector.best_loss["total"]),
        "n_basis": DB_N_BASIS,
        "settings": f"MLP {DB_HIDDEN} -> {DB_N_BASIS}, {DB_EPOCHS} ENG epochs",
    }


def _cold_random_features(mu_key: tuple[float, ...]) -> dict:
    """:func:`solve_random_features`, in the measuring process.

    Args:
        mu_key: The transport coefficients, as floats.

    Returns:
        Its row (or ``{"oom": message}``).
    """
    mu = scimba.xp.array(mu_key)
    return _oom_guard(
        solve_random_features, mu, f_manufactured_of(mu), u_exact_manufactured_of(mu)
    )


def _cold_deep_basis(mu_key: tuple[float, ...]) -> dict:
    """:func:`solve_deep_basis`, in the measuring process.

    Args:
        mu_key: The transport coefficients, as floats.

    Returns:
        Its row (or ``{"oom": message}``).
    """
    mu = scimba.xp.array(mu_key)
    return _oom_guard(
        solve_deep_basis, mu, f_manufactured_of(mu), u_exact_manufactured_of(mu)
    )


#: The three families of the final comparison, in printing order.
FAMILIES = (
    "classical linear space, fixed basis and a solve",
    "learned space without projection (the network is the solution)",
    "learned space with a projection (the network gives the basis)",
)


def _comparison_row(family, method, mu_label, n_cells, n_dofs, err, t, trained, note):
    """One line of :func:`print_comparison`, as a dict.

    Args:
        family: Index into :data:`FAMILIES`.
        method: The method's name.
        mu_label: The instance's name.
        n_cells: Cells per axis, or ``"-"``.
        n_dofs: Linear coefficients of the solve, or ``"-"``.
        err: Relative L2 error.
        t: Wall time, s.
        trained: Trained network parameters.
        note: Free text printed after the columns.

    Returns:
        The row.
    """
    return {
        "family": family,
        "method": method,
        "mu": mu_label,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
        "errL2": err,
        "time": t,
        "trained": trained,
        "note": note,
    }


def _cold_rows(mu_label: str, mu, order: int) -> list[dict]:
    """The fine FEM, random-feature, PINN and deep-basis rows for one ``mu``.

    Each method runs cold in its own process; one that runs out of memory is
    reported and skipped.

    Args:
        mu_label: The instance's name.
        mu: ``(2,)``, its transport coefficients.
        order: Local polynomial degree of the FEM rows.

    Returns:
        The rows.
    """
    mu_key = tuple(float(m) for m in mu)
    rows = []
    for kind in ("Jacobi", "MG"):
        try:
            r = _in_fresh_process(
                _cold_preconditioned, N_CELLS_CLASSICAL, order, mu_key, kind
            )
        except MemoryError:
            print(f"classical FEM, {kind}: out of memory at {N_CELLS_CLASSICAL}^3")
            continue
        rows.append(
            _comparison_row(
                0,
                f"FEM Q{order}, FGMRES + {kind}",
                mu_label,
                N_CELLS_CLASSICAL,
                r["n_dofs"],
                r["errL2"],
                r["t_setup"] + r["t_solve"],
                0,
                f"setup {r['t_setup']:.1f} + solve {r['t_solve']:.1f}, "
                f"{r['n_iter']} its, converged {r['converged']}",
            )
        )
    for cold, name in (
        (_cold_random_features, "random features"),
        (_cold_pinn, "PINN"),
        (_cold_deep_basis, "deep basis"),
    ):
        try:
            r = _in_fresh_process(cold, mu_key)
        except MemoryError:
            print(f"{name}: out of memory")
            continue
        if cold is _cold_random_features:
            rows.append(
                _comparison_row(
                    0,
                    "random features (RFM, POU), LSQ",
                    mu_label,
                    "-",
                    r["n_features"],
                    r["errL2"],
                    r["time"],
                    0,
                    r["settings"],
                )
            )
        elif cold is _cold_pinn:
            rows.append(
                _comparison_row(
                    1,
                    "PINN, MLP + ENG, weak Dirichlet",
                    mu_label,
                    "-",
                    "-",
                    r["errL2"],
                    r["t_train"],
                    r["n_params"],
                    f"{r['settings']}, best loss {r['loss']:.1e}",
                )
            )
        else:
            rows.append(
                _comparison_row(
                    2,
                    "deep basis, LSQ inside the loss",
                    mu_label,
                    "-",
                    r["n_basis"],
                    r["errL2"],
                    r["time"],
                    r["n_params"],
                    f"{r['settings']}, untrained {r['errL2_untrained']:.1e}, "
                    f"best loss {r['loss']:.1e}",
                )
            )
    return rows


def print_comparison(mus: list, order: int) -> None:
    """Every method in one table, grouped in three families, then a summary.

    Family 0, a classical linear space (a fixed basis and a solve): the FEM
    on the learned basis's mesh and on ``N_CELLS_CLASSICAL^3`` cells, the
    random features. Family 1, a learned space without projection: the PINN.
    Family 2, a learned space with a projection inside the loss: the learned
    FEM basis (Galerkin) and the deep basis (collocation least squares).

    Args:
        mus: The ``(label, mu)`` instances that were run.
        order: Local polynomial degree.
    """
    rows = []
    for row in _LEARNED_ROWS:
        rows.append(
            _comparison_row(
                0,
                f"FEM Q{order}, same mesh",
                row["mu_label"],
                row["n_cells"],
                row["n_dofs"],
                row["errL2_classical"],
                row["t_classical"],
                0,
                "",
            )
        )
        rows.append(
            _comparison_row(
                2,
                "learned FEM basis, Galerkin (best seed)",
                row["mu_label"],
                row["n_cells"],
                row["n_dofs"],
                row["errL2_learned_min"],
                row["t_build_mean"] + row["t_train_mean"] + row["t_solve_mean"],
                row["n_params"],
                f"mean {row['errL2_learned_mean']:.1e} over {row['n_seeds']} seeds, "
                f"{row['n_epochs']} epochs",
            )
        )
    for mu_label, mu in mus:
        rows.extend(_cold_rows(mu_label, mu, order))

    print(
        "\nComparison (relative L2 error; times in s, each measured cold in its own"
        " process: set-up and compilation included; 'trained' = trained network"
        " parameters, 'DOFs' = linear coefficients of the solve)"
    )
    header = (
        f"{'method':40s} {'mu':7s} {'n_cells':>7s} {'DOFs':>7s} {'trained':>7s} "
        f"{'errL2':>9s} {'time':>7s}"
    )
    for family, title in enumerate(FAMILIES):
        print(f"\n[{family + 1}] {title}")
        print(header)
        print("-" * len(header))
        for r in (r for r in rows if r["family"] == family):
            print(
                f"{r['method']:40s} {r['mu']:7s} {r['n_cells']!s:>7s} "
                f"{r['n_dofs']!s:>7s} {r['trained']:7d} {r['errL2']:9.2e} "
                f"{r['time']:7.1f}   {r['note']}".rstrip()
            )

    print("\nSummary (most accurate row of each family, per mu):")
    for mu_label, _ in mus:
        parts = []
        for family in range(len(FAMILIES)):
            candidates = [
                r for r in rows if r["family"] == family and r["mu"] == mu_label
            ]
            if not candidates:
                continue
            best = min(candidates, key=lambda r: r["errL2"])
            parts.append(
                f"[{family + 1}] {best['method']}: {best['errL2']:.1e} in "
                f"{best['time']:.0f} s ({best['n_dofs']} DOFs, {best['trained']} "
                "trained)"
            )
        print(f"  mu={mu_label}: " + "; ".join(parts))
    print(
        "  [1] needs no training but many DOFs; [2] trains every parameter of"
        " the solution; [3] trains a small basis and solves for its coefficients."
    )


# ── Main ─────────────────────────────────────────────────────────────────────


def main_classical_only() -> None:
    """Time and measure the classical solver alone, no learned run.

    Sweeps ``N_CELLS_LIST`` x the mu instances at ``ORDERS[0]`` and prints one
    line per point (error, convergence flag, wall/compile/run seconds): the
    classical side of the time-to-error comparison, for meshes far beyond what
    a learned run can afford.
    """
    mus = [(label, mu) for label, mu in MUS if not MU_LABELS or label in MU_LABELS]
    order = ORDERS[0]
    for n_cells in N_CELLS_LIST:
        for mu_label, mu in mus:
            if time.time() > DEADLINE:
                print(f"[deadline] skipping mu={mu_label} n_cells={n_cells}")
                continue
            print(f"[classical] mu={mu_label} n_cells={n_cells} ...", flush=True)
            try:
                row = _in_fresh_process(
                    _cold_classical, n_cells, order, tuple(float(m) for m in mu)
                )
            except MemoryError as err:
                print(f"[OOM] mu={mu_label} n_cells={n_cells}: {err}", flush=True)
                continue
            print(
                f"  -> errL2={row['errL2_classical']:.3e} "
                f"converged={row['classical_solver_converged']} "
                f"t={row['t_classical']:.1f}s (compile "
                f"{row['t_classical_compile']:.1f}s + run "
                f"{row['t_classical_run']:.1f}s)",
                flush=True,
            )


def main(check_only: bool = False, classical_only: bool = False) -> None:
    """Run the sanity checks, then sweep (mu, n_cells) at ORDERS[0].

    Source and reference (:data:`MANUFACTURED_LABEL`)
    are both built directly from ``mu`` -- no solve, no checkpoint, so
    ``source``/``u_exact_fn`` are cheap to rebuild once per ``mu`` and reused
    across every ``n_cells`` point.

    Args:
        check_only: If True, stop after the sanity checks.
        classical_only: If True, skip the learned runs and only time/measure
            the classical solver (see :func:`main_classical_only`).
    """
    if classical_only:
        main_classical_only()
        return
    print("Sanity checks ...", flush=True)
    sanity_checks()
    if check_only:
        return

    domain = build_domain()

    # MU_LABELS (empty by default, i.e. no filtering): see its own comment.
    mus = [(label, mu) for label, mu in MUS if not MU_LABELS or label in MU_LABELS]

    # n_cells OUTER, mu inner: if DEADLINE cuts the sweep short, every mu
    # still has the coarser meshes, rather than one mu having them all.
    oom = False
    for n_cells in N_CELLS_LIST:
        for mu_label, mu in mus:
            source = f_manufactured_of(mu)
            u_exact_fn = u_exact_manufactured_of(mu)
            for order in ORDERS:
                if time.time() > DEADLINE:
                    print(
                        f"[deadline] skipping mu={mu_label} n_cells={n_cells}",
                        flush=True,
                    )
                    continue
                print(
                    f"[{MANUFACTURED_LABEL}] mu={mu_label} order={order} "
                    f"n_cells={n_cells} ...",
                    flush=True,
                )
                try:
                    run_point(
                        domain,
                        MANUFACTURED_LABEL,
                        source,
                        mu_label,
                        mu,
                        order,
                        n_cells,
                        u_exact_fn,
                    )
                except MemoryError as err:
                    # Training memory grows with n_cells (measured on an
                    # 8 GiB GPU: fits at n_cells=4, ~20 GiB requested at
                    # 8), so a larger mesh cannot fit either: stop the
                    # sweep here instead of crashing and losing the rest.
                    print(
                        f"[OOM] mu={mu_label} n_cells={n_cells}: {err}; "
                        "no larger n_cells attempted",
                        flush=True,
                    )
                    oom = True
                    break
            if oom:
                break
        if oom:
            break

    if not oom:
        print_comparison(mus, ORDERS[0])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the sanity checks only, without the sweep",
    )
    parser.add_argument(
        "--classical-only",
        action="store_true",
        help="time/measure the classical solver alone (no learned run)",
    )
    parser.add_argument(
        "--multiplier",
        choices=("affine", "exp2tanh"),
        default="exp2tanh",
        help="map applied to the network output -- see MULTIPLIER_KIND",
    )
    parser.add_argument(
        "--kappa",
        type=lambda v: None if v.lower() == "none" else float(v),
        default=KAPPA,
        help="softly cap every layer's weight norm at this multiple of its "
        "initial Frobenius norm (default 16; 'none' = unbounded) -- see KAPPA / "
        "Section 2",
    )
    args = parser.parse_args()
    MULTIPLIER_KIND = args.multiplier
    KAPPA = args.kappa
    main(check_only=args.check, classical_only=args.classical_only)
