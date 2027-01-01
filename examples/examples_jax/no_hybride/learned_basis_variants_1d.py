"""Four enrichment FORMS for the basis of a hybrid NO, on the hard case.

Why this file exists
--------------------
``advection_diffusion_1d_learned_basis.py`` measures a learned basis of the form

    ``phi_k(x) = m(x) T_k(x)``,   ``m(x) = exp(2 tanh(N(x)))``

on two sources. With ``f = 1`` it gains a factor 8; with ``f = sin(3 pi x)`` the
gain drops to 2.6 and the error stops decreasing near the cell interfaces. The
reason is *structural*, not a tuning defect: a shared scalar multiplier
modulates an AMPLITUDE. That represents a change of scale (a boundary layer)
very well and a frequency content not at all; only polynomial degrees (or other
atoms) bring the latter.

So four ways of enriching the same Taylor basis are compared here, with an
**identical number of degrees of freedom** (the space changes, never its
dimension), on the oscillating source alone: the case where the first form
reaches a plateau.

The four forms
--------------
=====================  ====================================================
``shared mult.``       ``m(x) T_k(x)``, one single field for all modes.
                       The reference form, the one of the first example.
``per-mode mult.``     ``m_k(x) T_k(x)``. The network outputs one multiplier
                       PER mode, so it can stretch the high modes without
                       touching the low ones, which a single field cannot.
``additive``           ``T_k(x) + tanh(a_k(x)) / 2``. The enrichment is no
                       longer multiplicative: it adds a free shape.
                       ⚠ The perturbation is BOUNDED and small at the start,
                       otherwise nothing guarantees that the ``p+1``
                       functions stay independent, and a degenerate local
                       basis makes the system singular without raising.
``Gabor``              ``exp(-((xi-c_k)/s_k)^2/2) cos(omega_k (xi-c_k) + phi_k)``
                       in the local coordinate ``xi``, with **learned
                       frequency, position, width and phase**, one of each per
                       mode. This is no longer an enrichment of a polynomial
                       basis: it is ANOTHER basis, and it carries the
                       frequency content that the three previous ones do not
                       produce.
=====================  ====================================================

What Gabor changes, and what it costs
-------------------------------------
Four numbers per mode against several hundred weights: ``4 (p+1)`` parameters
in total, i.e. **12** here, against ~350 for an MLP. It is the difference
between learning a field and learning *where to look*: a basis of localised
atoms whose place and scale are adjusted, exactly what a wavelet does by hand.
Measured, it reaches ``9.2e-03`` of best approximation against ``8.2e-03`` for
the best MLP: a 13 % gap for thirty times fewer parameters.

⚠ **It needs a FINER QUADRATURE, and the measurement said so.** ``2 p + 2``
points integrate a polynomial basis exactly (this is the default everywhere in
the repository) but not a Gaussian times a cosine whose argument reaches
``4 pi`` on a cell, i.e. two periods for six points. Measured, everything else
equal: ``4.3e-02`` of solve with six points (hence *worse* than the classical
scheme) against ``1.7e-02`` with sixteen, and ``2.2e-02`` against ``9.2e-03`` of
best approximation.

⚠⚠ And the trap closes at the worst place: at INITIALISATION the coarse
quadrature is enough (``omega_k = k pi``, at most one period, error
``5.60e-01`` against ``5.59e-01``). It is training that pushes the frequencies
out of its reach: the optimiser heads exactly where the assembly stops being
correct, and then optimises a problem that is no longer the right one.

⚠ **All parameters are BOUNDED**, each for its own reason. ``omega`` must stay
integrable (above); ``s`` must not go to zero, because an atom concentrated at
the centre of the cell no longer sees the faces, and DG *couples through the
faces*, so an envelope that vanishes there destroys the scheme even before
conditioning does. Hence ``s in (0.2, 0.8)``: at ``s = 0.5``, an atom is still
worth ``0.61`` at the boundary of its cell.

⚠ **Gabor is NOT equal to the classical scheme at initialisation**, unlike the
three other forms (where ``tanh(0) = 0`` leaves the Taylor basis unchanged).
The "initial basis" column of the table shows it, and that is why it is there.

Run:  python learned_basis_variants_1d.py
"""

from __future__ import annotations

import functools
import time

import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import (
    AnalyticBasis,
    PatchwiseParametricBasis,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.neural_operator.physic_no.solver_based import DGSolverOperator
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
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

# ── Parameters ───────────────────────────────────────────────────────────────

DIM = 1
EPS = 0.05
F_FREQ = 3.0
MU_LOW, MU_HIGH = 0.8, 1.2

N_CELLS, ORDER = 8, 2  # 24 dofs: the resolution where the multiplicative form stalls
NB_BASIS = ORDER + 1
N_CELLS_REF, ORDER_REF = 128, 4

B_TRAIN, B_TEST = 32, 32
BATCH_SIZE = 16
GRID_SIZE = 101
N_EPOCHS = 400
OPTIMIZER = "SS-BFGS"
#: Gauss points per direction. ⚠ ``2 p + 2`` integrates a polynomial basis
#: EXACTLY, and that is why it is the default everywhere in the repository, but
#: a Gabor atom is not a polynomial. Its argument can reach ``4 pi`` on a cell,
#: i.e. two periods, which six points sample at three points per period. Hence
#: the variant with a fine quadrature.
QUAD_POINTS = 2 * ORDER + 2
QUAD_POINTS_FINE = 16
HIDDEN = [16, 16]
SEED = 0

_MAPPING = Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)])


def source(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``f = sin(3 pi x)``: the difficulty is spread over the whole domain."""
    return scimba.xp.sin(F_FREQ * scimba.xp.pi * x[0])


# ── The PDE family ───────────────────────────────────────────────────────────


class LinearTransport(ScimbaPytree):
    """``b(x; mu) = mu_0 + mu_1 x``, carried by a LEAF (hence batchable).

    Args:
        mu: ``(2,)``.
    """

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu, dtype=float)

    def __call__(self, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """``b(x)``, of shape ``(1,)``."""
        return scimba.xp.array([self.mu[0] + self.mu[1] * x[0]])


class AdvectionDiffusion1D(AbstractPhysicalModel):
    """The sampled model: ``mu``, and the reference values.

    Args:
        main_domain: The segment.
        mu: ``(2,)``.
        data: ``(x, u_ref(x))``.
    """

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
        A=lambda x: EPS * scimba.xp.eye(DIM),
        b=LinearTransport(pde.mu),
        c=lambda x: scimba.xp.zeros(()),
        f=source,
    )
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )


# ── The four enrichment forms ────────────────────────────────────────────────


def make_mesh(n_cells: int, order: int, quad_points: int | None = None) -> Mesh:
    """The 1D Cartesian mesh.

    Args:
        n_cells: Number of cells.
        order: Local degree (sets the default quadrature).
        quad_points: Gauss points per direction; ``2 order + 2`` otherwise.

    Returns:
        The mesh.
    """
    points = 2 * order + 2 if quad_points is None else quad_points
    return Mesh(
        dim=DIM,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=DIM, order=points),
        mapping=_MAPPING,
    )


@functools.lru_cache(maxsize=None)
def _taylor_of(order: int):
    """The Taylor basis of one order, built ONCE (stable treedef)."""

    def local(y, i, mesh):
        return local_taylor_basis(y, i, mesh, order=order, out_dim=1)

    return local


def classical_space(n_cells: int, order: int) -> VariablesDG:
    """The usual DG space."""
    mesh = make_mesh(n_cells, order)
    return VariablesDG(
        basis=AnalyticBasis(
            nb_basis=order + 1,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=_taylor_of(order),
        ),
        nb_variables=1,
    )


class FieldNN(MLP):
    """A learned field with ``out`` outputs. ⚠ Its weights declare themselves."""

    def __init__(self, key, out: int = 1):
        super().__init__(in_size=DIM, out_size=out, hidden_sizes=HIDDEN, key=key)


class GaborParams(ScimbaPytree):
    """A CARRIER of learned parameters, not a field: it ignores the point.

    ⚠ This is a deliberate reuse of ``PatchwiseParametricBasis``, which expects
    ``y -> u`` then ``local_basis(u, y, i, mesh)``. Here ``u`` does not depend
    on ``y``: these are the parameters of the atoms, and ``local_basis`` uses
    them to build the basis. The whole machinery (pytree, differentiation,
    partition) is thus reused without writing one more basis class.

    ⚠ ``theta`` MUST be declared ``trainable``: the rule of the repository is
    that a leaf is active if, and only if, the field that carries it said so.
    An MLP has nothing to declare because its ``Linear`` layers already do it;
    here, nobody else can.

    Args:
        n_modes: Number of atoms per cell.
    """

    theta = trainable(True)

    def __init__(self, n_modes: int):
        # (frequency, position, width, PHASE) per mode, all at their neutral
        # value: tanh(0) = 0 and sigmoid(0) = 1/2, so omega_k = k pi,
        # c_k = 0, s = 0.5 and phi_k = k pi / 2.
        self.theta = scimba.xp.zeros((4, n_modes))

    def __call__(self, y: scimba.xp.ndarray) -> scimba.xp.ndarray:
        """The parameters, whatever the point."""
        return self.theta


def multiplier(u: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``exp(2 tanh(N))``: positive, equal to 1 at ``N = 0``, spanning a factor 55."""
    return scimba.xp.exp(2.0 * scimba.xp.tanh(u))


def shared_multiplier_basis(u, y, i, mesh):
    """``m(x) T_k(x)``: one single field for all modes."""
    return local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1) * multiplier(u[0])


def per_mode_multiplier_basis(u, y, i, mesh):
    """``m_k(x) T_k(x)``: one multiplier per mode.

    ⚠ ``u`` has ``NB_BASIS`` components and the basis is ``(NB_BASIS, 1)``: the
    product is taken mode by mode, hence the ``[:, None]``. Without it, NumPy
    broadcasting would give ``(NB_BASIS, NB_BASIS)`` without raising.
    """
    taylor = local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1)
    return taylor * multiplier(u)[:, None]


def additive_basis(u, y, i, mesh):
    """``T_k(x) + tanh(a_k(x)) / 2``: the enrichment is no longer a factor.

    The perturbation is bounded by ``1/2`` and zero at initialisation: the basis
    starts from Taylor, and cannot move away from it to the point of
    degenerating.
    """
    taylor = local_taylor_basis(y, i, mesh, order=ORDER, out_dim=1)
    return taylor + 0.5 * scimba.xp.tanh(u)[:, None]


def gabor_basis(u, y, i, mesh):
    """Gabor atoms with LEARNED frequency, position and width.

    ``phi_k(xi) = exp(-((xi - c_k) / s_k)^2 / 2) cos(omega_k (xi - c_k))`` where
    ``xi`` is the local coordinate in the cell, in ``[-1/2, 1/2]``.

    ⚠ **The PHASE is not a refinement, it is what makes the basis viable.**
    ``cos`` is EVEN; without a phase and with centres initialised at zero, the
    ``p+1`` atoms of a cell are all even functions of the local coordinate, and
    the local space contains NO odd function, so it cannot represent a simple
    slope. Measured without it: an error of ``9.4e-01`` at initialisation
    (against ``4e-02`` for the other forms) and ``0.88x`` the classical scheme
    after training, that is, worse than it. ``phi_k = k pi / 2`` at the start
    alternates cosines and sines, exactly like a local Fourier basis.

    ⚠ The other parameters are bounded, each for a different reason: ``omega``
    to stay integrable by the quadrature, ``c`` to stay in the cell, and ``s``
    so that the atom does not vanish on the FACES: DG couples through the
    faces, and an envelope that dies there breaks the scheme well before
    conditioning does.

    Args:
        u: ``(4, NB_BASIS)``, the raw parameters returned by the carrier.
        y: The physical point.
        i: The cell index.
        mesh: The mesh.

    Returns:
        ``(NB_BASIS, 1)``.
    """
    xi = (y - mesh.cell_centroid(i)) * scimba.xp.asarray(mesh.n_cells, dtype=y.dtype)
    modes = scimba.xp.arange(NB_BASIS, dtype=y.dtype)

    # k pi at initialisation
    omega = scimba.xp.pi * (modes + 2.0 * scimba.xp.tanh(u[0]))
    center = 0.5 * scimba.xp.tanh(u[1])  # in the cell
    width = 0.2 + 0.6 * scimba.nn.sigmoid(u[2])  # 0.5 at initialisation
    # cos, sin, cos, ...
    phase = 0.5 * scimba.xp.pi * modes + scimba.xp.pi * scimba.xp.tanh(u[3])

    z = (xi[0] - center) / width
    atoms = scimba.xp.exp(-0.5 * z**2) * scimba.xp.cos(omega * (xi[0] - center) + phase)
    return atoms[:, None]


def learned_space(key, kind: str) -> VariablesDG:
    """The space enriched with the requested form.

    Args:
        key: The state of the generator.
        kind: ``"shared"``, ``"per_mode"``, ``"additive"`` or ``"gabor"``.

    Returns:
        The space.

    Raises:
        ValueError: On an unknown form.
    """
    quad = QUAD_POINTS_FINE if kind.endswith("_hq") else QUAD_POINTS
    mesh = make_mesh(N_CELLS, ORDER, quad)
    kind = kind.removesuffix("_hq")
    if kind == "shared":
        carrier, local, local_coords = FieldNN(key, 1), shared_multiplier_basis, True
    elif kind == "per_mode":
        carrier = FieldNN(key, NB_BASIS)
        local, local_coords = per_mode_multiplier_basis, True
    elif kind == "additive":
        carrier = FieldNN(key, NB_BASIS)
        local, local_coords = additive_basis, True
    elif kind == "gabor":
        carrier, local, local_coords = GaborParams(NB_BASIS), gabor_basis, False
    else:
        raise ValueError(f"unknown form: {kind!r}")

    return VariablesDG(
        basis=PatchwiseParametricBasis(
            nb_basis=NB_BASIS,
            out_dim=1,
            mesh=mesh,
            patchwise_parametric_function=carrier,
            local_basis=local,
            basis_type="scalar",
            use_local_coords=local_coords,
        ),
        nb_variables=1,
    )


def make_operator(space: VariablesDG, order: int) -> DGSolverOperator:
    """The operator: the space, the flux, the translation of the model."""
    return DGSolverOperator(
        space,
        SIPGFlux(sigma=10.0 * order * (order + 1), h=None),
        weak_model_fn=weak_model_from,
    )


# ── The measurements ─────────────────────────────────────────────────────────


def relative_l2(prediction, reference) -> float:
    """Relative L2 error averaged over the batch."""
    num = scimba.xp.linalg.norm(prediction - reference, axis=(1, 2))
    den = scimba.xp.linalg.norm(reference, axis=(1, 2))
    return float(scimba.xp.mean(scimba.xp.where(den > 0, num / den, num)))


def best_approximation(operator, reference, points) -> float:
    """The error of the BEST approximation of the family in the space.

    The discrete counterpart of what a POD measures: the scheme is forgotten and
    the space is asked what the best it could do is. The basis matrix is
    obtained by passing the canonical basis of the DOFs to the DECODER.
    """
    shape = operator.variables.dofsl.shape
    n_dofs = int(np.prod(shape))
    basis_matrix = scimba.vmap(
        lambda e: operator.evaluate_at(e.reshape(shape), points)[:, 0]
    )(scimba.xp.eye(n_dofs)).T

    def project_one(values):
        coefficients, *_ = scimba.xp.linalg.lstsq(
            basis_matrix, values[:, 0], rcond=None
        )
        return basis_matrix @ coefficients

    return relative_l2(scimba.vmap(project_one)(reference)[..., None], reference)


def prepare_family(key, domain, x_eval):
    """The ``mu``, the references (solved AS A BATCH), and the models."""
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


def run_variant(key, kind: str, data, domain, x_eval):
    """Train one enrichment form and measure it.

    Args:
        key: The state of the generator.
        kind: The form.
        data: What :func:`prepare_family` produced.
        domain: The segment.
        x_eval: The grid.

    Returns:
        ``(key, results)``.
    """
    key, sub = scimba.random.split(key)
    operator = make_operator(learned_space(sub, kind), ORDER)
    grid = GridEvaluation(operator, x_eval)

    initial = operator.evaluate_batch(data["test_batch"], x_eval)

    projector = DiscreteBatchedProjector(
        grid, (data["train_batch"], data["train_ref"]), optimizer=OPTIMIZER
    )
    start = time.perf_counter()
    key, projector = projector.project(key, grid, N_EPOCHS, BATCH_SIZE, verbose=True)
    seconds = time.perf_counter() - start

    trained = projector.operator.operator
    learned = trained.evaluate_batch(data["test_batch"], x_eval)
    return key, {
        "kind": kind,
        "n_params": grid.ndof(),
        "seconds": seconds,
        "initial": relative_l2(initial, data["test_ref"]),
        "solve": relative_l2(learned, data["test_ref"]),
        "best": best_approximation(trained, data["test_ref"], x_eval),
        "curve": learned,
        "history": np.asarray(projector.losses.losses_history["total"]).reshape(-1),
    }


VARIANTS = ("shared", "per_mode", "additive", "gabor", "gabor_hq")
LABELS = {
    "shared": "shared mult.",
    "per_mode": "per-mode mult.",
    "additive": "additive",
    "gabor": f"Gabor ({QUAD_POINTS} pts quad)",
    "gabor_hq": f"Gabor ({QUAD_POINTS_FINE} pts quad)",
}


def main() -> None:
    """Compare the four forms on the oscillating source."""
    key = scimba.random.key(SEED)

    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    x_eval = scimba.xp.linspace(0.0, 1.0, GRID_SIZE)[:, None]

    key, data = prepare_family(key, domain, x_eval)

    classical_op = make_operator(classical_space(N_CELLS, ORDER), ORDER)
    classical = classical_op.evaluate_batch(data["test_batch"], x_eval)
    e_classical = relative_l2(classical, data["test_ref"])
    b_classical = best_approximation(classical_op, data["test_ref"], x_eval)
    print(
        f"\nclassical DG ({N_CELLS * NB_BASIS} dofs): solve {e_classical:.3e}, "
        f"best approx. {b_classical:.3e}"
    )

    results = []
    for kind in VARIANTS:
        print(f"\n=== {LABELS[kind]} ===")
        key, result = run_variant(key, kind, data, domain, x_eval)
        results.append(result)
        print(
            f"  {result['n_params']} parameters, {N_EPOCHS} epochs in "
            f"{result['seconds']:.1f} s   solve {result['solve']:.3e}"
        )

    print(
        f"\n{'form':18s} {'params':>7s} {'init.':>11s} {'solve':>11s} "
        f"{'gain':>7s} {'best approx':>12s} {'gain':>7s}"
    )
    print("-" * 78)
    print(
        f"{'classical DG':18s} {'-':>7s} {'-':>11s} {e_classical:11.3e} "
        f"{'-':>7s} {b_classical:12.3e} {'-':>7s}"
    )
    for r in results:
        print(
            f"{LABELS[r['kind']]:18s} {r['n_params']:7d} {r['initial']:11.3e} "
            f"{r['solve']:11.3e} {e_classical / r['solve']:6.2f}x "
            f"{r['best']:12.3e} {b_classical / r['best']:6.2f}x"
        )

    # ── The figure ───────────────────────────────────────────────────────
    x = np.asarray(x_eval).ravel()
    test_ref = data["test_ref"]
    worst = int(
        np.argmax(np.asarray(scimba.xp.linalg.norm(classical - test_ref, axis=(1, 2))))
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    axes[0].plot(x, np.asarray(test_ref[worst, :, 0]), "k-", lw=2, label="reference")
    axes[0].plot(
        x, np.asarray(classical[worst, :, 0]), "--", color="0.5", label="classical DG"
    )
    for r in results:
        axes[0].plot(x, np.asarray(r["curve"][worst, :, 0]), label=LABELS[r["kind"]])
    axes[0].set_title(f"hardest test PDE ({N_CELLS} cells, p{ORDER})")
    axes[0].set_xlabel("x")
    axes[0].legend(fontsize=8)

    axes[1].semilogy(
        x,
        np.abs(np.asarray(classical[worst, :, 0] - test_ref[worst, :, 0])),
        "--",
        color="0.5",
        label="classical DG",
    )
    for r in results:
        axes[1].semilogy(
            x,
            np.abs(np.asarray(r["curve"][worst, :, 0] - test_ref[worst, :, 0])),
            label=LABELS[r["kind"]],
        )
    for edge in np.linspace(0.0, 1.0, N_CELLS + 1):
        axes[1].axvline(edge, color="0.9", lw=0.6, zorder=0)
    axes[1].set_title("pointwise error (cells in grey)")
    axes[1].set_xlabel("x")
    axes[1].legend(fontsize=8)

    for r in results:
        axes[2].semilogy(r["history"], label=LABELS[r["kind"]])
    axes[2].set_title(f"training loss ({OPTIMIZER})")
    axes[2].set_xlabel("epoch")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("learned_basis_variants_1d.png", dpi=120)
    print("\nfigure: learned_basis_variants_1d.png")


if __name__ == "__main__":
    main()
