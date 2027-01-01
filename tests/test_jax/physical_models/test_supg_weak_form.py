"""SUPG weak form with a pluggable ``tau`` and the closure operator around it.

1. ``optimal_xi`` is ``coth Pe - 1 / Pe``, finite with a finite gradient at 0.
2. The classical ``tau`` makes P1 nodally exact in 1D (``-eps u'' + u' = 1``),
   the property that defines it; plain Galerkin is not.
3. ``FEMClosureOperator`` with a learned ``tau``: the active parameters are
   exactly the network's, the batch equals the loop, and the gradient through
   the solve matches central differences.
4. Nonlinear SUPG (``NonlinearSUPGTau``): with its zero-initialised correction
   ``tau(u)`` is bitwise the linear learned ``tau``, the Newton solve (warm
   started from the classical scheme) equals the linear SUPG solve, the batch
   equals the loop, and the implicit gradient matches central differences.
5. ``FreeSUPGTau`` (the oracle): fitted by ``ContinuousBatchedProjector``/ENG
   with fewer parameters than rows, the case where the projector used to pick
   ``jacfwd`` and fail on the ``custom_vjp`` solve.
"""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.neural_operator.physic_no.solver_based import FEMClosureOperator
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.batched_projectors import (
    rows_jacobian,
    supports_forward_mode,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (  # noqa: E501
    ContinuousBatchedProjector,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.supg_weak_form import (
    ClassicalSUPGTau,
    FreeSUPGTau,
    LearnedSUPGTau,
    NonlinearSUPGTau,
    SUPGEllipticWeakForm,
    cell_peclet,
    optimal_xi,
    supg_features,
    supg_features_square_cells,
)
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)
xp = scimba.xp

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="the closure operator trains on JAX"
)

N_CELLS = 8


class Diffusion(ScimbaPytree):
    def __init__(self, eps):
        self.eps = xp.asarray(eps, dtype=float)

    def __call__(self, x):
        return self.eps * xp.eye(1)


def velocity(x):
    return xp.ones(1)


def source(x):
    return xp.ones(())


def zero(x):
    return xp.zeros(1)


def exact(x, eps):
    """``-eps u'' + u' = 1``, ``u(0) = u(1) = 0``."""
    return x - (np.exp((x - 1.0) / eps) - np.exp(-1.0 / eps)) / (
        1.0 - np.exp(-1.0 / eps)
    )


def p1_space():
    return VariablesFE(
        basis=lagrange_basis(cartesian_mesh([N_CELLS], quad_order=3), 1),
        nb_variables=1,
    )


def model(eps, form_class=SUPGEllipticWeakForm, **kwargs):
    form = form_class(dim=1, A=Diffusion(eps), b=velocity, f=source, **kwargs)
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero)


NODES = np.linspace(0.0, 1.0, N_CELLS + 1)[:, None]


def test_optimal_xi_formula_and_small_peclet():
    pe = xp.asarray([1e-3, 5e-3, 2e-2, 0.5, 3.0, 40.0])
    expected = 1.0 / np.tanh(np.asarray(pe)) - 1.0 / np.asarray(pe)
    # the series branch below 1e-2 is exact to Pe^5 / 945 there
    np.testing.assert_allclose(np.asarray(optimal_xi(pe)), expected, rtol=1e-6)
    value, slope = scimba.value_and_grad(optimal_xi)(xp.asarray(0.0))
    assert float(value) == 0.0 and abs(float(slope) - 1.0 / 3.0) < 1e-12


def test_square_cell_features_ignore_axis_permutations():
    h, eps = xp.asarray(0.1), xp.asarray(0.02)
    b = xp.asarray([0.3, -0.8])
    swapped = xp.asarray([-0.8, 0.3])
    np.testing.assert_array_equal(
        np.asarray(supg_features_square_cells(h, b, eps)),
        np.asarray(supg_features_square_cells(h, swapped, eps)),
    )
    plain = np.asarray(supg_features(h, b, eps))
    assert not np.array_equal(plain, np.asarray(supg_features(h, swapped, eps)))
    np.testing.assert_array_equal(
        np.sort(plain[1:]), np.asarray(supg_features_square_cells(h, b, eps))[1:]
    )


def test_classical_tau_is_nodally_exact_in_1d():
    eps = 0.02  # cell Peclet number 3.1
    u_exact = exact(NODES[:, 0], eps)
    gaps = {}
    for name, form_class in (
        ("supg", SUPGEllipticWeakForm),
        ("galerkin", EllipticWeakForm),
    ):
        scheme = EllipticFEscheme(model(eps, form_class), p1_space())
        EllipticFEscheme.solve(scheme, matrix_free=False, tol=1e-12)
        u = np.asarray(scheme.variables.evaluate(xp.asarray(NODES))[:, 0])
        gaps[name] = np.abs(u - u_exact).max()
    print(gaps)
    assert gaps["supg"] < 1e-10
    assert gaps["galerkin"] > 1e-2


def stabilised(pde, tau):
    return model(pde.eps, tau=tau)


class Problem(ScimbaPytree):
    def __init__(self, eps):
        self.eps = xp.asarray(eps, dtype=float)


def test_closure_operator_parameters_batch_and_gradient():
    network = MLP(2, 1, hidden_sizes=[4], key=scimba.random.key(0))
    operator = FEMClosureOperator(p1_space(), LearnedSUPGTau(network), stabilised)
    n_weights = sum(int(leaf.size) for leaf in scimba.tree_util.tree_leaves(network))
    assert operator.ndof() == n_weights

    points = xp.asarray(NODES)
    problems = [Problem(e) for e in (0.02, 0.05)]
    batch = scimba.tree_util.tree_map(lambda *a: xp.stack(a), *problems)
    batched = operator.evaluate_batch(batch, points)
    looped = [
        operator.evaluate_at(operator.propagator(operator.encoder(p)), points)
        for p in problems
    ]
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), atol=1e-12)
    assert float(xp.abs(batched[0] - batched[1]).max()) > 1e-3

    theta, unravel = scimba.ravel(network)
    reference = xp.asarray(exact(NODES[:, 0], 0.02))

    def loss(th):
        op = operator.with_closure(LearnedSUPGTau(unravel(th)))
        u = op.evaluate_at(op.propagator(op.encoder(problems[0])), points)
        return xp.sum((u[:, 0] - reference) ** 2)

    direction = xp.asarray(np.random.default_rng(0).standard_normal(theta.shape))
    adjoint = float(xp.dot(scimba.grad(loss)(theta), direction))
    step = 1e-5
    finite = (
        float(loss(theta + step * direction)) - float(loss(theta - step * direction))
    ) / (2 * step)
    print(adjoint, finite)
    assert abs(finite) > 1e-6
    assert abs(adjoint - finite) < 1e-6 * max(1.0, abs(finite))


# --- nonlinear SUPG: tau(u, grad u) -------------------------------------------


def nonlinear_tau(seed=0, perturb=0.0):
    base = LearnedSUPGTau(
        MLP(2, 1, hidden_sizes=[4], key=scimba.random.key(seed)),
        features=_features_1d,
    )
    tau = NonlinearSUPGTau.from_linear(
        base, 2, hidden_sizes=(4,), key=scimba.random.key(seed + 1)
    )
    if perturb:
        theta, unravel = scimba.ravel(tau.correction)
        tau.correction = unravel(theta + perturb)
    return tau


def _features_1d(h, b, eps):
    """``(log Pe, |b| / |b|)`` in 1D."""
    speed, peclet = cell_peclet(h, b, eps)
    return xp.concatenate([xp.log(peclet)[None], xp.abs(b) / speed])


def test_nonlinear_tau_starts_bitwise_at_the_linear_one():
    tau = nonlinear_tau()
    h, b, eps = xp.asarray(0.125), xp.ones(1), xp.asarray(0.02)
    rng = np.random.default_rng(1)
    for solution in rng.standard_normal((5, 3)):
        assert float(tau.tau_at(h, b, eps, xp.asarray(solution))) == float(
            tau.base(h, b, eps)
        )
    # the correction is live: a nonzero output layer moves tau with u
    moved = nonlinear_tau(perturb=0.3)
    values = {float(moved.tau_at(h, b, eps, xp.asarray(s))) for s in rng.random((3, 3))}
    assert len(values) == 3


def nonlinear_operator(tau, warm_start=True):
    return FEMClosureOperator(
        p1_space(),
        tau,
        stabilised,
        warm_start=ClassicalSUPGTau() if warm_start else None,
    )


def test_nonlinear_solve_equals_linear_supg_batch_and_newton():
    tau = nonlinear_tau()
    points = xp.asarray(NODES)
    problems = [Problem(e) for e in (0.02, 0.05)]
    batch = scimba.tree_util.tree_map(lambda *a: xp.stack(a), *problems)
    linear = FEMClosureOperator(p1_space(), tau.base, stabilised)
    nonlinear = nonlinear_operator(tau)
    u_lin = linear.evaluate_batch(batch, points)
    u_nl = nonlinear.evaluate_batch(batch, points)
    # same scheme written two ways (f term moved into the bilinear form)
    np.testing.assert_allclose(np.asarray(u_nl), np.asarray(u_lin), atol=1e-12)

    moved = nonlinear_operator(nonlinear_tau(perturb=0.3))
    batched = moved.evaluate_batch(batch, points)
    looped = [
        moved.evaluate_at(moved.propagator(moved.encoder(p)), points) for p in problems
    ]
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), atol=1e-12)
    assert float(xp.abs(batched - u_lin).max()) > 1e-4  # the correction acts
    _, report = moved.propagator_with_report(moved.encoder(problems[0]))
    print("newton iterations", int(report.n_iter), float(report.residual))
    assert bool(report.converged) and 1 < int(report.n_iter) <= 8


def test_nonlinear_tau_implicit_gradient():
    tau = nonlinear_tau(perturb=0.1)
    operator = nonlinear_operator(tau)
    points = xp.asarray(NODES)
    problem = Problem(0.02)
    reference = xp.asarray(exact(NODES[:, 0], 0.02))
    theta, unravel = scimba.ravel(tau)

    def loss(th):
        op = operator.with_closure(unravel(th))
        u = op.evaluate_at(op.propagator(op.encoder(problem)), points)
        return xp.sum((u[:, 0] - reference) ** 2)

    direction = xp.asarray(np.random.default_rng(0).standard_normal(theta.shape))
    adjoint = float(xp.dot(scimba.grad(loss)(theta), direction))
    step = 1e-5
    finite = (
        float(loss(theta + step * direction)) - float(loss(theta - step * direction))
    ) / (2 * step)
    print(adjoint, finite)
    assert abs(finite) > 1e-6
    assert abs(adjoint - finite) < 1e-6 * max(1.0, abs(finite))


# --- the oracle, and the projector's reverse-mode fallback ---------------------


class DataProblem(AbstractPhysicalModel):
    def __init__(self, domain, eps, data):
        super().__init__(main_domain=domain)
        self.eps = xp.asarray(eps, dtype=float)
        self.data_residuals["data"] = CollocDataResidual(
            size=1, model_type="x", data=data, batchable_args=False
        )


@pytest.mark.parametrize("per_cell", [False, True])
def test_free_tau_fitted_through_the_solve_fewer_params_than_rows(per_cell):
    eps = 0.02
    pe = float(cell_peclet(1.0 / N_CELLS, xp.ones(1), eps)[1])
    xi = float(optimal_xi(xp.asarray(pe)))
    start = FreeSUPGTau.from_xi(0.5 * xi, N_CELLS if per_cell else None)
    operator = FEMClosureOperator(p1_space(), start, stabilised)
    domain = Segment1D((0.0, 1.0), is_main_domain=True)
    points = xp.asarray(NODES)
    target = xp.asarray(exact(NODES[:, 0], eps))[:, None]
    pde = DataProblem(domain, eps, (points, target))
    space = PhysicNOApproximationSpace(
        dims={"x": 1}, list_models=[operator], model_type="x"
    )
    n_params = space.compute_ndof()
    assert n_params == (N_CELLS if per_cell else 1) < points.shape[0]
    projector = ContinuousBatchedProjector(
        [pde],
        space,
        TensorizedSampler([DomainSampler(domain)], bc=False, model_type="x"),
        optimizer="ENG",
        only_data=True,
    )
    before = float(
        xp.abs(operator.evaluate_batch(_stack([pde]), points)[0] - target).max()
    )
    _, projector = projector.project(
        scimba.random.key(0),
        space,
        8,
        n_models=1,
        n_colloc=1,
        n_dl_colloc=int(points.shape[0]),
    )
    fitted = projector.space.models[0]
    after = float(
        xp.abs(fitted.evaluate_batch(_stack([pde]), points)[0] - target).max()
    )
    print(before, after)
    # 1D: the classical xi is nodally exact and the fit heads there (measured
    # in 8 epochs: 0.21 -> 2e-9 for one xi, 0.21 -> 3e-4 for one per cell,
    # whose values are not identifiable from 9 nodes); margin x30
    assert after < 5e-2 * before


def _stack(models):
    return type(models[0]).create_batch(models)


def test_rows_jacobian_falls_back_to_reverse_mode():
    @jax.custom_vjp
    def solve(x):
        return 2.0 * x

    solve.defvjp(lambda x: (solve(x), None), lambda _, g: (2.0 * g,))

    class Undeclared:
        pass

    def compute(jac_fn):
        return jax.jit(jac_fn(lambda t: solve(t) ** 2))(xp.ones(3))

    with pytest.raises(TypeError, match="forward-mode"):
        compute(jax.jacfwd)
    out = rows_jacobian(compute, 3, 5, Undeclared())
    np.testing.assert_allclose(np.asarray(out), 8.0 * np.eye(3))
    assert not supports_forward_mode(
        PhysicNOApproximationSpace(
            dims={"x": 1},
            list_models=[nonlinear_operator(nonlinear_tau())],
            model_type="x",
        )
    )
    assert supports_forward_mode(Undeclared())
