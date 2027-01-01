r"""``ClosedScheme``: ``u = u_h + g``, ``g`` on ``W = Q2``, ``gamma = mask * G(alpha)``.

Each case is checked against a computation that does not use the closure:

- ``G = 0`` is the FE scheme bit for bit (dense Newton, Newton-Krylov);
- a known ``g`` (``G`` constant) is the scheme with the source shifted by
  ``-(grad g, grad v)``;
- the fixed point (``closure_iteration="fixed_point"``) converges to the
  composite Newton's solution;
- the gradient of a functional of the solve with respect to ``G``'s
  parameters, against central differences with a Richardson step (dense
  Newton, BiCGSTAB, through the fixed point), and the adjoint ``J_u^T`` alone
  is measurably wrong;
- a batch over networks (``solve_pure_batch`` with ``with_closure``) is the
  loop, and new networks recompile nothing;
- the mask (hierarchical surplus, Dirichlet sides), the refusals, and the
  evaluation of ``u_h + g`` after ``solve``.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.closed_scheme import (
    ClosedScheme,
    held_closure_dofs,
    with_closure_dofs,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import (
    LinearKrylov,
    NewtonKrylov,
    NewtonSolver,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import ClosureOp
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree, stack_pytrees

xp = scimba.xp
pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="derivatives through the solve: JAX"
)


def _one(x):
    return xp.ones(1)


def _zero(x):
    return xp.zeros(1)


def _identity(x, u):
    return xp.eye(x.shape[0])


def _cubic(x, u):
    return 3.0 * u[0] ** 2


def _ten(x):
    return 10.0 * xp.ones(())


def _model(dim, nonlinear):
    if nonlinear:
        form = NLEllipticWeakForm(dim=dim, A=_identity, c=_cubic, f=_ten)
    else:
        form = LaplacianWeakForm(dim=dim, f=_one)
    return AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)


class _Scaled(ScimbaPytree):
    """``G(alpha) = scale * net(alpha)``."""

    def __init__(self, net, scale):
        self.net = net
        self.scale = float(scale)

    def __call__(self, alpha):
        return self.scale * self.net(alpha)


class _Constant(ScimbaPytree):
    """``G(alpha) = gamma``."""

    def __init__(self, gamma):
        self.gamma = gamma

    def __call__(self, alpha):
        return self.gamma


def _schemes(dim, n, nonlinear, assembly="auto", closure_degree=2, degree=1):
    """The FE scheme carrying ``ClosureOp(W)``, and the same scheme without it."""
    mesh = cartesian_mesh([n] * dim, quad_order=6)
    w = VariablesFE(basis=lagrange_basis(mesh, closure_degree), nb_variables=1)
    v = VariablesFE(
        basis=lagrange_basis(mesh, degree), nb_variables=1, post_processing=ClosureOp(w)
    )
    plain = VariablesFE(basis=lagrange_basis(mesh, degree), nb_variables=1)
    model = _model(dim, nonlinear)
    return (
        EllipticFEscheme(model, v, assembly=assembly),
        EllipticFEscheme(_model(dim, nonlinear), plain, assembly=assembly),
        w,
    )


def _network(inner, w, scale=0.05, seed=0):
    n_v, n_w = int(inner.variables.dofsl.shape[0]), int(w.dofsl.shape[0])
    net = MLP(n_v, n_w, hidden_sizes=[8], key=scimba.random.key(seed))
    return _Scaled(net, scale)


DENSE = NewtonSolver(tol=1e-13, max_iter=30)
KRYLOV = NewtonKrylov(tol=1e-13, max_iter=30, cg_solver="bicgstab")


@pytest.mark.parametrize("solver", [DENSE, KRYLOV], ids=["dense", "krylov"])
def test_zero_closure_is_the_scheme_bit_for_bit(solver):
    inner, plain, w = _schemes(1, 8, nonlinear=True)
    closed = ClosedScheme(inner, _Constant(xp.zeros(w.dofsl.shape)))
    a, report = ClosedScheme.solve_pure(closed, solver=solver)
    b, plain_report = EllipticFEscheme.solve_pure(plain, solver=solver)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert int(report.n_iter) == int(plain_report.n_iter)


class _ShiftedSource(LaplacianWeakForm):
    """``(grad u, grad v) = (f, v) - (grad g, grad v)``, ``g`` known on ``W``."""

    def __init__(self, space, gamma):
        super().__init__(dim=2, f=_one)
        self._space = space
        self._gamma = gamma

    def linear_form(self, v):
        g = self.known_field(self._space, self._gamma)
        return self.get_fields()["f"] * v - g.gradient("x").dot(v.gradient("x"))


@pytest.mark.parametrize("assembly", ["auto", "general"])
def test_known_closure_is_the_shifted_source_scheme(assembly):
    inner, _, w = _schemes(2, 4, nonlinear=False, assembly=assembly)
    gamma = np.random.default_rng(0).normal(size=w.dofsl.shape) * 0.1
    gamma[held_closure_dofs(inner)] = 0.0
    gamma = xp.asarray(gamma)
    closed = ClosedScheme(inner, _Constant(gamma))
    mesh = inner.variables.mesh
    space = VariablesFE(basis=lagrange_basis(mesh, 1), nb_variables=1)
    model = AbstractPhysicalWeakModel.from_weak_form(
        _ShiftedSource(w, gamma), dirichlet=_zero
    )
    shifted = EllipticFEscheme(model, space, assembly=assembly)
    a, _ = ClosedScheme.solve_pure(closed, solver=DENSE)
    b, _ = EllipticFEscheme.solve_pure(shifted, solver=DENSE)
    assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-14


@pytest.mark.parametrize("solver", [DENSE, KRYLOV], ids=["dense", "krylov"])
def test_fixed_point_converges_to_the_composite_newton(solver):
    inner, plain, w = _schemes(2, 4, nonlinear=True)
    closed = ClosedScheme(inner, _network(inner, w))
    a, report = ClosedScheme.solve_pure(closed, solver=solver)
    f, fixed = ClosedScheme.solve_pure(
        closed, solver=solver, closure_iteration="fixed_point"
    )
    plain_dofs, _ = EllipticFEscheme.solve_pure(plain, solver=solver)
    assert bool(report.converged) and bool(fixed.converged)
    assert int(fixed.n_iter) == 0 and 0 < int(fixed.n_outer) < 20
    assert float(fixed.contraction) < 1.0
    assert float(np.max(np.abs(np.asarray(a) - np.asarray(f)))) < 1e-11
    # the closure changes the resolved part on a nonlinear problem
    assert float(np.max(np.abs(np.asarray(a) - np.asarray(plain_dofs)))) > 1e-4


def _leaves_and_direction(closure):
    leaves, treedef = scimba.tree_util.tree_flatten(closure)
    rng = np.random.default_rng(1)
    direction = [xp.asarray(rng.normal(size=leaf.shape)) for leaf in leaves]
    return leaves, treedef, direction


@pytest.mark.parametrize(
    "solver, iteration",
    [(DENSE, "newton"), (KRYLOV, "newton"), (KRYLOV, "fixed_point")],
    ids=["dense", "krylov", "krylov-fixed-point"],
)
def test_gradient_through_the_closed_solve_matches_finite_differences(
    solver, iteration
):
    inner, _, w = _schemes(2, 4, nonlinear=True)
    leaves, treedef, direction = _leaves_and_direction(_network(inner, w))

    def functional(t):
        moved = [leaf + t * d for leaf, d in zip(leaves, direction)]
        closed = ClosedScheme(inner, scimba.tree_util.tree_unflatten(treedef, moved))
        a, _ = ClosedScheme.solve_pure(
            closed, solver=solver, closure_iteration=iteration
        )
        return 0.5 * xp.sum(a * a)

    exact = float(scimba.jit(scimba.grad(functional))(0.0))
    f = scimba.jit(functional)
    h = 1e-4
    central = [float((f(s) - f(-s)) / (2 * s)) for s in (h, 2 * h)]
    richardson = (4 * central[0] - central[1]) / 3
    assert abs(exact - richardson) < 1e-8 * abs(richardson)


def test_the_adjoint_of_the_fe_part_alone_is_wrong():
    """``J_u^T`` without ``(J_g L_G)^T``: the trap the composite adjoint avoids."""
    inner, _, w = _schemes(2, 4, nonlinear=True)
    closed = ClosedScheme(inner, _network(inner, w, scale=0.2))
    a, _ = ClosedScheme.solve_pure(closed, solver=DENSE)
    n = a.size
    full = ClosedScheme._jacobian_scheme(closed, a).reshape(n, n)
    frozen = with_closure_dofs(inner, ClosedScheme.closure_dofs(closed, a))
    j_u = type(frozen)._jacobian_scheme(frozen, a).reshape(n, n)
    rhs = -a.reshape(-1)
    _, pull = scimba.vjp(
        lambda c: ClosedScheme._assembly_scheme_pure(c, a).reshape(-1), closed
    )

    def gradient(jacobian):
        (g,) = pull(xp.linalg.solve(jacobian.T, rhs))
        return np.concatenate(
            [np.ravel(x) for x in scimba.tree_util.tree_leaves(g.closure)]
        )

    exact = gradient(full)
    exact_auto = np.concatenate(
        [
            np.ravel(x)
            for x in scimba.tree_util.tree_leaves(
                scimba.grad(
                    lambda c: (
                        0.5 * xp.sum(ClosedScheme.solve_pure(c, solver=DENSE)[0] ** 2)
                    )
                )(closed).closure
            )
        ]
    )
    assert np.max(np.abs(exact - exact_auto)) < 1e-10 * np.max(np.abs(exact))
    assert np.max(np.abs(gradient(j_u) - exact)) > 1e-3 * np.max(np.abs(exact))


def test_refusals():
    inner, _, w = _schemes(1, 4, nonlinear=True)
    closed = ClosedScheme(inner, _network(inner, w))
    with pytest.raises(ValueError, match="nonlinear in alpha"):
        ClosedScheme.solve_pure(closed, solver=LinearKrylov(cg_solver="bicgstab"))
    with pytest.raises(ValueError, match="not symmetric"):
        ClosedScheme.solve_pure(closed, solver=NewtonKrylov(cg_solver="lax"))
    with pytest.raises(ValueError, match="transpose"):
        ClosedScheme.solve_pure(
            closed,
            solver=NewtonKrylov(cg_solver="bicgstab", adjoint="complex_symmetric"),
        )
    with pytest.raises(ValueError, match="operator_source"):
        ClosedScheme.solve_pure(
            closed,
            closure_iteration="fixed_point",
            inner_solver=LinearKrylov(operator_source="preconditioner"),
        )
    with pytest.raises(ValueError, match="closure_iteration"):
        ClosedScheme.solve_pure(closed, closure_iteration="picard")
    # no element blocks: a block consumer would take J_u for the Jacobian
    assert not hasattr(ClosedScheme, "element_matrices")
    with pytest.raises(AttributeError):
        ClosedScheme._make_element_matrices_fn()
    with pytest.raises(TypeError, match="ClosureOp"):
        _, plain, _ = _schemes(1, 4, nonlinear=True)
        ClosedScheme(plain, _network(inner, w))


def test_mask_hierarchical_surplus_and_dirichlet():
    inner, _, w = _schemes(2, 3, nonlinear=False)
    held = held_closure_dofs(inner)
    n_side = 7  # Q2 nodes per direction on 3 cells
    corners = {i * n_side + j for i in range(0, n_side, 2) for j in range(0, n_side, 2)}
    boundary = set(np.asarray(w.boundary_dofs("boundary")).tolist())
    assert set(held.tolist()) == corners | boundary
    assert set(held_closure_dofs(inner, surplus=False).tolist()) == boundary
    over_q2, _, _ = _schemes(1, 2, nonlinear=False, closure_degree=3, degree=2)
    with pytest.raises(ValueError, match="not nodes of W"):
        held_closure_dofs(over_q2)


def test_batch_over_networks_is_the_loop_without_recompiling():
    inner, _, w = _schemes(2, 4, nonlinear=True)
    nets = [_network(inner, w, seed=s) for s in range(3)]
    closed = ClosedScheme(inner, nets[0])

    def build(c, g):
        return c.with_closure(g)

    batched = scimba.jit(
        lambda c, items: ClosedScheme.solve_pure_batch(
            build, c, items, solver=KRYLOV, closure_iteration="fixed_point"
        )[0]
    )
    out = batched(closed, stack_pytrees(*nets[:2]))
    for i in range(2):
        alone, _ = ClosedScheme.solve_pure(closed.with_closure(nets[i]), solver=KRYLOV)
        assert float(np.max(np.abs(np.asarray(out[i]) - np.asarray(alone)))) < 1e-11
    again = stack_pytrees(nets[2], nets[0])
    assert (
        scimba.count_compilations(
            lambda: scimba.block_until_ready(batched(closed, again))
        )
        == 0
    )
    single = scimba.jit(
        lambda c: ClosedScheme.solve_pure(
            c, solver=KRYLOV, closure_iteration="fixed_point"
        )[0]
    )
    single(closed)
    assert (
        scimba.count_compilations(
            lambda: scimba.block_until_ready(single(closed.with_closure(nets[1])))
        )
        == 0
    )


def test_solve_stores_the_closure_for_evaluation():
    inner, _, w = _schemes(2, 4, nonlinear=True)
    closed = ClosedScheme(inner, _network(inner, w, scale=0.2))
    ClosedScheme.solve(closed, solver=KRYLOV)
    alpha = np.asarray(closed.variables.dofsl)
    gamma = np.asarray(ClosedScheme.closure_dofs(closed, xp.asarray(alpha)))
    assert np.max(np.abs(gamma)) > 1e-3
    points = xp.asarray(np.random.default_rng(2).uniform(0.05, 0.95, (5, 2)))
    u = np.asarray(closed.variables.evaluate(points))
    plain = VariablesFE(basis=lagrange_basis(inner.variables.mesh, 1), nb_variables=1)
    plain.dofsl = xp.asarray(alpha)
    fine = VariablesFE(basis=lagrange_basis(inner.variables.mesh, 2), nb_variables=1)
    fine.dofsl = xp.asarray(gamma)
    expected = np.asarray(plain.evaluate(points)) + np.asarray(fine.evaluate(points))
    assert np.max(np.abs(u - expected)) < 1e-12
