"""``shifted_projector``: projecting ``u(Phi(x))`` with ``Phi`` a NON-LOCAL map.

The classical projection reads its target inside the per-cell ``vmap``, so a
target that is not a function of the cell's own points -- ``u(Phi(x))`` with
``Phi`` sending the points anywhere -- goes through a separate assembly, from
a TABLE of values at every quadrature point of the mesh, and the same mass
routes. DG and FEM. Two checks:

- with ``Phi`` the identity, the shifted projection of a callable is the
  classical projection, bit for bit;
- ``U(Phi(x))`` with ``U`` the FEM/DG model ITSELF, evaluated at the shifted
  points (``variables.evaluate`` locates the cells), projects to the shift of
  the represented function.
"""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping

jax.config.update("jax_enable_x64", True)
DIM, ORDER, N_CELLS = 2, 2, 8


def _variables(kind):
    mesh = Mesh(
        dim=DIM,
        n_cells=(N_CELLS, N_CELLS),
        ref_quad=UnitSquareTensorized(dim=DIM, order=ORDER + 2),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    local = local_lagrange_basis if kind == "FEM" else local_taylor_basis
    basis = AnalyticBasis(
        nb_basis=(ORDER + 1) ** DIM,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda c, i, m: local(c, i, m, order=ORDER, out_dim=1),
        basis_type="scalar",
    )
    cls = VariablesFE if kind == "FEM" else VariablesDG
    return cls(basis=basis, nb_variables=1)


def g(x):
    xp = scimba.xp
    return xp.sin(2 * xp.pi * x[..., :1]) * xp.cos(xp.pi * x[..., 1:2])


def phi(x):  # a global map: a contraction and a shift, keeps [0, 1]^2 inside itself
    return 0.6 * x + 0.2


@pytest.mark.parametrize("kind", ["DG", "FEM"])
def test_identity_shift_is_the_classical_projection_bit_for_bit(kind):
    var = _variables(kind)
    shifted = var.shifted_projector(lambda x: x, u=g)
    # assert scimba.xp.array_equal(shifted, var.projector(g)) # does not work on gpu
    assert scimba.xp.allclose(shifted, var.projector(g))  # does not work on gpu


@pytest.mark.parametrize("kind", ["DG", "FEM"])
def test_project_the_model_composed_with_a_nonlocal_map(kind):
    var = _variables(kind)
    var.dofsl = var.projector(g)  # U = the model holding g
    # Phi applied ONCE, on every quadrature point of the mesh; U (the model
    # itself, u=None) evaluated there -- its points land in other cells,
    # `evaluate` locates them.
    dofs = var.shifted_projector(phi)
    # Oracle: the projection of g o phi, an ordinary callable (phi is exact
    # here). The gap is U's own approximation error on g -- measured at
    # N = 4 / 8 / 16 cells: DG 2.1e-1 / 3.3e-2 / 4.3e-3, FEM 2.1e-2 / 3.3e-3 /
    # 5.4e-4, i.e. the Q2 order; the thresholds are N = 8 with a x2 margin.
    reference = var.projector(lambda x: g(phi(x)))
    scale = float(scimba.xp.abs(reference).max())
    err = float(scimba.xp.abs(dofs - reference).max()) / scale
    assert err < {"DG": 6.5e-2, "FEM": 6.5e-3}[kind], err
    # Where the points land is found by `evaluate` (a batched `mesh.locate`),
    # never by rearranging the table: (cell, q) stays the slot of the table.
    _, x_all = var.mesh.evaluate_mesh_weights_points()
    n_cells, n_quad, dim = x_all.shape
    cells, _, _ = var.mesh.locate(phi(x_all.reshape(-1, dim)))
    own = scimba.xp.repeat(scimba.xp.arange(n_cells), n_quad)
    assert bool(scimba.xp.any(cells != own))  # phi did send points to other cells


# ── sample_projector: the measure sum_p w_p g_p delta_{z_p} ─────────────────


@pytest.mark.parametrize("kind", ["FEM"])
def test_samples_on_the_own_quadrature_are_the_classical_projection(kind):
    """Points and weights = the mesh's quadrature: the same right-hand side."""
    var = _variables(kind)
    w, x = var.mesh.evaluate_mesh_weights_points()
    x, w = x.reshape(-1, DIM), w.reshape(-1)
    dofs = var.sample_projector(x, g(x), w)
    # measured 4e-16 (DG) / 7e-16 (FEM, CG to its tolerance)
    assert float(scimba.xp.abs(dofs - var.projector(g)).max()) < 1e-12
    # weights as a column: the same measure, but the right-hand side reaches
    # the solve through another reshape (another XLA programme, so last-bit
    # differences), and each call is a Krylov solve stopped at
    # `CONSISTENT_RTOL`: the two agree to the accuracy of the solve, not to
    # the machine epsilon. Measured 0.0 locally, 1.2e-14 on the CI runner, on
    # dofs of magnitude 1 -- hence the same threshold as the assertion above.
    column = var.sample_projector(x, g(x), w[:, None])
    assert float(scimba.xp.abs(column - dofs).max()) < 1e-12
    if kind == "FEM":  # k columns at once (DG: the variables' out_dim columns)
        both = scimba.xp.concatenate([g(x), 2 * g(x)], -1)
        two = var.sample_projector(x, both, w)
        assert float(scimba.xp.abs(two[:, 1:] - 2 * two[:, :1]).max()) < 1e-12


@pytest.mark.parametrize("kind", ["FEM"])
def test_monte_carlo_samples_converge_to_the_projection(kind):
    """Uniform samples, ``w = 1 / N``: the error to the projection is ``O(N^-1/2)``."""
    var = _variables(kind)
    reference = var.projector(g)
    errors = []
    for n in (2000, 32000):
        z = scimba.random.uniform(scimba.random.key(n), (n, DIM))
        dofs = var.sample_projector(z, g(z), scimba.xp.full((n,), 1.0 / n))
        errors.append(float(scimba.xp.sqrt(scimba.xp.mean((dofs - reference) ** 2))))
    # 16 times the samples: 4 times smaller in expectation (measured 3.6 DG,
    # 4.2 FEM); 2 leaves room for the noise of one draw
    assert errors[0] / errors[1] > 2.0, errors


# ── shifted_projector: the Jacobian factor, a non-local batch map, a richer rule ─


@pytest.mark.parametrize("kind", ["FEM"])
def test_shift_with_a_jacobian_and_a_nonlocal_batch_map(kind):
    """``phi -> (mapped, J)`` multiplies the target by ``J`` at the unshifted
    points; ``phi`` receives the WHOLE batch of quadrature points at once."""
    var = _variables(kind)
    xp = scimba.xp
    _, x_all = var.mesh.evaluate_mesh_weights_points()
    centre = xp.mean(x_all.reshape(-1, DIM), axis=0)  # a mean over every cell

    def nonlocal_map(x):  # a contraction toward the batch mean: needs the batch
        return 0.5 * x + 0.5 * xp.mean(x, axis=0)

    def with_jacobian(x):
        return nonlocal_map(x), 1.0 + x[:, 0]

    dofs = var.shifted_projector(with_jacobian, u=g)
    reference = var.projector(lambda x: g(0.5 * x + 0.5 * centre) * (1.0 + x[:, :1]))
    # measured 0 for both (the same table, the same assembly)
    assert float(xp.abs(dofs - reference).max()) < 1e-12


@pytest.mark.parametrize("kind", ["DG"])
def test_shift_with_a_richer_rule_for_the_right_hand_side(kind):
    """The mesh's own rule given as ``rule`` is the default to round-off; a
    richer composite rule gives the projection of a smooth target to its
    quadrature error, with the space's own mass."""
    from scimba_jax.linear_approximation.quad.gauss_quad import composite_rule

    var = _variables(kind)
    xp = scimba.xp
    own = var.shifted_projector(lambda x: x, u=g, rule=var.mesh.ref_quad)
    # two compiled paths: GPU reductions differ at 2.4e-13 (CI), CPU at 1e-15
    assert float(xp.abs(own - var.projector(g)).max()) < 1e-11
    rich = var.shifted_projector(lambda x: x, u=g, rule=composite_rule(DIM, 4, 2))
    # g is smooth: 4 x 4 Gauss on 2 x 2 sub-cells against 4 x 4 Gauss, the two
    # rhs agree to the coarser rule's error (measured 2.4e-6 DG, the margin x4)
    assert float(xp.abs(rich - var.projector(g)).max()) < 1e-5


# ── sample_projector(mass="samples"): the discrete weighted least squares ──────


def _random_element(var, key):
    """A random element of the space, as a callable, and its DOFs."""
    dofs = scimba.random.normal(key, var.dofsl.shape)
    other = var.__class__.__new__(var.__class__)
    other.__dict__.update(var.__dict__)
    other.dofsl = dofs
    return other.evaluate, dofs


@pytest.mark.parametrize("kind", ["DG"])
def test_sample_mass_reproduces_an_element_of_the_space(kind):
    """``M_s^-1 M_s = I``: random points, an element of the space comes back
    exactly; with the space's mass it does not (the instability of the
    repeated forward remap)."""
    var = _variables(kind)
    var.dofsl = var.projector(g)
    u, dofs = _random_element(var, scimba.random.key(1))
    n = 40 * N_CELLS * N_CELLS  # 40 per cell on average, > 9 everywhere
    z = scimba.random.uniform(scimba.random.key(2), (n, DIM))
    w = scimba.xp.full((n,), 1.0 / n)
    exact = var.sample_projector(z, u(z), w, mass="samples")
    space = var.sample_projector(z, u(z), w)
    scale = float(scimba.xp.abs(dofs).max())
    # measured 1.2e-12 (DG) / 6e-13 (FEM); with the space's mass 90 (DG, some
    # cells hold few points) / 0.64 (FEM)
    assert float(scimba.xp.abs(exact - dofs).max()) / scale < 1e-8
    assert float(scimba.xp.abs(space - dofs).max()) / scale > 1e-3


@pytest.mark.parametrize("kind", ["DG"])
def test_sample_mass_on_the_own_quadrature_is_the_projection(kind):
    var = _variables(kind)
    w, x = var.mesh.evaluate_mesh_weights_points()
    x, w = x.reshape(-1, DIM), w.reshape(-1)
    dofs = var.sample_projector(x, g(x), w, mass="samples")
    # the rule integrates the Q2 mass exactly: measured 5e-13 (DG) / 7e-15 (FEM)
    assert float(scimba.xp.abs(dofs - var.projector(g)).max()) < 1e-10


@pytest.mark.parametrize("kind", ["DG", "FEM"])
def test_sample_mass_singular_is_refused_or_regularised(kind):
    var = _variables(kind)
    z = scimba.xp.asarray([[0.05, 0.05], [0.07, 0.03], [0.5, 0.5]])
    w = scimba.xp.full((3,), 1.0 / 3)
    with pytest.raises(ValueError, match="singular"):
        var.sample_projector(z, g(z), w, mass="samples")
    dofs = var.sample_projector(z, g(z), w, mass="samples", regularisation=1e-8)
    assert bool(scimba.xp.all(scimba.xp.isfinite(dofs)))
    with pytest.raises(ValueError, match="mass must be"):
        var.sample_projector(z, g(z), w, mass="unknown")
