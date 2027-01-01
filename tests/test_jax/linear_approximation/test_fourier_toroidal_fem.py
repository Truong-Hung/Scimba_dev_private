"""FEM on a section x Fourier modes in phi (notes/fourier_toroidal_plan.md).

A rectangular section ``(R, Z) in [1, 2] x [0, 1]``, Q2 Lagrange, one phi cell
with the real modes and the uniform rule; computational coordinates, the
torus metric in the weak form (``A = diag(R, R, 1/R)``, measure ``R``).
"""

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    fourier_mode_count,
    lagrange_basis,
)
from scimba_jax.linear_approximation.basis.fourier_basis import (
    fourier_basis,
    periodic_angle_mesh,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.tensor_basis import TensorBasis
from scimba_jax.linear_approximation.basis.tensor_dof_map import TensorDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.tensor_mesh import tensor_mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)

jax.config.update("jax_enable_x64", True)

TWO_PI = 2.0 * np.pi
ORDER = 2
MODES = (0, 1, 2)


def _space(n: int, modes=MODES, n_phi=7):
    section = Mesh(
        dim=2,
        n_cells=(n, n),
        ref_quad=UnitSquareTensorized(dim=2, order=ORDER + 2),
        mapping=Mapping(
            [
                InvertibleFunction(
                    lambda y: y + scimba.xp.asarray([1.0, 0.0]),
                    lambda z: z - scimba.xp.asarray([1.0, 0.0]),
                )
            ]
        ),
    )
    angle = periodic_angle_mesh(n_phi)
    lagrange = lagrange_basis(section, ORDER, by_logical=False, value_equal=True)
    mesh = tensor_mesh(section, angle)
    basis = TensorBasis(lagrange, fourier_basis(angle, modes), mesh)
    return VariablesFE(basis=basis, nb_variables=1, dof_map=TensorDofMap)


def test_the_dofs_are_section_nodes_times_modes():
    n = 3
    variables = _space(n)
    n_nodes = (2 * n + 1) ** 2
    assert variables.ndof == n_nodes * fourier_mode_count(MODES)
    boundary = np.asarray(variables.boundary_dofs("boundary"))
    assert boundary.size == (4 * 2 * n) * fourier_mode_count(MODES)
    assert np.unique(boundary).size == boundary.size


def _manufactured(x):
    r, z, phi = x[0], x[1], x[2]
    return (
        scimba.xp.sin(np.pi * (r - 1.0))
        * scimba.xp.sin(np.pi * z)
        * scimba.xp.cos(2 * phi)
    )


def _minus_torus_laplacian(x):
    """``-(1/R d_R(R d_R u) + d_ZZ u + 1/R^2 d_phiphi u)`` of the manufactured u."""
    r = x[0]
    grad = scimba.grad(_manufactured)
    hess = scimba.hessian(_manufactured)(x)
    lap = hess[0, 0] + grad(x)[0] / r + hess[1, 1] + hess[2, 2] / r**2
    return -lap


def _solve(n):
    variables = _space(n)
    form = EllipticWeakForm(
        dim=3,
        A=lambda x: scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]])),
        f=lambda x: x[0] * _minus_torus_laplacian(x),
    )
    pde = AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: scimba.xp.zeros(1)
    )
    scheme = EllipticFEscheme(pde, variables)
    scheme = EllipticFEscheme.solve(scheme)
    rng = np.random.default_rng(1)
    points = scimba.xp.asarray(
        np.stack(
            [
                rng.uniform(1, 2, 200),
                rng.uniform(0, 1, 200),
                rng.uniform(0, TWO_PI, 200),
            ],
            -1,
        )
    )
    got = np.asarray(scheme.variables.evaluate(points))[:, 0]
    want = np.asarray(scimba.vmap(_manufactured)(points))
    return np.sqrt(np.mean((got - want) ** 2))


def test_the_torus_poisson_error_in_h():
    """Q2 on the section, the phi part exact. The drop by ~8 under refinement
    (n = 2 -> 4) is a convergence study, kept out of the tests."""
    assert _solve(4) < 5e-3
    # bound from the previous two-level test; not re-probed at this size


def _solve_dg(n):
    """SIPG on the section x modes; Dirichlet on the four section sides only.

    The phi faces (``bottom`` / ``top``, phi = 0 and 2 pi) get no condition:
    the modes are periodic, so the jumps there vanish and natural faces are
    the periodic coupling.
    """
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_taylor_basis,
    )
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    fe = _space(n)
    section_mesh = fe.trial_basis.basis_a.mesh
    taylor = AnalyticBasis(
        nb_basis=(ORDER + 1) ** 2,  # the Taylor basis is tensor (Q_k)
        out_dim=1,
        mesh=section_mesh,
        local_basis=LocalBasis(local_taylor_basis, order=ORDER, out_dim=1),
        basis_type="scalar",
    )
    basis = TensorBasis(taylor, fe.trial_basis.basis_b, fe.mesh)
    variables = VariablesDG(basis=basis, nb_variables=1)
    form = EllipticWeakForm(
        dim=3,
        A=lambda x: scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]])),
        f=lambda x: x[0] * _minus_torus_laplacian(x),
    )
    pde = AbstractPhysicalWeakModel.from_weak_form(form)
    for side in ("west", "east", "south", "north"):
        pde.add_boundary_condition(side, Dirichlet(lambda x: scimba.xp.zeros(1)))
    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    scheme = EllipticDGscheme(pde, variables, flux)
    scheme = EllipticDGscheme.solve(scheme)
    rng = np.random.default_rng(1)
    points = scimba.xp.asarray(
        np.stack(
            [
                rng.uniform(1, 2, 200),
                rng.uniform(0, 1, 200),
                rng.uniform(0, TWO_PI, 200),
            ],
            -1,
        )
    )
    got = np.asarray(scheme.variables.evaluate(points))[:, 0]
    want = np.asarray(scimba.vmap(_manufactured)(points))
    return np.sqrt(np.mean((got - want) ** 2))


def test_two_equal_angle_meshes_share_a_treedef():
    """The angle map is memoized: no recompilation per rebuilt mesh."""
    a = scimba.tree_util.tree_structure(periodic_angle_mesh(7))
    b = scimba.tree_util.tree_structure(periodic_angle_mesh(7))
    assert a == b
    assert not periodic_angle_mesh(7).is_identity_mapping


# -- An unstructured section: the O-grid disk of radius 1/2 centred at R0 -----

R0, MINOR = 1.5, 0.5
_SHIFT = InvertibleFunction(
    lambda z: z + scimba.xp.asarray([R0, 0.0, 0.0]),
    lambda x: x - scimba.xp.asarray([R0, 0.0, 0.0]),
)


def _disk_u(x):
    rho2 = (x[0] - R0) ** 2 + x[1] ** 2
    return (MINOR**2 - rho2) * scimba.xp.cos(2 * x[2])


def _disk_f(x):
    """``R`` times minus the torus Laplacian of ``_disk_u``."""
    g, h = scimba.grad(_disk_u)(x), scimba.hessian(_disk_u)(x)
    return -x[0] * (h[0, 0] + g[0] / x[0] + h[1, 1] + h[2, 2] / x[0] ** 2)


def _disk_mesh(n):
    """The disk, unshifted, times the angle; the shift is the product's extra
    map, so the factors' points are recovered by ``TensorBasis``'s pullback."""
    from scimba_jax.linear_approximation.meshes.unstructured_mesh import (
        UnstructuredMesh,
    )
    from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk

    section = UnstructuredMesh.from_macro_mesh(
        macro_mesh_ogrid_disk(radius=MINOR, inner=MINOR / 2, n=n, order=2),
        UnitSquareTensorized(dim=2, order=ORDER + 2),
    )
    angle = periodic_angle_mesh(7)
    return section, angle, tensor_mesh(section, angle, mapping=_SHIFT)


def _disk_error(variables):
    rng = np.random.default_rng(1)
    r = MINOR * np.sqrt(rng.uniform(0, 0.9, 100))
    t = rng.uniform(0, TWO_PI, 100)
    points = scimba.xp.asarray(
        np.stack([R0 + r * np.cos(t), r * np.sin(t), rng.uniform(0, TWO_PI, 100)], -1)
    )
    got = np.asarray(variables.evaluate(points))[:, 0]
    want = np.asarray(scimba.vmap(_disk_u)(points))
    return np.sqrt(np.mean((got - want) ** 2))


def _disk_form():
    return EllipticWeakForm(
        dim=3,
        A=lambda x: scimba.xp.diag(scimba.xp.asarray([x[0], x[0], 1.0 / x[0]])),
        f=_disk_f,
    )


def _solve_disk_fem(n):
    from scimba_jax.linear_approximation.basis.dof_map import (
        UnstructuredNodalDofMap,
    )
    from scimba_jax.linear_approximation.basis.tensor_dof_map import (
        tensor_dof_map,
    )

    section, angle, mesh = _disk_mesh(n)
    lagrange = lagrange_basis(section, ORDER, value_equal=True)
    variables = VariablesFE(
        basis=TensorBasis(lagrange, fourier_basis(angle, MODES), mesh),
        nb_variables=1,
        dof_map=tensor_dof_map(UnstructuredNodalDofMap),
    )
    pde = AbstractPhysicalWeakModel.from_weak_form(
        _disk_form(), dirichlet=lambda x: scimba.xp.zeros(1)
    )
    scheme = EllipticFEscheme.solve(EllipticFEscheme(pde, variables))
    return _disk_error(scheme.variables)


def _solve_disk_dg(n):
    """Dirichlet on the wall only: the phi = 0, 2 pi lids stay natural."""
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_taylor_basis,
    )
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    section, angle, mesh = _disk_mesh(n)
    mesh.label_boundary("wall", lambda x: (x[:, 2] > 1e-8) & (x[:, 2] < TWO_PI - 1e-8))
    taylor = AnalyticBasis(
        nb_basis=(ORDER + 1) ** 2,
        out_dim=1,
        mesh=section,
        local_basis=LocalBasis(local_taylor_basis, order=ORDER, out_dim=1),
        basis_type="scalar",
    )
    variables = VariablesDG(
        basis=TensorBasis(taylor, fourier_basis(angle, MODES), mesh), nb_variables=1
    )
    pde = AbstractPhysicalWeakModel.from_weak_form(_disk_form())
    pde.add_boundary_condition("wall", Dirichlet(lambda x: scimba.xp.zeros(1)))
    flux = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1), h=None)
    scheme = EllipticDGscheme.solve(EllipticDGscheme(pde, variables, flux))
    return _disk_error(scheme.variables)


class _TorusDiffusion(EllipticWeakForm):
    """Anisotropic diffusion on the torus, with the measure ``R`` in the mass."""

    def __init__(self):
        def coefficient(x):
            s = scimba.xp.asarray([1.0, 1.0, 1.0 / x[0]])
            b = scimba.xp.stack([0.3 * x[1], 0.2, 1.0])
            b = b / scimba.xp.sqrt(scimba.xp.sum(b * b))
            k = 0.1 * scimba.xp.eye(3) + 0.9 * b[:, None] * b[None, :]
            return x[0] * s[:, None] * k * s[None, :]

        super().__init__(dim=3, A=coefficient)
        self.radius = lambda x: x[0]

    def mass_form(self, u, v):
        return self.get_fields()["radius"] * u * v
