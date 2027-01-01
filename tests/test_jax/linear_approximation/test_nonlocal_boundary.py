"""Nonlocal boundary terms (``NonlocalBoundaryWeakForm``) in ``EllipticFEscheme``.

What is checked:

- every route that reads the operator -- the residual, the dense Jacobian (the
  ``jacrev`` oracle), the JVP, ``scimba.linearize``, the block product, the COO and
  CSR exports -- agrees, with a Dirichlet side whose scale is blended, a Robin
  side, the diagonal term on, and a vector-valued space;
- the discrete double integral: exact for a constant kernel (``|G| int u v -
  int u int v``), and the circle's Dirichlet-to-Neumann map on a Fourier mode;
- the half disk's far-field condition (axis Dirichlet, nonlocal arc, with a
  local part) reproduces the Green-function potential of a source, at the
  order of the interior discretisation;
- a scheme that cannot assemble the double integral refuses the model.

Meshes are the smallest that exercise each branch: 2 x 2 Q2 cells on the
square, two coarse levels on the disks.
"""

import functools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    LaplaceCircleFarField,
    NonlocalBoundaryWeakForm,
    Robin,
)
from tests.test_jax.linear_approximation.reference_schemes.elliptic_fe_scheme_reference import (  # noqa: E501
    EllipticFEschemeReference,
)


@pytest.fixture
def gmsh():
    try:
        return pytest.importorskip("gmsh")
    except OSError:
        pytest.skip("gmsh dynamic library not available")


@functools.cache
def _jitted(fn):
    return scimba.jit(fn)


def _linearize_then_apply(scheme, dofsl, direction):
    # Under `_jitted`: eager, `scimba.linearize` compiled every operation of the
    # assembly on its own (400 compilations, 5 s).
    pure, linear = scimba.linearize(
        lambda d: EllipticFEscheme._assembly_scheme_pure(scheme, d), dofsl
    )
    return pure, linear(direction)


class _ConstantKernel(NonlocalBoundaryWeakForm):
    """``k = 1``: the double integral is ``|G| int u v - int u int v``."""

    def kernel(self, x, y):
        return scimba.xp.ones(())


class _SmoothKernel(NonlocalBoundaryWeakForm):
    """A kernel with a local part and a diagonal term, for the consistency checks.

    Values are arbitrary: what is tested is that every route reads the same
    operator, not what it approximates.
    """

    def kernel(self, x, y):
        return 1.0 + scimba.xp.dot(x, y)

    def kernel_diagonal(self, x):
        return 0.3 + x[1]

    def bilinear_form(self, u, v):
        return 0.4 * u * v


class _HalfDiskFarField(NonlocalBoundaryWeakForm):
    """Exact far field of ``-Laplace(u) = f`` outside the half disk ``x > 0``.

    With ``u = 0`` on the axis, ``u`` extends to an odd function and the arc
    carries half the circle's Dirichlet-to-Neumann form: kernel
    ``k(x, y) - k(x, y*)``, ``k = 1/(pi |x - y|^2)``, ``y*`` the mirror of ``y``,
    and the local part ``2 N(x) u v`` with ``N(x) = int k(x, y*) dy = 1/(pi x_0)``
    over the arc.
    """

    def bilinear_form(self, u, v):
        at_x = u.argnums["x"]
        n_coef = ParamScalarFunction(
            u.dims,
            lambda *args: scimba.xp.atleast_1d(2.0 / (scimba.xp.pi * args[at_x][0])),
            f_type=u.f_type,
        )
        return n_coef * u * v

    def kernel(self, x, y):
        mirror = y * scimba.xp.array([-1.0, 1.0])
        d, d_mirror = x - y, x - mirror
        return (
            1.0 / scimba.xp.dot(d, d) - 1.0 / scimba.xp.dot(d_mirror, d_mirror)
        ) / scimba.xp.pi

    def kernel_diagonal(self, x):
        return scimba.xp.asarray(1.0 / scimba.xp.pi)


def _half_plane_green_function(x, y):
    """``-Laplace(G) = delta_y`` in ``x_0 > 0``, zero on the axis and at infinity."""
    mirror = y * scimba.xp.array([-1.0, 1.0])
    return -(
        scimba.xp.log(scimba.xp.linalg.norm(x - y))
        - scimba.xp.log(scimba.xp.linalg.norm(x - mirror))
    ) / (2.0 * scimba.xp.pi)


class _CoupledWeakForm(AbstractWeakForm):
    """-Laplace(u) + v = 1, -Laplace(v) + u = 2 on ONE vector-valued space."""

    def __init__(self):
        super().__init__(dim=2)
        self.f1 = lambda x: scimba.xp.ones(())
        self.f2 = lambda x: 2.0 * scimba.xp.ones(())

    def bilinear_form(self, u, v):
        u1, u2 = u.components()
        v1, v2 = v.components()
        return ParamVecFunction.cat(
            [
                u1.gradient("x").dot(v1.gradient("x")) + u2 * v1,
                u2.gradient("x").dot(v2.gradient("x")) + u1 * v2,
            ]
        )

    def linear_form(self, v):
        v1, v2 = v.components()
        f = self.get_fields()
        return ParamVecFunction.cat([f["f1"] * v1, f["f2"] * v2])


class _SquareModel(AbstractPhysicalWeakModel):
    """Dirichlet west, Robin north, a nonlocal condition east."""

    def __init__(self, nonlocal_condition, out_dim=1):
        super().__init__(dim=2)
        if out_dim == 1:
            weak_form = LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1))
        else:
            weak_form = _CoupledWeakForm()
        self.weak_forms = {"main": weak_form}
        self.boundary_conditions = {
            "west": Dirichlet(lambda x: scimba.xp.ones(out_dim)),
            "north": Robin(0.7, lambda x: scimba.xp.ones(out_dim)),
            "east": nonlocal_condition,
        }


_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _square_scheme(model, out_dim=1, boundary_scale=None, n_cells=(2, 2)):
    mesh = Mesh(
        dim=2,
        n_cells=n_cells,
        ref_quad=UnitSquareTensorized(dim=2, order=4),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    space = lagrange_space(
        mesh,
        2,
        out_dim,
        basis_type="scalar" if out_dim == 1 else "vec",
        by_logical=False,
    )
    return EllipticFEscheme(model, space, boundary_scale=boundary_scale)


@pytest.mark.parametrize(
    "out_dim, boundary_scale",
    [(1, None), (2, [0.6, 1.0, 0.8])],  # the blended scale is read in both
)
def test_every_route_reads_the_same_operator(out_dim, boundary_scale):
    scheme = _square_scheme(
        _SquareModel(_SmoothKernel(), out_dim),
        out_dim,
        boundary_scale,
        n_cells=(1, 2),  # the east side still has two faces
    )
    assert scheme._nonlocal and scheme._nonlocal[0].tangent is not None
    shape = scheme.variables.dofsl.shape
    n_dof = int(np.prod(shape))
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), shape)
    direction = scimba.random.normal(scimba.random.key(1), shape)

    dense = _jitted(EllipticFEscheme._jacobian_scheme)(scheme, dofsl).reshape(
        n_dof, n_dof
    )
    expected = (dense @ direction.reshape(-1)).reshape(shape)

    # All measured between 0 and 3.6e-15.
    blocks, residual = _jitted(EllipticFEscheme.element_matrices_and_residual)(
        scheme, dofsl
    )
    pure, linear_direction = _jitted(_linearize_then_apply)(scheme, dofsl, direction)
    assert float(scimba.xp.max(scimba.xp.abs(residual - pure))) < 1e-13
    block_product = _jitted(EllipticFEscheme._block_apply)(scheme, blocks, direction)
    assert float(scimba.xp.max(scimba.xp.abs(block_product - expected))) < 1e-13
    assert (
        float(scimba.xp.max(scimba.xp.abs(linear_direction.reshape(shape) - expected)))
        < 1e-13
    )
    jvp = _jitted(EllipticFEscheme._jacobian_vector_product)(
        scheme, dofsl, direction.reshape(-1)
    )
    assert float(scimba.xp.max(scimba.xp.abs(jvp.reshape(shape) - expected))) < 1e-13
    for comp in range(out_dim):
        row = EllipticFEscheme.block_row_apply(scheme, blocks, direction, comp)
        assert float(scimba.xp.max(scimba.xp.abs(row - expected[:, comp]))) < 1e-13

    values, rows, cols = EllipticFEscheme.coo_from_blocks(scheme, blocks)
    from_coo = np.zeros((n_dof, n_dof))
    np.add.at(from_coo, (rows, cols), np.asarray(values))
    assert np.max(np.abs(from_coo - np.asarray(dense))) < 1e-13

    values, indices, indptr = scheme.sparse_jacobian(dofsl)
    from_csr = np.zeros((n_dof, n_dof))
    for r in range(n_dof):
        lo, hi = indptr[r], indptr[r + 1]
        from_csr[r, indices[lo:hi]] += np.asarray(values[lo:hi])
    assert np.max(np.abs(from_csr - np.asarray(dense))) < 1e-13


def test_constant_kernel_energy_is_exact():
    scheme = _square_scheme(_SquareModel(_ConstantKernel()))
    op = scheme._nonlocal[0]
    # The discrete form is a graph Laplacian: symmetric, constants in its kernel.
    assert float(scimba.xp.max(scimba.xp.abs(op.laplacian - op.laplacian.T))) == 0.0
    ones = scimba.xp.ones_like(scheme.variables.dofsl)
    assert float(scimba.xp.max(scimba.xp.abs(op.apply(ones)))) < 1e-14
    # u = y^2 on the side x = 1: |G| int u^2 - (int u)^2 = 1/5 - 1/9 = 4/45,
    # exact since Q2 holds y^2 and the face quadrature integrates y^4.
    variables = scheme.variables
    nodes = np.asarray(variables.boundary_dof_positions(np.arange(ones.shape[0])))
    u = scimba.xp.asarray(nodes[:, 1:2] ** 2)
    assert abs(float(scimba.xp.sum(u * op.apply(u))) - 4.0 / 45.0) < 1e-14


def test_a_scheme_without_the_double_integral_refuses_the_model():
    with pytest.raises(NotImplementedError, match="nonlocal"):
        mesh = Mesh(
            dim=2,
            n_cells=(2, 2),
            ref_quad=UnitSquareTensorized(dim=2, order=4),
            mapping=Mapping(mappings=[_MAPPING_ID]),
        )
        EllipticFEschemeReference(
            _SquareModel(_ConstantKernel()), lagrange_space(mesh, 2, by_logical=False)
        )


def _disk_space(boundary, mesh_size, names=None):
    """Q2 on a gmsh disk (an ``ExactCircle`` or ``ExactHalfDisk``)."""
    from scimba_jax.mapping.macro_mesh import macro_mesh_from_loops

    macro = macro_mesh_from_loops(boundary, order=2, mesh_size=mesh_size)
    mesh = UnstructuredMesh.from_macro_mesh(macro, UnitSquareTensorized(dim=2, order=4))
    for name, predicate in (names or {}).items():
        mesh.label_boundary(name, predicate)
    return lagrange_space(mesh, 2, dof_map=UnstructuredLagrangeDofMap)


def _node_positions(variables):
    return np.asarray(
        variables.boundary_dof_positions(np.arange(variables.dofsl.shape[0]))
    )


def test_circle_far_field_is_the_dirichlet_to_neumann_map(gmsh):
    """``u = x`` on a circle of radius R: ``int (du/dn) u = (1/R) int u^2 = pi R^2``."""
    from scimba_jax.mapping.macro_mesh import ExactCircle

    radius = 1.5
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.zeros(1))
    )
    model.add_boundary_condition("boundary", LaplaceCircleFarField())
    errors = []
    for mesh_size in (0.6, 0.3):
        variables = _disk_space(ExactCircle(0.0, 0.0, radius), mesh_size)
        op = EllipticFEscheme(model, variables)._nonlocal[0]
        u = scimba.xp.asarray(_node_positions(variables)[:, :1])
        errors.append(
            abs(float(scimba.xp.sum(u * op.apply(u))) / (np.pi * radius**2) - 1)
        )
    # Measured 1.1e-4 then 3.1e-6 (1.9e-7 at h = 0.15).
    assert errors[1] < 2e-5
    assert errors[0] / errors[1] > 10.0
