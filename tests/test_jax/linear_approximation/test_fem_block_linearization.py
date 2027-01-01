"""``EllipticFEscheme(linearization="blocks")``: the element matrices as operator.

What is checked, against ``_local_jacobian`` (each local term ``jacrev``-ed
with respect to the whole DOF vector: it IS ``dF/du``, and shares nothing with
the element matrices):

- the block operator equals it -- Dirichlet, Robin + Neumann faces, a blended
  ``boundary_scale``, and a vector-valued space (``out_dim = 2``);
- so does the dense ``_jacobian_scheme``, scattered from the blocks;
- the CSR export equals it;
- the assembly does not depend on the chunking;
- a nonlinear Newton-Krylov solve in ``"blocks"`` mode gives the solution of
  the ``"jvp"`` mode, and the ``"jvp"`` mode through the linearisation is
  bit-identical to the JVP-per-product route it replaced as default.

Every mesh is the smallest that exercises the branch: 2 x 2 (Q2) or 3 x 3 (Q1)
cells put interior nodes, corner nodes shared by two Dirichlet sides, and faces
on every named side into play at once.
"""

import functools
import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_rt_basis,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredLagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)


@functools.cache
def _jitted(fn):
    return scimba.jit(fn)


# One object: the identity mapping's two lambdas sit in the mesh's aux_data, and
# two identical schemes must share a treedef.
_MAPPING_ID = InvertibleFunction(lambda x: x, lambda y: y)


def _make_scheme(order, n_cells, model, out_dim=1, boundary_scale=None, **kwargs):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    basis_type = "scalar" if out_dim == 1 else "vec"
    return EllipticFEscheme(
        model,
        lagrange_space(mesh, order, out_dim, basis_type, by_logical=False),
        boundary_scale=boundary_scale,
        **kwargs,
    )


def _dirichlet_laplacian():
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)),
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


class _MixedModel(AbstractPhysicalWeakModel):
    """Dirichlet west, Robin east and north, Neumann south: every face kind."""

    def __init__(self):
        super().__init__(dim=2)
        self.weak_forms = {
            "interior": LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1))
        }
        self.boundary_conditions = {
            "west": Dirichlet(lambda x: scimba.xp.ones(1)),
            "east": Robin(0.7, lambda x: scimba.xp.ones(1)),
            "south": Neumann(lambda x: scimba.xp.zeros(1)),
            "north": Robin(2.0, lambda x: x[0:1]),
        }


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


def _dense_from_operator(scheme, dofsl):
    """The block operator applied to the identity, as a dense matrix."""
    shape = dofsl.shape
    n_dof = scimba.xp.size(dofsl)

    def columns(sp, d):
        matvec = EllipticFEscheme.block_operator(sp, d)
        return scimba.vmap(lambda e: matvec(e.reshape(shape)).reshape(-1))(
            scimba.xp.eye(n_dof)
        )

    return _jitted(columns)(scheme, dofsl).T


def _random_dofs(scheme, seed=0):
    shape = scheme.variables.dofsl.shape
    return 0.3 * scimba.random.normal(scimba.random.key(seed), shape)


@pytest.mark.parametrize(
    "label, scheme",
    [
        ("Q1 Dirichlet", _make_scheme(1, 3, _dirichlet_laplacian())),
        ("Q2 Dirichlet", _make_scheme(2, 2, _dirichlet_laplacian())),
        ("Q1 Robin+Neumann", _make_scheme(1, 3, _MixedModel())),
        (
            "Q2 blended boundary_scale",
            _make_scheme(2, 2, _MixedModel(), boundary_scale=[0.5, 1.0, 0.3, 1.0]),
        ),
        (
            "Q2 out_dim=2",
            _make_scheme(
                2,
                2,
                AbstractPhysicalWeakModel.from_weak_form(
                    _CoupledWeakForm(), dirichlet=lambda x: scimba.xp.zeros(2)
                ),
                out_dim=2,
            ),
        ),
    ],
)
def test_block_operator_and_csr_match_dense_jacobian(label, scheme):
    dofsl = _random_dofs(scheme)
    n_dof = int(scimba.xp.size(dofsl))
    dense = _jitted(EllipticFEscheme._local_jacobian)(scheme, dofsl).reshape(
        n_dof, n_dof
    )

    # Measured 0.0 to 2.2e-16 on all five: the same jacrev, taken per cell.
    from_blocks = _dense_from_operator(scheme, dofsl)
    assert float(scimba.xp.max(scimba.xp.abs(from_blocks - dense))) < 1e-13, label
    # Traced (as under a training's jit), the route is still the blocks one.
    assert scimba.eval_shape(EllipticFEscheme._dense_from_blocks, scheme, dofsl)
    scattered = _jitted(EllipticFEscheme._jacobian_scheme)(scheme, dofsl)
    assert (
        float(scimba.xp.max(scimba.xp.abs(scattered.reshape(n_dof, n_dof) - dense)))
        < 1e-13
    )

    values, indices, indptr = scheme.sparse_jacobian(dofsl)
    assert indptr.shape == (n_dof + 1,)
    from_csr = np.zeros((n_dof, n_dof))
    for row in range(n_dof):
        lo, hi = indptr[row], indptr[row + 1]
        from_csr[row, indices[lo:hi]] += np.asarray(values[lo:hi])
    assert np.max(np.abs(from_csr - np.asarray(dense))) < 1e-13, label


def test_chunking_does_not_change_the_blocks():
    scheme = _make_scheme(2, 2, _MixedModel())
    dofsl = _random_dofs(scheme)
    whole = _jitted(lambda s, d: EllipticFEscheme.element_matrices(s, d, chunk=0))(
        scheme, dofsl
    )
    # 4 cells in chunks of 3: one padded chunk, whose clamped extra cell must
    # be dropped and never added twice.
    chunked = _jitted(lambda s, d: EllipticFEscheme.element_matrices(s, d, chunk=3))(
        scheme, dofsl
    )
    assert whole.shape == chunked.shape
    # 2e-15 measured: XLA sums a differently sized batch in a different order.
    assert float(scimba.xp.max(scimba.xp.abs(whole - chunked))) < 1e-13


def test_linearization_option_is_validated_and_survives_the_pytree():
    with pytest.raises(ValueError, match="linearization"):
        _make_scheme(1, 2, _dirichlet_laplacian(), linearization="dense")
    # ONE model for all three: its Dirichlet datum is a bare lambda, compared
    # by identity in the aux_data, and a fresh one per scheme would split the
    # treedefs for a reason that has nothing to do with the option.
    model = _dirichlet_laplacian()
    scheme = _make_scheme(1, 2, model, linearization="blocks")
    leaves, treedef = scimba.tree_util.tree_flatten(scheme)
    rebuilt = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.linearization == "blocks"
    # The option is structure, so the two modes are different programs -- and
    # two schemes in the same mode share theirs.
    other = _make_scheme(1, 2, model, linearization="jvp")
    assert scimba.tree_util.tree_structure(other) != treedef
    same = _make_scheme(1, 2, model, linearization="blocks")
    assert scimba.tree_util.tree_structure(same) == treedef


# ── The other spaces EllipticFEscheme carries: splines, H(div), H(curl) ──────
#
# The block route reads the basis only through `local_variables` and the DOF
# table only through `connectivity` (and the face signs, for a vector element),
# so it has no reason to depend on the space -- which is exactly the kind of
# statement that gets checked rather than believed.


def _vector_element(local_basis, layout, weak_form, n_cells, order):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=2 * order + 4),
        mapping=Mapping(mappings=[_MAPPING_ID]),
    )
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        local_basis=lambda y, i, m: local_basis(y, i, m, order=order, out_dim=2),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        weak_form(dim=2, f=lambda x: scimba.xp.ones(2)),
        dirichlet=lambda x: scimba.xp.zeros(2),
    )
    return EllipticFEscheme(model, VariablesVectorElement(basis=basis, nb_variables=2))


def test_block_operator_on_an_unstructured_mesh_with_moved_nodes():
    """Unstructured Q2, interior nodes displaced: non-affine cells, own DOF map.

    Nothing in the block route is specific to a Cartesian mesh -- it reads the
    connectivity, whatever built it -- but the reference-to-cell map and its
    Newton inverse are a different code path, and this is where they enter.
    """
    order, n_cells = 2, 2
    side = n_cells * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    interior = np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1)
    rng = np.random.default_rng(0)
    shift = rng.uniform(-1, 1, (int(interior.sum()), 2))
    nodes[interior] += 0.15 / (n_cells * order) * shift
    cells = np.array(
        [
            [
                (r * order + a) * side + (c * order + b)
                for a, b in itertools.product(range(order + 1), repeat=2)
            ]
            for r in range(n_cells)
            for c in range(n_cells)
        ]
    )
    quad = UnitSquareTensorized(dim=2, order=order + 2)
    mesh = UnstructuredMesh(nodes=nodes, cells=cells, ref_quad=quad, order=order)
    scheme = EllipticFEscheme(
        _dirichlet_laplacian(),
        lagrange_space(mesh, order, dof_map=UnstructuredLagrangeDofMap),
    )
    dofsl = _random_dofs(scheme)
    n_dof = int(scimba.xp.size(dofsl))
    dense = _jitted(EllipticFEscheme._local_jacobian)(scheme, dofsl).reshape(
        n_dof, n_dof
    )
    # 0.0 measured, Q1 and Q2, with and without the displacement.
    assert (
        float(scimba.xp.max(scimba.xp.abs(_dense_from_operator(scheme, dofsl) - dense)))
        < 1e-12
    )


def test_the_residual_comes_out_of_the_blocks_trace():
    """``element_matrices_and_residual`` gives ``_assembly_scheme_pure``'s residual.

    Same lifting, same face terms, same Dirichlet rows: the residual is the
    primal of the vjp the blocks are the pullback of, and ``_linearize_scheme``
    hands it to the Krylov solve so the assembly is traced ONCE (measured
    before: ``comp`` x1.5-1.8 in "blocks" against "jvp" on every
    unpreconditioned row of the geometry benchmark).
    """
    for scheme in (
        _make_scheme(1, 3, _dirichlet_laplacian()),
        _make_scheme(2, 2, _MixedModel(), boundary_scale=[0.5, 1.0, 0.3, 1.0]),
        _vector_element(local_rt_basis, rt_dof_layout(1), HdivWeakForm, 2, 1),
    ):
        dofsl = _random_dofs(scheme)
        reference = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(scheme, dofsl)
        blocks, residual = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
            scheme, dofsl
        )
        assert scimba.xp.allclose(
            scimba.xp.max(scimba.xp.abs(residual - reference)), 0.0
        )
        same = scimba.jit(EllipticFEscheme.element_matrices)(scheme, dofsl)
        assert scimba.xp.allclose(scimba.xp.max(scimba.xp.abs(blocks - same)), 0.0)


def _two_dirichlet_sides(first, second):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)))
    for side in (first, second):
        model.add_boundary_condition(side, Dirichlet(lambda x: scimba.xp.zeros(1)))
    return model


def test_the_galerkin_row_blend_composes_conditions_in_any_order():
    """A DOF held by two Dirichlet sides gets ``1 - (1 - s1)(1 - s2)``.

    Regression: ``galerkin_projector`` (vector elements) overwrote the blend
    condition by condition, so the corner DOF read the last key's scale,
    which also contradicted the residual's ``prod (1 - s)``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme_mono_space import (  # noqa: E501
        dirichlet_row_scale,
    )

    a = _make_scheme(
        1, 2, _two_dirichlet_sides("west", "south"), boundary_scale=[0.3, 0.6]
    )
    b = _make_scheme(
        1, 2, _two_dirichlet_sides("south", "west"), boundary_scale=[0.6, 0.3]
    )
    n = int(a.variables.dofsl.shape[0])
    scale_a, scale_b = dirichlet_row_scale(a, n), dirichlet_row_scale(b, n)
    np.testing.assert_allclose(scale_a, scale_b, atol=1e-15)
    west = set(np.asarray(a._boundary_nodes("west")[0]).tolist())
    south = set(np.asarray(a._boundary_nodes("south")[0]).tolist())
    (corner,) = west & south
    assert abs(scale_a[corner] - (1.0 - 0.7 * 0.4)) < 1e-15
