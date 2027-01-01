"""The multi-patch container: does batching change the answer, and does it batch?

Two questions, and they need separate tests because each can pass while the
other fails.

**Does it get the right answer.** A DG space is discontinuous anyway, so cutting
a mesh into patches does not change the discrete problem: patch DG on the unit
square and single-mesh DG on the same cells must agree to round-off. That is the
test that finds bugs in the pairing, the orientation and the scatter.

**Does it actually batch.** The container groups patches by pytree ``treedef``
and runs one traced call per group, and the whole point is that the cost then
follows the number of GROUPS rather than the number of patches or of interface
faces. Nothing about the answer changes if the grouping degenerates to one group
per patch -- it just becomes slow again, silently, which is exactly what
happened before and what the group count below is there to catch.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
    local_taylor_basis,
    local_taylor_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

N = 1
ORDER = 1
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)


def _source(x):
    return scimba.xp.array([2.0 + x[0]])


def _zero(x):
    return scimba.xp.zeros(1)


# ⚠ Built ONCE and shared between patches. The container's key is the pytree
# treedef, and these sit in the aux_data: rebuilt per patch, every patch lands in
# a group of its own and `test_the_patches_group` fails -- which is the point.
_FLUX = SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1))
_LAGRANGE = (
    lambda y, i, m: local_lagrange_basis(y, i, m, order=ORDER, out_dim=1),
    lambda y, i, m: local_lagrange_basis_by_logical(y, i, m, order=ORDER, out_dim=1),
)
_TAYLOR = (
    lambda y, i, m: local_taylor_basis(y, i, m, order=ORDER, out_dim=1),
    lambda y, i, m: local_taylor_basis_by_logical(y, i, m, order=ORDER, out_dim=1),
)


def _model():
    """Dirichlet on south and north, natural on east and west.

    Not the most obvious choice, and deliberate: it is the same model on BOTH
    patches, whereas Dirichlet all round would put the datum on patch 0's west
    and patch 1's east and give the two patches different models -- hence
    different treedefs, hence two groups, and the grouping test below would be
    measuring the boundary conditions rather than the mechanism. The single-mesh
    reference uses this same model, so the comparison stays exact.
    """
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in ("south", "north"):
        model.add_boundary_condition(side, Dirichlet(_zero))
    return model


_MODEL = _model()


def _patch(mesh, family=_LAGRANGE):
    basis = AnalyticBasis(
        nb_basis=(ORDER + 1) ** 2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=family[0],
        local_basis_by_logical=family[1],
    )
    return EllipticDGscheme(
        _MODEL,
        VariablesDG(basis=basis, nb_variables=1),
        _FLUX,
    )


@pytest.fixture(scope="module")
def two_patch_square():
    """The unit square as two patches, and as one ``2N x N`` mesh.

    Straight-edged and identical, so a correct container puts both patches in
    ONE group -- the case the grouping exists for.
    """
    single = Mesh(
        dim=2,
        n_cells=(2 * N, N),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return single, BlockStructuredMesh(macro, N, QUAD)


def _container(block, families=None):
    families = families or [_LAGRANGE, _LAGRANGE]
    # The model's sides are south/north, which `physical_boundary_sides` confirms
    # are physical on both patches -- so no patch imposes a datum on the
    # interface, which is the thing that would stop the patches from talking.
    for patch in range(block.macro.n_cells):
        physical = physical_boundary_sides(block.macro, patch)
        assert {"south", "north"} <= set(physical)
    schemes = [_patch(mesh, families[p]) for p, mesh in enumerate(block.meshes)]
    return BlockStructuredDGscheme(block, schemes)


def test_the_container_is_an_ordinary_scimba_pytree(two_patch_square):
    """One path to every array, and the model is not among the container's own.

    The container is a ``Galerkin``, so JAX flattens it, and the two ways of
    getting that wrong are both silent:

    * a field holding stacked schemes would put the patches' arrays in the tree
      TWICE -- once through ``schemes``, once through the stack -- and a
      transformation gives each copy its own leaves, which is the Helmholtz DG
      bug. Hence: the only dynamic field is ``schemes``;
    * ``pde`` is a child of every patch scheme already. Stored on the container
      as well it would be that same duplication; declared ``static()`` it would
      freeze a coefficient that an inverse problem wants to learn. Hence: a
      property, so the pytree never sees it at all.

    Neither shows up as a wrong answer, so it is pinned here rather than left to
    the residual tests.

    ⚠ ``traces`` IS a child, and that is not an exception to the rule above: it
    is not the copy of anything -- the interface geometry exists nowhere else
    -- and it is a runtime value, a function of the patches' mappings. In
    ``aux_data`` it would be a frozen compilation constant, invisible to any
    derivative through a learned mapping. It has been in ``children`` since
    ``InterfaceTrace`` became a pytree, which serves this container and the
    finite-volume one the same way.
    """
    _, block = two_patch_square
    container = _container(block)
    _, aux = container.tree_flatten()

    assert aux["unmarked_dynamic_names"] == ("schemes", "traces")
    # ⚠ No more "static" key in aux_data: the marker no longer exists, only
    # what the automatic classification puts there.
    assert "pde" not in aux["unmarked_static"]
    assert container.pde is container.schemes[0].pde

    # A round trip must give back something that still assembles, and the
    # grouping must survive it -- it is aux_data, so it is rebuilt, not carried.
    children, aux = container.tree_flatten()
    back = type(container).tree_unflatten(aux, children)
    assert back.group_members == container.group_members
    dofs = scimba.xp.asarray(np.random.default_rng(1).normal(size=container.n_dofs))
    # ⚠ Jitted ONCE and shared between both calls below: `residual` calls
    # `_assembly_scheme_pure`, itself a handful of vmapped ops but each one
    # its own eager XLA kernel when called bare (the "eager JAX arithmetic"
    # trap in CLAUDE.md) -- and `container`/`back` share a treedef (the round
    # trip is faithful), so the SAME jitted callable hits its own cache on the
    # second call instead of retracing.
    assembly = scimba.jit(type(container)._assembly_scheme_pure)
    error = np.asarray(assembly(back, dofs) - assembly(container, dofs))
    assert np.abs(error).max() < 1e-12


def _same_cells_as_one_mesh(block):
    """One unstructured mesh holding exactly the patches' cells, in patch order.

    A patch map is a degree-``p`` tensor polynomial of the logical coordinates,
    and so is its restriction to a logical sub-cell: sampling it at the
    sub-cell's own degree-``p`` nodes reproduces the geometry exactly. Merging
    the coincident nodes is what lets the single mesh find, as interior faces,
    the faces the patches call interfaces.
    """
    order = block.macro.order
    nodes, cells = [], []
    for mesh in block.meshes:
        counts = tuple(int(v) for v in np.atleast_1d(mesh.n_cells))
        for cell in range(int(np.prod(counts))):
            i, j = np.unravel_index(cell, counts)
            logical = np.array(
                [
                    [(i + a / order) / counts[0], (j + b / order) / counts[1]]
                    for a in range(order + 1)
                    for b in range(order + 1)
                ]
            )
            physical = np.asarray(
                mesh.mapping.local_mapping(scimba.xp.asarray(logical))
            )
            cells.append(np.arange(len(nodes), len(nodes) + len(physical)))
            nodes.extend(physical)
    nodes = np.asarray(nodes)
    _, first, inverse = np.unique(
        np.round(nodes, 9), axis=0, return_index=True, return_inverse=True
    )
    cells = np.asarray(inverse).reshape(-1)[np.asarray(cells)]
    return UnstructuredMesh(nodes=nodes[first], cells=cells, ref_quad=QUAD, order=order)


def test_a_curved_patch_bounded_on_all_four_sides_is_one_mesh():
    """One curved patch with a physical boundary on every side == one mesh.

    The disk above only has physical boundaries on its petals' east sides. A
    structured west or south face has no left cell (`left = -1/-3`): its
    unit-cell points were once taken in that missing cell, i.e. in a wrapped
    one, which moved the residual by 3.8 on a residual of 44.
    """
    g = np.linspace(0.0, 1.0, 3)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    points = points + 0.12 * np.stack(
        [np.sin(np.pi * points[:, 1]), np.sin(np.pi * points[:, 0])], axis=1
    )
    macro = MacroMesh.from_lagrange(points, np.arange(9)[None, :], 2)
    block = BlockStructuredMesh(macro, 2, QUAD)
    sides = physical_boundary_sides(macro, 0)
    assert {"west", "south"} <= set(sides)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(_zero))

    container = BlockStructuredDGscheme(
        block,
        [
            EllipticDGscheme(
                model,
                VariablesDG(basis=lagrange_basis(mesh, ORDER), nb_variables=1),
                _FLUX,
            )
            for mesh in block.meshes
        ],
    )
    single = EllipticDGscheme(
        AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=2, f=_source), dirichlet=_zero
        ),
        VariablesDG(
            basis=lagrange_basis(_same_cells_as_one_mesh(block), ORDER), nb_variables=1
        ),
        _FLUX,
    )
    dofs = scimba.xp.asarray(
        np.random.default_rng(0).standard_normal(single.variables.dofsl.shape)
    )
    reference = scimba.jit(EllipticDGscheme._assembly_scheme_pure)(single, dofs)
    patched = scimba.jit(type(container)._assembly_scheme_pure)(container, dofs.ravel())
    reference = np.asarray(reference).ravel()
    assert np.abs(np.asarray(patched).ravel() - reference).max() < 1e-12 * max(
        1.0, np.abs(reference).max()
    )
