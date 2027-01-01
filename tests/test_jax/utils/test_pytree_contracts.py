"""The contract every pytree of the library keeps, whoever writes its flatten.

The guard of the migration to the generic ``ScimbaPytree`` flatten
(``notes/pytree_generic_plan.md``): it has to hold before (hand-written
flattens) and after (generic ones), and a case that does not hold today is a
latent bug, marked as such until it is fixed.

- **Round trip.** ``tree_unflatten(tree_flatten(x))`` keeps every field of
  ``x``. Only caches may be dropped -- what a round trip must not carry --
  and they are named here, class by class.
- **Shared treedef.** Two objects built identically have EQUAL treedefs, so a
  compiled program is reused rather than rebuilt.
- **No leaf twice.** A leaf flattened twice becomes two independent copies
  under a transformation (the trial/test basis bug) and two blocks in a Gram.
- **Nothing trainable by accident.** ``auto_partition`` finds no active leaf
  in an object that declares none.
"""

import functools

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_lagrange_basis,
    local_lagrange_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_partition,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.temporal_pde.allen_cahn import AllenCahnResidual
from scimba_jax.physical_models.temporal_pde.gray_scott import GrayScottResidual
from scimba_jax.physical_models.temporal_pde.kdv import KdVResidual
from scimba_jax.physical_models.temporal_pde.viscous_burgers import (
    ViscousBurgersResidual,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

jax.config.update("jax_enable_x64", True)

# Module-level callables: a fresh lambda per object would be a fresh aux_data
# entry, and two identical objects would not share a treedef for a reason that
# has nothing to do with the flatten under test.
_IDENTITY = InvertibleFunction(lambda x: x, lambda y: y)


def _q1(y, i, m):
    return local_lagrange_basis(y, i, m, order=1, out_dim=1)


def _one(x):
    return scimba.xp.ones(1)


def _zero(x):
    return scimba.xp.zeros(1)


def _cartesian(storage=False):
    return Mesh(
        dim=2,
        n_cells=(2, 2),
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        mapping=Mapping(mappings=[_IDENTITY]),
        storage=storage,
    )


def _unstructured():
    axis = np.linspace(0.0, 1.0, 3)
    nodes = np.array([[a, b] for a in axis for b in axis])
    cells = np.array([[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]])
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=2), order=1
    )


def _macro_mesh():
    points = np.array([[i, j] for i in range(3) for j in range(2)], float)
    cells = np.array([[0, 1, 2, 3], [2, 3, 4, 5]])
    return MacroMesh.from_lagrange(points, cells, order=1)


def _variables_fe():
    basis = AnalyticBasis(
        nb_basis=4, out_dim=1, mesh=_cartesian(), local_basis=_q1, basis_type="scalar"
    )
    return VariablesFE(basis=basis, nb_variables=1)


@functools.cache
def _laplacian():
    return AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=2, f=_one), dirichlet=_zero
    )


def _fe_scheme():
    return EllipticFEscheme(_laplacian(), _variables_fe())


@functools.cache
def _laplacian_space_0():
    model = AbstractPhysicalWeakModel.from_weak_form(LaplacianWeakForm(dim=2, f=_one))
    model.add_boundary_condition("0/boundary", Dirichlet(_zero))
    return model


def _fe_multi_space():
    return EllipticFEscheme(_laplacian_space_0(), [_variables_fe()])


# Module-level domains: a fresh domain per residual would differ in aux_data for
# reasons unrelated to the residual's flatten.
_SQUARE = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
_SEGMENT = Segment1D((0.0, 1.0), is_main_domain=True)
_TIME = (0.0, 1.0)


#: ``name -> (builder, fields a round trip may drop: caches only)``.
CASES = {
    "Mesh": (_cartesian, set()),
    "Mesh(storage)": (functools.partial(_cartesian, storage=True), set()),
    "UnstructuredMesh": (_unstructured, set()),
    "MacroMesh": (_macro_mesh, set()),
    "AnalyticBasis": (lambda: _variables_fe().trial_basis, set()),
    "VariablesFE": (_variables_fe, set()),
    "VariablesDG": (
        lambda: VariablesDG(
            basis=AnalyticBasis(
                nb_basis=4,
                out_dim=1,
                mesh=_cartesian(),
                local_basis=_q1,
                basis_type="scalar",
            ),
            nb_variables=1,
        ),
        set(),
    ),
    "VariablesFV": (lambda: VariablesFV(_cartesian(), nb_variables=1), set()),
    "EllipticFEschemeMonoSpace": (_fe_scheme, set()),
    "EllipticFEscheme": (_fe_multi_space, set()),
    "AllenCahnResidual": (
        lambda: AllenCahnResidual(_SQUARE, _TIME, epsilon_sq=0.01, alpha=1.0),
        set(),
    ),
    "KdVResidual": (lambda: KdVResidual(_SEGMENT, _TIME, alpha=6.0, delta=1.0), set()),
    "ViscousBurgersResidual": (
        lambda: ViscousBurgersResidual(domain=_SEGMENT, time_domain=_TIME),
        set(),
    ),
    "GrayScottResidual(two)": (
        lambda: GrayScottResidual(domain=_SQUARE, time_domain=_TIME),
        set(),
    ),
    "GrayScottResidual(single)": (
        lambda: GrayScottResidual(domain=_SQUARE, time_domain=_TIME, mode="single"),
        set(),
    ),
}


def _round_trip(obj):
    leaves, treedef = scimba.tree_util.tree_flatten(obj)
    return scimba.tree_util.tree_unflatten(treedef, leaves)


def _fields(obj):
    return {name for name in vars(obj) if not name.startswith("_scimba_")}


@pytest.mark.parametrize("name", CASES)
def test_pytree_contract(name):
    """Round trip keeps every field, two identical builds share a treedef
    (residuals used to wrap their source in a functional-field class of their
    own), no leaf object is flattened twice (numpy leaves too) and nothing is
    trainable when nothing is declared."""
    build, caches = CASES[name]
    obj = build()
    lost = _fields(obj) - _fields(_round_trip(obj)) - caches
    assert not lost, f"{name} loses {sorted(lost)} at a round trip"
    assert scimba.tree_util.tree_structure(obj) == scimba.tree_util.tree_structure(
        build()
    )
    leaves = scimba.tree_util.tree_leaves(obj)
    ids = [id(x) for x in leaves if isinstance(x, scimba.xp.ndarray | np.ndarray)]
    assert len(ids) == len(set(ids)), f"{name}: a leaf object is flattened twice"
    active, _ = auto_partition(obj)
    assert sum(np.size(x) for x in scimba.tree_util.tree_leaves(active)) == 0


# ── What the lost fields broke, beyond their absence ─────────────────────────


def _q1_logical(y, i, m):
    return local_lagrange_basis_by_logical(y, i, m, order=1, out_dim=1)


def test_unstructured_variables_keep_their_boundary_dofs_through_a_round_trip():
    """The DOF map used to be dropped: the Cartesian nodal fallback took over."""
    basis = AnalyticBasis(
        nb_basis=4,
        out_dim=1,
        mesh=_unstructured(),
        local_basis=_q1,
        local_basis_by_logical=_q1_logical,
        basis_type="scalar",
    )
    variables = VariablesFE(
        basis=basis, nb_variables=1, dof_map=UnstructuredLagrangeDofMap
    )
    rebuilt = _round_trip(variables)
    np.testing.assert_array_equal(
        rebuilt.boundary_dofs("boundary"), variables.boundary_dofs("boundary")
    )
    np.testing.assert_array_equal(
        rebuilt.boundary_dof_positions(rebuilt.boundary_dofs("boundary")),
        variables.boundary_dof_positions(variables.boundary_dofs("boundary")),
    )


def test_refresh_storage_works_after_a_round_trip():
    """The fingerprint is a cache: missing, the stored tables are recomputed."""
    rebuilt = _round_trip(_cartesian(storage=True))
    assert rebuilt.refresh_storage() is True
    assert rebuilt.refresh_storage() is False


def test_a_mesh_changed_after_a_comparison_is_no_longer_equal():
    """The equality key is cached; changing the mesh must drop it.

    It was dropped by ``label_cells`` only: a mesh compared once, then given
    storage, still compared equal to one without -- and an executable traced
    for one could be reused for the other.
    """
    first, second = _cartesian(storage=None), _cartesian(storage=None)
    assert first == second
    assert first.request_storage("faces")  # accepted: storage not cut explicitly
    assert first != second


def test_comparing_a_macro_mesh_does_not_change_its_treedef():
    """The equality key was cached as a plain attribute, i.e. into aux_data."""
    compared, fresh = _macro_mesh(), _macro_mesh()
    assert compared == _macro_mesh()
    assert scimba.tree_util.tree_structure(compared) == scimba.tree_util.tree_structure(
        fresh
    )


def test_a_mesh_built_without_faces_stays_without_faces():
    """``build_faces=False`` was not carried: a round trip built the faces."""
    axis = np.linspace(0.0, 1.0, 3)
    nodes = np.array([[a, b] for a in axis for b in axis])
    cells = np.array([[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]])
    mesh = UnstructuredMesh(
        nodes=nodes,
        cells=cells,
        ref_quad=UnitSquareTensorized(dim=2, order=2),
        order=1,
        build_faces=False,
    )
    rebuilt = _round_trip(mesh)
    assert not rebuilt.faces_are_built
    assert rebuilt.n_faces == 0


def test_a_round_tripped_gray_scott_residual_dispatches_on_its_own_mode():
    """Regression: the dispatch was a bound method stored on the instance, so
    after a round trip it pointed at the OLD object."""
    rebuilt = _round_trip(
        GrayScottResidual(domain=_SQUARE, time_domain=_TIME, mode="single")
    )
    assert "construct_residual" not in vars(rebuilt)
    assert rebuilt.mode == "single"


def test_a_basis_rebuilds_its_mesh_even_without_storage():
    """Regression: a mesh without storage has no array leaf; filed in the
    basis's aux_data, the rebuilt tree SHARED it and a scheme built inside a
    trace filled the original with tracers (`request_storage`)."""
    basis = _variables_fe().trial_basis
    assert scimba.tree_util.tree_leaves(basis.mesh) == []
    rebuilt = _round_trip(basis)
    assert rebuilt.mesh is not basis.mesh
    assert rebuilt.mesh == basis.mesh
