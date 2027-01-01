"""Multigrid for time-harmonic Maxwell: Nedelec on a nested GMSH hierarchy.

What makes a shifted-Maxwell cycle (``MaxwellWeakForm(shift=...)``, a PEC
obstacle and an impedance wall, ``E = E_re + i E_im`` as two fields) contract,
each piece found by measuring:

1. a cell-local transfer between nested Nedelec spaces on curved cells
   (``NestedVectorElementTransfer``), exact like the dense one;
2. a cell-local, sparse discrete gradient (``local_discrete_gradient``);
3. a Hiptmair potential that vanishes on the PEC wall: the operator's
   constrained columns are eliminated, so a gradient reaching them is not
   curl-free as the operator sees it (measured: the cycle amplified by 1e3
   per cycle);
4. the fields of a node relaxed together (``node_block_inverse``): an
   impedance wall couples Re and Im by ``k0 / h``, and once ``k0 h`` is not
   small the real diagonal crosses zero (measured: 1e12 per cycle at 4 pi).

And 5: the unshifted solve is differentiable with respect to the medium
(``eps_r``, ``mu_r`` as ``ParametricField``) with each preconditioner (this
cycle, ORAS, a two-level ORAS with the geometric coarse space), and batches.
"""

import types

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_nedelec_basis,
    local_nedelec_basis_by_logical,
    nedelec_dof_layout,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    UnstructuredFaceDofMap,
    UnstructuredLagrangeDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    HiptmairSmoother,
    node_block_inverse,
)
from scimba_jax.linear_approximation.transfer.hierarchy import build_hierarchy_nested
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.maxwell_weak_form import (
    MaxwellImpedance,
    MaxwellWeakForm,
    PlaneWave,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

ORDER = 1  # Nedelec_1, potential Q2
K0 = np.pi
RADIUS = 0.4


def _nedelec_basis(mesh):
    layout = nedelec_dof_layout(ORDER)
    return AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        basis_type="field",
        local_basis=lambda y, i, m: local_nedelec_basis(
            y, i, m, order=ORDER, out_dim=2
        ),
        local_basis_by_logical=lambda y, i, m: local_nedelec_basis_by_logical(
            y, i, m, order=ORDER, out_dim=2
        ),
        dof_layout=layout,
    )


def _potential(mesh, dof_map=UnstructuredLagrangeDofMap):
    extra = {} if dof_map is None else {"dof_map": dof_map}
    return lagrange_space(mesh, ORDER + 1, **extra)


def _zero(x):
    return scimba.xp.zeros(4)


def _scheme(level_macro):
    mesh = UnstructuredMesh.from_macro_mesh(
        level_macro, UnitSquareTensorized(dim=2, order=2 * ORDER + 4)
    )
    mesh.label_boundary("obstacle", lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.7)
    mesh.label_boundary("outer", lambda p: np.hypot(p[:, 0], p[:, 1]) >= 0.7)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", MaxwellWeakForm(K0, shift=0.5))
    model.add_boundary_condition("obstacle", Dirichlet(_zero))
    model.add_boundary_condition(
        "outer", MaxwellImpedance(K0, incident=PlaneWave(K0, (1.0, 0.0)))
    )
    variables = VariablesVectorElement(
        basis=_nedelec_basis(mesh),
        nb_variables=2,
        n_fields=2,
        dof_map=UnstructuredFaceDofMap,
    )
    return EllipticFEscheme(model, variables)


@pytest.fixture(scope="module")
def hierarchy():
    """Two levels of the PEC disk in the square, h = 0.8 then 0.4 (curved)."""
    pytest.importorskip("gmsh")
    from scimba_jax.mapping.macro_mesh import ExactCircle, macro_mesh_from_loops
    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy

    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    macro = macro_mesh_from_loops(
        square,
        holes=[ExactCircle(0.0, 0.0, RADIUS)],
        order=2,
        mesh_size=0.8,
        smooth=False,
    )
    return build_hierarchy_nested(_scheme, mesh_hierarchy(macro, n_levels=2))


# -- 1. The transfer -----------------------------------------------------------


# -- 2. The discrete gradient --------------------------------------------------


# -- 3 and 4. The smoother -----------------------------------------------------


def test_node_blocks_are_read_off_the_operator():
    """Probe (field, colour) holds the node's block column; inverted per node."""
    rng = np.random.default_rng(0)
    n_nodes, n_fields = 6, 2
    cells = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0]])
    matrix = np.zeros((n_nodes * n_fields, n_nodes * n_fields))
    for cell in cells:
        flat = (cell[:, None] * n_fields + np.arange(n_fields)).reshape(-1)
        matrix[np.ix_(flat, flat)] += rng.normal(size=(flat.size, flat.size))
    matrix += 10 * np.eye(matrix.shape[0])
    space = types.SimpleNamespace(
        dofsl=np.zeros((n_nodes, n_fields)), connectivity=cells
    )
    inverse = node_block_inverse(
        space, n_fields, lambda v: scimba.xp.asarray(matrix) @ v
    )
    for node in range(n_nodes):
        block = matrix[2 * node : 2 * node + 2, 2 * node : 2 * node + 2]
        np.testing.assert_allclose(inverse[node], np.linalg.inv(block), atol=1e-12)


def test_the_shifted_maxwell_cycle_contracts(hierarchy):
    """Hiptmair (Q2 potential, PEC nodes dropped, node blocks) and a Galerkin
    coarse level: measured 0.44 per cycle on these two levels."""
    smoother = HiptmairSmoother(_potential, omega=0.35, omega_aux=1.0)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2, own_operator=True)
    n_dofs = hierarchy.finest.n_dofs
    start = scimba.xp.asarray(np.random.default_rng(0).normal(size=n_dofs))
    zero = scimba.xp.zeros(n_dofs)
    cycle = scimba.jit(lambda u: mg.cycle(u, zero))
    current = start
    n_cycles = 6
    for _ in range(n_cycles):
        current = cycle(current)
    rate = (
        float(scimba.xp.linalg.norm(current)) / float(scimba.xp.linalg.norm(start))
    ) ** (1.0 / n_cycles)
    assert rate < 0.6


# -- 5. Differentiable solves, preconditioned ------------------------------------
#
# The gradient of a near-field intensity with respect to the medium (eps_r and
# mu_r as ParametricFields), through the unshifted Maxwell solve preconditioned
# by the shifted-Laplacian multigrid, an optimised Schwarz (ORAS) or a
# two-level one, against central finite differences of direct solves.


def _bump(centre):
    def field(params, x):
        d = x - scimba.xp.asarray(centre)
        return 1.0 + params[0] * scimba.xp.exp(-(d @ d) / 0.05)

    return field


_EPS_FIELD, _MU_FIELD = _bump((0.55, 0.3)), _bump((-0.5, 0.4))
# built once: a PlaneWave made inside a traced `build` leaks its direction
_PEC = Dirichlet(_zero)
_IMPEDANCE = MaxwellImpedance(K0, incident=PlaneWave(K0, (1.0, 0.0)))
_PROBES = np.array([[0.7, 0.1], [0.1, 0.75], [-0.6, -0.55], [0.5, -0.6]])


def _medium_scheme(fine, params):
    """The unshifted problem on the fine level, ``params = (a_eps, a_mu)``."""
    from scimba_jax.utils.functional_fields import ParametricField

    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        MaxwellWeakForm(
            K0,
            eps_r=ParametricField(_EPS_FIELD, params[:1]),
            mu_r=ParametricField(_MU_FIELD, params[1:]),
        ),
    )
    model.add_boundary_condition("obstacle", _PEC)
    model.add_boundary_condition("outer", _IMPEDANCE)
    return EllipticFEscheme(model, fine.variables)


_LOCATED: dict = {}


def _intensity(fine, dofs):
    """``sum |E|^2`` at the probe points (located once, outside any trace)."""
    variables = fine.variables
    key = id(variables.mesh)
    if key not in _LOCATED:
        cells, preimages, ok = variables.mesh.locate(scimba.xp.asarray(_PROBES))
        assert bool(np.all(np.asarray(ok)))
        _LOCATED[key] = (cells, preimages)
    cells, preimages = _LOCATED[key]
    values = scimba.vmap(
        lambda c, x, y: VariablesVectorElement.local_expansion_pure(
            variables, dofs, c, x, y
        )
    )(cells, scimba.xp.asarray(_PROBES), preimages)
    return scimba.xp.sum(values**2)


def _objective(fine, solver):
    def objective(params):
        scheme = _medium_scheme(fine, params)
        dofs, _ = EllipticFEscheme.solve_pure(scheme, solver=solver)
        return _intensity(fine, dofs)

    return objective


PARAMS = np.array([0.8, 0.5])


@pytest.fixture(scope="module")
def finite_differences(hierarchy):
    """Central differences of direct solves, ``h = 1e-3`` (truncation ~1e-7)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearSolve

    objective = _objective(hierarchy.levels[-1].scheme, LinearSolve())
    step = 1e-3
    return np.array(
        [
            (
                float(objective(scimba.xp.asarray(PARAMS + step * e)))
                - float(objective(scimba.xp.asarray(PARAMS - step * e)))
            )
            / (2 * step)
            for e in np.eye(2)
        ]
    )


def _preconditioner(name, hierarchy, frozen_on=None):
    from scimba_jax.linear_approximation.solvers.schwarz import (
        GeometricCoarse,
        Schwarz,
        Subdomains,
        complex_robin,
    )

    if name == "multigrid":
        return MG(
            hierarchy,
            HiptmairSmoother(_potential, omega=0.35, omega_aux=1.0),
            nu_pre=2,
            nu_post=2,
            own_operator=True,
            shared_in_batch=True,
        )
    coarse = None
    if name == "two-level":
        coarse = GeometricCoarse(
            hierarchy.levels[0].scheme, transfer=hierarchy.transfers[0]
        )
    schwarz = Schwarz(
        Subdomains(parts=4, overlap=1),
        combine="multiplicative",
        transmission=complex_robin(0.0, K0),
        trace="tangential",
        local_solver="complex_inverse",
        coarse=coarse,
    )
    return schwarz if frozen_on is None else schwarz.freeze(frozen_on)


def test_the_shifted_api_is_the_old_maxwell_path(hierarchy):
    """``solve_shifted`` with the Hiptmair cycle (Re/Im node blocks) at
    ``sigma_pc = -k0^2 (1 + 0.5 i)`` is ``LinearKrylov(preconditioner=MG)`` on the
    unshifted Maxwell problem: the same iterations and solution."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.shifted import (
        multigrid_factory,
        solve_shifted,
        system_of,
    )

    scheme = _medium_scheme(hierarchy.levels[-1].scheme, scimba.xp.zeros(2))

    def multigrid(sigma):
        # MaxwellWeakForm(shift=s): k0^2 -> k0^2 (1 + i s), i.e. sigma = -k0^2 (1 + i s)
        assert np.isclose(-complex(sigma).imag / K0**2, 0.5)
        return MG(
            hierarchy,
            HiptmairSmoother(_potential, omega=0.35, omega_aux=1.0),
            nu_pre=2,
            nu_post=2,
            own_operator=True,
        )

    tol = 1e-8
    old = LinearKrylov(
        tol=tol, cg_solver="bicgstab", preconditioner=multigrid(-(K0**2) * (1 + 0.5j))
    )
    dofs_old, report = EllipticFEscheme.solve_pure(scheme, solver=old)
    u, mine = solve_shifted(
        lambda sigma: scheme,
        -(K0**2),
        multigrid_factory(multigrid),
        eps=-0.5 * K0**2,
        krylov="bicgstab",
        tol=tol / float(scimba.xp.linalg.norm(system_of(scheme).rhs)),
    )
    ref = np.asarray(dofs_old).reshape(-1)
    assert np.linalg.norm(np.asarray(u) - ref) <= 1e-6 * np.linalg.norm(ref)
    assert abs(int(mine.n_iter) - int(report.n_linear)) <= 1
