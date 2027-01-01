"""``EllipticFEscheme``'s fast volume assembly against its general path.

The default (``assembly="auto"``) reads the same weak forms through jet probes
and assembles the volume terms by products. ``assembly="general"`` is the
oracle: on every case the residual, the element matrices and the operator must
agree to rounding.

Meshes are the smallest that exercise each branch (see
test_fem_block_linearization.py, whose cases are reused).
"""

import itertools
import warnings

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakFormSingleSpace,
)

from .test_fem_block_linearization import (
    _CoupledWeakForm,
    _dirichlet_laplacian,
    _make_scheme,
    _MixedModel,
)

jax.config.update("jax_enable_x64", True)


def _model(form, out_dim=1):
    return AbstractPhysicalWeakModel.from_weak_form(
        form, dirichlet=lambda x: 0.1 * scimba.xp.ones(out_dim)
    )


def _elliptic():
    return _model(
        EllipticWeakForm(
            dim=2,
            A=lambda x: (1.0 + x[0] ** 2) * scimba.xp.eye(2),
            b=lambda x: scimba.xp.array([1.0, 0.5]),
            c=lambda x: 2.0 + x[1],
            f=lambda x: scimba.xp.ones(1),
        )
    )


def _nl_elliptic():
    return _model(
        NLEllipticWeakForm(
            dim=2,
            A=lambda x, u: (1.0 + u[0] ** 2) * scimba.xp.eye(2),
            b=lambda x, u: scimba.xp.array([1.0, u[0]]),
            c=lambda x, u: 1.0 + u[0] ** 2,
            f=lambda x: scimba.xp.ones(1),
        )
    )


def _helmholtz():
    return _model(
        HelmholtzWeakForm(
            dim=2,
            kappa=lambda x: 30.0 * (1.0 + 0.2 * x[0]),
            kappa_im=lambda x: 3.0,
            f=lambda x: scimba.xp.array([1.0, 0.0]),
        ),
        out_dim=2,
    )


CASES = [
    ("Q2 Laplace Dirichlet", 2, 2, _dirichlet_laplacian, 1),
    ("Q1 Robin+Neumann", 1, 3, _MixedModel, 1),
    ("Q2 Elliptic A(x), b, c", 2, 2, _elliptic, 1),
    (
        "Q2 coupled system",
        2,
        2,
        lambda: _model(_CoupledWeakForm(), out_dim=2),
        2,
    ),
]


def _pair(order, n_cells, make_model, out_dim):
    general = _make_scheme(
        order, n_cells, make_model(), out_dim=out_dim, assembly="general"
    )
    fast = EllipticFEscheme(
        general.pde,
        VariablesFE(basis=general.variables.trial_basis, nb_variables=out_dim),
    ).prepare()
    return general, fast


@pytest.mark.parametrize("label, order, n_cells, make_model, out_dim", CASES)
def test_residual_blocks_and_operator_match(label, order, n_cells, make_model, out_dim):
    general, fast = _pair(order, n_cells, make_model, out_dim)
    _assert_same_assembly(general, fast, label)


def _assert_same_assembly(general, fast, label, tol=1e-13):
    """Residual, element matrices and Krylov operator: fast against general."""
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )

    res_g = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(general, dofsl)
    res_f = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(fast, dofsl)
    scale = scimba.xp.max(scimba.xp.abs(res_g))
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= tol * scale, label

    blocks_g, res2_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    blocks_f, res2_f = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        fast, dofsl
    )
    assert scimba.xp.max(scimba.xp.abs(res2_f - res2_g)) <= tol * scale, label
    b_scale = scimba.xp.max(scimba.xp.abs(blocks_g))
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= tol * b_scale, label

    # The operator the Krylov loop sees, against the JVP of the residual.
    direction = scimba.random.normal(scimba.random.key(1), dofsl.shape)
    applied = scimba.jit(
        lambda s, d, x: EllipticFEscheme._linearize_scheme(s, d)[1](x).reshape(-1)
    )(fast, dofsl, direction)
    # Under jit: the eager jvp of the general assembly compiled ~30 ops per case.
    _, jvp_g = scimba.jit(
        lambda s, d, x: scimba.jvp(
            lambda dd: EllipticFEscheme._assembly_scheme_pure(s, dd), (d,), (x,)
        )
    )(general, dofsl, direction)
    assert scimba.xp.max(scimba.xp.abs(applied - jvp_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(jvp_g)
    ), label


class _HessianForm(AbstractWeakForm):
    """Reads the Laplacian of the unknown: not for the fast path."""

    def __init__(self):
        super().__init__(dim=2)

    def bilinear_form(self, u, v):
        return u.laplacian("x") * v

    def linear_form(self, v):
        return 0.0 * v


# The order-2 tests are at the end, next to the meshes they run on.


@pytest.mark.parametrize(
    "make_model, out_dim, expected",
    [
        # grad u . grad v only: the two diagonal gradient entries
        (_dirichlet_laplacian, 1, ((4, 8),)),
        # Re/Im: gradient diagonal + reaction on each, one value-value coupling
        (
            _helmholtz,
            2,
            ((0, 4, 8), (0,), (0,), (0, 4, 8)),
        ),
    ],
)
def test_block_plan_finds_the_zeros(make_model, out_dim, expected, monkeypatch):
    # The probe itself is under test: on for the scalar form too.
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly

    monkeypatch.setattr(fast_assembly, "PROBE_SCALAR", True)
    general = _make_scheme(2, 2, make_model(), out_dim=out_dim, assembly="general")
    fast = EllipticFEscheme(
        general.pde,
        VariablesFE(basis=general.variables.trial_basis, nb_variables=out_dim),
    ).prepare()
    # Kept entries of D per (equation, trial component): (value, value) is 0,
    # the gradient diagonal 4 and 8 of the flattened 3 x 3 block.
    assert fast._fast_plan[0].pairs[0].kept == expected


def test_preparation_is_lazy_and_done_by_the_entry_points():
    """Constructing prepares nothing; the first assembly through the library does.

    A multigrid level whose blocks come from Galerkin never assembles, and must
    not pay the tables (0.2 s of compilation per level, measured).
    """
    general = _make_scheme(2, 2, _dirichlet_laplacian(), assembly="general")
    fast = EllipticFEscheme(
        general.pde, VariablesFE(basis=general.variables.trial_basis, nb_variables=1)
    )
    assert not fast._prepared and fast._fast_plan is None
    type(fast)._make_element_matrices_fn()(fast, fast.variables.dofsl)
    assert fast._prepared and fast._fast_plan is not None

    solved = EllipticFEscheme(
        general.pde, VariablesFE(basis=general.variables.trial_basis, nb_variables=1)
    )
    dofs, _ = type(solved).solve_pure(solved, None, tol=1e-10)
    assert solved._prepared
    ref, _ = type(general).solve_pure(general, None, tol=1e-10)
    assert scimba.xp.max(scimba.xp.abs(dofs - ref)) < 1e-9


# ----------------------------------------------------------------------------
# Meshes other than the uniform Cartesian one: the geometry folded into D
# ----------------------------------------------------------------------------


class _NavierStokesSingleSpace(StokesWeakFormSingleSpace):
    """Stokes on one packed (u_x, u_y, p) space, plus the convection.

    Equal order fails inf-sup, which does not matter here: what is compared is
    the assembly, residual and blocks, not a solution.
    """

    def bilinear_form(self, u, v):
        velocity, _ = self._split(u)
        velocity_test, _ = self._split(v)
        stokes = super().bilinear_form(u, v).components()
        convection = []
        for axis in range(self.dim):
            grad = velocity[axis].gradient("x")
            adv = grad.component(0) * velocity[0]
            for k in range(1, self.dim):
                adv = adv + grad.component(k) * velocity[k]
            convection.append(stokes[axis] + adv * velocity_test[axis])
        return ParamVecFunction.cat([*convection, stokes[self.dim]])


def _stokes_single(navier=False):
    cls = _NavierStokesSingleSpace if navier else StokesWeakFormSingleSpace
    return _model(
        cls(dim=2, f=lambda x: scimba.xp.array([1.0, 0.5]), viscosity=0.1), out_dim=3
    )


def _stretch(x):
    return x + 0.4 * x**2


def _stretch_inv(y):
    return (-1.0 + scimba.xp.sqrt(1.0 + 1.6 * y)) / 0.8


_STRETCH = Mapping(mappings=[InvertibleFunction(_stretch, _stretch_inv)])


def _basis(mesh, order, out_dim, logical):
    kind = "scalar" if out_dim == 1 else "vec"
    return lagrange_basis(mesh, order, out_dim, kind, by_logical=logical)


def _mapped_pair(mapping, order, n_cells, model, out_dim, post_processing=None):
    mesh = Mesh(
        dim=2,
        n_cells=(n_cells, n_cells),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=mapping,
    )
    basis = _basis(mesh, order, out_dim, logical=False)

    def variables():
        return VariablesFE(
            basis=basis, nb_variables=out_dim, post_processing=post_processing
        )

    return (
        EllipticFEscheme(model, variables(), assembly="general"),
        EllipticFEscheme(model, variables()).prepare(),
    )


def _stretched_pair(order, n_cells, model, out_dim, post_processing=None):
    return _mapped_pair(_STRETCH, order, n_cells, model, out_dim, post_processing)


def _identity(x):
    return x


_IDENTITY = Mapping(mappings=[InvertibleFunction(_identity, _identity)])


def _uniform_pair(order, n_cells, model, out_dim, post_processing=None):
    return _mapped_pair(_IDENTITY, order, n_cells, model, out_dim, post_processing)


def _unstructured_pair(order, n_cells, model, out_dim, post_processing=None):
    """Unstructured mesh, interior nodes displaced: non-affine cells."""
    side = n_cells * order + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    interior = np.all((nodes > 1e-9) & (nodes < 1 - 1e-9), axis=1)
    shift = np.random.default_rng(0).uniform(-1, 1, (int(interior.sum()), 2))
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
    basis = _basis(mesh, order, out_dim, logical=True)

    def variables():
        return VariablesFE(
            basis=basis,
            nb_variables=out_dim,
            dof_map=UnstructuredLagrangeDofMap,
            post_processing=post_processing,
        )

    return (
        EllipticFEscheme(model, variables(), assembly="general"),
        EllipticFEscheme(model, variables()).prepare(),
    )


MESHES = {"stretched": _stretched_pair, "unstructured": _unstructured_pair}
MODELS = {
    "Laplace": (_dirichlet_laplacian, 1),
    "NLElliptic": (_nl_elliptic, 1),
    "Helmholtz": (_helmholtz, 2),
    "Stokes single space": (_stokes_single, 3),
    "Navier-Stokes single space": (lambda: _stokes_single(navier=True), 3),
}


# Representative subset of the product (every model, mesh and order at least
# once); the full product checks the same paths.
@pytest.mark.parametrize(
    "mesh_kind, model_name, order",
    [
        ("stretched", "Laplace", 1),
        ("unstructured", "Laplace", 2),
        ("stretched", "NLElliptic", 2),
        ("unstructured", "Helmholtz", 2),
        ("stretched", "Stokes single space", 2),
        ("unstructured", "Navier-Stokes single space", 1),
    ],
)
def test_folded_geometry_matches_on_general_meshes(mesh_kind, model_name, order):
    make_model, out_dim = MODELS[model_name]
    general, fast = MESHES[mesh_kind](order, 2, make_model(), out_dim)
    # The plan must be ACTIVE, with the geometry folded: otherwise this test
    # would only check the dense fallback.
    assert fast._fast_plan is not None
    assert fast._fast_refs[0][2][0][1] is not None  # the geometry is folded
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )
    blocks_g, res_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    blocks_f, res_f = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        fast, dofsl
    )
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(res_g)
    )
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )


def test_multigrid_on_the_fast_scheme_matches_and_skips_galerkin_levels():
    """A Galerkin hierarchy built on the fast scheme: same coarse blocks, and
    the coarse levels (blocks given from above) are never prepared."""
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )

    def factory(assembly):
        def scheme(n_cells):
            base = _make_scheme(
                2, n_cells[0], _dirichlet_laplacian(), assembly="general"
            )
            return EllipticFEscheme(
                base.pde,
                VariablesFE(basis=base.variables.trial_basis, nb_variables=1),
                assembly=assembly,
            )

        return scheme

    general = build_hierarchy_structured(factory("general"), (8, 8), 2)
    fast = build_hierarchy_structured(factory("auto"), (8, 8), 2)
    assert fast.finest.scheme._prepared
    assert not fast.coarsest.scheme._prepared
    for g, f in zip(general.levels, fast.levels):
        scale = scimba.xp.max(scimba.xp.abs(g.blocks))
        assert scimba.xp.max(scimba.xp.abs(f.blocks - g.blocks)) <= 1e-12 * scale


def test_scheme_relinearised_inside_a_trace_is_prepared():
    """The Schur multigrid of the reduced MHD: a scheme built beforehand, never
    prepared, copied inside a traced Newton step with a TRACED model, then
    assembled there. Its preparation runs during that trace."""
    import copy

    general = _make_scheme(2, 2, _dirichlet_laplacian(), assembly="general")
    fast = EllipticFEscheme(
        general.pde, VariablesFE(basis=general.variables.trial_basis, nb_variables=1)
    )
    assert not fast._prepared

    @scimba.jit
    def blocks_in_trace(dofsl, shift):
        moved = copy.copy(fast)
        moved.pde = scimba.tree_util.tree_map(
            lambda leaf: (
                leaf + 0.0 * shift
                if scimba.xp.issubdtype(scimba.xp.result_type(leaf), scimba.xp.floating)
                else leaf
            ),
            fast.pde,
        )
        blocks, residual = EllipticFEscheme.element_matrices_and_residual(moved, dofsl)
        return blocks, residual, moved._fast_plan is not None

    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )

    # No fallback to the dense route: the warning is an error here.
    from scimba_jax.linear_approximation.galerkin.fem import (
        fast_assembly as fast_module,
    )

    fast_module._warn_unprepared.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        blocks_f, res_f, planned = blocks_in_trace(dofsl, 1.0)
    blocks_g, res_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    assert bool(planned)
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(res_g)
    )


class _KnownFieldForm(AbstractWeakForm):
    """grad u . grad v + w u v + (grad w . grad u) v, w a KNOWN field on the
    same space: what a time stage does with the previous state."""

    def __init__(self, variables, known):
        super().__init__(dim=2)
        self.variables = variables
        self.known = known

    def bilinear_form(self, u, v):
        w = self.known_field(self.variables, self.known)
        grad_u = u.gradient("x")
        return grad_u.dot(v.gradient("x")) + w * u * v + w.gradient("x").dot(grad_u) * v

    def linear_form(self, v):
        return 1.0 * v


@pytest.mark.parametrize("mesh_kind", ["uniform", "stretched"])
def test_known_field_read_off_the_tables(mesh_kind):
    from scimba_jax.physical_models import abstract_weak_form

    order = 2
    if mesh_kind == "uniform":
        base = _make_scheme(order, 3, _dirichlet_laplacian(), assembly="general")
        basis = base.variables.trial_basis
    else:
        mesh = Mesh(
            dim=2,
            n_cells=(3, 3),
            ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
            mapping=_STRETCH,
        )
        basis = _basis(mesh, order, 1, logical=False)
    variables = VariablesFE(basis=basis, nb_variables=1)
    known = 0.5 + 0.3 * scimba.random.normal(
        scimba.random.key(3), variables.dofsl.shape
    )

    model = _model(_KnownFieldForm(variables, known))
    general = EllipticFEscheme(
        model, VariablesFE(basis=basis, nb_variables=1), assembly="general"
    )
    fast = EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=1)).prepare()
    assert fast._fast_plan is not None

    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), variables.dofsl.shape)
    blocks_g, res_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    # The field IS read off the tables (a silent fallback to the basis would
    # pass the oracle too): count the successful reads while tracing.
    reads = []
    original = abstract_weak_form._read_off_tables

    def counting(*args):
        out = original(*args)
        reads.append(out is not None)
        return out

    abstract_weak_form._read_off_tables = counting
    try:
        blocks_f, res_f = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
            fast, dofsl
        )
    finally:
        abstract_weak_form._read_off_tables = original
    assert reads and all(reads)
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(res_g)
    )
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )


def test_traced_space_gets_a_plan_built_in_the_trace():
    """The time loop of the reduced MHD: the SPACE itself is traced (the time
    scheme is an argument of the compiled loop). A space of the same
    structure prepared concretely before lets the plan be rebuilt in the
    trace -- no dense fallback, same blocks and residual."""
    import copy

    from scimba_jax.linear_approximation.galerkin.fem import (
        fast_assembly as fast_module,
    )

    general = _make_scheme(2, 3, _helmholtz(), out_dim=2, assembly="general")
    basis = general.variables.trial_basis
    # Verifies the space's structure, concretely.
    EllipticFEscheme(general.pde, VariablesFE(basis=basis, nb_variables=2)).prepare()
    template = EllipticFEscheme(general.pde, VariablesFE(basis=basis, nb_variables=2))

    @scimba.jit
    def in_trace(variables, dofsl):
        stage = copy.copy(template)
        stage.variables = variables  # a traced space
        blocks, residual = EllipticFEscheme.element_matrices_and_residual(stage, dofsl)
        return blocks, residual, stage._fast_plan is not None

    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )

    fast_module._warn_unprepared.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        blocks_f, res_f, planned = in_trace(template.variables, dofsl)
    blocks_g, res_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    assert bool(planned)
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(res_g)
    )


@pytest.mark.skipif(
    not scimba.has("jaxpr"),
    reason="JAX only: patterns keyed by the jaxpr (torch: by the form structure)",
)
def test_zero_pattern_shared_by_program_not_by_lambda(monkeypatch):
    """Fresh lambdas with the same physics share ONE probe; a constant matrix
    with different zeros does not share it."""
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly

    monkeypatch.setattr(fast_assembly, "PROBE_SCALAR", True)
    fast_module = fast_assembly

    def scheme(form):
        base = _make_scheme(2, 3, _model(form), assembly="general")
        return EllipticFEscheme(
            base.pde, VariablesFE(basis=base.variables.trial_basis, nb_variables=1)
        ).prepare()

    draws = []
    original = fast_module._jitted_probe_draw

    def counting(*args, **kwargs):
        draws.append(1)
        return original(*args, **kwargs)

    fast_module._jitted_probe_draw = counting
    fast_module._ZERO_PATTERNS.clear()
    try:
        for value in (0.0, 1.0, 2.0):
            scheme(
                LaplacianWeakForm(dim=2, f=lambda x, _v=value: _v * scimba.xp.ones(1))
            )
        assert len(draws) == fast_module.PROBE_DRAWS

        eye = np.eye(2)
        full = np.array([[1.0, 0.5], [0.5, 1.0]])

        def elliptic(matrix):
            return EllipticWeakForm(
                dim=2,
                A=lambda x: scimba.xp.asarray(matrix),
                b=lambda x: scimba.xp.zeros(2),
                c=lambda x: scimba.xp.zeros(()),
                f=lambda x: scimba.xp.ones(1),
            )

        diagonal = scheme(elliptic(eye))
        coupled = scheme(elliptic(full))
    finally:
        fast_module._jitted_probe_draw = original
    # grad-grad block: the diagonal tensor keeps 2 entries, the full one 4.
    assert diagonal._fast_plan != coupled._fast_plan


def test_scalar_form_is_not_probed_by_default():
    """A scalar form keeps every entry of D, without a probe (its compilation
    costs more setup than the skipped zeros pay back): same blocks."""
    general, fast = _pair(2, 2, _nl_elliptic, 1)
    assert fast._fast_plan[0].pairs[0].kept == (tuple(range(9)),)
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )
    blocks_g, _ = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    blocks_f, _ = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        fast, dofsl
    )
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )


# ----------------------------------------------------------------------------
# Vector elements: Raviart-Thomas (H(div)) and Nedelec (H(curl))
# ----------------------------------------------------------------------------


def _vector_pair(family, order, mesh_kind):
    from scimba_jax.linear_approximation.basis.analytic_bases import (
        local_nedelec_basis,
        local_rt_basis,
        nedelec_dof_layout,
        rt_dof_layout,
    )
    from scimba_jax.linear_approximation.variables.variables_vector_element import (
        VariablesVectorElement,
    )
    from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import (
        HcurlWeakForm,
    )
    from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import (
        HdivWeakForm,
    )

    local, layout, form = {
        "RT": (local_rt_basis, rt_dof_layout(order), HdivWeakForm),
        "Nedelec": (local_nedelec_basis, nedelec_dof_layout(order), HcurlWeakForm),
    }[family]
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=2 * order + 4),
        mapping=_STRETCH if mesh_kind == "stretched" else _vector_identity(),
    )
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(2),
        out_dim=2,
        mesh=mesh,
        local_basis=_VECTOR_BASES.setdefault(
            (family, order),
            lambda y, i, m, _f=local, _k=order: _f(y, i, m, order=_k, out_dim=2),
        ),
        basis_type="field",
        dof_layout=layout,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        form(dim=2, f=_vector_source), dirichlet=_zero2_field
    )
    return (
        EllipticFEscheme(
            model,
            VariablesVectorElement(basis=basis, nb_variables=2),
            assembly="general",
        ),
        EllipticFEscheme(
            model, VariablesVectorElement(basis=basis, nb_variables=2)
        ).prepare(),
    )


_VECTOR_BASES = {}


def _vector_identity():
    return Mapping(mappings=[InvertibleFunction(_identity_map, _identity_map)])


def _identity_map(x):
    return x


def _vector_source(x):
    return scimba.xp.array([1.0, x[0]])


def _zero2_field(x):
    return scimba.xp.zeros(2)


@pytest.mark.parametrize(
    "family, order, mesh_kind",
    [
        ("RT", 1, "stretched"),
        ("Nedelec", 0, "stretched"),
    ],
)
def test_vector_elements_match(family, order, mesh_kind):
    general, fast = _vector_pair(family, order, mesh_kind)
    # The vector plan must be ACTIVE (Piola, geometry and signs folded away),
    # or this would only check the dense fallback.
    plan = fast._fast_plan[0]
    assert plan.layouts[0].kind == "field" and plan.modes[0] == "ref"
    dofsl = 0.3 * scimba.random.normal(
        scimba.random.key(0), general.variables.dofsl.shape
    )
    blocks_g, res_g = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        general, dofsl
    )
    blocks_f, res_f = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        fast, dofsl
    )
    assert scimba.xp.max(scimba.xp.abs(res_f - res_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(res_g)
    )
    assert scimba.xp.max(scimba.xp.abs(blocks_f - blocks_g)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(blocks_g)
    )


# -- Order-2 jets and post-processed unknowns ---------------------------------


class _ThirdDerivativeForm(AbstractWeakForm):
    """Reads the gradient of a Laplacian: beyond an order-2 jet."""

    def __init__(self):
        super().__init__(dim=2)

    def bilinear_form(self, u, v):
        return u.laplacian("x").gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return 0.0 * v


class _Square(AbstractPostProcessingOp):
    """``Op(u) = u**2``: algebraic, nonlinear, read at order 1."""

    def __init__(self):
        super().__init__(dim=2)

    def formula(self, u):
        return u * u


class _Dx(AbstractPostProcessingOp):
    """``Op(u) = du/dx``: a Laplacian of ``Op(u)`` reads a Hessian of ``u``."""

    def __init__(self):
        super().__init__(dim=2, linear=True, kills_constants=True)

    def formula(self, u):
        return u.gradient("x").components()[0]


def _laplace_model():
    return _model(LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)))


# case -> (model, post-processing, jet order the engine must pick)
ORDER_CASES = {
    "Laplacian of u": (lambda: _model(_HessianForm()), None, 2),
    "Op(u) = u**2": (_laplace_model, _Square, 1),
    "Op(u) = du/dx": (_laplace_model, _Dx, 2),
}
ORDER_MESHES = {
    "uniform": _uniform_pair,
    "stretched": _stretched_pair,
    "unstructured": _unstructured_pair,
}


@pytest.mark.parametrize(
    "mesh_kind, case, order",
    [
        ("unstructured", "Laplacian of u", 2),
        ("stretched", "Op(u) = u**2", 2),
        ("stretched", "Op(u) = du/dx", 1),
    ],
)
def test_order_two_and_post_processing_match(mesh_kind, case, order):
    """The engine reads these forms itself (no general fallback), at the jet
    order they need, and assembles what the general path does."""
    make_model, op, jet_order = ORDER_CASES[case]
    general, fast = ORDER_MESHES[mesh_kind](
        order, 2, make_model(), 1, post_processing=None if op is None else op()
    )
    assert fast._fast_plan is not None, case
    assert fast._jet_order == jet_order, case
    # Order-2 contractions sum more terms (the Hessian rows): 1e-12.
    _assert_same_assembly(general, fast, f"{case}, {mesh_kind}, Q{order}", tol=1e-12)


def test_third_derivative_form_takes_the_general_path():
    """Beyond order 2: the general path, by itself, with the same numbers."""
    general, fast = _uniform_pair(2, 2, _model(_ThirdDerivativeForm()), 1)
    assert fast._fast_plan is None
    _assert_same_assembly(general, fast, "third derivative")


def test_the_concrete_copy_has_no_tracer_inside_a_trace():
    """Inside ``jit(vmap(...))``, the stand-in of a traced leaf is concrete.

    It used to be ``scimba.xp.ones``, itself a tracer under an outer ``jit``: the
    space tables then came back traced, and a scheme factorised inside
    ``jit(vmap(...))`` (``uq_batched_transport_1d.py``) failed on ``np.asarray``.
    """
    from scimba_jax.linear_approximation.galerkin.fem.fast_assembly import (
        _concrete_copy,
    )
    from scimba_jax.utils.scimba_pytree import ScimbaPytree

    class Holder(ScimbaPytree):
        def __init__(self, value):
            self.value = value

    seen = []

    def probe(value):
        copied = _concrete_copy(Holder(value))
        seen.append(
            any(scimba.is_tracing(x) for x in scimba.tree_util.tree_leaves(copied))
        )
        return value

    scimba.jit(scimba.vmap(probe))(scimba.xp.zeros((3, 2)))
    assert seen == [False]


@pytest.mark.skipif(scimba.get_backend() != "torch", reason="torch.compile only")
def test_cell_assembly_compiles_whole_and_once_on_torch(monkeypatch):
    """The fast assembly under torch.compile: the eager blocks, no eager
    fallback (the jet probes' custom rule used to force one), and one program
    for new dof values (a trace counter used to recompile at every call)."""
    import torch._dynamo
    from torch._dynamo.utils import counters

    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")
    _, fast = _pair(1, 3, _dirichlet_laplacian, 1)
    dofsl = 0.3 * scimba.random.normal(scimba.random.key(0), fast.variables.dofsl.shape)
    eager = EllipticFEscheme.element_matrices_and_residual(fast, dofsl)
    # the mode through the environment: set_torch_compile would override it
    # for the next tests of the worker
    monkeypatch.setenv("SCIMBA_TORCH_COMPILE", "all")
    torch._dynamo.reset()
    counters.clear()
    assemble = scimba.jit(EllipticFEscheme.element_matrices_and_residual)
    compiled = assemble(fast, dofsl)
    assemble(fast, 2.0 * dofsl)
    graphs = counters["stats"]["unique_graphs"]
    for got, ref in zip(compiled, eager):
        scale = scimba.xp.max(scimba.xp.abs(ref))
        assert scimba.xp.max(scimba.xp.abs(got - ref)) <= 1e-13 * scale
    assert graphs == 1
