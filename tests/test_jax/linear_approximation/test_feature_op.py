r"""``FeatureOp``: ``u = u_h + M(G(u_h, x))`` or ``M(G(u_h, x))``, no training.

Each case is checked against a computation that does not use the operator:

- ``M = 0`` with the identity is the identity operator bit for bit;
- ``psi -> B = curl psi`` (a vector output of a scalar space, reduced MHD):
  the solve of ``(B, curl v) = (f, v)`` is the Laplacian solve of ``psi``, and
  ``B`` is the derivative of the plain solution taken directly;
- an enrichment ``u_h + N(x)`` by a known ``N`` is the scheme with the source
  shifted by ``-(grad N, grad v)``;
- a VMS closure ``u_h + tau (f - a u_h')`` on P1 transport, the form written
  integrated by parts, is SUPG assembled by hand;
- ``orthogonal=True``: the correction is L2-orthogonal to the space, cell by
  cell;
- the phase space ``(x, v)`` with a basis constant in ``v``: a moment method,
  broken and conforming in ``x`` (``BSplineDofMap`` with degrees ``(1, 0)``);
- an enrichment ``N(x, kappa)``, ``kappa`` a field of the weak form
  (``pde_fields``): one ``kappa`` and a vmapped batch of them;
- the gradient of a functional of the solve with respect to a parameter of
  ``M``, against central differences (direct Newton and Newton-Krylov).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_basis,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_bspline_l2_basis,
    local_bspline_l2_basis_by_logical,
    local_taylor_basis,
)
from scimba_jax.linear_approximation.basis.dof_map import (
    BSplineDofMap,
    DiscontinuousDofMap,
)
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_postprocessing_op import (
    AbstractPostProcessingOp,
    FeatureOp,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.utils.functional_fields import ParametricField

xp = scimba.xp
jax_only = pytest.mark.skipif(
    scimba.get_backend() != "jax", reason="derivatives through the solve: JAX"
)


def _zero(z):
    return 0.0 * z[:1]


def _value(u, x):
    return u


class Identity(AbstractPostProcessingOp):
    """``Op(u) = u``, written by hand."""

    def __init__(self):
        super().__init__(linear=True)

    def formula(self, u):
        return u


def _one(x):
    return xp.ones(1)


def _zero_bc(x):
    return xp.zeros(1)


def _fem_1d(op, form, dirichlet=_zero_bc, n_cells=6, order=1, assembly=None):
    mesh = cartesian_mesh([n_cells], quad_order=order + 3)
    variables = VariablesFE(
        basis=lagrange_basis(mesh, order), nb_variables=1, post_processing=op
    )
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=dirichlet)
    return EllipticFEscheme(model, variables, assembly=assembly)


def _solved_dofs(scheme, **kwargs):
    # the dense Newton: CG (the matrix-free default) needs a symmetric system
    dofs, _ = type(scheme).solve_pure(scheme, **{"matrix_free": False, **kwargs})
    return np.asarray(dofs)


# ---------------------------------------------------------------- identity


def test_identity_with_a_zero_model_is_the_identity_operator_bitwise():
    form = LaplacianWeakForm(dim=1, f=_one)
    plain = _solved_dofs(_fem_1d(Identity(), form))
    feature = _solved_dofs(
        _fem_1d(FeatureOp(features=_value, model=_zero, linear=True), form)
    )
    assert np.array_equal(plain, feature)
    # and the space without any operator, to round-off (another engine)
    none = _solved_dofs(_fem_1d(None, form))
    assert np.max(np.abs(none - feature)) < 1e-14  # measured 0


def test_identity_with_a_zero_model_in_dg_is_the_identity_operator_bitwise():
    def scheme(op):
        mesh = cartesian_mesh([4], quad_order=5)
        basis = AnalyticBasis(
            nb_basis=2,
            out_dim=1,
            mesh=mesh,
            local_basis=lambda c, i, m: local_taylor_basis(c, i, m, order=1, out_dim=1),
            basis_type="scalar",
        )
        model = AbstractPhysicalWeakModel.from_weak_form(
            LaplacianWeakForm(dim=1, f=_one), dirichlet=_zero_bc
        )
        variables = VariablesDG(basis=basis, nb_variables=1, post_processing=op)
        return EllipticDGscheme(model, variables, SIPGFlux(sigma=2.0, h=0.25))

    plain = _solved_dofs(scheme(Identity()))
    feature = _solved_dofs(scheme(FeatureOp(features=_value, model=_zero)))
    assert np.array_equal(plain, feature)


# ----------------------------------------------- psi -> B = curl psi (2D)


class CurlForm(AbstractWeakForm):
    """``(B, curl v) = (f, v)``: the Laplacian of ``psi`` written on ``B``."""

    def __init__(self, f, wrong=False):
        super().__init__(dim=2)
        self.f = f
        self.wrong = wrong

    def bilinear_form(self, b, v):
        if self.wrong:
            return b * v  # B's size, not the test function's
        return b.dot(v.curl("x"))

    def linear_form(self, v):
        return self.get_fields()["f"] * v


class RawForm(LaplacianWeakForm):
    """The Laplacian read on the raw expansion, ``u.raw``."""

    def bilinear_form(self, u, v):
        return u.raw.gradient("x").dot(v.gradient("x"))


def _curl(u, x):
    return u.curl("x")


def _curl_op():
    return FeatureOp(
        features=_curl,
        identity=False,
        dim=2,
        linear=True,
        kills_constants=True,
        output_dim=2,
        output_type="field",
    )


def _fem_2d(op, form, nb_variables=1, assembly=None):
    mesh = cartesian_mesh([3, 3], quad_order=3)
    variables = VariablesFE(
        basis=lagrange_basis(mesh, 1), nb_variables=nb_variables, post_processing=op
    )
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero_bc)
    return EllipticFEscheme(model, variables, assembly=assembly)


def test_curl_of_a_scalar_space_solves_the_laplacian_of_psi():
    psi = _solved_dofs(_fem_2d(None, LaplacianWeakForm(dim=2, f=_one)))
    for assembly in ("general", None):
        b_scheme = _fem_2d(_curl_op(), CurlForm(_one), 2, assembly)
        # measured 2.8e-17 (general), 0 (jets)
        assert np.max(np.abs(_solved_dofs(b_scheme) - psi)) < 1e-14


def test_curl_evaluates_to_the_derivative_of_the_plain_solution():
    plain = EllipticFEscheme.solve(_fem_2d(None, LaplacianWeakForm(dim=2, f=_one)))
    b_scheme = EllipticFEscheme.solve(_fem_2d(_curl_op(), CurlForm(_one), 2))
    points = xp.asarray([[0.1, 0.2], [0.45, 0.7], [0.8, 0.35]])
    b_values = np.asarray(b_scheme.variables.evaluate(points))
    assert b_values.shape == (3, 2)
    var = plain.variables

    def psi_at(p):
        return type(var).local_evaluate_pure(var, var.dofsl, p)[0]

    grad = np.asarray(scimba.vmap(scimba.jacfwd(psi_at))(points))
    direct = np.stack([grad[:, 1], -grad[:, 0]], axis=1)
    assert np.max(np.abs(b_values - direct)) < 1e-14  # measured 2.8e-17


def test_the_raw_expansion_is_read_as_u_raw():
    psi = _solved_dofs(_fem_2d(None, LaplacianWeakForm(dim=2, f=_one)))
    raw = _solved_dofs(_fem_2d(_curl_op(), RawForm(dim=2, f=_one), 2))
    assert np.max(np.abs(raw - psi)) < 1e-14  # measured 0


def test_a_form_returning_the_operator_size_is_refused():
    scheme = _fem_2d(_curl_op(), CurlForm(_one, wrong=True), 2, "general")
    with pytest.raises(ValueError, match="test function has 1"):
        type(scheme)._assembly_scheme_pure(scheme, scheme.variables.dofsl)


def test_nb_variables_must_be_the_operator_output():
    with pytest.raises(ValueError, match="output size of FeatureOp"):
        _fem_2d(_curl_op(), CurlForm(_one), 1)


def test_dg_refuses_a_change_of_representation():
    mesh = cartesian_mesh([2, 2], quad_order=3)
    variables = VariablesDG(
        basis=lagrange_basis(mesh, 1), nb_variables=2, post_processing=_curl_op()
    )
    model = AbstractPhysicalWeakModel.from_weak_form(CurlForm(_one), _zero_bc)
    with pytest.raises(NotImplementedError, match="CG-FEM only"):
        EllipticDGscheme(model, variables, SIPGFlux(sigma=2.0, h=0.5))


# ------------------------------------------------- enrichment by a known N

AMP = 0.3


def _enrichment(z):
    """``N(x) = 0.3 sin(pi x)``, zero on the boundary."""
    return AMP * xp.sin(np.pi * z[:1])


def _enrichment_slope(x):
    return AMP * np.pi * xp.cos(np.pi * x[:1])


def _position(u, x):
    return x


class ShiftedSource(LaplacianWeakForm):
    """``(grad u, grad v) = (f, v) - (grad N, grad v)``."""

    def __init__(self, f):
        super().__init__(dim=1, f=f)
        self.slope = _enrichment_slope

    def linear_form(self, v):
        fields = self.get_fields()
        return fields["f"] * v - fields["slope"] * v.gradient("x").components()[0]


def test_enrichment_by_a_known_function_is_the_shifted_source_scheme():
    enriched = FeatureOp(features=_position, model=_enrichment, linear=True)
    with_op = _solved_dofs(_fem_1d(enriched, LaplacianWeakForm(dim=1, f=_one)))
    shifted = _solved_dofs(_fem_1d(None, ShiftedSource(_one)))
    assert np.max(np.abs(with_op - shifted)) < 1e-13  # measured 2.8e-17


# ------------------------------- enrichment N(x, kappa), kappa a PDE field


def _constant(params, x):
    return params


def _kappa_field(kappa):
    """``kappa`` as a field of the weak form: a leaf, stacked by a batch."""
    return ParametricField(_constant, xp.asarray([kappa]))


class KappaLaplacian(AbstractWeakForm):
    """``(kappa u', v') = (f, v) - (kappa^3 s, v')``, ``s = 0`` without a shift.

    With ``s = AMP pi cos(pi x)`` it is the equation of ``u_h`` once
    ``N(x, kappa) = AMP kappa^2 sin(pi x)`` is added to it.
    """

    def __init__(self, kappa, shifted=False):
        super().__init__(dim=1)
        self.kappa = kappa
        self.f = _one
        if shifted:
            self.slope = _enrichment_slope

    def bilinear_form(self, u, v):
        kappa = self.get_fields()["kappa"]
        return kappa * u.gradient("x").components()[0] * v.gradient("x").components()[0]

    def linear_form(self, v):
        fields = self.get_fields()
        out = fields["f"] * v
        if "slope" in fields:
            k = fields["kappa"]
            out = out - k * k * k * fields["slope"] * v.gradient("x").components()[0]
        return out


def _point_and_kappa(u, x, kappa):
    return ParamVecFunction.cat([x, kappa])


def _kappa_enrichment(z):
    """``N(x, kappa) = AMP kappa^2 sin(pi x)``, ``z = (x, kappa)``."""
    return AMP * z[1:2] ** 2 * xp.sin(np.pi * z[:1])


KAPPA_OP = FeatureOp(
    features=_point_and_kappa,
    model=_kappa_enrichment,
    linear=True,
    pde_fields=("kappa",),
)
KAPPAS = (0.5, 2.0)


def _kappa_scheme(op, kappa, shifted=False, assembly=None):
    mesh = cartesian_mesh([6], quad_order=4)
    variables = VariablesFE(
        basis=lagrange_basis(mesh, 1), nb_variables=1, post_processing=op
    )
    form = KappaLaplacian(_kappa_field(kappa), shifted)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero_bc)
    return EllipticFEscheme(model, variables, assembly=assembly)


@pytest.mark.parametrize("assembly", [None, "general"])
def test_an_enrichment_reading_a_pde_field_is_the_shifted_scheme(assembly):
    for kappa in KAPPAS:
        with_op = _solved_dofs(_kappa_scheme(KAPPA_OP, kappa, assembly=assembly))
        shifted = _solved_dofs(_kappa_scheme(None, kappa, shifted=True))
        assert np.max(np.abs(with_op - shifted)) < 1e-13  # measured 2.2e-16


@jax_only
@pytest.mark.parametrize("assembly", [None, "general"])
def test_a_batch_of_kappas_is_each_kappa_alone(assembly):
    """``create_batch``'s idiom: the kappa leaves stacked, the scheme vmapped."""

    def build(_shared, kappa):
        mesh = cartesian_mesh([6], quad_order=4)
        variables = VariablesFE(
            basis=lagrange_basis(mesh, 1), nb_variables=1, post_processing=KAPPA_OP
        )
        form = KappaLaplacian(ParametricField(_constant, kappa))
        model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero_bc)
        return EllipticFEscheme(model, variables, assembly=assembly)

    kappas = xp.asarray([[k] for k in KAPPAS])
    batch, _ = EllipticFEscheme.solve_pure_batch(build, None, kappas, matrix_free=False)
    batch = np.asarray(batch)
    for b, kappa in enumerate(KAPPAS):
        alone = _solved_dofs(_kappa_scheme(None, kappa, shifted=True))
        assert np.max(np.abs(batch[b] - alone)) < 1e-13  # measured 4.4e-16
    assert np.max(np.abs(batch[0] - batch[1])) > 1e-2  # measured 1.31


def test_pde_fields_are_refused_where_there_is_no_pde():
    scheme = _kappa_scheme(KAPPA_OP, 1.0)
    with pytest.raises(RuntimeError, match="only the CG-FEM assembly"):
        scheme.variables.evaluate(xp.asarray([[0.3], [0.6]]))
    mesh = cartesian_mesh([2], quad_order=3)
    variables = VariablesDG(
        basis=lagrange_basis(mesh, 1), nb_variables=1, post_processing=KAPPA_OP
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        KappaLaplacian(_kappa_field(1.0)), _zero_bc
    )
    with pytest.raises(NotImplementedError, match="CG-FEM only"):
        EllipticDGscheme(model, variables, SIPGFlux(sigma=2.0, h=0.5))


def test_a_missing_pde_field_is_named():
    op = FeatureOp(
        features=lambda u, x, nu: x, model=None, linear=True, pde_fields=("nu",)
    )
    scheme = _kappa_scheme(op, 1.0, assembly="general")
    with pytest.raises(KeyError, match="no field"):
        _solved_dofs(scheme)


# --------------------------------------------- VMS closure = SUPG on P1

ADVECTION, TAU = 1.0, 0.07


class TransportByParts(AbstractWeakForm):
    """``-(u, a v') = (f, v)``: transport integrated by parts (v = 0 on the ends)."""

    def __init__(self, f):
        super().__init__(dim=1)
        self.f = f

    def bilinear_form(self, u, v):
        return -ADVECTION * u * v.gradient("x").components()[0]

    def linear_form(self, v):
        return self.get_fields()["f"] * v


class SUPG(AbstractWeakForm):
    """``(a u', v) + (tau (a u' - f), a v') = (f, v)``, by hand."""

    def __init__(self, f):
        super().__init__(dim=1)
        self.f = f

    def bilinear_form(self, u, v):
        du = u.gradient("x").components()[0]
        dv = v.gradient("x").components()[0]
        return ADVECTION * du * v + TAU * ADVECTION * du * ADVECTION * dv

    def linear_form(self, v):
        f = self.get_fields()["f"]
        dv = v.gradient("x").components()[0]
        return f * v + TAU * f * ADVECTION * dv


def _slope_and_position(u, x):
    return ParamVecFunction.cat([u.gradient("x"), x])


def _fine_scale(z):
    """``u' = tau R(u_h)``, ``R = f - a u_h'``, ``f = 1``."""
    return TAU * (1.0 - ADVECTION * z[:1])


def test_vms_closure_on_p1_transport_is_supg():
    vms = FeatureOp(features=_slope_and_position, model=_fine_scale, linear=True)
    # 9 cells: 8 interior unknowns, the centred Galerkin matrix is invertible
    closed = _solved_dofs(_fem_1d(vms, TransportByParts(_one), n_cells=9))
    supg = _solved_dofs(_fem_1d(None, SUPG(_one), n_cells=9))
    galerkin = _solved_dofs(_fem_1d(None, TransportByParts(_one), n_cells=9))
    assert np.max(np.abs(closed - supg)) < 1e-13  # measured 1.1e-16
    assert np.max(np.abs(galerkin - supg)) > 1e-3  # the closure does something


# ------------------------------------------------------------ orthogonal


@pytest.mark.parametrize("space", ["dg", "fem"])
def test_orthogonal_correction_is_l2_orthogonal_to_the_space(space):
    mesh = cartesian_mesh([3], quad_order=6)
    op = FeatureOp(features=_position, model=_enrichment, orthogonal=True)
    cls = VariablesDG if space == "dg" else VariablesFE
    variables = cls(basis=lagrange_basis(mesh, 1), nb_variables=1, post_processing=op)
    # zero DOFs: Op(u_h) is the orthogonalised correction itself
    variables.dofsl = xp.zeros_like(variables.dofsl)
    points = scimba.vmap(lambda i: mesh._local_weights_points(i)[1])(
        xp.arange(mesh.n_cells_total)
    )
    values = variables.evaluate_quad(points)
    moments = VariablesDG._local_rhs(variables, values=values)
    assert float(xp.max(xp.abs(values))) > 1e-3  # sin is not P1
    assert float(xp.max(xp.abs(moments))) < 1e-15  # measured 3.4e-18


def test_orthogonal_enrichment_solves_without_the_jet_engine():
    op = FeatureOp(features=_position, model=_enrichment, orthogonal=True)
    form = LaplacianWeakForm(dim=1, f=_one)
    general = _solved_dofs(_fem_1d(op, form, assembly="general"))
    auto = _fem_1d(op, form).prepare()
    assert auto._fast_plan is None
    assert np.max(np.abs(_solved_dofs(auto) - general)) < 1e-14  # measured 0


# ------------------------------------------------- phase space (x, v)

V_MAX = 4.0


def _maxwellian(z):
    """``rho(x) exp(-v^2/2) / sqrt(2 pi)``, ``z = (rho, x, v)``."""
    return z[:1] * xp.exp(-0.5 * z[2:3] ** 2) / np.sqrt(2.0 * np.pi)


def _density_and_point(u, z):
    return ParamVecFunction.cat([u, z])


def _density_target(x):
    return 1.0 + 0.5 * xp.sin(2.0 * np.pi * x[..., :1])


class Moment(AbstractWeakForm):
    """``(F, phi) = (g M, phi)`` in ``(x, v)``: the density is the projection of g."""

    def __init__(self):
        super().__init__(dim=2)
        self.g = lambda z: _maxwellian(
            xp.concatenate([_density_target(z[:1]), z[:1], z[1:2]])
        )

    def bilinear_form(self, f, phi):
        return f * phi

    def linear_form(self, phi):
        return self.get_fields()["g"] * phi


def test_phase_space_with_a_basis_constant_in_v_is_a_moment_method():
    """Degree 1 in ``x``, 0 in ``v``, one cell in ``v``: ``rho(x)`` only.

    The per-cell functions are the spline L2 member of the H1 degree
    ``(2, 1)``: degrees ``(1, 0)``, glued by nothing (``DiscontinuousDofMap``),
    the reference the broken projection. The conforming space in ``x`` is the
    next test.
    """
    mesh = cartesian_mesh([4, 1], quad_order=6, bounds=[(0.0, 1.0), (-V_MAX, V_MAX)])
    order, regularity = (2, 1), (1, 0)
    basis = AnalyticBasis(
        nb_basis=2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_bspline_l2_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        local_basis_by_logical=lambda y, i, m: local_bspline_l2_basis_by_logical(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
    )
    op = FeatureOp(
        features=_density_and_point, model=_maxwellian, identity=False, linear=True
    )
    variables = VariablesFE(
        basis=basis, nb_variables=1, dof_map=DiscontinuousDofMap, post_processing=op
    )
    model = AbstractPhysicalWeakModel.from_weak_form(Moment())
    scheme = EllipticFEscheme.solve(EllipticFEscheme(model, variables))
    # the broken L2 projection of g on P1 in x, same Gauss rule in x
    line = VariablesDG(basis=lagrange_basis(cartesian_mesh([4], 6), 1), nb_variables=1)
    line.project(_density_target)
    xs = xp.asarray([[0.05], [0.3], [0.55], [0.9]])
    for v in (-2.0, 0.0, 1.5):
        points = xp.concatenate([xs, xp.full_like(xs, v)], axis=1)
        maxwellian = np.exp(-0.5 * v**2) / np.sqrt(2.0 * np.pi)
        f_values = np.asarray(scheme.variables.evaluate(points))
        rho = np.asarray(line.evaluate(xs))
        assert np.max(np.abs(f_values - rho * maxwellian)) < 1e-12


def _moment_space(mesh, dof_map):
    """Degree 1 in ``x`` (C^0 with ``BSplineDofMap``), 0 in ``v``, read as rho M."""
    order, regularity = (1, 0), (0, -1)
    basis = AnalyticBasis(
        nb_basis=2,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(
            local_bspline_basis, order=order, regularity=regularity, out_dim=1
        ),
        local_basis_by_logical=LocalBasis(
            local_bspline_basis_by_logical,
            order=order,
            regularity=regularity,
            out_dim=1,
        ),
        spline_order=order,
        spline_regularity=regularity,
    )
    op = FeatureOp(
        features=_density_and_point, model=_maxwellian, identity=False, linear=True
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=dof_map, post_processing=op)


def _jumps_in_x(variables, interfaces, v, eps=1e-12):
    left = xp.asarray([[x - eps, v] for x in interfaces])
    right = xp.asarray([[x + eps, v] for x in interfaces])
    return np.max(np.abs(variables.evaluate(right) - variables.evaluate(left)))


def test_phase_space_conforming_in_x_is_the_conforming_moment_method():
    """The same moment method on ``BSplineDofMap`` with degrees ``(1, 0)``.

    C^0 in ``x``, one constant per cell in ``v``: the density is the
    conforming L2 projection of ``rho`` (P1 Lagrange, same Gauss rule in x).
    """
    mesh = cartesian_mesh([4, 1], quad_order=6, bounds=[(0.0, 1.0), (-V_MAX, V_MAX)])
    variables = _moment_space(mesh, BSplineDofMap)
    assert variables.ndof_linear == 5  # 4 cells of P1 in x, one in v
    model = AbstractPhysicalWeakModel.from_weak_form(Moment())
    scheme = EllipticFEscheme.solve(EllipticFEscheme(model, variables))
    line = VariablesFE(basis=lagrange_basis(cartesian_mesh([4], 6), 1), nb_variables=1)
    line.project(_density_target)
    xs = xp.asarray([[0.05], [0.25], [0.3], [0.55], [0.9]])
    for v in (-2.0, 0.0, 1.5):
        points = xp.concatenate([xs, xp.full_like(xs, v)], axis=1)
        maxwellian = np.exp(-0.5 * v**2) / np.sqrt(2.0 * np.pi)
        f_values = np.asarray(scheme.variables.evaluate(points))
        rho = np.asarray(line.evaluate(xs))
        assert np.max(np.abs(f_values - rho * maxwellian)) < 1e-12  # measured 1.1e-16
        # continuous at the x interfaces (the broken space is not): measured
        # 1.9e-12, eps times the slope
        assert _jumps_in_x(scheme.variables, (0.25, 0.5, 0.75), v) < 1e-10
    broken = EllipticFEscheme.solve(
        EllipticFEscheme(model, _moment_space(mesh, DiscontinuousDofMap))
    )
    assert _jumps_in_x(broken.variables, (0.25, 0.5, 0.75), 0.0) > 1e-3  # 4.6e-2


def test_a_degree_zero_direction_has_no_trace():
    mesh = cartesian_mesh([3, 2], quad_order=4)
    variables = _moment_space(mesh, BSplineDofMap)
    dof_map = variables._scimba_dof_map
    # 4 functions in x times 2 cells in v; the x ends only
    assert sorted(dof_map.boundary_dofs("boundary").tolist()) == [0, 1, 6, 7]
    with pytest.raises(ValueError, match="degree 0"):
        dof_map.boundary_dofs("south")


# ------------------------------------- gradient through the solve vs FD


def _learned_op(params):
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 2}, [(net, "scalar", None)])
    leaves, treedef = scimba.tree_util.tree_flatten(space)
    leaves = [leaf + 0.0 for leaf in leaves]
    leaves[0] = params
    space = scimba.tree_util.tree_unflatten(treedef, leaves)
    return FeatureOp(
        features=lambda u, x: ParamVecFunction.cat([u, x]), model=space, dim=2
    )


@jax_only
@pytest.mark.parametrize("matrix_free", [False, True])
def test_gradient_through_the_solve_matches_finite_differences(matrix_free):
    net = MLP(in_size=2, out_size=1, hidden_sizes=[4], key=scimba.random.key(0))
    space = ApproximationSpace({"x": 2}, [(net, "scalar", None)])
    base = scimba.tree_util.tree_leaves(space)[0]
    direction = scimba.at(xp.zeros_like(base).ravel())[1].set(1.0).reshape(base.shape)
    form = LaplacianWeakForm(dim=1, f=_one)

    def functional(t):
        scheme = _fem_1d(_learned_op(base + t * direction), form, n_cells=4)
        dofs, _ = type(scheme).solve_pure(
            scheme, matrix_free=matrix_free, max_iter=20, tol=1e-13
        )
        return 0.5 * xp.sum(dofs * dofs)

    grad = float(scimba.grad(functional)(0.0))
    h = 1e-5
    fd = float((functional(h) - functional(-h)) / (2 * h))
    assert abs(fd) > 1e-6
    # measured relative 3.7e-10 (dense Newton), 5.5e-9 (Newton-Krylov)
    assert abs(grad - fd) < 1e-5 * abs(fd)
