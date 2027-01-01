"""Masses and Hodge operators of the multipatch spline de Rham sequence (plan P4).

Exact properties on the affine T-junction (three patches, one turned, a
T point) with 2 x 2 cells per patch, p = 2:

* weighted and axisymmetric masses integrate their weight exactly;
* the broken mass glues to the conforming one, ``E^T M^pw E = M``;
* the quarter turn ``T`` maps the H(div) mass to the H(curl) one, and the
  mixed mass ``M_{curl,div}[w]`` integrates ``w f . g`` exactly;
* the weight-adjusted Kronecker inverse is exact for a constant weight on an
  affine patch, and well conditioned for the ``R`` weight;
* the CONGA and conforming Hodge maps reproduce a constant field, and the
  dual derivatives are the mass adjoints of ``D^pw P``;
* a batch of two coefficient fields is one ``vmap``, and new values compile
  nothing.

Rates and iteration studies are in the ``spline_derham_preconditioners``
benchopt family.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import spline_hodge as H  # noqa: N812
from scimba_jax.mapping.macro_mesh import MacroMesh, Segment
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
    axisymmetric_weight,
)
from scimba_jax.utils.functional_fields import ParametricField
from tests.test_jax.helpers.linear_approximation import compilations

xp = scimba.xp
P = 2
RADIUS = axisymmetric_weight(1)


def _affine(p, params):
    return params[0:2] + p[0] * params[2:4] + p[1] * params[4:6]


def _t_junction_affine(n=2):
    """The T-junction of the multipatch tests with affine maps (B turned)."""
    a = FunctionQuadMapping(_affine, np.r_[0, 0, 0.5, 0, 0, 1])
    b = FunctionQuadMapping(_affine, np.r_[1.0, 0.0, 0, 0.5, -0.5, 0])
    c = FunctionQuadMapping(_affine, np.r_[0.5, 0.5, 0.5, 0, 0, 0.5])
    segments = [
        Segment(0, 1, (0, 1), 1, 2, (0, 1), False),
        Segment(0, 1, (1, 2), 2, 3, (0, 1), False),
        Segment(1, 1, (0, 1), 2, 0, (0, 1), True),
    ]
    unit = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    macro = MacroMesh.from_segments(
        [a, b, c],
        segments,
        [(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])), unit, unit],
    )
    g = np.linspace(0.0, 1.0, n + 1)
    breaks = [(g, np.r_[0.5 * g, 0.5 + 0.5 * g[1:]]), (g, g), (g, g)]
    return BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=6), breaks=breaks
    )


@pytest.fixture(scope="module")
def seq():
    return SplineDeRham(_t_junction_affine(), P)


def _dense(container):
    n = int(container.n_dofs)
    blocks = type(container).element_matrices(container, xp.zeros(n))
    v, r, c = type(container).coo_from_blocks(container, blocks)
    return sp.csr_matrix(
        (np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(n, n)
    ).toarray()


def _constant(seq, kind, value):
    """Global coefficients of a constant field (in ``V_k`` on affine patches)."""
    value = np.atleast_1d(np.asarray(value, dtype=float))
    if kind in ("h1", "l2"):
        return seq.projection(kind, lambda x: np.full(len(x), value[0]))
    return seq.projection(kind, lambda x: np.tile(value, (len(x), 1)))


def test_the_broken_mass_glues_to_the_conforming_one(seq):
    for kind in ("hcurl", "l2"):  # a rotated-interface member and the scalar one
        broken = _dense(H.spline_mass(seq, kind, RADIUS, broken=True))
        glued = _dense(H.spline_mass(seq, kind, RADIUS))
        e = seq.E[kind]
        assert np.abs(e.T @ broken @ e - glued).max() < 1e-14


def test_the_turn_and_the_mixed_mass(seq):
    """``T^T M_curl T = M_div``; ``T^pw E_div = E_curl T``; ``K`` skew;
    ``Pi f . M_{curl,div}[R] Pi g = int R f . g``."""
    turn = H.turn_matrix(seq)
    m_curl = _dense(H.spline_mass(seq, "hcurl"))
    m_div = _dense(H.spline_mass(seq, "hdiv"))
    assert np.abs(turn.T @ m_curl @ turn - m_div).max() < 1e-14
    broken = H.turn_matrix(seq, broken=True)
    assert abs(seq.E["hcurl"] @ turn - broken @ seq.E["hdiv"]).max() == 0.0
    mixed = H.MixedMass(seq, RADIUS)
    k = _dense(mixed.container)
    assert np.abs(k + k.T).max() < 1e-15
    f, g = _constant(seq, "hcurl", (1.0, 2.0)), _constant(seq, "hdiv", (-0.5, 3.0))
    value = float(f @ np.asarray(mixed.operator()(xp.asarray(g))))
    assert abs(value - 0.5 * (-0.5 + 6.0)) < 1e-13


@pytest.mark.parametrize("kind", ["h1", "hcurl", "l2"])
def test_the_weight_adjusted_kronecker_inverse(seq, kind):
    """Exact inverse of the broken mass for ``w = 1`` (affine maps whose metric
    is diagonal); ``kappa(B M[R]) < 1.5`` (measured 1.13 on L2, 1.22-1.23 else)."""
    mass = _dense(H.spline_mass(seq, kind, broken=True))
    inverse = H.PatchMassInverse(seq, kind)
    eye = np.eye(mass.shape[0])
    columns = np.asarray(scimba.jit(scimba.vmap(inverse))(xp.asarray(eye))).T
    assert np.abs(columns @ mass - eye).max() < 1e-11
    weighted = _dense(H.spline_mass(seq, kind, RADIUS, broken=True))
    adjusted = inverse.refreshed(RADIUS)
    columns = np.asarray(scimba.jit(scimba.vmap(adjusted))(xp.asarray(eye))).T
    values = np.linalg.eigvals(columns @ weighted).real
    assert values.max() / values.min() < 1.5, values.max() / values.min()


@pytest.mark.parametrize("conforming", [False, True])
def test_the_hodge_maps_reproduce_a_constant_field(seq, conforming):
    hodge = H.SplineHodge(seq, RADIUS, conforming=conforming)
    f = (1.0, -2.0)
    b, h = _constant(seq, "hdiv", f), _constant(seq, "hcurl", f)
    if not conforming:
        b, h = seq.E["hdiv"] @ b, seq.E["hcurl"] @ h
    x, its = hodge.div_to_curl(xp.asarray(b))
    assert np.abs(np.asarray(x) - h).max() < 1e-10
    assert int(its) <= 12, int(its)  # measured 8 (CONGA and conforming)


@pytest.mark.parametrize("conforming", [False, True])
def test_the_dual_derivatives_are_mass_adjoints(seq, conforming):
    """``(M_s D~ v) . u = (M_t v) . (D u)``, ``D = D^pw P`` (CONGA) or the
    global ``D``; on random fields, for the four derivatives."""
    hodge = H.SplineHodge(seq, RADIUS, conforming=conforming)
    rng = np.random.default_rng(0)
    for source, target in (("h1", "hcurl"), ("h1", "hdiv"), ("hcurl", "l2")):
        n_s = hodge.inverses[source].n_global
        n_t = hodge.inverses[target].n_global
        u, v = xp.asarray(rng.normal(size=n_s)), xp.asarray(rng.normal(size=n_t))
        w, _ = hodge.dual_derivative(source, target, v)
        left = float(u @ hodge.mass(source)(w))
        if conforming:
            du = hodge.derivative[(source, target)] @ u
        else:
            du = hodge.patch_derivative[(source, target)] @ (
                hodge.projections[source] @ u
            )
        right = float(du @ hodge.mass(target)(v))
        assert abs(left - right) < 1e-9 * abs(right), (source, target, left, right)


def _bump(params, x):
    return (1.0 + params[0] * x[0] + params[1] * x[1] * x[1])[None]


def test_a_batch_of_two_weights_is_one_vmap_and_new_values_compile_nothing(seq):
    """The CONGA Hodge map with two weights at once equals two set-ups, and
    a second batch of values compiles no program."""
    weight = ParametricField(_bump, xp.asarray([0.5, 0.2]))
    hodge = H.SplineHodge(seq, weight, members=("hcurl", "hdiv"))
    b = xp.asarray(np.random.default_rng(1).normal(size=seq.E["hdiv"].shape[0]))

    @scimba.jit
    def batched(operators, batch, rhs):
        def one(params):
            return operators.with_weight_params(params).div_to_curl(rhs)

        return scimba.vmap(one)(batch)

    first = xp.asarray([[0.5, 0.2], [2.0, -0.3]])
    x, its = batched(hodge, first, b)
    for k in range(2):
        alone = H.SplineHodge(
            seq, ParametricField(_bump, first[k]), members=("hcurl", "hdiv")
        )
        reference, _ = alone.div_to_curl(b)
        assert np.abs(np.asarray(x[k]) - np.asarray(reference)).max() < 1e-9
    second = xp.asarray([[0.1, 0.9], [-0.4, 0.4]])
    _, count = compilations(lambda: scimba.block_until_ready(batched(hodge, second, b)))
    assert count == 0, count


# -- the three Hodge-Laplacians: iterations on two refinements -----------------------


def _iterations(kind, tau, n, levels):
    """PCG iterations (relative 1e-8) of ``alpha d*d + tau`` with homogeneous
    essential conditions: the spline H1 multigrid (H1), the auxiliary space
    preconditioner (H(curl), H(div)); coarsest 2 x 2 cells per patch."""
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
        h1_chebyshev_smoother,
        spline_auxiliary_space,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
        level_from_scheme,
    )
    from scimba_jax.physical_models.classical_weakform.hodge_weak_form import (
        HodgeWeakForm,
    )

    form = HodgeWeakForm(dim=2, kind=kind, alpha=1.0, tau=tau)
    seq = SplineDeRham(_t_junction_affine(n), P)
    container = seq.container(kind, form)
    level = level_from_scheme(container)
    if kind == "h1":
        hierarchy = build_hierarchy_structured(
            lambda m: SplineDeRham(_t_junction_affine(int(m[0])), P).container(
                kind, form
            ),
            (n, n),
            levels,
            coarse_blocks="galerkin",
        )
        apply = MG(hierarchy, h1_chebyshev_smoother(), nu_pre=2, nu_post=2).build()
    else:
        apply = spline_auxiliary_space(
            _t_junction_affine, P, kind, n, levels, container, tau=tau
        ).build()
    free = np.ones(level.n_dofs)
    free[seq.boundary_dofs(kind)] = 0.0
    b = xp.asarray(np.random.default_rng(4).normal(size=level.n_dofs) * free)
    _, its, _ = cg_lax(
        level.matvec, b, tol=1e-8 * float(xp.linalg.norm(b)), precond=apply
    )
    return int(its)


#: Bounds on the count at n = 8 (measured, n = 4 / 8 cells per patch, two
#: levels each: H1 4 / 4, H(curl) 7 / 8, H(div) 7 / 7; H(curl) with the mass
#: coefficient tau = 1e-4 and 1e4 (an implicit step 1 / dt) 7 / 8 both, H(div)
#: at 1e-4 / 1e4 7 / 8 and 7 / 7 (not kept: the 2D quarter turn of H(curl));
#: with three levels at n = 8 the same counts for 4x the set-up time: the
#: deeper hierarchies and the tau sweep are in the benchopt family).
_HODGE_LAPLACIANS = {
    ("h1", 1.0): 6,
    ("hcurl", 1.0): 10,
    ("hdiv", 1.0): 10,
    ("hcurl", 1e-4): 10,
    ("hcurl", 1e4): 10,
}
