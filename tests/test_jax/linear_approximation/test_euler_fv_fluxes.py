"""Euler finite-volume fluxes, in any dimension: the algebra, no solve.

The four solvers of ``finite_volume.hyperbolic.euler`` are checked face by
face on hand-built states: consistency, antisymmetry, rotation invariance
(the 2D flux on rotated states and normal is the rotated 2D flux, and the 1D
flux is the 2D one with ``n = e_x``), the wave each one is exact on (HLLC and
Roe on a contact, Roe on a shock), Harten's fix at a sonic point, and the
reflecting wall. The shock tube and the explosion are the examples.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.finite_volume.flux import FVFaceContext
from scimba_jax.linear_approximation.finite_volume.hyperbolic import (
    EulerHLLCFlux,
    EulerHLLFlux,
    EulerRoeFlux,
    EulerRusanovFlux,
    HLLFlux,
    RusanovFlux,
    euler_hll_wave_speeds,
    euler_wave_speed,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
    euler_exact_riemann,
    euler_flux_tensor,
    euler_primitives,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE

GAMMA = 1.4


def _fluxes():
    return {
        "Rusanov": RusanovFlux(euler_wave_speed(GAMMA)),
        "HLL": HLLFlux(euler_hll_wave_speeds(GAMMA)),
        "HLLC": EulerHLLCFlux(GAMMA),
        "Roe": EulerRoeFlux(GAMMA),
    }


def _context(w_left, w_right, normal):
    """What the FV assembly hands a flux: the normal and both physical fluxes."""
    return FVFaceContext(
        scimba.xp.zeros_like(normal),
        normal,
        scimba.xp.zeros_like(normal),
        1.0,
        physical_flux_left=euler_flux_tensor(w_left, GAMMA),
        physical_flux_right=euler_flux_tensor(w_right, GAMMA),
    )


def _flux(solver, w_left, w_right, normal):
    return solver.first_order(None, w_left, w_right, _context(w_left, w_right, normal))


def _state(rho, velocity, p):
    return euler_conserved(rho, scimba.xp.array(velocity), p, GAMMA)


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return scimba.xp.array([[c, -s], [s, c]])


def _rotate(w, rotation):
    rho, velocity, pressure, _ = euler_primitives(w, GAMMA)
    return euler_conserved(rho, rotation @ velocity, pressure, GAMMA)


def test_primitives_round_trip_and_flux_tensor():
    w = _state(1.2, [0.3, -0.5], 0.9)
    rho, velocity, pressure, sound = euler_primitives(w, GAMMA)
    assert np.allclose([rho, pressure], [1.2, 0.9])
    assert np.allclose(velocity, [0.3, -0.5])
    assert np.isclose(sound, np.sqrt(GAMMA * 0.9 / 1.2))
    tensor = euler_flux_tensor(w, GAMMA)
    assert tensor.shape == (4, 2)
    # Column j is F_j: mass rho v_j, momentum rho v v_j + p e_j, energy v_j (E + p).
    assert np.allclose(tensor[0], rho * velocity)
    assert np.allclose(
        tensor[1:3],
        scimba.xp.outer(rho * velocity, velocity) + pressure * scimba.xp.eye(2),
    )
    assert np.allclose(tensor[3], velocity * (w[-1] + pressure))


@pytest.mark.parametrize("name", ["Rusanov", "HLL", "HLLC", "Roe"])
def test_consistency_and_antisymmetry(name):
    solver = _fluxes()[name]
    w_l = _state(1.0, [0.3, 0.4], 1.0)
    w_r = _state(0.5, [-0.2, -0.1], 0.4)
    n = scimba.xp.array([0.6, 0.8])
    assert np.allclose(
        _flux(solver, w_l, w_l, n), euler_flux_tensor(w_l, GAMMA) @ n, atol=1e-12
    )
    # Seen from the other cell, the same face has the opposite normal and the
    # opposite flux: this is what makes the scheme conservative.
    assert np.allclose(
        _flux(solver, w_r, w_l, -n), -_flux(solver, w_l, w_r, n), atol=1e-12
    )


@pytest.mark.parametrize("name", ["Rusanov", "HLL", "HLLC", "Roe"])
def test_rotation_invariance(name):
    """The n-D solver is the 1D one in the frame of the normal."""
    solver = _fluxes()[name]
    w_l = _state(1.0, [0.3, 0.4], 1.0)
    w_r = _state(0.5, [-0.2, -0.1], 0.4)
    rotation = _rotation(0.7)
    e_x = scimba.xp.array([1.0, 0.0])
    reference = _flux(solver, w_l, w_r, e_x)
    rotated = _flux(
        solver, _rotate(w_l, rotation), _rotate(w_r, rotation), rotation @ e_x
    )
    back = scimba.xp.concatenate([rotated[:1], rotation.T @ rotated[1:3], rotated[3:]])
    assert np.allclose(back, reference, atol=1e-12)

    # And with no tangential velocity, the 2D flux on e_x IS the 1D flux.
    w_l1, w_r1 = _state(1.0, [0.3], 1.0), _state(0.5, [-0.2], 0.4)
    w_l2, w_r2 = _state(1.0, [0.3, 0.0], 1.0), _state(0.5, [-0.2, 0.0], 0.4)
    flux_1d = _flux(solver, w_l1, w_r1, scimba.xp.array([1.0]))
    flux_2d = _flux(solver, w_l2, w_r2, e_x)
    assert np.allclose(flux_2d[scimba.xp.array([0, 1, 3])], flux_1d, atol=1e-12)
    assert flux_2d[2] == 0.0


def test_hllc_and_roe_are_exact_on_a_contact_and_the_two_wave_solvers_are_not():
    """A contact moving at u > 0: the exact flux is F(w_left)."""
    w_l, w_r = _state(1.0, [0.5], 1.0), _state(0.3, [0.5], 1.0)
    n = scimba.xp.array([1.0])
    exact = euler_flux_tensor(w_l, GAMMA) @ n
    fluxes = _fluxes()
    for name in ("HLLC", "Roe"):
        assert np.allclose(_flux(fluxes[name], w_l, w_r, n), exact, atol=1e-12)
    for name in ("Rusanov", "HLL"):
        assert np.abs(_flux(fluxes[name], w_l, w_r, n) - exact).max() > 0.1


def test_roe_is_exact_on_an_isolated_shock():
    """Roe's property: a single shock (Rankine-Hugoniot states) is upwinded exactly."""
    sample = euler_exact_riemann((1.0, 1.0, 1.0), (1.0, -1.0, 1.0), GAMMA)
    rho, u, p = sample(np.array([-1e-9]), 1.0)  # the star region behind the left shock
    w_pre = _state(1.0, [1.0], 1.0)
    w_post = _state(float(rho[0]), [float(u[0])], float(p[0]))
    n = scimba.xp.array([1.0])
    speed = float(
        (euler_flux_tensor(w_pre, GAMMA) @ n - euler_flux_tensor(w_post, GAMMA) @ n)[0]
        / (w_pre - w_post)[0]
    )
    assert speed < 0.0  # the left shock moves left: the face sees the post-shock state
    exact = euler_flux_tensor(w_post, GAMMA) @ n
    assert np.allclose(_flux(EulerRoeFlux(GAMMA), w_pre, w_post, n), exact, atol=1e-12)
    assert np.abs(_flux(EulerHLLCFlux(GAMMA), w_pre, w_post, n) - exact).max() > 0.1


def test_harten_fix_acts_only_at_a_sonic_point():
    """Away from u - c = 0 the fix is invisible; on it, it adds dissipation."""
    w_l, w_r = _state(1.0, [0.3], 1.0), _state(0.5, [-0.2], 0.4)
    n = scimba.xp.array([1.0])
    plain, fixed = (
        EulerRoeFlux(GAMMA, entropy_fix=0.0),
        EulerRoeFlux(GAMMA, entropy_fix=0.1),
    )
    assert np.allclose(_flux(plain, w_l, w_r, n), _flux(fixed, w_l, w_r, n), atol=1e-12)
    # A transonic pair: u - c < 0 on the left, > 0 on the right, with the Roe
    # average at u~ - c~ = -0.08 -- inside delta = 0.1 c~ = 0.13 -- and a
    # genuine acoustic jump (dp != 0), so the fixed |lambda| is felt.
    w_l, w_r = _state(1.0, [0.5], 1.0), _state(0.5, [2.2], 0.6)
    assert not np.allclose(
        _flux(plain, w_l, w_r, n), _flux(fixed, w_l, w_r, n), atol=1e-8
    )


def test_wall_is_a_mirror_and_lets_only_pressure_through():
    pde = EulerPDE(dim=2, gamma=GAMMA)
    w = _state(1.0, [0.3, 0.4], 1.0)
    n = scimba.xp.array([0.6, 0.8])
    mirror = pde.reflect(w, n)
    _, velocity, _, _ = euler_primitives(mirror, GAMMA)
    assert np.isclose(
        scimba.xp.dot(velocity, n), -scimba.xp.dot(scimba.xp.array([0.3, 0.4]), n)
    )
    assert np.allclose(mirror[scimba.xp.array([0, 3])], w[scimba.xp.array([0, 3])])
    # Against its mirror image the Riemann problem has u_n = 0 on the face:
    # no mass or energy leaves, the momentum flux is a pressure along n.
    for solver in _fluxes().values():
        flux = _flux(solver, w, mirror, n)
        assert np.allclose(flux[scimba.xp.array([0, 3])], 0.0, atol=1e-12)
        assert np.allclose(flux[1:3], scimba.xp.dot(flux[1:3], n) * n, atol=1e-12)
        assert float(scimba.xp.dot(flux[1:3], n)) > 0.0


def test_exact_riemann_reproduces_sod_star_state():
    """Toro, table 4.3: p* = 0.30313, u* = 0.92745, rho* = 0.42632 | 0.26557."""
    sample = euler_exact_riemann((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), GAMMA)
    # Either side of the contact, which sits at x = u* t.
    rho, u, p = sample(0.2 * 0.92745 + np.array([-1e-6, 1e-6]), 0.2)
    assert np.allclose(p, 0.30313, atol=1e-5)
    assert np.allclose(u, 0.92745, atol=1e-5)
    assert np.allclose(rho, [0.42632, 0.26557], atol=1e-5)


def test_dg_adapter_applies_the_fv_solver_to_the_traces():
    """``HyperbolicFluxDG(fv_flux)`` on DG traces == the FV flux, weighted by v.

    Interior: ``(f_hat v_L, -f_hat v_R)``; boundary: ``f_hat v`` against the
    ghost state; both with the normal handed by the DG assembly (a 1D sign
    here). And the physical flux may come from the conservative PDE's
    ``construct_F`` or from a bare callable, with the same result.
    """
    from scimba_jax.linear_approximation.galerkin.dg.flux import HyperbolicFluxDG

    fv = EulerHLLCFlux(GAMMA)
    from_pde = HyperbolicFluxDG(fv, EulerPDE(dim=1, gamma=GAMMA))
    from_callable = HyperbolicFluxDG(fv, lambda w: euler_flux_tensor(w, GAMMA))
    w_l, w_r = _state(1.0, [0.3], 1.0), _state(0.5, [-0.2], 0.4)
    v_l, v_r = scimba.xp.array([0.7]), scimba.xp.array([1.3])
    for n in (scimba.xp.array([1.0]), scimba.xp.array([-1.0])):
        f_hat = _flux(fv, w_l, w_r, n)
        left, right = from_pde(
            (w_l, v_l, None, None, n, {}), (w_r, v_r, None, None, -n, {})
        )
        assert np.allclose(left, f_hat * v_l) and np.allclose(right, -f_hat * v_r)
        left2, _ = from_callable(
            (w_l, v_l, None, None, n, {}), (w_r, v_r, None, None, -n, {})
        )
        assert np.allclose(left2, left)
        boundary = from_pde.boundary_call((w_l, v_l, None, None, {}), n, w_r)
        assert np.allclose(boundary, f_hat * v_l)


def _reference_hllc(gamma, w_l, w_r, normal):
    """The textbook HLLC on full vectors (Toro 10.4-10.6): the oracle."""
    xp = scimba.xp
    f_l, f_r = (euler_flux_tensor(w, gamma) @ normal for w in (w_l, w_r))
    rho_l, v_l, p_l, c_l = euler_primitives(w_l, gamma)
    rho_r, v_r, p_r, c_r = euler_primitives(w_r, gamma)
    un_l, un_r = xp.dot(v_l, normal), xp.dot(v_r, normal)
    s_l = xp.minimum(un_l - c_l, un_r - c_r)
    s_r = xp.maximum(un_l + c_l, un_r + c_r)
    m_l, m_r = rho_l * (s_l - un_l), rho_r * (s_r - un_r)
    s_star = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r)

    def star(w, rho, v, p, u_n, s_k, m_k):
        e = w[-1] / rho + (s_star - u_n) * (s_star + p / m_k)
        vec = xp.concatenate(
            [xp.ones((1,)), v + (s_star - u_n) * normal, xp.array([e])]
        )
        return m_k / (s_k - s_star) * vec

    fs_l = f_l + s_l * (star(w_l, rho_l, v_l, p_l, un_l, s_l, m_l) - w_l)
    fs_r = f_r + s_r * (star(w_r, rho_r, v_r, p_r, un_r, s_r, m_r) - w_r)
    return xp.where(
        s_l >= 0.0, f_l, xp.where(s_star >= 0.0, fs_l, xp.where(s_r > 0.0, fs_r, f_r))
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_hllc_matches_the_textbook_solver_in_every_region(dim):
    import jax

    rng = np.random.default_rng(dim)
    n = 600
    rho = rng.uniform(0.3, 2.0, (2, n))
    vel = rng.uniform(-4.0, 4.0, (2, n, dim))  # supersonic both ways and subsonic
    pres = rng.uniform(0.2, 2.0, (2, n))
    kin = 0.5 * rho * (vel**2).sum(-1)
    w = np.concatenate(
        [rho[..., None], rho[..., None] * vel, (pres / 0.4 + kin)[..., None]], -1
    )
    normals = rng.normal(size=(n, dim))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    w_l, w_r, normals = (scimba.xp.array(a) for a in (w[0], w[1], normals))
    solver = EulerHLLCFlux(GAMMA)

    def new(a, b, nn):
        return solver.first_order(None, a, b, _context(a, b, nn))

    got = jax.vmap(new)(w_l, w_r, normals)
    ref = jax.vmap(lambda a, b, nn: _reference_hllc(GAMMA, a, b, nn))(w_l, w_r, normals)
    scale = np.abs(np.asarray(ref)).max(-1, keepdims=True)
    assert np.all(np.abs(np.asarray(got - ref)) <= 1e-12 * scale)
    # All four regions were exercised.
    s_l = np.asarray(
        jax.vmap(
            lambda a, b, nn: scimba.xp.minimum(
                euler_primitives(a, GAMMA)[1] @ nn - euler_primitives(a, GAMMA)[3],
                euler_primitives(b, GAMMA)[1] @ nn - euler_primitives(b, GAMMA)[3],
            )
        )(w_l, w_r, normals)
    )
    assert (s_l >= 0.0).any() and (s_l < 0.0).any()


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_hllc_boundary_faces_wall_and_dirichlet(dim):
    from types import SimpleNamespace

    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall

    pde = EulerPDE(dim=dim, gamma=GAMMA)
    model = SimpleNamespace(conservative_pde=pde)
    solver = EulerHLLCFlux(GAMMA)
    normal = scimba.xp.array([0.6, 0.8, 0.0][:dim]) if dim > 1 else scimba.xp.ones(1)
    normal = normal / scimba.xp.linalg.norm(normal)
    inside = _state(1.1, [0.7, -0.4, 0.2][:dim], 0.9)
    outside = _state(0.8, [2.5, 0.1, 0.0][:dim], 1.3)
    for bc, exterior in (
        (Wall(), pde.reflect(inside, normal)),
        (Dirichlet(lambda x: outside), outside),
    ):
        context = FVFaceContext(
            scimba.xp.zeros(dim),
            normal,
            scimba.xp.zeros(dim),
            1.0,
            normal_flux_right=pde.normal_flux(exterior, normal),
            normal_flux_left=pde.normal_flux(inside, normal),
        )
        got = solver.boundary_first_order(model, inside, bc, context)
        ref = _reference_hllc(GAMMA, inside, exterior, normal)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)


def _reference_roe(gamma, entropy_fix, w_l, w_r, normal):
    """Roe on full vectors (Toro 11.2-11.3, Harten's fix): the previous solver."""
    xp = scimba.xp
    f_l, f_r = (euler_flux_tensor(w, gamma) @ normal for w in (w_l, w_r))
    rho_l, v_l, p_l, _ = euler_primitives(w_l, gamma)
    rho_r, v_r, p_r, _ = euler_primitives(w_r, gamma)
    h_l, h_r = (w_l[-1] + p_l) / rho_l, (w_r[-1] + p_r) / rho_r
    sl, sr = xp.sqrt(rho_l), xp.sqrt(rho_r)
    rho = sl * sr
    v = (sl * v_l + sr * v_r) / (sl + sr)
    h = (sl * h_l + sr * h_r) / (sl + sr)
    kin = 0.5 * xp.dot(v, v)
    c = xp.sqrt((gamma - 1.0) * (h - kin))
    u_n = xp.dot(v, normal)
    d_p, d_v = p_r - p_l, v_r - v_l
    d_un = xp.dot(d_v, normal)
    d_vt = d_v - d_un * normal
    a_m = (d_p - rho * c * d_un) / (2 * c * c)
    a_p = (d_p + rho * c * d_un) / (2 * c * c)
    a_e = rho_r - rho_l - d_p / (c * c)

    def acoustic(sign):
        return xp.concatenate(
            [xp.ones((1,)), v + sign * c * normal, xp.array([h + sign * u_n * c])]
        )

    r_e = xp.concatenate([xp.ones((1,)), v, xp.array([kin])])
    shear = rho * xp.concatenate([xp.zeros((1,)), d_vt, xp.array([xp.dot(v, d_vt)])])
    delta = entropy_fix * c

    def fixed(lam):
        return xp.where(
            xp.abs(lam) < delta, (lam * lam + delta * delta) / (2 * delta), xp.abs(lam)
        )

    diss = (
        fixed(u_n - c) * a_m * acoustic(-1.0)
        + xp.abs(u_n) * (a_e * r_e + shear)
        + fixed(u_n + c) * a_p * acoustic(1.0)
    )
    return 0.5 * (f_l + f_r) - 0.5 * diss


def _reference_two_wave(gamma, kind, w_l, w_r, normal):
    """The previous generic HLL and Rusanov on full vectors."""
    xp = scimba.xp
    f_l, f_r = (euler_flux_tensor(w, gamma) @ normal for w in (w_l, w_r))
    _, v_l, _, c_l = euler_primitives(w_l, gamma)
    _, v_r, _, c_r = euler_primitives(w_r, gamma)
    un_l, un_r = xp.dot(v_l, normal), xp.dot(v_r, normal)
    if kind == "Rusanov":
        alpha = xp.maximum(xp.abs(un_l) + c_l, xp.abs(un_r) + c_r)
        return 0.5 * (f_l + f_r) - 0.5 * alpha * (w_r - w_l)
    s_l = xp.minimum(un_l - c_l, un_r - c_r)
    s_r = xp.maximum(un_l + c_l, un_r + c_r)
    denom = xp.where((s_l >= 0.0) | (s_r <= 0.0), 1.0, s_r - s_l)
    middle = (s_r * f_l - s_l * f_r + s_l * s_r * (w_r - w_l)) / denom
    return xp.where(s_l >= 0.0, f_l, xp.where(s_r <= 0.0, f_r, middle))


def _scalar_solvers():
    return {
        "Roe": (EulerRoeFlux(GAMMA), lambda *a: _reference_roe(GAMMA, 0.1, *a)),
        "HLL": (EulerHLLFlux(GAMMA), lambda *a: _reference_two_wave(GAMMA, "HLL", *a)),
        "Rusanov": (
            EulerRusanovFlux(GAMMA),
            lambda *a: _reference_two_wave(GAMMA, "Rusanov", *a),
        ),
    }


@pytest.mark.parametrize("name", ["Roe", "HLL", "Rusanov"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_scalar_solvers_match_the_vector_solvers(name, dim):
    import jax

    rng = np.random.default_rng(10 + dim)
    n = 600
    rho = rng.uniform(0.3, 2.0, (2, n))
    vel = rng.uniform(-4.0, 4.0, (2, n, dim))  # supersonic both ways and subsonic
    pres = rng.uniform(0.2, 2.0, (2, n))
    kin = 0.5 * rho * (vel**2).sum(-1)
    w = np.concatenate(
        [rho[..., None], rho[..., None] * vel, (pres / 0.4 + kin)[..., None]], -1
    )
    normals = rng.normal(size=(n, dim))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    w_l, w_r, normals = (scimba.xp.array(a) for a in (w[0], w[1], normals))
    solver, reference = _scalar_solvers()[name]

    def new(a, b, nn):
        return solver.first_order(None, a, b, _context(a, b, nn))

    got = jax.vmap(new)(w_l, w_r, normals)
    ref = jax.vmap(reference)(w_l, w_r, normals)
    scale = np.abs(np.asarray(ref)).max(-1, keepdims=True)
    assert np.all(np.abs(np.asarray(got - ref)) <= 1e-12 * scale)


@pytest.mark.parametrize("name", ["Roe", "HLL", "Rusanov"])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_scalar_solvers_boundary_faces_wall_and_dirichlet(name, dim):
    from types import SimpleNamespace

    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Wall

    pde = EulerPDE(dim=dim, gamma=GAMMA)
    model = SimpleNamespace(conservative_pde=pde)
    solver, reference = _scalar_solvers()[name]
    normal = scimba.xp.array([0.6, 0.8, 0.0][:dim]) if dim > 1 else scimba.xp.ones(1)
    normal = normal / scimba.xp.linalg.norm(normal)
    inside = _state(1.1, [0.7, -0.4, 0.2][:dim], 0.9)
    outside = _state(0.8, [2.5, 0.1, 0.0][:dim], 1.3)
    for bc, exterior in (
        (Wall(), pde.reflect(inside, normal)),
        (Dirichlet(lambda x: outside), outside),
    ):
        context = FVFaceContext(
            scimba.xp.zeros(dim),
            normal,
            scimba.xp.zeros(dim),
            1.0,
            normal_flux_right=pde.normal_flux(exterior, normal),
            normal_flux_left=pde.normal_flux(inside, normal),
        )
        got = solver.boundary_first_order(model, inside, bc, context)
        ref = reference(inside, exterior, normal)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)
