"""torch, compiled mode: the FEM / DG time loops compile their step (see
notes/dual_backend_plan.md, "FEM and DG time steps compiled on torch").

Every case forces the loop body to compile from its third step (no
rent-or-buy) and compares the final state with eager torch. Explicit DG and
FEM steps, and an implicit FEM step with its Krylov loop, compile as one graph
(checked under ``SCIMBA_TORCH_STRICT_JIT``, which raises at any stop); the
implicit DG step (a Newton loop assembling the operator) compiles in pieces.
"""

import types
import warnings

import numpy as np
import pytest

import scimba

pytestmark = pytest.mark.skipif(
    scimba.get_backend() != "torch", reason="torch.compile only"
)

from scimba_jax.linear_approximation.basis.analytic_bases import (  # noqa: E402
    local_lagrange_basis,
)
from scimba_jax.linear_approximation.basis.general_bases import (  # noqa: E402
    AnalyticBasis,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux  # noqa: E402
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (  # noqa: E402
    ExplicitTimeDiscreteDGscheme,
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (  # noqa: E402
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh  # noqa: E402
from scimba_jax.linear_approximation.quad.gauss_quad import (  # noqa: E402
    UnitSquareTensorized,
)
from scimba_jax.linear_approximation.solvers.newton import (  # noqa: E402
    LinearKrylov,
    NewtonKrylov,
)
from scimba_jax.linear_approximation.variables.variables_dg import (  # noqa: E402
    VariablesDG,
)
from scimba_jax.linear_approximation.variables.variables_fe import (  # noqa: E402
    VariablesFE,
)
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping  # noqa: E402
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (  # noqa: E402
    LaplacianWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import (  # noqa: E402
    build_implicit_euler_tableau,
    build_rk4_tableau,
)

N_STEPS = 6


@pytest.fixture
def compiled(monkeypatch):
    """Mode "on", every loop body compiled from its third iteration."""
    import torch._dynamo

    from scimba._backends import _torch

    monkeypatch.setattr(_torch, "LOOP_COMPILE_SECONDS", 0.0)
    monkeypatch.setattr(_torch, "LOOP_COMPILE_STEPS", 0)
    monkeypatch.setattr(_torch, "_loop_stats", {})
    monkeypatch.setattr(_torch, "_loop_compile_cost", {})
    monkeypatch.setattr(_torch, "_loop_failed", set())
    monkeypatch.setattr(_torch, "_loop_breaks", set())
    # compiled in pieces: no timing against eager (tiny bodies)
    monkeypatch.setattr(_torch, "_TIMED_CALLS", 10**9)
    monkeypatch.setattr(_torch, "_loop_entries", {})
    torch._dynamo.reset()
    previous = scimba.get_torch_compile()
    scimba.set_torch_compile("on")
    yield _torch
    scimba.set_torch_compile(previous)
    torch._dynamo.reset()


def _mesh(n_cells, quad_order):
    return Mesh(
        dim=1,
        n_cells=[n_cells],
        ref_quad=UnitSquareTensorized(dim=1, order=quad_order),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )


def _basis(mesh, order):
    return AnalyticBasis(
        nb_basis=order + 1,
        out_dim=1,
        mesh=mesh,
        local_basis=lambda y, i, m, k=order: local_lagrange_basis(
            y, i, m, order=k, out_dim=1
        ),
        basis_type="scalar",
    )


def _source(x):
    return 1.0 + 0.0 * x[0]


def _form():
    return LaplacianWeakForm(dim=1, f=_source)


def _zero(x):
    return scimba.xp.zeros(1)


def _u0(x):
    return scimba.xp.sin(scimba.xp.pi * x)


def _dg_space(n_cells=5, order=1):
    return VariablesDG(basis=_basis(_mesh(n_cells, order + 2), order), nb_variables=1)


def _fe_space(n_cells=6, order=1):
    return VariablesFE(basis=_basis(_mesh(n_cells, order + 2), order), nb_variables=1)


def _explicit_dg():
    return ExplicitTimeDiscreteDGscheme(
        _form(),
        _dg_space(),
        SIPGFlux(sigma=6.0, h=None),
        build_rk4_tableau(),
        1e-4,
        dirichlet=_zero,
    )


def _implicit_dg():
    return TimeDiscreteDGscheme(
        _form(),
        _dg_space(),
        SIPGFlux(sigma=6.0, h=None),
        build_implicit_euler_tableau(),
        1e-3,
        dirichlet=_zero,
        solver=NewtonKrylov(tol=1e-12),
    )


def _explicit_fe():
    return TimeDiscreteFEscheme(
        _form(),
        _fe_space(),
        build_rk4_tableau(),
        1e-4,
        dirichlet=_zero,
        mass_lumping=True,
    )


def _implicit_fe():
    return TimeDiscreteFEscheme(
        _form(),
        _fe_space(),
        build_implicit_euler_tableau(),
        1e-3,
        dirichlet=_zero,
        solver=LinearKrylov(tol=1e-12),
    )


def _final(build, scheme=None):
    scheme = build() if scheme is None else scheme
    final, _ = scheme.solve(
        scheme.initialize(_u0), 0.0, N_STEPS, keep_history=False, no_tqdm=True
    )
    return scimba.to_numpy(final)


def _eager(build):
    scimba.set_torch_compile("off")
    try:
        return _final(build)
    finally:
        scimba.set_torch_compile("on")


def _steps(keys):
    """The keys of the time loop's body (its inner loops compile too).

    A body key starts with its code; a compiled entry's key, with a body key.
    """
    codes = [(k[0] if isinstance(k[0], types.CodeType) else k[0][0], k) for k in keys]
    return [k for code, k in codes if code.co_name == "_scan_body"]


@pytest.mark.parametrize("build", [_explicit_dg, _explicit_fe, _implicit_fe])
def test_step_compiles_whole_and_matches_eager(compiled, monkeypatch, build):
    """One graph, no stop (strict), the same state as eager to rounding."""
    monkeypatch.setenv("SCIMBA_TORCH_STRICT_JIT", "1")
    scheme = build()
    out = _final(build, scheme)
    np.testing.assert_allclose(out, _eager(build), rtol=0, atol=1e-12)
    assert len(_steps(compiled._loop_entries)) == 1
    assert not _steps(compiled._loop_breaks)
    # a second solve: the same program
    np.testing.assert_allclose(_final(build, scheme), out, rtol=0, atol=1e-14)
    assert len(_steps(compiled._loop_entries)) == 1


def test_newton_step_compiles_in_pieces_and_matches_eager(compiled):
    """A Newton loop assembling its operator: graphs around a Python loop."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _final(_implicit_dg)
    assert not [w for w in caught if "runs eagerly" in str(w.message)]
    np.testing.assert_allclose(out, _eager(_implicit_dg), rtol=0, atol=1e-12)
    assert len(_steps(compiled._loop_breaks)) == 1
    assert not _steps(compiled._loop_failed)
