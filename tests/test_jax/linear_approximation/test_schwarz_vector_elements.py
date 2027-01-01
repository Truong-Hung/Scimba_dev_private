"""Local Neumann / Robin problems on vector elements (RT, Nedelec).

The Neumann problems of a partition sum to the operator; the Robin mass
pairs the normal trace (H(div)) or the tangential one (H(curl)) with the
cells' orientation signs. The measured behaviour of ORAS and GenEO on these
spaces is in ``solvers/schwarz/NOTES.md``.
"""

import jax
import numpy as np
import pytest
from test_jax.linear_approximation.test_multigrid_vector_element import (
    _source,
    _vector_space,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import _face_neighbours
from scimba_jax.linear_approximation.solvers.schwarz import (
    PatchSet,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
    _face_mass,
    local_problems,
)
from scimba_jax.linear_approximation.solvers.schwarz.patches import constrained_dofs
from scimba_jax.linear_approximation.transfer.hierarchy import (
    assemble_level_operator,
    level_from_scheme,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.hcurl_weak_form import (
    HcurlWeakForm,
)
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import (
    HdivWeakForm,
)

jax.config.update("jax_enable_x64", True)


def _zero(x):
    return scimba.xp.zeros(2)


def _scheme(family, n=8):
    form = (
        HdivWeakForm(dim=2, f=_source, gamma=10.0)
        if family == "rt"
        else HcurlWeakForm(dim=2, f=_source)
    )
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    return EllipticFEscheme(model, _vector_space(n, family))


@pytest.mark.parametrize("family", ["rt", "nedelec"])
def test_vector_element_neumann_problems_sum_to_the_operator(family):
    """2 x 2 subdomains without overlap: the free rows of ``A`` (measured 0)."""
    scheme = _scheme(family)
    operator = np.asarray(assemble_level_operator(level_from_scheme(scheme)))
    rule = Subdomains(parts=(2, 2), overlap=0)
    patchset = PatchSet(rule(scheme), operator.shape[0], cover=False)
    constrained = constrained_dofs(scheme)
    neumann = np.asarray(
        local_problems(
            scheme, rule.cells(scheme), patchset, 0.0, constrained=constrained
        )
    )
    total = np.zeros_like(operator)
    for i in range(patchset.n_patches):
        real = patchset.mask[i] > 0
        dofs = patchset.idx[i][real]
        total[np.ix_(dofs, dofs)] += neumann[i][np.ix_(real, real)]
    free = np.setdiff1d(np.arange(operator.shape[0]), constrained)
    np.testing.assert_allclose(
        total[np.ix_(free, free)],
        operator[np.ix_(free, free)],
        atol=1e-12 * np.abs(operator).max(),
    )


@pytest.mark.parametrize("family, trace", [("rt", "normal"), ("nedelec", "tangential")])
def test_the_robin_trace_of_the_lowest_order_element_is_its_face_dof(family, trace):
    """RT0 / Nedelec0: on a face, only that face's function has a normal /
    tangential trace, so each face mass has rank one; the other trace sees
    the functions of the two faces across."""
    scheme = _scheme(family)
    mesh = scheme.variables.mesh
    left, _ = _face_neighbours(mesh)
    faces = np.asarray(mesh.internal_faces_idx)[:6]
    coupling = np.eye(1)
    own = np.asarray(_face_mass(scheme, faces, left[:6], "left", coupling, trace))
    other = "tangential" if trace == "normal" else "normal"
    cross = np.asarray(_face_mass(scheme, faces, left[:6], "left", coupling, other))
    scale = np.abs(own).max()
    for m in own:
        values = np.linalg.eigvalsh(m)
        assert np.sum(values > 1e-10 * scale) == 1
    assert all(np.linalg.matrix_rank(m, tol=1e-10 * scale) == 2 for m in cross)


@pytest.mark.parametrize("family, trace", [("rt", "normal"), ("nedelec", "tangential")])
def test_oras_on_vector_elements_converges(family, trace):
    """Robin local problems on RT / Nedelec, ``p`` of the order of the outer
    cell's share: as fast as RAS, whose closure-rule extraction already holds
    that share. Measured (2 x 2, overlap 1, FGMRES(30)): RT RAS 3, ORAS
    p = 160: 3; Nedelec RAS 11, ORAS p = 16: 13 (BiCGStab breaks down on
    the Nedelec ORAS)."""
    boxes = Subdomains(parts=(2, 2), overlap=1)
    p = 160.0 if family == "rt" else 16.0
    frozen = Schwarz(boxes, combine="restricted", transmission=p, trace=trace).freeze(
        _scheme(family)
    )
    solver = LinearKrylov(
        tol=1e-8, cg_solver="fgmres:30", preconditioner=frozen, max_iter_linear=100
    )
    _, report = EllipticFEscheme.solve(
        _scheme(family), solver=solver, return_report=True
    )
    assert bool(report.converged)
    assert int(report.n_linear) <= 20


@pytest.mark.parametrize("combine", ["restricted", "multiplicative"])
@pytest.mark.parametrize("transmission", [None, 16.0])
def test_a_chunked_setup_stores_the_same_factors(combine, transmission):
    """``chunk`` bounds the set-up's peak, not its result: the factors of a
    set-up one patch at a time are those of one made with all the patches."""
    boxes = Subdomains(parts=(2, 2), overlap=1)
    states = [
        Schwarz(
            boxes,
            combine=combine,
            transmission=transmission,
            trace="tangential" if transmission else None,
            chunk=chunk,
        )
        .freeze(_scheme("nedelec"))
        .state
        for chunk in (1, 1000)
    ]
    for one, many in zip(
        scimba.tree_util.tree_leaves(states[0].data),
        scimba.tree_util.tree_leaves(states[1].data),
    ):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(many))
