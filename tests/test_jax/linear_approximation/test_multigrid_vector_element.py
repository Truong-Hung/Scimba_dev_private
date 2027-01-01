"""Le multigrille des espaces VECTORIELS : RT et Nédélec.

Le fil : quatre choses doivent être vraies ensemble pour qu'un cycle H(div)
converge, et chacune, seule, est indispensable. Les trois premières ont été
trouvées en mesurant, pas en lisant, et deux d'entre elles échouaient
SILENCIEUSEMENT -- d'où ce fichier.

1. Le transfert doit respecter les moments de face (``VectorElementTransfer``).
2. Le lisseur doit rester sous ``omega < 2 / lambda_max(D^-1 A)``, qui ne vaut
   pas ``2/3`` hors d'un Laplacien.
3. L'opérateur grossier doit être celui de GALERKIN : la rediscrétisation ne
   commute pas avec le transfert pour un espace vectoriel.
4. Le lisseur doit être un HIPTMAIR : une relaxation ponctuelle ne voit pas le
   noyau de la divergence.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_space,
    local_nedelec_basis,
    local_rt_basis,
    nedelec_dof_layout,
    rt_dof_layout,
)
from scimba_jax.linear_approximation.basis.derham import discrete_gradient
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
    HiptmairSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
    transfer_between,
)
from scimba_jax.linear_approximation.transfer.vector_element import (
    NestedVectorElementTransfer,
    VectorElementTransfer,
)
from scimba_jax.linear_approximation.variables.variables_vector_element import (
    VariablesVectorElement,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.hdiv_weak_form import HdivWeakForm
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

DIM = 2


def _vector_space(n_cells, family, order=0):
    layout = (rt_dof_layout if family == "rt" else nedelec_dof_layout)(order)
    local = local_rt_basis if family == "rt" else local_nedelec_basis
    mesh = cartesian_mesh(n_cells=(n_cells, n_cells), quad_order=2 * order + 4)
    basis = AnalyticBasis(
        nb_basis=layout.nb_local_dofs(DIM),
        out_dim=DIM,
        mesh=mesh,
        local_basis=lambda y, i, m: local(y, i, m, order=order, out_dim=DIM),
        basis_type="field",
        dof_layout=layout,
    )
    return VariablesVectorElement(basis=basis, nb_variables=DIM)


def _potential(mesh):
    """Le Q1 scalaire du même maillage : le potentiel des deux complexes 2-D."""
    return lagrange_space(mesh, 1, by_logical=False)


def _source(x):
    return scimba.xp.stack(
        [
            scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.cos(scimba.xp.pi * x[1]),
            scimba.xp.cos(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1]),
        ]
    )


def _hdiv_scheme(counts):
    n = int(np.atleast_1d(counts)[0])
    model = AbstractPhysicalWeakModel.from_weak_form(
        HdivWeakForm(dim=DIM, f=_source), dirichlet=lambda x: scimba.xp.zeros(DIM)
    )
    return EllipticFEscheme(model, _vector_space(n, "rt"))


class _HdivAndLaplace(AbstractWeakForm):
    """H(div) on RT and a Laplacian on Q1, coupled by ``(p, div v) + (div e, q)``."""

    def __init__(self):
        super().__init__(dim=DIM)

    def bilinear_form(self, u, v):
        e, p = u
        v_e, q = v
        first = e.dot(v_e) + e.divergence("x") * v_e.divergence("x")
        second = p.gradient("x").dot(q.gradient("x")) + p * q
        coupling = 0.5 * p * v_e.divergence("x"), 0.5 * e.divergence("x") * q
        return ParamVecFunction.cat([first + coupling[0], second + coupling[1]])

    def linear_form(self, v):
        v_e, q = v
        return ParamVecFunction.cat([0.0 * v_e.divergence("x"), 0.0 * q])


def _two_space_scheme(counts):
    """RT and Q1 on one mesh: a multi-space scheme with a vector element."""
    vector = _vector_space(int(np.atleast_1d(counts)[0]), "rt")
    model = AbstractPhysicalWeakModel(dim=DIM)
    model.add_weak_form("main", _HdivAndLaplace())
    model.add_boundary_condition(
        "0/boundary", Dirichlet(lambda x: scimba.xp.zeros(DIM))
    )
    model.add_boundary_condition("1/boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    return EllipticFEscheme(model, [vector, _potential(vector.mesh)])


def _cycle_rate(mg, n_dofs, n_cycles=6):
    """Le facteur par cycle sur l'erreur, avec ``b = 0`` -- l'itéré EST l'erreur."""
    start = scimba.xp.asarray(np.random.default_rng(0).normal(size=n_dofs))
    current = start
    # ⚠ The cycle is jitted: it is a few dozen eager JAX ops spread over the
    # levels, so its cost is DISPATCH and not arithmetic -- unchanged when the
    # mesh shrinks. Tracing it into one executable pays a single compilation and
    # then near-free executions, for a bit-identical rate.
    zero = scimba.xp.zeros(n_dofs)
    cycle = scimba.jit(lambda u: mg.cycle(u, zero))
    for _ in range(n_cycles):
        current = cycle(current)
    ratio = float(scimba.xp.linalg.norm(current)) / float(scimba.xp.linalg.norm(start))
    return ratio ** (1.0 / n_cycles)


# ── 1. Le transfert ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("family", ["rt", "nedelec"])
def test_restricting_a_prolonged_field_returns_it(family):
    coarse, fine = _vector_space(2, family), _vector_space(4, family)
    transfer = VectorElementTransfer(coarse, fine)
    dofs = scimba.xp.asarray(np.random.default_rng(1).normal(size=coarse.dofsl.shape))
    back = transfer.restrict_primal(transfer.prolong(dofs))
    assert float(scimba.xp.abs(back - dofs).max() / scimba.xp.abs(dofs).max()) < 1e-12


def test_the_dispatcher_picks_the_vector_transfer():
    """On the rule "the basis declares a ``dof_layout``", not on a name.

    On a Cartesian grid the per-cell fit on the arithmetic child table (since
    2026-10-12): the same matrix as the dense ``VectorElementTransfer`` to
    3e-15, and a 32x32 three-level hierarchy built in 1.5 s instead of 10 s.
    """
    transfer = transfer_between(_hdiv_scheme(2), _hdiv_scheme(4))
    assert isinstance(transfer, NestedVectorElementTransfer)


# ── 2. Le gradient discret ───────────────────────────────────────────────────


def test_the_discrete_gradient_refuses_a_nodal_target():
    space = _vector_space(2, "rt")
    with pytest.raises(ValueError, match="needs a vector element"):
        discrete_gradient(_potential(space.mesh), _potential(space.mesh))


# ── 3 et 4. Le cycle, et les deux choses sans lesquelles il ne converge pas ──
#
# Only two distinct hierarchies exist below (n=(8, 8), n_levels in {2, 3}), and
# nothing downstream mutates one -- `MG` builds its own state from a hierarchy
# it is only ever read from -- so a single module-scoped fixture replaces the
# repeated fresh builds the tests used to trigger between them.


@pytest.fixture(scope="module")
def hierarchies():
    """Galerkin on every coarse level, the builders' default for RT blocks."""
    return {n: build_hierarchy_structured(_hdiv_scheme, (8, 8), n) for n in (2, 3)}


@pytest.fixture(scope="module")
def two_space_hierarchies():
    """The same with a Q1 space beside the RT one (a multi-space scheme)."""
    return {
        n: build_hierarchy_structured(
            _two_space_scheme, (4, 4), n, coarse_blocks="galerkin"
        )
        for n in (2, 3)
    }


@pytest.fixture(scope="module")
def rediscretised():
    """The coarse level rediscretised rather than projected (see its test)."""
    return build_hierarchy_structured(
        _hdiv_scheme, (8, 8), 2, coarse_blocks="rediscretised"
    )


def _dense_galerkin(hierarchy, k):
    """``P^T ... A_h ... P`` of level ``k`` against the FINEST, materialised.

    The oracle: transfers composed all the way to the finest level and back,
    which is what "Galerkin" means with more than two levels -- taken against
    the immediate neighbour it would be a different operator.
    """

    def operator(v):
        for level in range(k, hierarchy.n_levels - 1):
            v = hierarchy.prolong_flat(level, v)
        v = hierarchy.finest.matvec(v)
        for level in reversed(range(k, hierarchy.n_levels - 1)):
            v = hierarchy.restrict_dual_flat(level, v)
        return v

    n = hierarchy.levels[k].n_dofs
    return scimba.vmap(operator)(scimba.xp.eye(n)).T


@pytest.mark.parametrize("n_levels", [2, 3])
def test_the_hdiv_cycle_contracts(n_levels, hierarchies):
    """Le résultat : un cycle H(div) qui contracte, à deux comme à trois niveaux.

    Mesuré, avec Hiptmair et un grossier de Galerkin : 0.32 à 8x8, 0.32 à
    16x16, 0.33 à 32x32, et 0.33 à trois niveaux -- plat en taille de maillage
    ET en nombre de niveaux, ce qui est la définition d'un multigrille.
    """
    hierarchy = hierarchies[n_levels]
    smoother = HiptmairSmoother(_potential, omega=0.25, omega_aux=1.0)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    assert _cycle_rate(mg, hierarchy.finest.n_dofs) < 0.6


@pytest.mark.parametrize("spaces", ["one", "two"])
@pytest.mark.parametrize("n_levels", [2, 3])
def test_the_galerkin_blocks_are_the_dense_galerkin_operator(
    n_levels, spaces, hierarchies, two_space_hierarchies
):
    """Levels coarsened by ``P^T A_h P`` on the BLOCKS: the same operator as
    the transfers composed against the finest level (1e-13 at every level,
    boundary rows included), and no ``n_k x n_k`` matrix anywhere.

    ⚠ The boundary rows are what makes it work: projected whole, with the
    fine identity rows inside, and NOT re-imposed on the coarse level. The
    same matrix with its constrained rows put back to identity amplifies at
    2.687 -- a coarse boundary face reaches the fine interior faces next to
    it (``P = 0.25``), and an identity row makes its coarse correction
    sixteen times too large. That is also why rediscretising breaks the
    vector cycle (the test below).
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        assemble_level_operator,
    )

    projected = (hierarchies if spaces == "one" else two_space_hierarchies)[n_levels]
    for k in range(n_levels - 1):
        level = projected.levels[k]
        assert level.blocks is not None
        reference = _dense_galerkin(projected, k)
        gap = float(
            scimba.xp.max(scimba.xp.abs(assemble_level_operator(level) - reference))
        )
        assert gap < 1e-10, (k, gap)


def test_a_point_smoother_alone_does_not_do_the_job(hierarchies):
    """Le Jacobi ponctuel contracte à peine, et se dégrade avec le maillage.

    ⚠ Ce test n'attrape pas un bug, il ENREGISTRE pourquoi Hiptmair existe : un
    lisseur ponctuel n'amortit pas le noyau de la divergence, sur lequel
    l'opérateur H(div) se réduit au terme de masse. Mesuré, ``omega`` déjà mis
    sous sa borne de stabilité : 0.88 à 8x8, 0.90 à 16x16, 0.92 à 32x32 --
    il monte vers 1 quand Hiptmair reste à 0.32.
    """
    hierarchy = hierarchies[2]
    point = MG(hierarchy, DampedJacobiSmoother(omega=0.25), nu_pre=2, nu_post=2)
    hiptmair = MG(
        hierarchy,
        HiptmairSmoother(_potential, omega=0.25, omega_aux=1.0),
        nu_pre=2,
        nu_post=2,
    )
    n_dofs = hierarchy.finest.n_dofs
    assert _cycle_rate(hiptmair, n_dofs) < 0.5 * _cycle_rate(point, n_dofs)


def test_a_smoother_probes_the_operator_it_will_sweep():
    """Le lisseur sonde le ``matvec`` qu'on lui donne, pas celui du schéma.

    ⚠ Sans cela, un niveau de Galerkin fait balayer ``P^T A_h P`` avec la
    diagonale de l'opérateur rediscrétisé : diagonale d'un opérateur, balayage
    d'un autre. Mesuré à trois niveaux, le cycle passait d'un facteur 31 à un
    facteur 2.8e+06 -- c'est-à-dire qu'y toucher sans corriger le sondage rend
    les choses bien pires que de ne rien faire.
    """
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )

    scheme = _hdiv_scheme(4)
    zeros = scheme._initial_dofs()
    jvp_fn = type(scheme)._make_jvp_base_fn()

    def doubled_operator(v):
        return 2.0 * jvp_fn(scheme, zeros, v.reshape(zeros.shape)).reshape(-1)

    from_scheme = coloured_jacobi(scheme).inverse
    doubled = coloured_jacobi(scheme, matvec=doubled_operator).inverse
    assert float(scimba.xp.abs(doubled * 2.0 - from_scheme).max()) < 1e-10
