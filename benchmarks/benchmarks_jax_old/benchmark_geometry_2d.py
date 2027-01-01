r"""Le coût de la GÉOMÉTRIE dans un assemblage DG 2-D, et ce que ``storage`` enlève.

Les quatre modes de stockage, sur trois familles de maillage.

**Les quatre modes.** ``storage=False`` recalcule tout dans chaque appel tracé ;
``"faces"`` pré-calcule la quadrature de face (poids, points, normales — ce que
lisent les flux DG) ; ``"volumes"`` pré-calcule le modèle du premier ordre de
``F`` aux points de quadrature de volume (``centre``, ``J``), c'est-à-dire ce
que ``local_inverse_expansion`` re-dérive à chaque évaluation de base ;
``"all"`` les deux.

**Les trois familles.** Le maillage **droit** (cartésien, mapping identité) a
des chemins rapides analytiques et n'emprunte même pas l'expansion de ``F^-1``
(mesuré : 0 appel tracé, contre 6 sur une maille courbe) — il est là comme
témoin, pas comme cas d'usage. Le **courbe** (patch Q2 bombé) et le **non
structuré** sont les cas où la géométrie coûte.

**Ce que les colonnes disent.**

- ``setup`` : ce qu'on paie une fois à la construction. ⚠ Il ne dépend
  pratiquement pas de la taille : c'est la compilation du pré-calcul, réutilisée
  d'un maillage de mêmes formes au suivant (donc ~0 dès le 2ᵉ patch).
- ``compil.`` : le premier appel du JVP, trace et compilation comprises.
- ``jaxpr`` : la taille du graphe, avant XLA — la mesure la moins bruitée.
- ``JVP en boucle`` : le régime permanent, mesuré DANS un ``scan`` de
  ``N_KRYLOV`` produits, donc sans le dispatch Python qu'un appel isolé paie
  (il vaut 0,3 à 0,4 ms ici, soit plus que le calcul lui-même aux petites
  tailles).

Lancer :  python benchmarks/benchmark_geometry_2d.py
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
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

DIM = 2
ORDER = 1
#: ``n_cells`` par direction. En DG Q1 2-D chaque maille porte 4 ddl, donc
#: 50 / 100 / 160 donnent ~10 000, ~40 000 et ~102 000 degrés de liberté.
SIZES = (50, 100, 160)
MODES = (False, "faces", "volumes", "all")
N_KRYLOV = 20


def _quad():
    return UnitSquareTensorized(dim=DIM, order=2 * ORDER + 2)


def _straight(n_cells, storage):
    """Cartésien, mapping identité : le témoin."""
    return Mesh(
        dim=DIM,
        n_cells=(n_cells,) * DIM,
        ref_quad=_quad(),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        storage=storage,
    )


def _curved(n_cells, storage):
    """Un patch Q2 dont deux bords sont bombés : géométrie non affine."""
    pts = np.array(
        [
            [0, 0],
            [0.5, -0.1],
            [1, 0],
            [0, 0.5],
            [0.5, 0.5],
            [1, 0.5],
            [0, 1],
            [0.5, 1.15],
            [1, 1],
        ],
        dtype=float,
    )
    macro = MacroMesh.from_lagrange(
        pts, np.array([[0, 3, 6, 1, 4, 7, 2, 5, 8]]), order=2
    )
    return BlockStructuredMesh(macro, n_cells, _quad(), storage=storage).meshes[0]


def _unstructured(n_cells, storage):
    """Une grille de quadrangles aux nœuds bruités : plus aucune structure."""
    rng = np.random.default_rng(0)
    side = n_cells + 1
    xs, ys = np.meshgrid(
        np.linspace(0, 1, side), np.linspace(0, 1, side), indexing="ij"
    )
    nodes = np.stack([xs.ravel(), ys.ravel()], axis=-1)
    interior = (
        (nodes[:, 0] > 1e-9)
        & (nodes[:, 0] < 1 - 1e-9)
        & (nodes[:, 1] > 1e-9)
        & (nodes[:, 1] < 1 - 1e-9)
    )
    nodes[interior] += rng.uniform(-0.25, 0.25, size=(interior.sum(), 2)) / n_cells
    cells = np.array(
        [
            [i * side + j, (i + 1) * side + j, i * side + j + 1, (i + 1) * side + j + 1]
            for i in range(n_cells)
            for j in range(n_cells)
        ]
    )
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=_quad(), order=1, storage=storage
    )


FAMILIES = (("droite", _straight), ("courbe", _curved), ("non struct.", _unstructured))


def build(mesh):
    """The DG Laplacian on a given mesh."""
    basis = lagrange_basis(mesh, ORDER)
    pde = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=DIM, f=lambda x: jnp.ones(1)),
        dirichlet=lambda x: jnp.zeros(1),
    )
    return EllipticDGscheme(
        pde,
        VariablesDG(basis=basis, nb_variables=1),
        SIPGFlux(sigma=ORDER * (ORDER + 1) * 4.0),
    )


def timed(fn, *args, rep=5):
    """Milliseconds per call, once compiled."""
    jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(rep):
        jax.block_until_ready(fn(*args))
    return (time.perf_counter() - t0) / rep * 1e3


def compile_ms(fn, *args):
    """Milliseconds of the FIRST call (trace + compile + run)."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return (time.perf_counter() - t0) * 1e3


def eqns(fn, *args):
    """Jaxpr equations, sub-jaxprs included -- the graph size before XLA."""
    jaxpr = jax.make_jaxpr(fn)(*args).jaxpr

    def count(j):
        n = len(j.eqns)
        for eq in j.eqns:
            for value in eq.params.values():
                inner = getattr(value, "jaxpr", None)
                if inner is not None:
                    n += count(getattr(inner, "jaxpr", inner))
        return n

    return count(jaxpr)


def main():
    """Every mode, on every family, at every size."""
    print(f"DG Q{ORDER} 2-D, Laplacien SIPG, chaîne de {N_KRYLOV} JVP\n")
    print(
        f"{'famille':>12} {'n_cells':>8} {'stockage':>9} {'ddl':>6} {'setup':>8} "
        f"{'compil.':>9} {'jaxpr':>7} {'JVP en boucle':>14}"
    )
    for name, make_mesh in FAMILIES:
        for n in SIZES:
            for mode in MODES:
                t0 = time.perf_counter()
                mesh = make_mesh(n, mode)
                setup = (time.perf_counter() - t0) * 1e3

                scheme = build(mesh)
                d = scheme._initial_dofs()
                v = jnp.ones(d.size)
                jvp = jax.jit(EllipticDGscheme._jacobian_vector_product)

                def krylov(sp, dd, vv, _jvp=jvp):
                    def one(carry, _):
                        return _jvp(sp, dd, carry).reshape(-1), None

                    out, _ = jax.lax.scan(one, vv, None, length=N_KRYLOV)
                    return out

                comp = compile_ms(jvp, scheme, d, v)
                n_eq = eqns(EllipticDGscheme._jacobian_vector_product, scheme, d, v)
                loop = timed(jax.jit(krylov), scheme, d, v, rep=3) / N_KRYLOV

                print(
                    f"{name:>12} {n:>8} {str(mode):>9} {d.size:>6} {setup:>7.0f}m "
                    f"{comp:>8.0f}m {n_eq:>7} {loop:>13.2f}m"
                )
        print()


if __name__ == "__main__":
    main()
