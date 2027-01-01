"""Le conteneur block-structuré C⁰ : partager un ddl, et le partager au bon endroit.

⚠ Ce fichier tient le test que le multi-patch FEM n'avait PAS. Recoller des
patchs continus par Nitsche change l'espace, donc il n'existe aucune réponse
mono-maillage à comparer -- ``test_block_structured_scheme`` le dit, et le FEM
n'y a droit qu'à des taux de convergence. Partager les ddl ne change PAS
l'espace : la somme des contributions d'un ddl d'interface est exactement la
ligne qu'un maillage conforme unique aurait assemblée. Le test net revient donc,
et c'est lui qui trouve les bugs d'appariement, d'orientation et de scatter.

Le reste vérifie ce que la numérotation doit savoir faire et ce qu'elle doit
refuser : la transitivité (un coin de l'O-grid touche TROIS patchs, mesuré) et
les interfaces non conformes.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    lagrange_basis,
    lagrange_space,
)
from scimba_jax.linear_approximation.basis.dof_map import BlockStructuredNodalDofMap
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_ogrid_disk
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

N = 2
ORDER = 2
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)


def _source(x):
    return scimba.xp.array([2.0 + x[0]])


def _zero(x):
    return scimba.xp.zeros(1)


def _model():
    """Dirichlet au sud et au nord, naturel à l'est et à l'ouest.

    Le même choix que ``test_block_structured_scheme``, et pour la même raison :
    Dirichlet tout autour mettrait la donnée sur l'ouest du patch 0 et sur l'est
    du patch 1, donc deux modèles, donc deux groupes, et le test de groupement
    mesurerait les conditions aux limites au lieu du mécanisme. La référence
    mono-maillage porte ce même modèle, donc la comparaison reste exacte.
    """
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in ("south", "north"):
        model.add_boundary_condition(side, Dirichlet(_zero))
    return model


_MODEL = _model()


def _patch(mesh):
    return EllipticFEscheme(_MODEL, lagrange_space(mesh, ORDER))


def _node_positions(mesh, order):
    """Les nœuds Q_k d'un patch, dans l'ordre où sa numérotation les compte."""
    n_cells = tuple(int(x) for x in np.atleast_1d(mesh.n_cells))
    n_nodes = tuple(n * order + 1 for n in n_cells)
    midx = np.unravel_index(np.arange(int(np.prod(n_nodes))), n_nodes)
    ref = np.zeros((int(np.prod(n_nodes)), mesh.dim))
    for d in range(mesh.dim):
        ref[:, d] = midx[d] / (n_cells[d] * order)
    return np.asarray(mesh.mapping.local_mapping(scimba.xp.asarray(ref)))


def _global_positions(block, table, order):
    """La position de chaque nœud global, et l'écart entre ceux qu'on a fusionnés.

    Le seul contrôle géométrique du fichier, et il est un ORACLE, pas un
    appariement : la fusion s'est faite sur des indices, et on vérifie après coup
    que ce qui a été identifié coïncide. L'inverse -- apparier par proximité --
    est précisément ce que cette numérotation ne fait pas.
    """
    positions = [_node_positions(mesh, order) for mesh in block.meshes]
    coords = np.zeros((table.n_nodes_total, block.meshes[0].dim))
    seen = np.zeros(table.n_nodes_total, dtype=bool)
    worst = 0.0
    for patch, to_global in enumerate(table.patch_to_global):
        for local, glob in enumerate(to_global):
            if seen[glob]:
                worst = max(
                    worst, float(np.linalg.norm(coords[glob] - positions[patch][local]))
                )
            else:
                coords[glob], seen[glob] = positions[patch][local], True
    return coords, worst


@pytest.fixture(scope="module")
def two_patch_square():
    """Le carré unité en deux patchs droits, et en un seul maillage ``2N x N``.

    Les deux patchs sont affines et le maillage unique tient exactement leurs
    mailles, donc l'espace C⁰ sur les patchs EST le Q_k du maillage unique --
    c'est ce qui rend le test net possible.
    """
    single = Mesh(
        dim=2,
        n_cells=(2 * N, N),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return single, BlockStructuredMesh(macro, N, QUAD)


def _container(block):
    for patch in range(block.macro.n_cells):
        assert {"south", "north"} <= set(physical_boundary_sides(block.macro, patch))
    schemes = [_patch(mesh) for mesh in block.meshes]
    return ConformingBlockStructuredFEscheme(block, schemes)


def test_the_numbering_counts_the_conforming_mesh(two_patch_square):
    """Fusionner les interfaces doit rendre exactement les nœuds du maillage unique.

    Deux patchs de ``N x N`` mailles Q_k ont ``2 (Nk+1)^2`` nœuds ; le maillage
    ``2N x N`` en a ``(2Nk+1)(Nk+1)``. La différence est la colonne partagée,
    ``Nk+1`` nœuds, et c'est le compte que la numérotation doit retrouver.
    """
    single, block = two_patch_square
    table = BlockStructuredNodalDofMap(block, ORDER).build()
    per_dir = N * ORDER + 1
    assert table.n_nodes_total == (2 * N * ORDER + 1) * per_dir
    assert table.n_shared == per_dir
    _, worst = _global_positions(block, table, ORDER)
    assert worst < 1e-13


def test_the_patches_group(two_patch_square):
    """Deux patchs de même nature, UN groupe -- comme pour le conteneur faible."""
    _, block = two_patch_square
    assert len(_container(block).group_members) == 1


def test_no_interface_geometry_is_built(two_patch_square):
    """Un recollement fort n'a pas de terme de face, donc pas de trace à calculer.

    ``interface_traces`` est un calcul jitté que le conteneur faible paie pour
    ses flux ; ici rien ne le lit, et le porter quand même ferait porter au
    conteneur une géométrie que personne ne consulte.
    """
    _, block = two_patch_square
    container = _container(block)
    assert container.traces is None
    assert container.face_groups == []


@pytest.fixture(scope="module")
def ogrid_disk():
    """L'O-grid disque : cinq patchs courbes, et un coin qui en touche trois."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    return BlockStructuredMesh(macro, N, QUAD)


def test_a_node_touches_three_patches(ogrid_disk):
    """La transitivité est nécessaire, pas prudente.

    Les interfaces sont appariées DEUX à deux, donc un nœud vu par trois patchs
    n'apparaît que dans des paires ``(A,B)`` et ``(B,C)``. Sans union-find les
    deux fusions restent indépendantes et il reste deux ddl là où il en faut un
    -- ce que la multiplicité 3 ci-dessous serait incapable d'atteindre.
    """
    table = BlockStructuredNodalDofMap(ogrid_disk, ORDER).build()
    multiplicity = np.bincount(
        np.concatenate(table.patch_to_global), minlength=table.n_nodes_total
    )
    assert multiplicity.max() == 3
    assert int(np.sum(multiplicity == 3)) == 4
    # Et la géométrie confirme : ce que la topologie a identifié coïncide.
    _, worst = _global_positions(ogrid_disk, table, ORDER)
    assert worst < 1e-13


def test_the_disk_matches_the_unstructured_count(ogrid_disk):
    """Le même espace C⁰ que la route ``MacroMesh -> UnstructuredMesh``.

    Mesuré par ailleurs sur cette géométrie à deux mailles par patch et Q2 : 32
    ddl partagés sur 89. Cette classe doit retrouver les deux nombres -- c'est
    ce qui dit qu'elle construit le même espace, en gardant les mappings.
    """
    table = BlockStructuredNodalDofMap(ogrid_disk, ORDER).build()
    assert (table.n_nodes_total, table.n_shared) == (89, 32)


def test_a_broken_space_is_refused(two_patch_square):
    """Un patch DG n'a rien à partager, et le message doit le dire.

    ⚠ Le critère est la PROPRIÉTÉ -- l'espace porte-t-il une ``connectivity`` --
    et pas le nom de la classe, comme partout ailleurs où les deux méthodes se
    distinguent. Sans ce garde-fou, la construction tombait plus loin sur
    ``'VariablesDG' object has no attribute 'n_nodes_total'``, qui est exact et
    ne dit pas quoi faire.
    """
    _, block = two_patch_square
    schemes = [
        EllipticDGscheme(
            _MODEL,
            VariablesDG(basis=lagrange_basis(mesh, ORDER), nb_variables=1),
            SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1)),
        )
        for mesh in block.meshes
    ]
    with pytest.raises(ValueError, match="BROKEN space"):
        ConformingBlockStructuredFEscheme(block, schemes)


def test_a_non_conforming_interface_is_refused():
    """On ne partage pas un ddl entre deux côtés raffinés différemment."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    counts = [2 * N if patch == 0 else N for patch in range(macro.n_cells)]
    block = BlockStructuredMesh(macro, counts, QUAD)
    with pytest.raises(ValueError, match="non-conformingly"):
        BlockStructuredNodalDofMap(block, ORDER).build()


def test_dirichlet_lift_of_rows_sharing_a_node_is_the_last_held_site():
    """Rows of one node: ``w_r = s_r prod_{later} (1 - s)``, by multiplicity."""
    from scimba_jax.linear_approximation.galerkin.fem import (
        conforming_block_fe_scheme as module,
    )

    C, _later_rows = module.ConformingBlockStructuredFEscheme, module._later_rows

    nodes = np.array([0, 1, 0, 2, 0, 1, 0, 0, 3])
    scales = np.array([1.0, 0.5, 0.0, 1.0, 0.3, 1.0, 1.0, 0.0, 0.2])
    data = np.arange(1.0, 10.0)[:, None]
    expect = np.zeros((4, 1))
    for r in range(len(nodes)):  # the sites in order: x <- s d + (1 - s) x
        expect[nodes[r]] = scales[r] * data[r] + (1 - scales[r]) * expect[nodes[r]]
    sites = (
        nodes,
        scimba.xp.asarray(scales),
        scimba.xp.asarray(data),
        _later_rows(nodes),
    )
    got = C._lift_offset(sites, scimba.xp.zeros((4, 1)))
    np.testing.assert_allclose(np.asarray(got), expect, atol=1e-14)
