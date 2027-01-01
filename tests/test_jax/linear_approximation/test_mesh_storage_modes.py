"""``storage`` doit être un choix de PERFORMANCE, jamais de résultat.

Les trois classes de maillage l'exposent, et depuis le 2026-08-21 le défaut est
``True`` partout (``Mesh``, ``UnstructuredMesh``, ``BlockStructuredMesh``).
Ce que ce fichier interdit, c'est que le drapeau change une VALEUR.

⚠ Les défauts ont longtemps différé (``False`` pour les structurés) parce que
le pré-calcul se payait très cher : il bouclait en Python face par face, soit
524 s sur un patch courbe 32x32. Vectorisé, il coûte ~2 s indépendamment du
nombre de faces, et le stockage rend alors -18 % de graphe et -26 % de
compilation sur ce même cas.

Ce que le pré-calcul touche est la géométrie des faces — poids de quadrature,
points physiques, normales — donc c'est là-dessus que porte la comparaison,
et pas sur une norme globale qui pourrait masquer une erreur de signe sur une
face en la moyennant avec les autres.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.networks.structure_preserving_nets.invertible_nn import (  # noqa: E501
    InvertibleNet,
)
from scimba_jax.utils.scimba_pytree import trainable

_QUAD = UnitSquareTensorized(dim=2, order=3)


@scimba.jit
def _face_geometry_batch(mesh, faces):
    weights, points = scimba.vmap(mesh._local_weights_points_interface)(faces)
    normals = scimba.vmap(mesh._local_unit_normals_interface)(faces)
    return weights, points, normals


def _face_geometry(mesh):
    """Poids, points et normales de toutes les faces, calculés à la demande.

    Passe par les accesseurs publics plutôt que par les tables ``_store_*`` :
    c'est ce que l'assemblage appelle, donc c'est ce qui doit coïncider, que
    la réponse vienne du cache ou d'un recalcul.

    ⚠ Batched (`vmap`, jitted) over each face group, not a Python loop over
    faces: exactly the "eager JAX arithmetic" trap this file's own module
    docstring measured at 524 s on a 32x32 curved patch (see
    `_face_geometry_batched` in `mesh.py`, which this mirrors). Measured here
    on the 2x2 block patches: 3.4-3.8 s looped against 0.52-0.55 s batched,
    bit-identical (`np.array_equal`, not merely close).
    """
    out = []
    for faces in (mesh.internal_faces_idx, mesh.external_faces_idx):
        faces = np.asarray(faces)
        if scimba.xp.size(faces) == 0:
            continue
        weights, points, normals = _face_geometry_batch(mesh, scimba.xp.asarray(faces))
        for i in range(faces.shape[0]):
            out.append(
                (np.asarray(weights[i]), np.asarray(points[i]), np.asarray(normals[i]))
            )
    return out


def _same_geometry(a, b):
    assert len(a) == len(b) and a, "aucune face comparée : le test ne teste rien"
    for (wa, pa, na), (wb, pb, nb) in zip(a, b):
        assert np.allclose(wa, wb, atol=1e-14)
        assert np.allclose(pa, pb, atol=1e-14)
        assert np.allclose(na, nb, atol=1e-14)


def _structured(storage):
    return Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        storage=storage,
    )


def _unstructured(storage):
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.1]])
    nodes = np.vstack([nodes, [[2.0, 1.0], [0.0, 2.0], [1.0, 2.0], [2.0, 2.0]]])
    cells = np.array([[0, 3, 1, 4], [1, 4, 2, 5], [3, 6, 4, 7], [4, 7, 5, 8]])
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=_QUAD, order=1, storage=storage
    )


def _block(storage):
    macro = MacroMesh.from_lagrange(
        np.array(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]] + [[2.0, 1.0]]
        ),
        np.array([[0, 3, 1, 4], [1, 4, 2, 5]]),
        order=1,
    )
    return BlockStructuredMesh(macro, n_cells=2, ref_quad=_QUAD, storage=storage)


def _curved_mesh(storage):
    """Un patch Q2 bombé : la géométrie cesse d'être affine, donc de coûter zéro."""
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
    cells = np.array([[0, 3, 6, 1, 4, 7, 2, 5, 8]])
    macro = MacroMesh.from_lagrange(pts, cells, order=2)
    return BlockStructuredMesh(macro, 3, _QUAD, storage=storage).meshes[0]


def _volume_pair(curved):
    """Le même maillage sans stockage et en mode « volumes »."""
    if curved:
        return _curved_mesh(False), _curved_mesh("volumes")
    return _structured(False), _structured("volumes")


@pytest.mark.parametrize(
    "build", [_structured, _unstructured], ids=["mesh", "unstruct"]
)
def test_storage_does_not_change_the_face_geometry(build):
    """Le cache doit rendre EXACTEMENT ce que le recalcul rend."""
    _same_geometry(_face_geometry(build(False)), _face_geometry(build(True)))


def test_the_block_container_forwards_storage_to_every_patch():
    """⚠ Le conteneur n'a pas de faces à lui : ce sont celles de ses patchs.

    Un drapeau qui resterait sur le conteneur sans descendre ne servirait à
    rien, et rien ne le dirait.
    """
    off, on = _block(False), _block(True)
    assert all(not m.storage for m in off.meshes)
    assert all(m.storage for m in on.meshes)
    for mesh_off, mesh_on in zip(off.meshes, on.meshes):
        _same_geometry(_face_geometry(mesh_off), _face_geometry(mesh_on))


def test_a_mesh_stores_nothing_until_a_scheme_asks():
    """Le maillage ne devine pas ; c'est le SCHÉMA qui réclame ce qu'il lit.

    ⚠ Ce test a dit successivement trois choses, et la dernière est mesurée.
    Les défauts ont d'abord différé d'une classe à l'autre, puis ont tous été
    mis à ``True`` -- et le benchmark a tranché : à 100 000 ddl, tout stocker
    fait gagner 9 à 12 % du temps total à un schéma **DG** (69 % de son résidu
    est dans les faces) et en fait PERDRE 8 à 29 % à un **CG-FEM**, qui n'a
    aucun flux de face intérieure et paie donc un setup dont il ne tire rien.

    Le drapeau est une propriété du maillage, mais le bénéfice dépend de qui le
    lit : le maillage part donc vide, et chaque schéma demande.
    """
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    # ⚠ `None` = NON RÉGLÉ, et ce n'est pas `False`. Un maillage non réglé
    # laisse les schémas réclamer ; un maillage explicitement à `False` refuse.
    # Sans cette distinction, demander « aucun stockage » ne voudrait plus rien
    # dire : le premier schéma attaché le rallumerait.
    assert mesh.storage is None
    assert BlockStructuredMesh(_block(False).macro, 2, _QUAD).storage is None
    assert mesh.stores_faces is False and mesh.stores_volumes is False


class _LearnedStretch(InvertibleNet):
    """``x -> (1 + a) x``, with ``a`` declared trainable: a learned mapping."""

    a: scimba.xp.ndarray = trainable(True)

    def __init__(self):
        super().__init__(size=2, conditional_size=0, layers_list=[])
        self.a = scimba.xp.array(0.0)

    def __call__(self, x):
        return (1.0 + self.a) * x

    def backward(self, y):
        return y / (1.0 + self.a)


def test_a_learned_mapping_gets_no_storage():
    """A mapping with a trainable leaf refuses every storage request.

    The stored geometry would stay the initial mapping's, and the gradient
    would not flow through it: ``dgelliptic_mapping_1d.py`` trained to loss
    1.42 with the cells packed at the wrong end (commit 81a33c2c), 2.2e-3
    once the storage is refused.
    """
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[_LearnedStretch()]),
        is_identity_mapping=False,
    )
    assert mesh.request_storage("all") is False
    assert mesh.stores_faces is False and mesh.stores_volumes is False


def test_a_scheme_request_is_monotone():
    """⚠ Un maillage porte parfois PLUSIEURS schémas -- c'est le multi-espace.

    Une demande n'enlève donc jamais : sans quoi le second schéma priverait le
    premier de ce qu'il lit, en silence, et la seule trace serait un résidu
    subtilement faux dans un flux.
    """
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    off = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        storage=False,
    )
    assert off.request_storage("all") is False, "un `False` explicite refuse"

    assert mesh.request_storage("volumes") is True
    assert (mesh.stores_faces, mesh.stores_volumes) == (False, True)
    assert mesh.request_storage("faces") is True
    assert (mesh.stores_faces, mesh.stores_volumes) == (True, True), (
        "une demande a retire ce qu'une autre avait pose"
    )
    assert mesh.request_storage("volumes") is False, "rien a ajouter"
    assert mesh.request_storage(False) is False


@pytest.mark.parametrize(
    "mode, faces, volumes",
    [
        (False, False, False),
        (None, False, False),
        ("faces", True, False),
        ("volumes", False, True),
        ("all", True, True),
        (True, True, True),
    ],
)
def test_each_mode_stores_exactly_what_it_names(mode, faces, volumes):
    """Les quatre modes, et rien de plus que ce qu'ils disent.

    ⚠ Le piège que ce test garde : ``"volumes"`` est une chaîne, donc
    **truthy**. Un ``if mesh.storage:`` y répond oui alors qu'aucune face n'est
    stockée — c'est ainsi que l'assemblage des flux a reçu un ``None`` là où il
    attendait une table (``None is not a valid value for scimba.xp.array``, au fond
    d'un ``vmap``). La question se pose donc à ``stores_faces`` /
    ``stores_volumes``, jamais à la vérité du drapeau.
    """
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
        storage=mode,
    )
    assert (mesh.stores_faces, mesh.stores_volumes) == (faces, volumes)
    assert (mesh._store_int_face_wts is not None) is faces
    assert (mesh._store_vol_jac is not None) is volumes


def test_an_unknown_mode_is_refused():
    """Et le message dit ce qui est accepté."""
    with pytest.raises(ValueError, match="faces"):
        Mesh(
            dim=2,
            n_cells=(3, 3),
            ref_quad=_QUAD,
            mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
            storage="volume",  # au singulier : proche, donc facile a ecrire
        )


@pytest.mark.parametrize("curved", [False, True], ids=["droite", "courbe"])
def test_the_volume_storage_changes_no_value(curved):
    """Poids, points, ET la dérivée de l'expansion : le stockage est neutre.

    La dérivée est testée parce que c'est elle qui porte tout : ``J^-T`` entre
    dans ``u.gradient("x")`` par la chaîne, et un stockage qui rendrait la
    bonne valeur avec la mauvaise dérivée passerait un test de résidu tout en
    faussant chaque forme faible.
    """
    import scimba

    off, on = _volume_pair(curved)
    for cell in (0, 5):
        w_off, x_off = off._local_weights_points(cell)
        w_on, x_on = on._local_weights_points(cell)
        assert np.allclose(w_off, w_on, atol=1e-14)
        assert np.allclose(x_off, x_on, atol=1e-14)

    x_hat = scimba.xp.asarray(off.ref_quad.volumic_points)[2]
    x = off._local_weights_points(1)[1][2]
    geom = (on._store_vol_centre[1][2], on._store_vol_jac[1][2])
    assert np.allclose(
        off.local_inverse_expansion(1, x_hat, x),
        on.local_inverse_expansion(1, x_hat, x, geom=geom),
        atol=1e-14,
    )
    d_off = scimba.jacfwd(lambda z: off.local_inverse_expansion(1, x_hat, z))(x)
    d_on = scimba.jacfwd(lambda z: on.local_inverse_expansion(1, x_hat, z, geom=geom))(
        x
    )
    assert np.allclose(d_off, d_on, atol=1e-14)


def test_refresh_recomputes_when_the_mapping_moved():
    """Une géométrie stockée est une géométrie DATÉE.

    Bouger le mapping — pas d'adaptation r, pas d'optimiseur — périme chaque
    poids, point, normale et jacobien de la table, et rien ne lève : l'assemblage
    intègre simplement sur l'ancienne géométrie.
    """
    mesh = _curved_mesh("all")
    before = mesh._local_weights_points(5)[0]
    assert mesh.refresh_storage() is False, "rien n'a bouge, rien ne doit changer"

    quad = mesh.mapping.mappings[0]
    quad.coords = scimba.at(quad.coords)[7, 1].add(0.30)
    assert mesh.refresh_storage() is True
    after = mesh._local_weights_points(5)[0]
    assert not np.allclose(before, after), "les poids devaient suivre le mapping"
    assert mesh.refresh_storage() is False


def test_refresh_cannot_see_a_parameter_hidden_in_a_closure():
    """⚠ La limite, écrite pour qu'on ne la redécouvre pas.

    L'empreinte lit les FEUILLES du mapping. Un paramètre capturé dans une
    closure (``lambda x: a * x``) n'en est pas une : deux valeurs de ``a``
    donnent la même empreinte et rien n'est recalculé. Ce paramètre est de
    toute façon invisible à JAX, qui l'écrit en constante dans le graphe — un
    mapping destiné à bouger doit porter ses paramètres en feuilles.
    """

    def stretch(a):
        a = float(a)
        return Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x, _a=a: scimba.xp.stack([_a * x[..., 0], x[..., 1]], -1),
                    lambda y, _a=a: scimba.xp.stack([y[..., 0] / _a, y[..., 1]], -1),
                )
            ]
        )

    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=_QUAD,
        mapping=stretch(1.0),
        storage="all",
        is_identity_mapping=False,
    )
    assert scimba.tree_util.tree_leaves(mesh.mapping) == []
    assert mesh.refresh_storage(mapping=stretch(2.0)) is False
    assert mesh.refresh_storage(force=True) is True


# ── Invisible to the assembly, through a jit round trip ─────────────────────


def _q2_scheme(mesh, dg):
    """A Q2 Laplacian scheme on ``mesh``, FEM or DG, with a logical basis."""
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
    from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
        EllipticDGscheme,
    )
    from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
        EllipticFEscheme,
    )
    from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.physical_models.abstract_physical_weak_model import (
        AbstractPhysicalWeakModel,
    )
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )
    from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

    basis = lagrange_basis(mesh, 2)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: x[0] * x[1]))
    model.add_boundary_condition("boundary", Dirichlet(lambda x: scimba.xp.zeros(1)))
    if dg:
        return EllipticDGscheme(
            model, VariablesDG(basis=basis, nb_variables=1), SIPGFlux(sigma=60.0)
        )
    return EllipticFEscheme(model, VariablesFE(basis=basis, nb_variables=1))


@pytest.mark.parametrize("dg", [False, True], ids=["fem", "dg"])
def test_storage_is_invisible_to_the_blocks_and_residual_through_a_jit(dg):
    """The same blocks and residual with nothing stored and with everything,
    the scheme passed as a jit ARGUMENT -- a pytree round trip, which is where
    a misclassified stored array (constant where a value belongs, or the
    reverse) shows up. On the curved patch, where the stored geometry is a
    real computation. Round-off only: 1e-13 relative.
    """
    off, on = _q2_scheme(_curved_mesh(False), dg), _q2_scheme(_curved_mesh("all"), dg)
    assert on.variables.mesh.storage == "all" and not off.variables.mesh.stores_faces
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), off.variables.dofsl.shape)

    cls = type(off)
    blocks_off, res_off = scimba.jit(cls.element_matrices_and_residual)(off, dofs)
    blocks_on, res_on = scimba.jit(cls.element_matrices_and_residual)(on, dofs)
    # relative: the DG residual carries the SIPG penalty (entries ~ 6e3)
    scale = float(scimba.xp.max(scimba.xp.abs(res_off)))
    assert float(scimba.xp.max(scimba.xp.abs(res_on - res_off))) < 1e-13 * scale
    for a, b in zip(
        scimba.tree_util.tree_leaves(blocks_off),
        scimba.tree_util.tree_leaves(blocks_on),
    ):
        assert a.shape == b.shape
        assert float(scimba.xp.max(scimba.xp.abs(a - b))) < 1e-13 * max(
            1.0, float(scimba.xp.max(scimba.xp.abs(a)))
        )
