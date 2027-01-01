"""P0 upwind transport of a rotating Gaussian on a disk."""

import math

import numpy as np

import scimba
from scimba_jax.linear_approximation.finite_volume import (
    BlockFiniteVolumeScheme,
    FiniteVolumeScheme,
)
from scimba_jax.linear_approximation.finite_volume.hyperbolic import UpwindFlux
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_conservative_pde import (
    AbstractConservativePDE,
)
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)

_ANGULAR_SPEED = 2.0 * math.pi


class _RotationTransport(AbstractConservativePDE):
    """``u_t + div(b u) = 0`` with one complete turn over ``T=1``."""

    def __init__(self):
        super().__init__(dim=2)

    def construct_F(self, u):  # noqa: N802
        return ParamVecFunction(
            2,
            u.dims,
            lambda scheme, x: _ANGULAR_SPEED
            * scimba.xp.array([-x[1], x[0]])
            * u(scheme, x)[0],
            f_type=u.f_type,
        )

    def construct_A(self, u):  # noqa: N802
        return None

    def construct_R(self, u):  # noqa: N802
        return None


def _normal_speed(_model, context):
    x = context.point
    velocity = _ANGULAR_SPEED * scimba.xp.array([-x[1], x[0]])
    return scimba.xp.dot(velocity, context.normal)


def test_the_container_owns_a_shared_model_once():
    """Cinq patchs, UN modèle : il ne doit être aplati qu'une fois.

    La même règle que ``BlockStructuredScheme.shared_pde``, et le même risque :
    aplati cinq fois, un coefficient appris arrive à l'optimiseur en cinq blocs
    identiques, et la Gram du gradient naturel est exactement singulière.
    """
    ref_quad = UnitSquareTensorized(dim=2, order=2)
    block_mesh = BlockStructuredMesh(
        macro_mesh_ogrid_disk(n=1), n_cells=(2, 2), ref_quad=ref_quad
    )
    model = AbstractPhysicalConservativeModel(_RotationTransport())
    patches = [
        FiniteVolumeScheme(
            model,
            VariablesFV(mesh, projection="average"),
            UpwindFlux(_normal_speed),
            assemble_second_order=False,
            assemble_reaction=False,
            assemble_source=False,
        )
        for mesh in block_mesh.meshes
    ]
    container = BlockFiniteVolumeScheme(block_mesh, patches)
    assert container.shared_model is model
    assert all(scheme.model_owned_by_parent for scheme in container.schemes)
    # Et le conteneur répond pour lui, sans que le pytree le voie deux fois.
    assert container.model is model


def test_the_interface_geometry_travels_as_children():
    """La géométrie d'interface est une valeur d'EXÉCUTION, pas une constante.

    En ``aux_data`` elle serait gelée à la compilation, donc invisible à toute
    dérivation à travers un mapping appris -- et c'est la même règle que
    partout : entier = topologie = ``aux_data``, flottant = géométrie =
    ``children``.
    """
    ref_quad = UnitSquareTensorized(dim=2, order=2)
    block_mesh = BlockStructuredMesh(
        macro_mesh_ogrid_disk(n=1), n_cells=(2, 2), ref_quad=ref_quad
    )
    trace = block_mesh.interface_traces()
    leaves = scimba.tree_util.tree_leaves(trace)
    assert leaves, "la geometrie d'interface doit etre en children"
    assert all(np.asarray(leaf).dtype.kind == "f" for leaf in leaves)
    # La topologie, elle, reste lisible par du code Python.
    _, aux = trace.tree_flatten()
    static = aux["unmarked_static"]
    assert set(static) >= {"patch_left", "patch_right", "cell_left", "cell_right"}
