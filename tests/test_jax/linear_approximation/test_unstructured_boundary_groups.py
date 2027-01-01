"""Named boundaries on an unstructured mesh, and the local pseudo-time step.

No Gmsh needed: the unstructured mesh is the unit square given as nodes and
connectivity, whose four sides get names through ``label_boundary`` -- the
same names a Cartesian mesh gives itself, so ``boundary_faces`` serves both.
"""

import itertools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.finite_volume import local_time_steps
from scimba_jax.linear_approximation.finite_volume.finite_volume_scheme import (
    FiniteVolumeScheme,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fv import VariablesFV
from scimba_jax.physical_models.abstract_physical_conservative_model import (
    AbstractPhysicalConservativeModel,
)
from scimba_jax.physical_models.classical_weakform.euler_weak_form import (
    euler_conserved,
    euler_primitives,
)
from scimba_jax.physical_models.conservative_pde.euler import EulerPDE
from scimba_jax.physical_models.weak_boundary_conditions import boundary_faces


def _unit_square(n):
    side = n + 1
    axis = np.linspace(0.0, 1.0, side)
    nodes = np.array([[axis[i], axis[j]] for i in range(side) for j in range(side)])
    cells = np.array(
        [
            [(r + a) * side + (c + b) for a, b in itertools.product(range(2), repeat=2)]
            for r in range(n)
            for c in range(n)
        ]
    )
    return UnstructuredMesh(
        nodes=nodes, cells=cells, ref_quad=UnitSquareTensorized(dim=2, order=2), order=1
    )


def test_label_boundary_names_sides_and_survives_the_pytree_round_trip():
    mesh = _unit_square(3)
    assert mesh.boundary_groups == {}
    with pytest.raises(KeyError):
        boundary_faces(mesh, "west")
    mesh.label_boundary("west", lambda x: x[:, 0] < 1e-9)
    mesh.label_boundary("east", lambda x: x[:, 0] > 1 - 1e-9)
    assert len(mesh.boundary_groups["west"]) == 3
    assert len(boundary_faces(mesh, "east")) == 3
    assert len(boundary_faces(mesh, "boundary")) == 12
    assert not set(mesh.boundary_groups["west"]) & set(mesh.boundary_groups["east"])
    with pytest.raises(ValueError):
        mesh.label_boundary("nowhere", lambda x: x[:, 0] > 2.0)

    leaves, treedef = scimba.tree_util.tree_flatten(mesh)
    rebuilt = scimba.tree_util.tree_unflatten(treedef, leaves)
    assert {k: v.tolist() for k, v in rebuilt.boundary_groups.items()} == {
        k: v.tolist() for k, v in mesh.boundary_groups.items()
    }
    # Two meshes labelled alike carry EQUAL groups in their aux_data (value
    # equality, so that the treedefs can be shared -- the wrapped arrays
    # compare by content, not by identity).
    other = _unit_square(3)
    other.label_boundary("west", lambda x: x[:, 0] < 1e-9)
    other.label_boundary("east", lambda x: x[:, 0] > 1 - 1e-9)
    assert scimba.tree_util.tree_structure(mesh) == scimba.tree_util.tree_structure(
        other
    )
    # ... and a group is part of that structure: labelling one more side must
    # change it (an in-place update of the dict used to keep the stale key).
    other.label_boundary("south", lambda x: x[:, 1] < 1e-9)
    assert scimba.tree_util.tree_structure(mesh) != scimba.tree_util.tree_structure(
        other
    )
    assert mesh != other


def test_local_time_steps_follow_cell_size_and_wave_speed():
    gamma = 1.4
    mesh = _unit_square(4)
    model = AbstractPhysicalConservativeModel(EulerPDE(dim=2, gamma=gamma))
    scheme = FiniteVolumeScheme(
        model, VariablesFV(mesh, nb_variables=4), None, assemble_second_order=False
    )
    # Two speeds of sound: rho = 1, p = 1/gamma (c = 1) and p = 4/gamma (c = 2).
    slow = euler_conserved(1.0, scimba.xp.zeros(2), 1.0 / gamma, gamma)
    fast = euler_conserved(1.0, scimba.xp.zeros(2), 4.0 / gamma, gamma)
    dofsl = scimba.xp.stack([slow] * 8 + [fast] * 8)

    def wave_speed(w):
        _, velocity, _, sound = euler_primitives(w, gamma)
        return scimba.xp.linalg.norm(velocity) + sound

    steps = local_time_steps(scheme, dofsl, wave_speed, cfl=0.8)
    assert np.allclose(steps[:8], 0.8 * 0.25 / (2 * 1.0))
    assert np.allclose(steps[8:], 0.8 * 0.25 / (2 * 2.0))
