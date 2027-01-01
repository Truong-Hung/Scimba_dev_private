"""Slow runs moved from tests/test_jax/linear_approximation/test_nonlocal_boundary.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_nonlocal_boundary import (
    _disk_space,
    _half_plane_green_function,
    _HalfDiskFarField,
    _node_positions,
    gmsh,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet


def bench_half_disk_far_field_reproduces_the_green_function(gmsh):
    """Potential of a smooth source in the half disk, against ``int G f``.

    ``-Laplace(u) = f`` with ``u = 0`` on the axis and the far-field condition
    on the arc: the exact potential is ``int G(x, y) f(y) dy`` everywhere,
    compared at the nodes off the source's support (where it is smooth).
    """
    from scimba_jax.mapping.macro_mesh import ExactHalfDisk

    radius, centre, width = 2.0, np.array([1.0, 0.3]), 0.4

    def source(x):
        d = scimba.xp.sqrt(scimba.xp.sum((x - centre) ** 2))
        bump = scimba.xp.cos(0.5 * scimba.xp.pi * d / width) ** 2
        return scimba.xp.atleast_1d(scimba.xp.where(d < width, bump, 0.0))

    # int G f on the bump's disk, polar Gauss: smooth for x off the support.
    gr, wr = np.polynomial.legendre.leggauss(30)
    gt, wt = np.polynomial.legendre.leggauss(60)
    rho, theta = 0.5 * width * (gr + 1), np.pi * (gt + 1)
    rr, tt = np.meshgrid(rho, theta, indexing="ij")
    sources = np.stack(
        [centre[0] + rr * np.cos(tt), centre[1] + rr * np.sin(tt)], -1
    ).reshape(-1, 2)
    weights = ((0.5 * width * wr)[:, None] * (np.pi * wt)[None, :] * rr).reshape(
        -1
    ) * np.cos(0.5 * np.pi * rr / width).reshape(-1) ** 2

    @scimba.jit
    def exact(points):
        green = scimba.vmap(
            lambda x: scimba.vmap(lambda y: _half_plane_green_function(x, y))(sources)
        )(points)
        return green @ weights

    def solve(mesh_size, far_field):
        variables = _disk_space(
            ExactHalfDisk(radius),
            mesh_size,
            {"axis": lambda x: x[:, 0] < 1e-8, "farfield": lambda x: x[:, 0] >= 1e-8},
        )
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form(
            "main",
            EllipticWeakForm(
                dim=2,
                A=lambda x: scimba.xp.eye(2),
                b=lambda x: scimba.xp.zeros(2),
                c=lambda x: scimba.xp.zeros(()),
                f=source,
            ),
        )
        model.add_boundary_condition("axis", Dirichlet(lambda x: scimba.xp.zeros(1)))
        model.add_boundary_condition(
            "farfield",
            _HalfDiskFarField()
            if far_field
            else Dirichlet(lambda x: scimba.xp.zeros(1)),
        )
        scheme = EllipticFEscheme.solve(EllipticFEscheme(model, variables))
        # The axis is a NAMED side of an unstructured mesh: its nodes only.
        axis_nodes = _node_positions(variables)[scheme._boundary_nodes("axis")[0]]
        assert np.max(np.abs(axis_nodes[:, 0])) < 1e-12
        nodes = _node_positions(variables)
        off = np.linalg.norm(nodes - centre, axis=1) > width + 0.1
        reference = np.asarray(exact(scimba.xp.asarray(nodes[off])))
        computed = np.asarray(scheme.variables.dofsl[off, 0])
        return np.max(np.abs(computed - reference)) / np.max(np.abs(reference))

    coarse, fine = solve(0.4, True), solve(0.2, True)
    # Measured 2.3e-3 then 2.1e-4 (3.6e-5 at h = 0.1). Dropping the diagonal
    # term instead gives 5.2e-3 / 2.0e-3 / 9.7e-4.
    assert fine < 5e-4
    assert coarse / fine > 6.0
    # u = 0 on the arc instead: measured 0.70.
    assert solve(0.2, False) > 0.5
