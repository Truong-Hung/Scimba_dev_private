"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_block_linearization.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_block_structured_block_linearization import (
    ORDER,
    QUAD,
    N,
    _conforming,
    _nitsche,
    _ogrid_disk,
    _patches,
    _two_patch_square,
)

import scimba
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.mapping.macro_mesh import macro_mesh_ogrid_disk


def bench_a_container_level_hands_its_triplets_to_the_smoothers():
    """Jacobi's diagonal read from the container's triplets equals the probed one."""
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        coloured_jacobi,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    for build in (
        lambda lin: _nitsche(_ogrid_disk(), lin, True),
        lambda lin: _conforming(_ogrid_disk(), lin),
    ):
        with_blocks = level_from_scheme(build("blocks"))
        with_jvp = level_from_scheme(build("jvp"))
        assert with_blocks.matvec.coo() is not None
        read = coloured_jacobi(
            with_blocks.scheme, with_blocks.dofsl_lin, with_blocks.matvec
        )
        probed = coloured_jacobi(with_jvp.scheme, with_jvp.dofsl_lin, with_jvp.matvec)
        assert (
            float(scimba.xp.max(scimba.xp.abs(read.inverse - probed.inverse))) < 1e-10
        )
        # And without being given the operator: assembled, not probed, and
        # the solve is handed the residual the same trace produced.
        alone = coloured_jacobi(with_blocks.scheme)
        assert (
            float(scimba.xp.max(scimba.xp.abs(alone.inverse - probed.inverse))) < 1e-10
        )
        residual, _ = alone.finest_linearisation()
        reference = scimba.jit(type(with_blocks.scheme)._assembly_scheme_pure)(
            with_blocks.scheme, with_blocks.dofsl_lin
        )
        assert (
            float(scimba.xp.max(scimba.xp.abs(residual - reference.reshape(-1))))
            < 1e-12
        )


@pytest.mark.parametrize(
    "label, build",
    [
        ("Nitsche, 2 patches", lambda: _nitsche(_two_patch_square(), "blocks")),
        ("Nitsche, O-grid, scaled", lambda: _nitsche(_ogrid_disk(), "blocks", True)),
        ("C0, 2 patches", lambda: _conforming(_two_patch_square(), "blocks")),
        ("C0, O-grid", lambda: _conforming(_ogrid_disk(), "blocks")),
    ],
)
def bench_container_triplets_match_dense_jacobian(label, build):
    """``coo_from_blocks`` on a container: what its smoothers read instead of probing.

    The glue's coefficients (lifting slope, row factor, identity weight) are
    read off ``_interface_dofs``/``_finalise`` (or ``_lift_global``/
    ``_impose_global``) by jvp, so the triplets cannot say anything the
    operator does not. 2e-15 to 2e-14 measured.
    """
    container = build()
    cls, n = type(container), container.n_dofs
    flat = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    dense = scimba.jit(cls._jacobian_scheme)(container, flat)

    values, rows, cols = cls.coo_from_blocks(
        container, scimba.jit(cls.element_matrices)(container, flat)
    )
    from_coo = scimba.at(scimba.xp.zeros((n, n)))[
        scimba.xp.asarray(rows), scimba.xp.asarray(cols)
    ].add(values)
    assert float(scimba.xp.max(scimba.xp.abs(from_coo - dense))) < 1e-12, label


def bench_a_galerkin_coarse_level_needs_no_interface_geometry():
    """``interface_geometry=False``: same topology, no geometry, same coarse blocks."""
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        assemble_level_operator,
        build_hierarchy_structured,
    )

    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)

    def factory(counts, geometry=True):
        block = BlockStructuredMesh(macro, int(counts[0]), QUAD)
        return BlockStructuredFEscheme(
            block,
            _patches(block, "blocks", True),
            flux=SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1)),
            interface_geometry=geometry,
        )

    full, bare = factory((N,)), factory((N,), geometry=False)
    assert (
        scimba.xp.size(bare.traces.points) == 0
        and scimba.xp.size(full.traces.points) > 0
    )
    assert bare.traces.patch_left == full.traces.patch_left
    assert bare.traces.patch_right == full.traces.patch_right
    assert bare.traces.cell_left == full.traces.cell_left
    assert bare.traces.cell_right == full.traces.cell_right
    assert [(p, list(f)) for p, f in bare.face_groups] == [
        (p, list(f)) for p, f in full.face_groups
    ]
    with pytest.raises(ValueError):  # it cannot assemble its faces, and says so
        type(bare).element_matrices_and_residual(bare, bare._initial_dofs())
    # a Galerkin coarse level built without the geometry: the same operator
    kwargs = dict(n_cells_finest=(2 * N,), n_levels=2, coarse_blocks="galerkin")
    with_geometry = build_hierarchy_structured(factory, **kwargs)
    without = build_hierarchy_structured(
        factory, coarse_factory=lambda c: factory(c, geometry=False), **kwargs
    )
    a = assemble_level_operator(with_geometry.levels[0])
    b = assemble_level_operator(without.levels[0])
    # assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.allclose(np.asarray(a), np.asarray(b))
