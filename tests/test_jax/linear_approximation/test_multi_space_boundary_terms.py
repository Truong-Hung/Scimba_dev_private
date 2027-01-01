"""Flux boundary conditions and ``boundary_scale`` on a multi-space scheme.

Two DECOUPLED Laplacians, each with its own Dirichlet, Neumann and Robin
sides, assembled as one multi-space system: the residual, the blocks and the
solution must be those of the two one-space schemes, side by side. Every
boundary key names its space (``"1/east"``), so a condition reaching the
wrong space, or the wrong equation, shows here.
"""

import jax
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)

jax.config.update("jax_enable_x64", True)

SOURCES = (1.0, 2.0)


def _identity(x):
    return x


def _f0(x):
    return SOURCES[0] * scimba.xp.ones(1)


def _f1(x):
    return SOURCES[1] * scimba.xp.ones(1)


def _one(x):
    return scimba.xp.ones(1)


def _ramp(x):
    return x[0:1]


def _half(x):
    return 0.5 * scimba.xp.ones(1)


# Per space: its conditions, by side. Every kind on both spaces, on different
# sides, so that nothing lines up by accident.
CONDITIONS = (
    {"west": Dirichlet(_one), "east": Robin(0.7, _one), "south": Neumann(_half)},
    {"north": Dirichlet(_ramp), "east": Neumann(_one), "west": Robin(2.0, _ramp)},
)


class _TwoLaplacians(AbstractWeakForm):
    """``-Laplace(u_k) = f_k``, k = 0, 1, sharing nothing."""

    def __init__(self):
        super().__init__(dim=2)

    def bilinear_form(self, u, v):
        return ParamVecFunction.cat(
            [
                u[0].gradient("x").dot(v[0].gradient("x")),
                u[1].gradient("x").dot(v[1].gradient("x")),
            ]
        )

    def linear_form(self, v):
        return ParamVecFunction.cat([SOURCES[0] * v[0], SOURCES[1] * v[1]])


def _space(order):
    mesh = Mesh(
        dim=2,
        n_cells=(3, 3),
        ref_quad=UnitSquareTensorized(dim=2, order=order + 2),
        mapping=Mapping(mappings=[InvertibleFunction(_identity, _identity)]),
    )
    return lagrange_space(mesh, order, by_logical=False)


def _schemes(scales=None, assembly=None):
    """The multi-space scheme and the two one-space ones, same data."""
    orders = (2, 1)
    multi_model = AbstractPhysicalWeakModel(dim=2)
    multi_model.add_weak_form("main", _TwoLaplacians())
    multi_scale = []
    for space, conditions in enumerate(CONDITIONS):
        for side, condition in conditions.items():
            multi_model.add_boundary_condition(f"{space}/{side}", condition)
            if scales is not None:
                multi_scale.append(scales[space][side])
    multi = EllipticFEscheme(
        multi_model,
        [_space(order) for order in orders],
        assembly=assembly,
        boundary_scale=None if scales is None else multi_scale,
    )
    monos = []
    for space, (order, source) in enumerate(zip(orders, (_f0, _f1))):
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
        for side, condition in CONDITIONS[space].items():
            model.add_boundary_condition(side, condition)
        scale = (
            None if scales is None else [scales[space][s] for s in CONDITIONS[space]]
        )
        monos.append(
            EllipticFEscheme(
                model, _space(order), boundary_scale=scale, assembly=assembly
            )
        )
    return multi, monos


SCALES = (
    {"west": 0.6, "east": 0.0, "south": 1.0},
    {"north": 0.3, "east": 0.5, "west": 1.0},
)


@pytest.mark.parametrize("scales, assembly", [(None, "general"), (SCALES, None)])
def test_decoupled_system_is_the_two_single_space_ones(scales, assembly):
    multi, monos = _schemes(scales, assembly)
    shapes = [m.variables.dofsl.shape for m in monos]
    keys = scimba.random.split(scimba.random.key(0), 2)
    parts = [0.3 * scimba.random.normal(k, s) for k, s in zip(keys, shapes)]
    flat = scimba.xp.concatenate([p.reshape(-1) for p in parts])

    res_multi = scimba.jit(EllipticFEscheme._assembly_scheme_pure)(multi, flat)
    res_monos = scimba.xp.concatenate(
        [
            scimba.jit(EllipticFEscheme._assembly_scheme_pure)(m, p)
            for m, p in zip(monos, parts)
        ]
    )
    assert scimba.xp.max(scimba.xp.abs(res_multi - res_monos)) <= 1e-13 * scimba.xp.max(
        scimba.xp.abs(res_monos)
    )

    blocks, res_blocks = scimba.jit(EllipticFEscheme.element_matrices_and_residual)(
        multi, flat
    )
    assert scimba.xp.max(
        scimba.xp.abs(res_blocks - res_monos)
    ) <= 1e-13 * scimba.xp.max(scimba.xp.abs(res_monos))
    for space, (mono, part) in enumerate(zip(monos, parts)):
        mono_blocks = scimba.jit(EllipticFEscheme.element_matrices)(mono, part)
        diagonal = blocks[space][space]
        assert scimba.xp.max(
            scimba.xp.abs(diagonal - mono_blocks)
        ) <= 1e-13 * scimba.xp.max(scimba.xp.abs(mono_blocks))
        # Decoupled: the off-diagonal pair is exactly zero.
        assert float(scimba.xp.max(scimba.xp.abs(blocks[space][1 - space]))) == 0.0

    direction = scimba.random.normal(scimba.random.key(2), flat.shape)
    dense = scimba.jit(EllipticFEscheme._jacobian_scheme)(multi, flat)

    product = EllipticFEscheme._block_apply(multi, blocks, direction)
    assert scimba.xp.max(
        scimba.xp.abs(product - dense @ direction)
    ) <= 1e-12 * scimba.xp.max(scimba.xp.abs(dense @ direction))


def test_decoupled_solution_is_the_two_single_space_ones():
    multi, monos = _schemes()
    dofs, _ = EllipticFEscheme.solve_pure(multi, None, solver=LinearSolve())
    expected = scimba.xp.concatenate(
        [
            EllipticFEscheme.solve_pure(m, None, solver=LinearSolve())[0].reshape(-1)
            for m in monos
        ]
    )
    assert scimba.xp.max(scimba.xp.abs(dofs - expected)) <= 1e-12 * scimba.xp.max(
        scimba.xp.abs(expected)
    )


def test_a_flux_condition_needs_one_equation_on_its_space():
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", _TwoLaplacians())
    model.add_boundary_condition("1/east", Neumann(_one))
    with pytest.raises(ValueError, match="one equation"):
        EllipticFEscheme(model, [_space(1), _space(1)], equation_spaces=[0, 0])
