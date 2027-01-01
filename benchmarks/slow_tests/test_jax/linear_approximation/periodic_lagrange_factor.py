"""Slow runs moved from tests/test_jax/linear_approximation/test_periodic_lagrange_factor.py (each over 10 s cold); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_periodic_lagrange_factor import TWO_PI, _space

import scimba
from scimba_jax.linear_approximation.galerkin.fem import tensor_assembly
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)


@pytest.mark.parametrize("n_phi", [3])
def bench_sum_factorisation_equals_the_cell_by_cell_path(n_phi):
    """A coefficient coupling ``R`` and ``phi``: the factorised residual is the
    general one to rounding.
    """

    def a(x):
        k = scimba.xp.diag(scimba.xp.asarray([x[0], 1.0, 1.0 / x[0]]))
        return k + 0.3 * scimba.xp.asarray([[0, 0, 1.0], [0, 0, 0], [1.0, 0, 0]])

    def model():
        return AbstractPhysicalWeakModel.from_weak_form(
            EllipticWeakForm(
                dim=3, A=a, c=lambda x: x[0], f=lambda x: x[0] * scimba.xp.sin(x[2])
            )
        )

    rows = []
    for assembly in ("auto", "general"):
        scheme = EllipticFEscheme(model(), _space(n_phi), assembly=assembly)
        shape = scheme._initial_dofs().shape
        dofs = scimba.xp.asarray(np.random.default_rng(0).normal(size=shape))
        rows.append(np.asarray(EllipticFEscheme._assembly_scheme_pure(scheme, dofs)))
    scale = np.abs(rows[1]).max()
    assert np.abs(rows[0] - rows[1]).max() < 1e-12 * scale


def bench_the_projection_keeps_a_section_function_and_converges_in_phi():
    """``(1 + x^2 y) (2 + cos phi)``: exact in the section, Q2 in phi.

    Measured max errors 9.8e-2 / 1.4e-2 (rate 2.8) on 4 / 8 cells at 200
    random points; a phi-constant datum is projected to 1e-14. The
    projection is continuous across the seam: values at phi = 0 and 2 pi
    agree to rounding.
    """

    def datum(phi_part):
        def f(z):
            section = 1.0 + z[..., 0] * z[..., 0] * z[..., 1]
            return (section * phi_part(z[..., 2]))[..., None]

        return f

    rng = np.random.default_rng(3)
    points = np.stack(
        [rng.uniform(1, 2, 200), rng.uniform(0, 1, 200), rng.uniform(0, TWO_PI, 200)],
        1,
    )
    errors = []
    for n_phi in (4, 8):
        space = _space(n_phi)
        assert tensor_assembly.applies_to_space(space)
        cases = (
            (lambda p: 2.0 + 0.0 * p, False),
            (lambda p: 2.0 + scimba.xp.cos(p), True),
        )
        for phi_part, keep in cases:
            f = datum(phi_part)
            space.project_jit(f)
            values = np.asarray(space.evaluate(scimba.xp.asarray(points)))[:, 0]
            exact = np.asarray(f(scimba.xp.asarray(points)))[:, 0]
            error = np.abs(values - exact).max()
            if keep:
                errors.append(error)
            else:
                assert error < 1e-11, error
        seam = np.array([[1.3, 0.4, 0.0], [1.3, 0.4, TWO_PI - 1e-12]])
        ends = np.asarray(space.evaluate(scimba.xp.asarray(seam)))[:, 0]
        assert abs(ends[0] - ends[1]) < 1e-9
    rate = np.log2(errors[0] / errors[1])
    assert rate > 2.5, (errors, rate)
