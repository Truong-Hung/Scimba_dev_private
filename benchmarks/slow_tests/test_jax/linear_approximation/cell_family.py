import numpy as np
import pytest
from test_jax.linear_approximation.test_cell_family import _container, _exact, xp

import scimba
from scimba_jax.linear_approximation.error_analysis import h1_seminorm_error, l2_error
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly


@pytest.mark.parametrize("kind", ["bspline", "hb1", "lagrange"])
def bench_both_paths_agree(strip, monkeypatch, kind):
    from scimba_jax.linear_approximation.basis import continuity

    macro, block = strip
    calls = []
    for module, name in (
        (fast_assembly, "_batch_tables"),
        (continuity, "_cell_basis_jets"),
    ):
        original = getattr(module, name)

        def spy(*args, _f=original, _n=name):
            calls.append(_n)
            return _f(*args)

        monkeypatch.setattr(module, name, spy)
    out = {}
    for mode in ("group", "auto"):
        container = _container(macro, block, mode, monkeypatch, kind)
        # the family kernels run on "auto" only
        ran = {"_batch_tables", "_cell_basis_jets"} <= set(calls)
        assert ran == (mode == "auto")
        x = 0.1 * scimba.random.normal(scimba.random.key(0), (int(container.n_dofs),))
        container.store(x)
        residual = container.residual(x)
        product = scimba.jvp(container.residual, (x,), (x,))[1]
        out[mode] = [
            np.concatenate(
                [
                    np.ravel(a)
                    for a in container.extraction.apply(xp.reshape(x, (-1, 1)))
                ]
            ),
            np.asarray(residual),
            np.asarray(product),
            np.array(
                [
                    float(l2_error(container, _exact)),
                    float(h1_seminorm_error(container, _exact)),
                    float(l2_error(container, _exact, relative=True)),
                ]
            ),
        ]
    for a, b in zip(out["group"], out["auto"]):
        assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(a))
