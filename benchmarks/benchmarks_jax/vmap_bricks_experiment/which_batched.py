"""Do the element blocks come out batched, and from which input?"""

import jax

import scimba
from octet_setup import EllipticFEscheme, build, cell_problem, strains_batch

scheme, mg, basis6, tol = build()
S = strains_batch(basis6, 3)
d0 = scheme._initial_dofs()
D = scimba.xp.broadcast_to(d0, (3,) + d0.shape) + 0.0


def blocks(strain, dofs):
    sp = cell_problem(scheme, strain)
    b, r = EllipticFEscheme._linearize_scheme(sp, dofs)[1].blocks, None
    return b


for name, axes, args in (
    ("strain batched", (0, None), (S, d0)),
    ("dofs batched", (None, 0), (S[0], D)),
):
    try:
        jax.vmap(blocks, in_axes=axes, out_axes=None)(*args)
        print(name, "-> blocks UNBATCHED")
    except Exception as e:  # noqa: BLE001
        print(name, "-> blocks batched:", type(e).__name__, str(e)[:120])
