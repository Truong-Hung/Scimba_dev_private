"""Which big arrays carry the batch axis in the vmapped octet solve?"""

import collections
import re

import jax

import scimba
from octet_setup import EllipticFEscheme, build, cell_problem, solver, strains_batch

scheme, mg, basis6, tol = build()
B = 5
S = strains_batch(basis6, B)


def batch(scheme, mg, strains):
    return EllipticFEscheme.solve_pure_batch(
        cell_problem, scheme, strains, solver=solver(mg, tol)
    )


txt = str(jax.make_jaxpr(batch)(scheme, mg, S))
shapes = collections.Counter(re.findall(r"f64\[([0-9,]+)\]", txt))
big = sorted(
    ((s, c) for s, c in shapes.items() if eval("*".join(s.split(","))) > 200000),
    key=lambda t: -eval("*".join(t[0].split(","))),
)
for s, c in big[:40]:
    print(s, c)
