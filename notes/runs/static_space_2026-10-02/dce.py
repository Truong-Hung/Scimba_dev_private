import jax, jax.numpy as jnp
from jax._src.interpreters import partial_eval as pe
def depends_on(f, *args):
    cj = jax.make_jaxpr(f)(*args)
    _, used = pe.dce_jaxpr(cj.jaxpr, [True]*len(cj.jaxpr.outvars))
    return used
x = jnp.ones(2); j = jnp.ones(3)
N_lin = lambda x, j: 2.0 * j               # D constant
N_x   = lambda x, j: (1 + x[0]**2) * j     # D(x)
N_nl  = lambda x, j: (1 + j[0]**2) * j     # D(u)
for name, N in [("lin", N_lin), ("x", N_x), ("nl", N_nl)]:
    D = lambda x, j: jax.jacfwd(N, argnums=1)(x, j)
    print(name, "D depends on (x, j):", depends_on(D, x, j))
