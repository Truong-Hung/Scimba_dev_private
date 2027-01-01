"""What torch.compile accepts among the patterns scimba relies on (torch 2.9).

Usage: python probe_compile.py
Each probe compiles a function with fullgraph=True (and, if that fails, without
it: graph breaks allowed) and compares the result with the same function run
eagerly. Second derivatives (PINN Laplacian, its gradient with respect to the
network's parameters, the per-point parameter Jacobian of ENG) and control flow
(loops per cell, scan, cond, unrolled loops, implicit differentiation around a
loop).
"""

import subprocess
import sys
import warnings

import torch
import torch.func as tf
from torch._higher_order_ops import scan, while_loop

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
RESULTS = []


PROBES = []


def probe(name, fn, *args):
    """Register a probe; it runs in a process of its own (a crash is a result)."""
    PROBES.append((name, fn, args))


def run_probe(name, fn, *args):
    """Compile ``fn`` (fullgraph, then with graph breaks) and compare with eager."""
    try:
        reference = fn(*args)
    except Exception as e:  # the pattern itself, uncompiled
        RESULTS.append((name, "eager fails", f"{type(e).__name__}: {str(e).splitlines()[0][:90]}"))
        return
    for fullgraph in (True, False):
        torch._dynamo.reset()
        try:
            out = torch.compile(fn, fullgraph=fullgraph)(*args)
            ref_leaves = torch.utils._pytree.tree_leaves(reference)
            out_leaves = torch.utils._pytree.tree_leaves(out)
            err = max(float((a - b).abs().max()) for a, b in zip(out_leaves, ref_leaves))
            label = "OK fullgraph" if fullgraph else "OK with graph breaks"
            RESULTS.append((name, label, f"max |compiled - eager| = {err:.1e}"))
            return
        except Exception as e:
            reason = f"{type(e).__name__}: {str(e).splitlines()[0][:90]}"
    RESULTS.append((name, "FAIL", reason))


# ---------------------------------------------------------------- PINN network
D, H = 2, 16
params = {
    "w1": torch.randn(H, D),
    "b1": torch.randn(H),
    "w2": torch.randn(H, H),
    "b2": torch.randn(H),
    "w3": torch.randn(1, H),
}


def u(p, x):
    h = torch.tanh(p["w1"] @ x + p["b1"])
    h = torch.tanh(p["w2"] @ h + p["b2"])
    return (p["w3"] @ h).squeeze()


X = torch.rand(64, D)


def lap_hessian(p, x):
    return torch.trace(tf.hessian(lambda y: u(p, y))(x))


def lap_fwd_rev(p, x):
    return torch.trace(tf.jacfwd(tf.jacrev(lambda y: u(p, y)))(x))


def lap_rev_rev(p, x):
    return torch.trace(tf.jacrev(tf.jacrev(lambda y: u(p, y)))(x))


def lap_fwd_fwd(p, x):
    return torch.trace(tf.jacfwd(tf.jacfwd(lambda y: u(p, y)))(x))


def lap_jvp_jvp(p, x):
    # Sum over directions of d2u(x)[e_i, e_i], forward over forward.
    def second(e):
        def du(y):
            return tf.jvp(lambda z: u(p, z), (y,), (e,))[1]

        return tf.jvp(du, (x,), (e,))[1]

    return sum(second(e) for e in torch.eye(D))


for label, lap in (
    ("hessian", lap_hessian),
    ("jacfwd(jacrev)", lap_fwd_rev),
    ("jacrev(jacrev)", lap_rev_rev),
    ("jacfwd(jacfwd)", lap_fwd_fwd),
    ("jvp(jvp)", lap_jvp_jvp),
):
    probe(f"Laplacian by {label}, vmap over points", lambda p, X, lap=lap: tf.vmap(lambda x: lap(p, x))(X), params, X)

f_src = torch.ones(64)


def pinn_loss(p, X, lap=lap_fwd_fwd):
    r = tf.vmap(lambda x: lap(p, x))(X) + f_src
    return (r**2).mean()


for label, lap in (
    ("jacrev(jacrev)", lap_rev_rev),
    ("jacfwd(jacfwd)", lap_fwd_fwd),
    ("jvp(jvp)", lap_jvp_jvp),
    ("jacfwd(jacrev)", lap_fwd_rev),
):
    probe(f"grad of PINN loss wrt params (Laplacian by {label})", lambda p, X, lap=lap: tf.grad(lambda q: pinn_loss(q, X, lap))(p), params, X)
    probe(
        f"ENG: per-point Jacobian of the Laplacian wrt params ({label})",
        lambda p, X, lap=lap: tf.vmap(lambda x: tf.jacrev(lambda q: lap(q, x))(p))(X),
        params,
        X,
    )

# ---------------------------------------------------------------- control flow
TOL = 1e-12


def newton_scalar(a):
    """Newton for x**3 = a, as a while_loop (per-cell solves in scimba)."""

    def cond(i, x):
        return (i < 30) & ((x**3 - a).abs() > TOL)

    def body(i, x):
        return i + 1, x - (x**3 - a) / (3 * x**2)

    return while_loop(cond, body, (torch.tensor(0), torch.ones_like(a)))[1]


A = torch.rand(8) + 0.5
probe("while_loop, one solve", newton_scalar, A[0])
probe("vmap(while_loop), one solve per cell", lambda A: tf.vmap(newton_scalar)(A), A)


def newton_batched(a):
    """The same, written batched: one loop for all cells, stop when all converged."""

    def cond(i, x):
        return (i < 30) & ((x**3 - a).abs() > TOL).any()

    def body(i, x):
        active = (x**3 - a).abs() > TOL
        return i + 1, torch.where(active, x - (x**3 - a) / (3 * x**2), x)

    return while_loop(cond, body, (torch.tensor(0), torch.ones_like(a)))[1]


probe("batched while_loop (all cells, masked)", newton_batched, A)


def newton_unrolled(a, n=30):
    x = torch.ones_like(a)
    for _ in range(n):
        x = torch.where((x**3 - a).abs() > TOL, x - (x**3 - a) / (3 * x**2), x)
    return x


probe("unrolled Python loop (30 masked steps), vmap-free", newton_unrolled, A)
probe("unrolled loop under vmap", lambda A: tf.vmap(newton_unrolled)(A), A)


def time_steps(u0, n=20, dt=0.01):
    def step(c, _):
        nxt = c + dt * torch.sin(c)
        return nxt, nxt.clone()

    return scan(step, u0, torch.zeros(n, 1))


U0 = torch.rand(5)
probe("scan, time loop", time_steps, U0)
probe("vmap(scan)", lambda U: tf.vmap(time_steps)(U), torch.rand(4, 5))
probe("grad through scan", lambda u0: tf.grad(lambda v: time_steps(v)[0].sum())(u0), U0)
probe("cond under vmap", lambda v: tf.vmap(lambda s: torch.cond(s > 0.5, lambda t: t * 2, lambda t: t - 1, (s,)))(v), torch.rand(6))


class ImplicitNewton(torch.autograd.Function):
    """Newton for x**3 = a in forward, implicit derivative 1 / (3 x**2) in backward."""

    @staticmethod
    def forward(a):
        return newton_batched(a)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (3 * x**2)


probe("implicit differentiation around a while_loop (autograd.Function)", lambda a: tf.grad(lambda b: ImplicitNewton.apply(b).sum())(a), A)


class ImplicitNewtonUnrolled(ImplicitNewton):
    """The same implicit derivative, the forward an unrolled masked loop."""

    @staticmethod
    def forward(a):
        return newton_unrolled(a)


probe("implicit differentiation around an unrolled loop (autograd.Function)", lambda a: tf.grad(lambda b: ImplicitNewtonUnrolled.apply(b).sum())(a), A)
probe(
    "implicit differentiation, plain autograd (.backward-free torch.autograd.grad)",
    lambda a: torch.autograd.grad(ImplicitNewton.apply(a.requires_grad_()).sum(), a)[0],
    A.clone(),
)

# ------------------------------------------------- Newton-Krylov, nested loops
K = 6
N_CELLS = 40
conn = torch.stack([torch.arange(N_CELLS), torch.arange(N_CELLS) + 1], 1)  # 1D chain
N_NODES = N_CELLS + 1


STIFF = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])


def local_rows(theta):
    """Cell residual of -u'' + u + u**3 = 1 (P1, h = 1): SPD Jacobian."""
    return STIFF @ theta + 0.5 * (theta + theta**3) - 0.5


def residual(u):
    rows = tf.vmap(local_rows)(u[conn])
    return torch.zeros(N_NODES).index_add(0, conn.reshape(-1), rows.reshape(-1))


def apply_blocks(blocks, v):
    out = torch.einsum("cij,cj->ci", blocks, v[conn])
    return torch.zeros(N_NODES).index_add(0, conn.reshape(-1), out.reshape(-1))


def cg(blocks, b, tol=1e-12, maxiter=200):
    def cond(i, x, r, p, rs):
        return (i < maxiter) & (rs.sqrt() > tol)

    def body(i, x, r, p, rs):
        ap = apply_blocks(blocks, p)
        alpha = rs / (p @ ap)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = r @ r
        return i + 1, x, r, r + (rs_new / rs) * p, rs_new

    x0 = torch.zeros_like(b)
    return while_loop(cond, body, (torch.tensor(0), x0, b.clone(), b.clone(), b @ b))[1]


def newton_krylov(u0):
    def cond(i, u):
        return (i < 20) & (residual(u).norm() > 1e-10)

    def body(i, u):
        blocks = tf.vmap(tf.jacrev(local_rows))(u[conn])
        return i + 1, u - cg(blocks, residual(u))

    return while_loop(cond, body, (torch.tensor(0), u0))[1]


probe("Newton-Krylov: while(vmap(jacrev) blocks + CG while)", newton_krylov, torch.zeros(N_NODES))


def newton_unrolled_krylov(u0, n=8):
    u = u0
    for _ in range(n):
        blocks = tf.vmap(tf.jacrev(local_rows))(u[conn])
        u = u - cg(blocks, residual(u))
    return u


probe("Newton unrolled (8 steps) + CG while", newton_unrolled_krylov, torch.zeros(N_NODES))


def cg_fixed(blocks, b, n=60):
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rs = r @ r
    for _ in range(n):
        ap = apply_blocks(blocks, p)
        alpha = torch.where(rs > 1e-30, rs / (p @ ap), 0.0)
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = r @ r
        p = r + torch.where(rs > 1e-30, rs_new / rs, 0.0) * p
        rs = rs_new
    return x


def newton_while_cg_fixed(u0):
    def cond(i, u):
        return (i < 20) & (residual(u).norm() > 1e-10)

    def body(i, u):
        blocks = tf.vmap(tf.jacrev(local_rows))(u[conn])
        return i + 1, u - cg_fixed(blocks, residual(u))

    return while_loop(cond, body, (torch.tensor(0), u0))[1]


probe("Newton while + CG fixed (60 masked steps)", newton_while_cg_fixed, torch.zeros(N_NODES))


def cg_only(u):
    blocks = tf.vmap(tf.jacrev(local_rows))(u[conn])
    return cg(blocks, residual(u))


probe("one Newton step: vmap(jacrev) blocks + CG while", cg_only, torch.zeros(N_NODES))


if len(sys.argv) > 1:
    name, fn, args = PROBES[int(sys.argv[1])]
    run_probe(name, fn, *args)
    for name, status, detail in RESULTS:
        print(f"RESULT|{name}|{status}|{detail}", flush=True)
else:
    width = max(len(p[0]) for p in PROBES)
    for index, (name, _, _) in enumerate(PROBES):
        proc = subprocess.run(
            [sys.executable, __file__, str(index)], capture_output=True, text=True, timeout=900
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT|")]
        if lines:
            _, _, status, detail = lines[-1].split("|", 3)
        else:
            status, detail = "CRASH", f"process exit code {proc.returncode}"
        print(f"{name:<{width}}  {status:<22} {detail}", flush=True)
