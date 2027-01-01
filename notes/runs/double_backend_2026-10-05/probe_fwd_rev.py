"""The FEM cell pattern: vmap(cells) . jacfwd(test coeffs) . vmap(points) . grad(solution)."""
import torch, torch.func as tf, warnings
warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
W = torch.randn(4, 2)
P = torch.randn(3, 5, 2)  # cells x points x dim

def phi(x):                       # 4 "basis functions" at x
    return torch.tanh(W @ x)

def cell_rows(points, grad_mode):
    def integrals(c):             # c: test coefficients (4,)
        def at(x):
            u = lambda y: (phi(y) * 1.3).sum()          # "solution"
            v = lambda y: (phi(y) * c).sum()            # test function, linear in c
            gu = grad_mode(u)(x); gv = grad_mode(v)(x)
            return (gu * gv).sum()
        return tf.vmap(at)(points).sum()
    return tf.jacfwd(integrals)(torch.zeros(4))

def run(name, grad_mode):
    torch._dynamo.reset()
    f = lambda P: tf.vmap(lambda pts: cell_rows(pts, grad_mode))(P)
    try:
        out = torch.compile(f, fullgraph=True)(P); print(f"{name:40s} OK  {float((out-f(P)).abs().max()):.1e}")
    except Exception as e:
        print(f"{name:40s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:70]}")
run("jacfwd over grad (reverse)", tf.grad)
run("jacfwd over jacrev", lambda g: tf.jacrev(g))
run("jacfwd over jacfwd (forward)", lambda g: tf.jacfwd(g))
print("--- reductions")
pts = P[0]
def integrals_factory(inner_vmap, grad_mode=tf.grad):
    def integrals(c):
        def at(x):
            v = lambda y: (phi(y) * c).sum()
            return grad_mode(v)(x).sum()
        return (tf.vmap(at)(pts) if inner_vmap else at(pts[0])).sum()
    return integrals
cases = {
    "jacfwd(vmap(grad)) (no outer vmap)": lambda P: tf.jacfwd(integrals_factory(True))(torch.zeros(4)),
    "jacfwd(grad) (no vmap at all)": lambda P: tf.jacfwd(integrals_factory(False))(torch.zeros(4)),
    "vmap(jacfwd(grad)) (outer vmap only)": lambda P: tf.vmap(lambda p: tf.jacfwd(integrals_factory(False))(p[0, :4] * 0 + torch.zeros(4)))(P),
    "jacrev(vmap(grad)) (reverse instead of jacfwd)": lambda P: tf.jacrev(integrals_factory(True))(torch.zeros(4)),
}
for name, f in cases.items():
    torch._dynamo.reset()
    try:
        out = torch.compile(f, fullgraph=True)(P); print(f"{name:48s} OK")
    except Exception as e:
        msg = str(e)
        tag = "InferenceMode assert" if "inference" in msg.lower() else msg.splitlines()[0][:60]
        print(f"{name:48s} FAIL {tag}")
