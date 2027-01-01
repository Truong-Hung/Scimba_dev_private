import torch, torch.func as tf, warnings
warnings.filterwarnings("ignore")
import scimba
scimba.set_backend("torch")
torch.set_default_dtype(torch.float64)
W = torch.randn(5, 2)
X = torch.randn(4, 3, 2)
def u(x): return torch.tanh(W @ x).sum()
def run(name, f):
    torch._dynamo.reset()
    try:
        out = torch.compile(f, fullgraph=True)(X); ref = f(X)
        print(f"{name:55s} OK  {float((out-ref).abs().max()):.1e}")
    except Exception as e:
        print(f"{name:55s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:70]}")
run("torch.func: vmap(grad)", lambda X: tf.vmap(tf.grad(u))(X[0]))
run("torch.func: vmap(vmap(grad))", lambda X: tf.vmap(tf.vmap(tf.grad(u)))(X))
run("torch.func: vmap(vmap(jacrev))", lambda X: tf.vmap(tf.vmap(tf.jacrev(u)))(X))
run("scimba: vmap(grad)", lambda X: scimba.vmap(scimba.grad(u))(X[0]))
run("scimba: vmap(vmap(grad))", lambda X: scimba.vmap(scimba.vmap(scimba.grad(u)))(X))
run("scimba: vmap(vmap(jacrev))", lambda X: scimba.vmap(scimba.vmap(scimba.jacrev(u)))(X))
import numpy as np
C = np.array([0.5, 2.0])
def u_np_op(x): return torch.tanh(W @ (x * C)).sum()              # tensor * numpy (operator patch)
def u_asarray(x): return torch.tanh(W @ (x * scimba.xp.asarray(C))).sum()
def u_full(x): return torch.tanh(W @ x + scimba.xp.full((5,), 0.3)).sum()
def u_tensor_py(x): return torch.tanh(W @ x).sum() * scimba.xp.asarray(2.0)
for name, g in [("tensor * numpy", u_np_op), ("xp.asarray(numpy)", u_asarray), ("xp.full", u_full), ("xp.asarray(python float)", u_tensor_py)]:
    run(f"scimba: vmap(vmap(grad)), {name}", lambda X, g=g: scimba.vmap(scimba.vmap(scimba.grad(g)))(X))
