"""Which static values does dynamo read concretely? n must be a Python int (range)."""
import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
import torch._dynamo
x = torch.arange(20.0)
table_np = np.array([4, 2]); table_t = torch.as_tensor(table_np); idx = np.array([0, 3, 5])
class Mesh:
    def __init__(self, n): self.n_cells = n
mesh = Mesh(table_np)

def loop_sum(v, n):
    out = v[0] * 0
    for i in range(n):  # needs a concrete n
        out = out + v[i]
    return out

cases = {
    "closure numpy, int(np.prod)": lambda v: loop_sum(v, int(np.prod(table_np))),
    "closure tensor, int(prod)": lambda v: loop_sum(v, int(torch.prod(table_t))),
    "object attr numpy, int(np.prod)": lambda v: loop_sum(v, int(np.prod(mesh.n_cells))),
    "index by numpy table": lambda v: v[idx].sum(),
    "index by torch.as_tensor(numpy)": lambda v: v[torch.as_tensor(idx)].sum(),
    "tensor * numpy": lambda v: (v[:2] * table_np).sum(),
    "tensor * torch.as_tensor(numpy)": lambda v: (v[:2] * torch.as_tensor(table_np)).sum(),
}
for flag in (True, False):
    torch._dynamo.config.trace_numpy = flag
    print(f"--- trace_numpy={flag}")
    for name, f in cases.items():
        torch._dynamo.reset()
        try:
            torch.compile(f, fullgraph=True)(x); print(f"  {name:35s} OK")
        except Exception as e:
            print(f"  {name:35s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:50]}")
