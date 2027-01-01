import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
import torch._dynamo
x = torch.arange(20.0)
table_np = np.array([4, 2])

def loop_sum(v, n):
    out = v[0] * 0
    for i in range(n):
        out = out + v[i]
    return out

@torch.compiler.assume_constant_result
def total(a):
    return int(np.prod(a))

class Mesh:
    def __init__(self, n): self.n_cells = n
    @property
    def n_cells_total(self):
        return _n_total(self.n_cells)

@torch.compiler.assume_constant_result
def _n_total(n):
    return int(np.prod(n))

mesh = Mesh(table_np)
class Mesh2:
    def __init__(self, n): self.n_cells = n
    @torch.compiler.assume_constant_result
    def n_cells_total(self):
        return int(np.prod(self.n_cells))
mesh2 = Mesh2(table_np)

for name, f in {
    "assume_constant_result on a function of the numpy": lambda v: loop_sum(v, total(table_np)),
    "property calling such a function": lambda v: loop_sum(v, mesh.n_cells_total),
    "method itself decorated": lambda v: loop_sum(v, mesh2.n_cells_total()),
}.items():
    torch._dynamo.reset()
    try:
        out = torch.compile(f, fullgraph=True)(x); print(f"{name:52s} OK {float(out)}")
    except Exception as e:
        print(f"{name:52s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:60]}")
