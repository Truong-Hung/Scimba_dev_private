"""What can torch.compile read during the trace? A size read from an int table."""
import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
table_np = np.array([3, 5, 2])
table_t = torch.as_tensor(table_np)
x = torch.arange(10.0)

def run(name, f):
    torch._dynamo.reset()
    try:
        out = torch.compile(f, fullgraph=True)(x)
        print(f"{name:55s} OK   {out.tolist()}")
    except Exception as e:
        print(f"{name:55s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:70]}")

run("numpy table captured, n = int(table.max())", lambda v: v[: min(512, int(table_np.max()))])
run("tensor table captured, n = int(table.max())", lambda v: v[: min(512, int(table_t.max()))])
run("tensor made inside from numpy, n = int(t.max())", lambda v: v[: min(512, int(torch.as_tensor(table_np).max()))])
run("numpy table captured, n used in torch.zeros", lambda v: v[:3] + torch.zeros(int(table_np[1]))[:3])
run("tensor table, n = table.shape[0] (shape only)", lambda v: v[: table_t.shape[0]])
