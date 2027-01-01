import torch, torch._dynamo as d, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from torch._dynamo.utils import counters
def f(x, n): return x * n
x = torch.ones(3)
for fg in (True, False):
    d.reset(); counters.clear(); d.config.recompile_limit = 2
    cf = torch.compile(f, fullgraph=fg)
    try:
        outs = [float(cf(x, n)[0]) for n in range(5)]
        print(f"fullgraph={fg}: no error, outputs {outs}, frames compiled {counters['stats']['unique_graphs']}")
    except Exception as e:
        print(f"fullgraph={fg}: {type(e).__name__}")
d.config.recompile_limit = 8
d.reset(); counters.clear()
cf = torch.compile(f, fullgraph=True)
for m in [3, 4, 5, 6]: cf(torch.ones(m), 2)
print("4 shapes, default dynamic: graphs", counters['stats']['unique_graphs'])
d.reset(); counters.clear()
cf = torch.compile(f, fullgraph=True, dynamic=False)
for m in [3, 4, 5, 6]: cf(torch.ones(m), 2)
print("4 shapes, dynamic=False: graphs", counters['stats']['unique_graphs'])
