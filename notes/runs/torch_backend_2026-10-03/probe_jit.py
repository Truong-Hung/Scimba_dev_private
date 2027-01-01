import torch, torch._dynamo as d, warnings
warnings.filterwarnings("ignore")
c = d.config
print("recompile_limit", getattr(c, "recompile_limit", None), "fail_on_limit", hasattr(c, "fail_on_recompile_limit_hit"))
n_traces = 0
def f(x, n):
    global n_traces; n_traces += 1
    return x * n
cf = torch.compile(f, fullgraph=True)
x = torch.ones(3)
for n in [2, 3, 4, 5]:
    cf(x, n)
print("int arg, default: traces for 4 values =", n_traces)
n_traces = 0; d.reset()
cf = torch.compile(f, fullgraph=True, dynamic=False)
for n in [2, 3, 4, 5]:
    cf(x, n)
print("int arg, dynamic=False: traces =", n_traces)
# shapes
n_traces = 0; d.reset()
cf = torch.compile(f, fullgraph=True)
for m in [3, 4, 5]:
    cf(torch.ones(m), 2)
print("shape change, default: traces =", n_traces)
n_traces = 0; d.reset()
cf = torch.compile(f, fullgraph=True, dynamic=False)
for m in [3, 4, 5]:
    cf(torch.ones(m), 2)
print("shape change, dynamic=False: traces =", n_traces)
# recompile limit behaviour
d.reset(); c.recompile_limit = 2; n_traces = 0
cf = torch.compile(f, fullgraph=True, dynamic=False)
for n in range(5):
    cf(x, n)
print("limit 2, 5 values: traces =", n_traces, "(eager fallback beyond the limit if > 2)")
c.fail_on_recompile_limit_hit = True; d.reset(); n_traces = 0
cf = torch.compile(f, fullgraph=True, dynamic=False)
try:
    for n in range(5): cf(x, n)
    print("no error")
except Exception as e:
    print("fail_on_recompile_limit_hit ->", type(e).__name__)
