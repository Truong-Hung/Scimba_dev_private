"""Does torch.compile + torch.func keep the backward of an autograd.Function?"""
import torch, warnings
warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)

class Clip(torch.autograd.Function):
    generate_vmap_rule = True
    @staticmethod
    def forward(x): return x.clone()
    @staticmethod
    def setup_context(ctx, inputs, output): pass
    @staticmethod
    def backward(ctx, g): return g.clamp(-1.0, 1.0)

def loss(x): return (10.0 * Clip.apply(x)).sum()
x = torch.randn(4)
eager = torch.func.grad(loss)(x)
compiled = torch.compile(torch.func.grad(loss), fullgraph=True)(x)
print(torch.__version__, "eager grad", eager.tolist(), "compiled grad", compiled.tolist(),
      "-> rule kept" if torch.allclose(eager, compiled) else "-> RULE IGNORED")
