"""Time torch.compile on the pieces of one ENG step of the PINN prototype.

Run: SCIMBA_BACKEND=torch python compile_pieces.py <piece>
piece: loss | grad | step
"""

import sys
import time

import scimba
from pinn_eng_prototype_objects import build

piece = sys.argv[1]
pinn, space, sampler, key = build()
key, sample = sampler.sample(key, 2000, 3000)
if piece == "loss":
    fn = scimba.jit(lambda s, d: pinn.evaluate_loss(s, d))
    args = (space, sample)
elif piece == "grad":
    fn = scimba.jit(lambda s, d: pinn.grad_loss_function(s, d))
    args = (space, sample)
else:
    one_step = pinn.build_one_step_optim(2000, 3000)
    fn = one_step
    args = (space, key, pinn.optimizer)
t0 = time.perf_counter()
out = fn(*args)
scimba.block_until_ready(out)
t1 = time.perf_counter()
out = fn(*args)
scimba.block_until_ready(out)
t2 = time.perf_counter()
print(f"{scimba.get_backend()} {piece}: first call {t1 - t0:.1f} s, second {1e3 * (t2 - t1):.1f} ms")
