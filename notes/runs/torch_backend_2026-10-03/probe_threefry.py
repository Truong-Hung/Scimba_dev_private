"""Threefry-2x32 written with plain torch int64 ops vs jax.prng.threefry_2x32."""
import numpy as np, torch, jax, jax.numpy as jnp
from jax._src import prng
M = 0xFFFFFFFF
def rotl(x, r): return ((x << r) | (x >> (32 - r))) & M
def threefry2x32(key, x0, x1):
    k0, k1 = key[0], key[1]; k2 = k0 ^ k1 ^ 0x1BD11BDA
    ks = [k0, k1, k2]
    R = [[13, 15, 26, 6], [17, 29, 16, 24]]
    x0 = (x0 + ks[0]) & M; x1 = (x1 + ks[1]) & M
    for i in range(5):
        for r in R[i % 2]:
            x0 = (x0 + x1) & M; x1 = rotl(x1, r) ^ x0
        x0 = (x0 + ks[(i + 1) % 3]) & M
        x1 = (x1 + ks[(i + 2) % 3] + i + 1) & M
    return x0, x1
key = np.array([123456789, 987654321], dtype=np.uint32)
cnt = np.arange(10, dtype=np.uint32)
ref = np.asarray(prng.threefry_2x32(jnp.asarray(key), jnp.asarray(cnt)))
k = torch.tensor(key.astype(np.int64)); c = torch.tensor(cnt.astype(np.int64))
a, b = threefry2x32(k, c[:5], c[5:])
out = torch.cat([a, b]).numpy().astype(np.uint32)
print("bit-identical to jax threefry_2x32:", np.array_equal(out, ref))
# under vmap and compile
f = torch.compile(lambda kk, cc: threefry2x32(kk, cc[:5], cc[5:]), fullgraph=True)
print("compiled identical:", np.array_equal(torch.cat(f(k, c)).numpy().astype(np.uint32), ref))
keys = torch.stack([k, k + 1])
v = torch.func.vmap(lambda kk: torch.cat(threefry2x32(kk, c[:5], c[5:])))(keys)
print("vmap over keys OK:", tuple(v.shape))
