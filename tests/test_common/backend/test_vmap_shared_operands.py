"""Products under vmap with an operand the vmap does not batch, and torch's gemm guard.

What has to hold:

* ``einsum`` under ``vmap``, an operand shared by the whole batch: the same
  values and derivatives on JAX and torch, nested vmaps included;
* on torch, the shared operand is not copied once per batch element (torch's
  ``bmm`` batching rule would; the hat peels the vmap level);
* on torch, a ``(1, c)`` operand of ``mm`` / ``bmm`` with strides ``(1, 1)``
  (``v.mT`` of a contiguous column, what ``BmmBackward0`` multiplies by) is
  handed to the gemm as a row-major view of the same memory: Accelerate's
  DGEMM reads past the end of the other layout (segfault, macOS).
"""

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import scimba

rng = np.random.default_rng(3)
P, N_OUT, N_IN, B, M = 40, 5, 4, 6, 3
KERNEL = rng.standard_normal((P, N_OUT, N_IN))
FIELDS = rng.standard_normal((B, P, N_IN))
KERNELS = rng.standard_normal((M, P, N_OUT, N_IN))
FIELDS_M = rng.standard_normal((M, B, P, N_IN))
MU = rng.uniform(0.5, 1.5, 7)
KEYS = rng.standard_normal((9, 7, 2, 3))
QUERIES = rng.standard_normal((B, 7, 2, 3))


def per_pair(kernel, fields):
    return scimba.vmap(lambda h: scimba.xp.einsum("poi,pi->po", kernel, h))(fields)


def test_einsum_with_a_shared_operand_under_vmap(both):
    both(per_pair, KERNEL, FIELDS)
    both(lambda k, h: scimba.vmap(per_pair)(k, h), KERNELS, FIELDS_M)
    both(
        lambda mu, k, q: scimba.vmap(
            lambda q1: scimba.xp.einsum("n,nhd,knhd->hk", mu, q1, k)
        )(q),
        MU,
        KEYS,
        QUERIES,
    )
    # the shared operand batched, the other one shared
    both(
        lambda k, h: scimba.vmap(lambda k1: scimba.xp.einsum("poi,pi->po", k1, h))(k),
        KERNELS[0:1].repeat(B, 0),
        FIELDS[0],
    )


def test_einsum_with_a_shared_operand_differentiates(both):
    def loss(kernel, fields):
        return scimba.xp.sum(per_pair(kernel, fields) ** 2)

    both(lambda k, h: scimba.grad(loss, argnums=(0, 1))(k, h), KERNEL, FIELDS)
    both(
        lambda k, h: scimba.jvp(lambda kk: loss(kk, h), (k,), (scimba.xp.sin(k),)),
        KERNEL,
        FIELDS,
    )
    x = rng.standard_normal(N_IN)
    both(
        lambda k, h, xx: scimba.hessian(
            lambda y: scimba.xp.sum(per_pair(k, h * y) ** 3)
        )(xx),
        KERNEL,
        FIELDS,
        x,
    )


class _LargestTensor(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for o in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(o, torch.Tensor):
                self.largest = max(self.largest, o.numel())
        return out


def test_torch_einsum_under_vmap_does_not_copy_the_shared_operand():
    scimba.set_backend("torch")
    kernel = torch.as_tensor(rng.standard_normal((300, 16, 16)))
    fields = torch.as_tensor(rng.standard_normal((50, 300, 16)))
    mode = _LargestTensor()
    with mode:
        out = per_pair(kernel, fields)
    torch.testing.assert_close(out, torch.einsum("poi,bpi->bpo", kernel, fields))
    # torch.einsum alone expands the kernel to (50, 300, 16, 16): 3.84M values,
    # against 0.24M for the fields and the output
    assert mode.largest <= max(kernel.numel(), fields.numel()), mode.largest


def test_torch_gemm_restrides_a_size_one_row():
    scimba.set_backend("torch")
    from scimba._backends import _torch

    # the guard replaces the CPU kernels of mm/bmm only: pin the tensors there,
    # whatever the default device of the process (cuda once scimba_torch is imported)
    column = torch.as_tensor(rng.standard_normal((5, 16, 1)), device="cpu")
    row = column.mT  # (5, 1, 16), strides (16, 1, 1)
    assert row.stride() == (16, 1, 1)
    fixed = _torch._canonical_size_one_rows(row)
    assert fixed.stride() == (16, 16, 1)
    assert fixed.data_ptr() == row.data_ptr()
    assert torch.equal(fixed, row)

    seen = []
    original = _torch._canonical_size_one_rows

    def counted(t):
        out = original(t)
        seen.append((t.stride(), out.stride()))
        return out

    _torch._canonical_size_one_rows = counted
    try:
        left = torch.as_tensor(rng.standard_normal((5, 45, 1)), device="cpu")
        torch.testing.assert_close(torch.bmm(left, row), left * row)
        torch.testing.assert_close(torch.mm(left[0], row[0]), left[0] * row[0])
        # the backward of a batched matrix-vector product makes that call
        a = torch.as_tensor(
            rng.standard_normal((5, 45, 16)), device="cpu"
        ).requires_grad_()
        x = torch.as_tensor(rng.standard_normal((5, 16)), device="cpu").requires_grad_()
        torch.func.vmap(torch.mv)(a, x).sum().backward()
        torch.testing.assert_close(a.grad, x[:, None, :].expand(5, 45, 16))
    finally:
        _torch._canonical_size_one_rows = original
    assert ((16, 1, 1), (16, 16, 1)) in seen
