"""Exercise the actual Triton program under TRITON_INTERPRET=1 or on SM121."""

import os
from contextlib import nullcontext
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_pqx.mx import _indices, _project

BF = torch.bfloat16


def interpreter_rounding():
    """Triton 3.8 interprets the default FP32 -> BF16 cast by truncation. SM121 uses cvt.rn.

    Emulate that one instruction for finite inputs. Use integer ties-to-even here and PyTorch for the oracle.
    Explicit rounding modes use a different interpreter instruction. The GPU check uses Triton directly.
    """
    import numpy as np
    from triton.runtime.interpreter import TensorHandle, interpreter_builder

    cast = interpreter_builder.create_fp_trunc
    probe = TensorHandle(np.array([1 + 3*2**-9], dtype=np.float32), tl.float32)
    bits = cast(probe, tl.bfloat16).data.item()
    if bits == 0x3f81:
        return nullcontext()
    assert bits == 0x3f80, f"unexpected interpreter BF16 conversion {bits:#x}"
    print(f"Triton {triton.__version__} interpreter truncates BF16. Emulate cvt.rn.bf16 on CPU.", flush=True)

    def round_bf16(src, dst):
        if src.dtype.scalar != tl.float32 or dst.scalar != tl.bfloat16:
            return cast(src, dst)
        bits = src.data.view(np.uint32)
        rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return TensorHandle(rounded.astype(np.uint16), dst.scalar)

    return patch.object(interpreter_builder, "create_fp_trunc", round_bf16)


@triton.jit
def _offsets(Y, stride: tl.constexpr):
    i = tl.arange(0, 2)
    tl.store(Y + i[:, None] * 2 + i[None, :], _indices(i + 1048576, stride, i + 7))


def check_offsets(device):
    # Check large output, input and packed row offsets without allocating the planes.
    out = torch.empty(2, 2, device=device, dtype=torch.int64)
    for stride in (25600, 5120, 2560):
        _offsets[(1,)](out, stride)
        assert out.tolist() == [[r * stride + c for c in (7, 8)] for r in (1048576, 1048577)]
    print("PASS 64-bit MX offsets", flush=True)


def check(device, n, k):
    x = torch.eye(k, device=device, dtype=BF)
    if k > 128:
        x = torch.zeros(16, k, device=device, dtype=BF)
        x[:, 0], x[:, 128] = 1, 2**-9
        x[1, 128] = -1
        x[2:4] = 0
        x[2, 32], x[3, 64] = 1, 1
        x[5:, 195] = torch.arange(11, device=device)
    rows = len(x)
    a = torch.arange(n * k, device=device).reshape(n, k)
    codes = (a + a // k) % 11 - 5
    exps = (torch.arange(n//32, device=device)[:, None] + torch.arange(k//32, device=device)) % 5 - 2
    if k > 128:
        codes[0, [0, 32, 64, 128]] = 1
        exps[0, 0], exps[0, 1], exps[0, 2], exps[0, 4] = 0, -124, 119, 0
    codes = codes.to(torch.float8_e4m3fn)
    dense = torch.empty(rows, n, device=device)
    bn, bk = min(64, n), min(128, k)
    _project[(rows//16, n//bn)](x, codes.view(torch.uint8), (127+exps).byte(), dense, None, None, None, None,
                                 rows, 0, 1, k, n, -1, 0, 16, bn, bk)
    assert torch.equal(dense, x.float() @ (codes.float() * (2.**exps).repeat_interleave(32, 0).repeat_interleave(32, 1)).T)
    if k > 128:
        assert dense[1:5, 0].tolist() == [0, 2**-124, 2**119, 1 + 2**-9]
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=device)
    size = n*k//2 + max(256, n*k//32)
    slab = torch.zeros(4*size, dtype=torch.uint8, device=device)
    offsets = torch.tensor([-1, size], device=device)
    expected = []
    for i in range(3):
        idx = (a + a // k + i) % 16
        exps = (a[:, ::32] // 32 + i) % 5 - 2
        if k > 128:
            idx[0, [0, 32, 64, 128, 195]] = torch.tensor([2, 2, 2, 2, 0], device=device)
            exps[0, 0], exps[0, 1], exps[0, 2], exps[0, 4] = 0, -126, 125, 0
        p = (1+i)*size
        slab[p:p+n*k//2] = (idx[:, ::2] + 16 * idx[:, 1::2]).flatten()
        slab[p+n*k//2:p+n*k//2+n*k//32] = (127+exps).flatten()
        expected.append(x.float() @ (levels[idx] * (2.**exps).repeat_interleave(32, 1)).T)
    # A slot for another codec and extra padded blocks must leave the first row unchanged.
    slots = torch.arange(rows, device=device, dtype=torch.int32)
    slots[0] = rows
    order = torch.cat((slots, slots[:16]))
    ids = torch.ones(rows//16 + 1, device=device, dtype=torch.int32)
    count = torch.tensor([rows], device=device, dtype=torch.int32)
    for role in (0, 1, 2):
        want = torch.cat(expected[:2], dim=1) if role == 0 else expected[2].clone()
        if role != 2:
            want = want.to(BF).float()
        if k > 128:
            assert want[1:5, 0].tolist() == [0, 2**-126, 2**125, 1 + (2**-9 if role == 2 else 0)]
        want[0] = -77
        for grouped in (False, True):
            out = torch.full(want.shape, -77, device=device, dtype=BF if role == 0 else torch.float32)
            blocks = ids if grouped else (slots != rows).long()
            _project[(blocks.numel(), want.shape[1]//bn)](
                x, slab, slab[n*k//2:], out, offsets, blocks, order if grouped else None, count if grouped else None,
                rows, 2, 1, k, n, role, size, 16, bn, bk)
            torch.testing.assert_close(out.float(), want, rtol=0, atol=0, msg=lambda s: f"{role=} {grouped=} {s}")
    print(f"PASS {device} N={n} K={k} MXFP8, MXFP4 direct and grouped", flush=True)


if __name__ == "__main__":
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    check_offsets(device)
    for n, k in ((32, 32), (64, 128)):
        check(device, n, k)
    with interpreter_rounding() if device == "cpu" else nullcontext():
        check(device, 128, 256)
