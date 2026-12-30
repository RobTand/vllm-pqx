"""Exercise the actual Triton program under TRITON_INTERPRET=1 or on SM121."""

import os

import torch

from vllm_pqx.mx import _project

BF = torch.bfloat16


def check(device, n, k):
    # The identity input selects successive columns. Different rows and blocks use different powers of two.
    x = torch.eye(k, device=device, dtype=BF)
    a = torch.arange(n * k, device=device).reshape(n, k)
    codes = ((a + a // k) % 11 - 5).to(torch.float8_e4m3fn)
    exps = torch.arange(n*k//1024, device=device).reshape(n//32, k//32) % 4 - 2
    dense = torch.empty(k, n, device=device)
    bn, bk = min(64, n), min(128, k)
    _project[(k//16, n//bn)](x, codes.view(torch.uint8), (127+exps).byte(), dense, None, None, None, None,
                              k, 0, 1, k, n, -1, 0, 16, bn, bk)
    assert torch.equal(dense, (codes.float() * (2.**exps).repeat_interleave(32, 0).repeat_interleave(32, 1)).T)
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=device)
    size = n*k//2 + max(256, n*k//32)
    slab = torch.zeros(4*size, dtype=torch.uint8, device=device)
    offsets = torch.tensor([-1, size], device=device)
    expected = []
    for i in range(3):
        idx = (a + a // k + i) % 16
        exps = (a[:, ::32] // 32 + i) % 5 - 2
        p = (1+i)*size
        slab[p:p+n*k//2] = (idx[:, ::2] + 16 * idx[:, 1::2]).flatten()
        slab[p+n*k//2:p+n*k//2+n*k//32] = (127+exps).flatten()
        expected.append((levels[idx] * (2.**exps).repeat_interleave(32, 1)).T)
    # A remote expert and extra padded blocks must leave the first row unchanged.
    slots = torch.arange(k, device=device, dtype=torch.int32)
    slots[0] = k
    order = torch.cat((slots, slots[:16]))
    ids = torch.ones(k//16 + 1, device=device, dtype=torch.int32)
    count = torch.tensor([k], device=device, dtype=torch.int32)
    for role in (0, 1, 2):
        want = torch.cat(expected[:2], dim=1) if role == 0 else expected[2].clone()
        want[0] = -77
        for grouped in (False, True):
            out = torch.full(want.shape, -77, device=device, dtype=BF if role == 0 else torch.float32)
            blocks = ids if grouped else (slots != k).long()
            _project[(blocks.numel(), want.shape[1]//bn)](
                x, slab, slab[n*k//2:], out, offsets, blocks, order if grouped else None, count if grouped else None,
                k, 2, 1, k, n, role, size, 16, bn, bk)
            torch.testing.assert_close(out.float(), want, rtol=0, atol=0, msg=lambda s: f"{role=} {grouped=} {s}")
    print(f"PASS {device} N={n} K={k} MXFP8, MXFP4 direct and grouped", flush=True)


if __name__ == "__main__":
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    for n, k in ((32, 32), (64, 128)):
        check(device, n, k)
