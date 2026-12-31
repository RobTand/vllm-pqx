"""SM121 A16 projections. Each tile reads the original MX codes and UE8M0 bytes."""

import torch
import triton
import triton.language as tl

from .runtime_contract import aligned_slab_slot, dsv41_native_bytes
from .spec_ext import MXFP4, require


@triton.jit
def _indices(row, stride: tl.constexpr, col):
    # An activation or a weight plane can span more than 2^31 elements.
    return row.to(tl.int64)[:, None] * stride + col.to(tl.int64)[None, :]


@triton.jit(do_not_specialize=["rows"])
def _project(X, W, S, Y, Offsets, Experts, Slots, Count, rows, E: tl.constexpr, TOPK: tl.constexpr,
             K: tl.constexpr, N: tl.constexpr, ROLE: tl.constexpr, STRIDE: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    block, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    m = block * BM + tl.arange(0, BM)
    if E:
        if Slots is not None:
            if block * BM >= tl.load(Count):
                return
            m = tl.load(Slots + m)
            m = tl.where(m < 0, rows, m)
        else:
            m = tl.where(tl.arange(0, BM) == 0, block, rows)
        expert = tl.load(Experts + block)
        offset = tl.load(Offsets + expert, (expert >= 0) & (expert < E), -1)
        if offset < 0:
            return
        if ROLE == 0:
            offset += (tile // (N // BN)) * STRIDE
        else:
            offset += 2 * STRIDE
        W += offset
        S += offset
    n = (tile % (N // BN)) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for b in range(K // BK):
        k = b * BK + tl.arange(0, BK)
        a = tl.load(X + _indices(m // TOPK, K, k), m[:, None] < rows, 0)
        g = b * (BK // 32) + tl.arange(0, BK // 32)
        if E:
            p = b * (BK // 2) + tl.arange(0, BK // 2)
            w = tl.load(W + _indices(n, K // 2, p))
            s = tl.load(S + _indices(n, K // 32, g))
            acc = tl.dot_scaled(a, None, "bf16", tl.trans(w), s, "e2m1", acc)
        else:
            w = tl.load(W + _indices(n, K, k)).to(tl.float8e4nv, bitcast=True)
            s = tl.load(S + _indices(n // 32, K // 32, g))
            acc = tl.dot_scaled(a, None, "bf16", tl.trans(w), s, "e4m3", acc)
    if ROLE == 0:
        tl.store(Y + _indices(m, 2 * N, tile * BN + tl.arange(0, BN)), acc, m[:, None] < rows)
    else:
        if ROLE == 1:
            acc = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(Y + _indices(m, N, n), acc, m[:, None] < rows)


def project(x, weight, scale, out, *, routing=None, role=-1):
    """For routed projections, write only the slots that belong to this rank and codec."""
    require(x.is_cuda and torch.cuda.get_device_capability(x.device) == (12, 1), "DSV4.1 MX requires SM121")
    require(out.is_contiguous() and not x.is_neg(), "invalid MX activation or output storage")
    rows, width = out.shape
    if not rows:
        return
    n, k = width // 2 if role == 0 else width, x.shape[1]
    slots = count = experts = offsets = None
    groups, topk, stride = 0, 1, 0
    bm = 16
    blocks = triton.cdiv(rows, bm)
    if routing is not None:
        offsets, experts, slots, count, topk = routing
        groups = offsets.numel()
        blocks = rows if slots is None else experts.numel()
        scale = weight[aligned_slab_slot(n * k // 2):]
        stride = dsv41_native_bytes(MXFP4, k, n)
    bn = 64 if n % 64 == 0 else 32
    bk = 128 if k % 128 == 0 else 32
    _project[(blocks, width // bn)](x.contiguous(), weight, scale, out, offsets, experts, slots, count,
                                   rows, groups, topk, k, n, role, stride, bm, bn, bk)
