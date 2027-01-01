"""Scalar reference for the MXL1 ring, E2M1 rounding and exception rows, and CPU stand-ins for the two frozen plans."""

import hashlib
import json
import math
import struct
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from _urtq1 import decode_k4
from vllm_pqx import ops
from vllm_pqx.runtime_contract import MXL1_RUNTIME_CONTRACT

# The pin of the producer. A change of the contract must change this line.
CONTRACT_SHA256 = "96bcc12a6a0f3bff242d65bb9e3d5846f1fd7476673cd10f9d4b07923e2c2e35"
WIDTHS = {10: [2, 3, 2, 3], 12: [3]*4, 13: [4, 3, 3, 3], 14: [3, 4, 3, 4], 15: [4, 4, 4, 3]}


def contract_digest():
    return hashlib.sha256(json.dumps(MXL1_RUNTIME_CONTRACT, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack(scales, table):
    n, k32 = scales.shape
    freq = Counter(map(int, scales.flat))
    lo, hi = min(freq), max(freq)
    a, b = (sorted(freq, key=lambda e: (-freq[e], e))*2)[:2]
    buf = bytearray(struct.pack("<4s4BII", b"MXL1", lo, hi-lo+1, a, b, n, k32*32))
    for e in range(lo, hi+1):
        buf.extend(struct.pack("<f", table[e] if e in freq else 0))
    extra = bytearray()
    blocks = scales.T.reshape(-1, 16)
    for start in range(0, len(blocks), 32):
        prefix, mask, words = len(extra)//16, 0, [0]*32
        for i, row in enumerate(blocks[start:start+32]):
            if set(row) - {a, b}:
                mask |= 1 << i
                extra.extend(row.tobytes())
            else:
                words[i] = sum(1 << c for c, e in enumerate(row) if e != a)
        buf.extend(struct.pack("<II32H", prefix, mask, *words))
    return torch.frombuffer(buf + extra, dtype=torch.int16)


def read(plane):
    buf = plane.numpy().tobytes()
    _, lo, span, a, b, n, k = struct.unpack_from("<4s4BII", buf)
    table = dict(enumerate(struct.unpack_from(f"<{span}f", buf, 16), lo))
    start = 16 + 4*span
    blocks = k*n//512
    base = start + 72*((blocks+31)//32)
    scales = np.empty((blocks, 16), dtype="u1")
    for i, row in enumerate(scales):
        page, j = divmod(i, 32)
        prefix, mask, *bits = struct.unpack_from("<II32H", buf, start+72*page)
        if mask & (1 << j):
            index = prefix + (mask % (1 << j)).bit_count()
            row[:] = struct.unpack_from("16B", buf, base+16*index)
        else:
            row[:] = [b if bits[j] & (1 << c) else a for c in range(16)]
    return scales.reshape(k//32, n).T, table


def matrix(tr, scales, table):
    """Return [K,N] for the bytes of this call. Equal bytes decode once."""
    return _matrix(tr.numpy().tobytes(), tr.shape, scales.tobytes(), tuple((e, table[e]) for e in np.unique(scales).tolist())).clone()


@lru_cache(maxsize=None)
def _matrix(raw, shape, scales, table):
    """Visit even significands first for ties."""
    tr, table = np.frombuffer(raw, "<i2").reshape(shape), dict(table)
    scales = np.frombuffer(scales, "u1").reshape(16*shape[1], -1)
    levels = np.array([0, 1, 2, 4, .5, 1.5, 3, 6], dtype="f")
    out = np.empty((shape[0]*16, shape[1]*16), dtype="f")
    for i, j in np.ndindex(shape[:2]):
        values, _ = decode_k4(tr[i, j].tobytes(), WIDTHS[shape[2]//4])
        e = scales[16*j:16*j+16, i//2]
        unit = np.exp2(e.astype("f")-127)
        scaled = values.astype("f") * np.array([table[v] for v in e], dtype="f") / unit
        mag = levels[np.abs(np.abs(scaled[:, :, None])-levels).argmin(2)]
        out[16*i:16*i+16, 16*j:16*j+16] = np.where(mag == 0, 0, np.copysign(mag*unit, scaled))
    return torch.from_numpy(out)


def source(name, k, n, q, seed=0):
    tr = np.random.default_rng(seed).integers(-32768, 32768, (k//16, n//16, 4*q), dtype="<i2")
    scales = np.full((n, k//32), 124, dtype="u1")
    scales[1::2] = 125
    scales[n//2:, k//64:] += 1
    scales[0, 0] = 122
    table = {e: (3.53125 if e == 122 else 4.25)*2.**(e-127) for e in np.unique(scales).tolist()}
    planes = {name+".mxl1_trellis": torch.from_numpy(tr), name+".mxl1_plane": pack(scales, table)}
    return planes, matrix(torch.from_numpy(tr), scales, table)


def _device_copy(tr, plane):
    """What both constructors do with one pair: refuse a capture, check the host plane, and copy it one time."""
    if ops._capturing(tr):
        raise RuntimeError("MXL1: a plan cannot be made during graph capture")
    assert tr.is_contiguous() and tr.dtype == torch.int16 and plane.device.type == "cpu" and plane.dtype == torch.int16
    assert struct.unpack_from("<4s4BII", plane.numpy().tobytes())[-2:] == (16*tr.shape[1], 16*tr.shape[0])
    return plane.clone().to(tr.device, copy=True)


class Plan:
    """Mxfp4LatticePlan. It decodes the live planes, including views into a slab, in each call."""

    def __init__(self, tr, plane):
        self.tr, self.plane, self.calls = tr, _device_copy(tr, plane), []

    def resident_tensors(self):
        return [self.tr, self.plane]

    def decode_into(self, out):
        out.copy_(matrix(self.tr, *read(self.plane)).T)

    def run_into(self, x, out):
        assert 0 < len(x) <= 2048 and x.is_contiguous() and x.dtype == torch.bfloat16
        assert out.dtype == torch.float32 and out.is_contiguous()
        self.calls.append(len(x))
        out.copy_(x.float() @ matrix(self.tr, *read(self.plane)))


class MoePlan:
    """Mxfp4MoePlan. It writes one FP32 term for each active slot of its own experts and leaves the other slots alone."""

    def __init__(self, trellises, planes, g2l, H, I, topk, limit=10.0, round_expert_bf16=True):
        self.E, rest = divmod(len(trellises), 3)
        assert self.E and not rest and len(planes) == len(trellises) and min(H, I) > 0 and H % 32 == I % 32 == 0 and 1 <= topk <= 32
        assert all(tr.shape[:2] == ((I//16, H//16) if i % 3 == 2 else (H//16, I//16)) for i, tr in enumerate(trellises))
        assert g2l.dtype == torch.int64 and g2l.ndim == 1 and g2l.is_contiguous() and g2l.device == trellises[0].device
        assert sorted(i for i in g2l.tolist() if i != -1) == list(range(self.E))
        assert type(limit) is float and math.isfinite(limit) and limit >= 0 and type(round_expert_bf16) is bool
        self.trellises, self.planes = list(trellises), [_device_copy(*pair) for pair in zip(trellises, planes)]
        self.g2l, self.table = g2l, torch.zeros(3*64*self.E, dtype=torch.uint8, device=g2l.device)
        self.H, self.I, self.topk, self.limit, self.rounds, self.calls = H, I, topk, limit, round_expert_bf16, []

    def resident_tensors(self):
        return [*self.trellises, *self.planes, self.g2l, self.table]

    def workspace_bytes(self, rows):
        """Expert offsets, two words and the BF16 midpoint of each slot of a pass. Each part starts on 256 bytes."""
        slots = min(rows, 2048)*self.topk
        return sum(-(-size // 256)*256 for size in (4*(self.E+1), 8*slots, 2*slots*self.I)) if rows else 0

    def expert(self, e):
        return [matrix(tr, *read(plane)) for tr, plane in zip(self.trellises[3*e:3*e+3], self.planes[3*e:3*e+3])]

    def run_into(self, x, ids, weights, terms, work):
        m = len(x)
        assert all(t.is_contiguous() and not t.is_neg() for t in (x, ids, weights, terms, work))
        assert m and x.shape == (m, self.H) and x.dtype in (torch.half, torch.bfloat16)
        assert ids.shape == weights.shape == (m, self.topk) and ids.dtype in (torch.int32, torch.int64)
        assert weights.dtype in (torch.half, torch.bfloat16, torch.float32)
        assert terms.shape == (m*self.topk, self.H) and terms.dtype == torch.float32
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.numel() >= self.workspace_bytes(m)
        self.calls.append(m)
        work.fill_(0xa5)  # A peer on the same stream may use these bytes before and after this call.
        ids, weights = ids.flatten().long(), weights.flatten().float()
        known = (ids >= 0) & (ids < len(self.g2l)) & (weights != 0)
        local = torch.where(known, self.g2l[ids.clamp(0, len(self.g2l)-1)], -1)
        for e in range(self.E):
            slots = (local == e).nonzero().flatten()
            if not len(slots):
                continue
            w1, w3, w2 = self.expert(e)
            rows = x[slots // self.topk].float()
            gate, up = (rows @ w1).bfloat16().float(), (rows @ w3).bfloat16().float()
            if self.limit:
                gate, up = gate.clamp(max=self.limit), up.clamp(-self.limit, self.limit)
            act = (torch.nn.functional.silu(gate)*up*weights[slots, None]).bfloat16()
            y = act.float() @ w2
            terms[slots] = y.bfloat16().float() if self.rounds else y
