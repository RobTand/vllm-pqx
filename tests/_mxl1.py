"""Scalar reference for the MXL1 ring, E2M1 rounding and exception rows."""

import struct
from collections import Counter

import numpy as np
import torch

from _urtq1 import decode_k4

WIDTHS = {10: [2, 3, 2, 3], 12: [3]*4, 13: [4, 3, 3, 3], 14: [3, 4, 3, 4], 15: [4, 4, 4, 3]}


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
    """Return [K,N]. Visit even significands first for ties."""
    levels = np.array([0, 1, 2, 4, .5, 1.5, 3, 6], dtype="f")
    out = np.empty((tr.shape[0]*16, tr.shape[1]*16), dtype="f")
    for i, j in np.ndindex(tr.shape[:2]):
        values, _ = decode_k4(tr[i, j].numpy().tobytes(), WIDTHS[tr.shape[2]//4])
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


class Plan:
    """Model the private clone and device copy of the frozen plan, including views into a slab."""

    def __init__(self, tr, plane):
        assert tr.is_contiguous() and tr.dtype == torch.int16 and plane.device.type == "cpu"
        self.tr = tr
        self.plane = plane.clone().to(tr.device, copy=True)
        self.calls = []

    def decode_into(self, out):
        out.copy_(matrix(self.tr, *read(self.plane)).T)

    def run_into(self, x, out):
        assert 0 < len(x) <= 2048 and x.is_contiguous() and x.dtype == torch.bfloat16
        assert out.dtype == torch.float32 and out.is_contiguous()
        self.calls.append(len(x))
        out.copy_(x.float() @ matrix(self.tr, *read(self.plane)))
