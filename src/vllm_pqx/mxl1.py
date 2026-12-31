"""The little-endian pqx-ext MXL1 side plane. No model or device imports."""

import hashlib
import struct
from dataclasses import dataclass

from .spec_ext import MXL1_RATES, require

KINDS = {"mxl1_trellis": "mxl1_trellis", "mxl1_plane": "mxl1_plane"}


def blocks(k, n):
    require(type(k) is type(n) is int and min(k, n) > 0 and k % 32 == n % 16 == 0
            and max(k, n, k*n//256) < 2**31, "invalid MXL1 dimensions")
    return k*n//512


def plane_bytes(k, n, span, exceptions):
    count = blocks(k, n)
    require(type(span) is type(exceptions) is int and 1 <= span <= 27 and 0 <= exceptions <= count
            and (not exceptions or span >= 3), "invalid MXL1 inventory")
    return 16 + 4*span + 72*((count+31)//32) + 16*exceptions


@dataclass(frozen=True)
class Plane:
    k: int
    n: int
    span: int
    exceptions: int
    digest: bytes

    def check(self, name, parts, rate):
        require(type(rate) in (int, float) and rate in MXL1_RATES, f"{name} invalid MXL1 bits_per_weight")
        words = plane_bytes(self.k, self.n, self.span, self.exceptions)//2
        require(parts == {"mxl1_trellis": ("I16", [self.k//16, self.n//16, int(rate*16)]),
                          "mxl1_plane": ("I16", [words])}, f"{name} invalid MXL1 planes")


def _pack(grid, table):
    """Recompute the rank's pair, span, pages and exceptions. Keep source S_e bits."""
    import numpy as np

    k32, n16, _ = grid.shape
    freq = np.bincount(grid.ravel(), minlength=256)
    used = np.flatnonzero(freq)
    lo, hi = int(used[0]), int(used[-1])
    require(114 <= lo <= hi <= 140, "MXL1 exponent outside [114,140]")
    a, b = sorted(used, key=lambda e: -freq[e])[:2] if len(used) > 1 else (lo, lo)
    unit = np.ldexp(1., used.astype(int)-127)
    require(((table[used] >= 3.53125*unit) & (table[used] <= np.float32(6*1.1/0.293886130554747)*unit)).all(),
            "invalid MXL1 S_e")
    header = struct.pack("<4s4BII", b"MXL1", lo, hi-lo+1, a, b, n16*16, k32*32)
    stretches = table[lo:hi+1].copy()
    stretches[freq[lo:hi+1] == 0] = 0
    rows = grid.reshape(-1, 16)
    pages = (len(rows)+31)//32
    rare = np.zeros(pages*32, dtype=bool)
    rare[:len(rows)] = ((rows != a) & (rows != b)).any(1)
    data = np.zeros((pages, 72), dtype="u1")
    counts = rare.reshape(-1, 32).sum(1)
    data[:, :4] = (counts.cumsum()-counts).astype("<u4").view("u1").reshape(-1, 4)
    data[:, 4:8] = np.packbits(rare, bitorder="little").reshape(-1, 4)
    bits = np.zeros((pages*32, 2), dtype="u1")
    bits[:len(rows)] = np.packbits(rows != a, axis=1, bitorder="little")
    bits[rare] = 0
    data[:, 8:] = bits.reshape(-1, 64)
    return header + stretches.tobytes() + data.tobytes() + rows[rare[:len(rows)]].tobytes()


def _unpack(raw):
    import numpy as np

    require(len(raw) >= 16, "short MXL1 header")
    magic, lo, span, a, b, n, k = struct.unpack_from("<4s4BII", raw)
    count = blocks(k, n)
    end = plane_bytes(k, n, span, 0)
    require(magic == b"MXL1" and 114 <= lo <= lo+span-1 <= 140 and end <= len(raw), "invalid MXL1 header")
    table = np.zeros(256, dtype="<f4")
    table[lo:lo+span] = np.frombuffer(raw, "<f4", span, 16)
    pages = np.frombuffer(raw, "u1", end-16-4*span, 16+4*span).reshape(-1, 72)
    rare = np.unpackbits(pages[:, 4:8], bitorder="little")[:count].astype(bool)
    exceptions = int(rare.sum())
    require(len(raw) == plane_bytes(k, n, span, exceptions), "invalid MXL1 exception length")
    selectors = np.unpackbits(pages[:, 8:], bitorder="little").reshape(-1, 16)[:count]
    rows = np.array([a, b], dtype="u1")[selectors]
    rows[rare] = np.frombuffer(raw, "u1", offset=end).reshape(-1, 16)
    return Plane(k, n, span, exceptions, hashlib.sha256(raw).digest()), rows.reshape(k//32, n//16, 16), table


def inspect_plane(raw):
    info, grid, table = _unpack(raw)
    require(_pack(grid, table) == raw, "noncanonical MXL1 plane")
    return info


def split_inventory(raw, source, rate):
    """Read the local dimensions and final exception prefix from the repacked plane. Append the rate and the source inventory."""
    _, _, span, _, _, n, k = struct.unpack_from("<4s4BII", raw)
    if (k, n) == (source.k, source.n):
        return ()
    last = plane_bytes(k, n, span, 0) - 72
    prefix, mask = struct.unpack_from("<II", raw, last)
    return k, n, span, prefix + mask.bit_count(), int(4 * rate), source.k, source.n, source.span, source.exceptions


def local_plane(raw, info, dim, ranges):
    """Slice the input groups (dim 0) or output groups (dim 1) of a verified plane."""
    import numpy as np

    require(hashlib.sha256(raw).digest() == info.digest, "MXL1 plane changed after validation")
    full, unit = ((info.k, 32), (info.n, 16))[dim]
    if ranges == ((0, full),):
        return raw
    require(ranges and all(0 <= a < b <= full and a % unit == b % unit == 0 for a, b in ranges),
            "unaligned MXL1 shard")
    _, grid, table = _unpack(raw)
    grid = grid.swapaxes(0, dim)
    return _pack(np.concatenate([grid[a//unit:b//unit] for a, b in ranges]).swapaxes(0, dim), table)
