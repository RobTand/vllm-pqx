"""Independent bitstream and checkpoint fixtures for URTQ1."""

import json
import struct
from pathlib import Path

import numpy as np
import torch

from _checkpoint import descriptors, write
from vllm_pqx.spec_ext import URTQ1_MARKER

ASSETS = Path(__file__).parent / "fixtures" / "urtq1"
RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
DTYPES = {"I16": torch.int16, "I32": torch.int32, "F16": torch.float16,
          "BF16": torch.bfloat16, "F32": torch.float32}


def descriptor(rate, scale="fp16"):
    return dict(quant_format="urtq1", codebook="urtq1_cubic", bits_per_weight=rate,
                rotation=dict(kind="none", block_size=0, sides="none", scale_dtype=scale))


def payload(name, k=16, n=32, rate=6.5, scale="fp16", seed=15, gain=1.0):
    rng = np.random.default_rng(seed)
    words = int(16 * rate)
    tiles = rng.integers(-32768, 32768, (k // 16, n // 16, words), dtype="<i2")
    u = torch.tensor(rng.integers(-3, 4, k) / 4, dtype=torch.float32) * gain
    v = torch.tensor(rng.integers(-3, 4, n) / 4, dtype=torch.float32)
    tag = "F16" if scale == "fp16" else "BF16"
    return {name + ".ext.trellis": ("I16", list(tiles.shape), tiles.tobytes()),
            name + ".urtq1": ("I32", [], struct.pack("<I", URTQ1_MARKER)),
            name + ".su": (tag, [k], u.to(DTYPES[tag]).view(torch.int16).numpy().tobytes()),
            name + ".sv": (tag, [n], v.to(DTYPES[tag]).view(torch.int16).numpy().tobytes())}


def checkpoint(root, data, leaves, *, tokens=(), changes=None, defaults=None, **kwargs):
    required = ["urtq1", "custom_rotation", *tokens]
    if any(desc.get("rotation", {}).get("scale_dtype") == "bf16" for desc in leaves.values()):
        required.append("bf16_scales")
    summary = dict(codebook="urtq1_cubic", must_understand=sorted(set(required)))
    summary.update(changes or {})

    def edit(storage):
        for key, leaf in leaves.items():
            storage[key] = {"stored_tensors": storage[key]["stored_tensors"], **leaf}

    write(root, data, extended=True, changes=summary, edit=edit, **kwargs)
    if defaults:
        path = root / "quantization_config.json"
        cfg = json.loads(path.read_text())
        del cfg["tensor_storage"]
        path.write_text(json.dumps(dict(cfg, leaf_defaults=defaults, leaf_overrides=leaves)))
    return root


def tensors(data):
    return {name: torch.frombuffer(bytearray(buf), dtype=DTYPES[dtype]).reshape(shape)
            for name, (dtype, shape, buf) in data.items()}


def cubic(byte_sum):
    a, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype("f8")
    t = ((1024 + np.asarray(byte_sum, dtype="f8")) * a + b).astype("<f2").astype("f8")
    return (t * (1 + t * t).astype("<f2")).astype("<f2")


def byte_sum(state):
    return sum(((int(state) * 0x83DCD12D) & 0xFFFFFFFF).to_bytes(4, "little"))


def windows(raw_tile, k2):
    # Read the wire one bit at a time, including the two ends of the circular stream.
    words = [word for word, in struct.iter_unpack("<I", raw_tile)]
    bits = [(word >> bit) & 1 for word in words for bit in range(31, -1, -1)]
    ends = ((p + 1) * k2 // 2 for p in range(256))
    return np.array([sum(bits[b % len(bits)] << (end - 1 - b) for b in range(end - 16, end))
                     for end in ends], dtype="<u2")


def decode(trellis, k2):
    a = np.asarray(trellis)
    out = np.empty((a.shape[0] * 16, a.shape[1] * 16), dtype="<f2")
    for ib, jb in np.ndindex(a.shape[:2]):
        code = cubic([byte_sum(v) for v in windows(a[ib, jb].tobytes(), k2)])
        for i, j in np.ndindex(16, 16):
            p = 32 * (j % 8) + 8 * ((i % 8) // 2) + 4 * (j // 8) + 2 * (i // 8) + i % 2
            out[ib * 16 + i, jb * 16 + j] = code[p]
    return torch.from_numpy(out)


def weight(trellis, su, sv, k2):
    return decode(trellis, k2).float() * su.float()[:, None] * sv.float()


def explicit_storage(name, data, **fields):
    return dict(descriptors(data)[name], **fields)


QUARTER_RATES = (0.5, 0.75, 1.25, 1.75)
V11 = {"format_version": "1.1", "compat_profile": "pqx-1.1"}
QUARTER = "urtq1_quarter_rates_v1"


def decode_k4(tile, widths):
    """Read each raw state directly from the circular stream. Return Z and the raw trace."""
    bits = "".join(f"{w:032b}" for w, in struct.iter_unpack("<I", tile))
    assert len(bits) == 64 * sum(widths)
    ring = bits[-16:] + bits
    states = np.empty(256, dtype="<u2")
    sums = []
    end = 0
    for p, width in enumerate(widths * 64):
        end += width
        raw = int(ring[end:end + 16], 2)
        states[p] = raw
        u = raw if width else (((raw << 5) | (raw >> 11)) & 65535) ^ 0xa5c3
        sums.append(byte_sum(u))
    # One lane emits two columns, with four input rows in each.
    z = np.empty((16, 16), dtype="<f2")
    for lane, values in enumerate(cubic(sums).reshape(32, 2, 4)):
        r, c = 2 * (lane % 4), lane // 4
        z[[r, r + 1, r + 8, r + 9], c::8] = values.T
    return z, states
