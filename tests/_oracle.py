"""The row formats of the file tables in plain Python integers and NumPy scalars. No code is shared with the reader."""

import numpy as np

HALF = lambda bits: np.float32(np.array(bits, dtype="<u2").view("<f2"))


def e4m3(byte):
    exponent, mantissa = byte >> 3 & 15, byte & 7
    size = mantissa / 8 * 2.0 ** -6 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    return float("nan") if byte & 127 == 127 else -size if byte >> 7 else size


def engram_row(values, scales):
    """256 E4M3 bytes and one exponent byte for each 32 of them. vLLM reads exponent byte 0 as a scale of 0."""
    return [e4m3(v) * (2.0 ** (scales[i // 32] - 127) if scales[i // 32] else 0.0) for i, v in enumerate(values)]


def ring_row(words, k, bias):
    """The FP16 scale, then a circular bit stream. The 16-bit state of position t is the k bits of t, then those of t - 1."""
    raw, dim, out = np.asarray(words, dtype="<i2").tobytes(), len(bias), np.empty(len(bias), dtype=np.float16)
    scale, stream = np.frombuffer(raw[:2], "<f2")[0], int.from_bytes(raw[2:], "little")
    for t in range(dim):
        state = sum((stream >> (((t - m // k) % dim) * k + m % k) & 1) << m for m in range(16))
        z = sum((state * 0x83DCD12D % 2 ** 32).to_bytes(4, "little"))
        code = np.float16(np.float32(1024 + z) * HALF(0x1EEE) + HALF(0xC931))
        out[t] = np.float16(np.float32(code) * np.float32(scale) + np.float32(bias[t]))
    return out
