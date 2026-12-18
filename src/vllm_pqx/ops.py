"""PQX extension calls and graph-visible tensor schemas."""

import math
from types import SimpleNamespace

import torch
from torch import Tensor

from ._runtime import get_ext, get_mixed_moe_ext
from .ring import EmbedRingSpec, PqxRingEmbeddingMethod
from .spec_ext import (DEFAULT_TRELLIS_ROTATION, LEAF_TRELLIS_FORMATS, MUL1_MULTIPLIER, PAD_TO,
                       QUANT_FORMAT_RTQ1, QUANT_FORMAT_RTQ2, STRICT_RATES, TILE,
                       reconstruct_rotated_forward, rotation_tokens)
from .tp_spans import pad_128

MAX_RECONSTRUCT_SLICE_N = 32768
MAX_DECODE_ROWS = 144
CAPTURE_SIZES = (1, 2, 3, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128)
RESCALE_MODES = ("auto", "clamp", "off")
WIRE_DTYPES = dict(trellis=torch.int16, suh=torch.half, svh=torch.half,
                   su=torch.int16, sv=torch.int16, mul1=torch.int32)
_REGISTERED = False


def unpack_bitfield_signs(tensor):
    shifts = torch.arange(TILE, device=tensor.device)
    expanded = ((tensor.int().unsqueeze(-1) >> shifts) & 1).flatten()
    return 1.0 - expanded.to(torch.float16) * 2.0


def wire_kinds(s):
    tokens = rotation_tokens(s.name, s.rotation, DEFAULT_TRELLIS_ROTATION)
    if (s.quant_format not in LEAF_TRELLIS_FORMATS or s.quant_format == QUANT_FORMAT_RTQ2
            or s.trellis_suffix not in ("trellis", "ext.trellis") or s.bits_per_weight not in STRICT_RATES
            or (tokens and s.quant_format != QUANT_FORMAT_RTQ1)
            or (s.quant_format == QUANT_FORMAT_RTQ1 and s.trellis_suffix != "ext.trellis")):
        raise ValueError(f"{s.name} unsupported format, rotation or rate")
    return {"trellis": "trellis", s.su_suffix: "suh", s.sv_suffix: "svh", "mul1": "mul1"}


def load_shard(param, t, s, kind, norm, dim, ranges):
    def select(axis, unit):
        chunks = [t.narrow(axis, a // unit, (b - a) // unit) for a, b in ranges]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=axis)

    bf16 = kind in ("suh", "svh") and s.rotation["scale_dtype"] == "bf16"
    if t.dtype != (torch.bfloat16 if bf16 else WIRE_DTYPES[kind]) or t.is_neg() or any(step < 0 for step in t.stride()):
        raise ValueError(f"{s.name}.{kind} invalid dtype or negative view")
    if kind == "mul1":
        if t.ndim or t.view(torch.uint32).item() != MUL1_MULTIPLIER:
            raise ValueError(f"{s.name}.mul1 invalid marker")
    elif kind == "trellis":
        if t.shape != (s.in_pad // TILE, s.out_pad // TILE, int(TILE * s.bits_per_weight)):
            raise ValueError(f"{s.name}.trellis invalid shape")
        t = select(dim, TILE)
    else:
        axis = 0 if norm == "suh" else 1
        unit = 1 if norm == kind else TILE
        if t.shape != ((s.in_pad, s.out_pad)[axis] // unit,):
            raise ValueError(f"{s.name}.{kind} invalid shape")
        if dim == axis:
            t = select(0, unit)
        if unit == TILE:
            t = unpack_bitfield_signs(t)
    t = t.to(device=param.device).contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def _check(t, name, x, dtype, shape):
    if (t is None or t.dtype != dtype or t.device != x.device or t.shape != shape
            or not t.is_contiguous() or t.is_neg() or (t.numel() and t.data_ptr() % 16)):
        raise ValueError(f"PQX {name} requires aligned contiguous {dtype} {shape} on {x.device}")


def _operands(x, trellis, suh, svh, out_n, k=None):
    if x.ndim != 2 or trellis.ndim != 3:
        raise ValueError("expected 2D x and 3D trellis")
    rows, cols, words = trellis.shape
    d, n = rows * TILE, cols * TILE
    if (not d or d % PAD_TO or n % PAD_TO or not 0 < out_n <= n
            or words / TILE not in STRICT_RATES or (k is not None and words != k * TILE)):
        raise ValueError("invalid PQX dimensions or bits_per_weight")
    _check(x, "x", x, torch.half, (x.size(0), d))
    _check(trellis, "trellis", x, torch.int16, (rows, cols, words))
    _check(suh, "suh", x, torch.half, (d,))
    _check(svh, "svh", x, torch.half, (n,))
    return n


def _output(x, n, fp32):
    return x.new_empty((x.shape[0], n), dtype=torch.float32 if fp32 else torch.float16)


def pqx_gemm_fwd(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                  out_fp32: bool, out_n: int) -> Tensor:
    n = _operands(x, trellis, suh, svh, out_n)
    if not x.size(0):
        return _output(x, out_n, out_fp32)
    c = _output(x, n, out_fp32)
    get_ext().exl3_gemm(x, trellis, c, suh, torch.empty_like(x), svh, -1, False, True, 0)
    return c[:, :out_n].contiguous() if out_n < n else c


def _prefill(x, trellis, suh, svh, k, out_fp32, out_n, int8):
    n = _operands(x, trellis, suh, svh, out_n, k)
    if not x.size(0):
        return _output(x, out_n, out_fp32)
    ext = get_ext()
    int8 = int8 and getattr(ext, "HAS_INT8_PREFILL", False)
    width = MAX_RECONSTRUCT_SLICE_N
    if int8:
        xq = torch.empty_like(x, dtype=torch.int8)
        scales = x.new_empty((x.size(0),), dtype=torch.float32)
        ext.had_r_128_quant_int8(x, xq, scales, suh, 1.0)
        width = math.ceil(n / (math.ceil(n / width) * PAD_TO)) * PAD_TO
    output = _output(x, n, out_fp32)
    for start in range(0, n, width):
        count = min(width, n - start)
        y = output[:, start:start + count]
        if int8:
            w = x.new_empty((count, x.size(1)), dtype=torch.int8)
            gain = ext.reconstruct_int8_slice(w, trellis, float(k), False, True, start)
            ext.igemm_had_dequant(xq, w, y, scales, svh[start:start + count], gain)
        else:
            w = x.new_empty((x.size(1), count))
            ext.reconstruct_had_slice(w, trellis, suh, svh[start:], float(k), False, True, start)
            ext.hgemm_recon(x, w, y)
        del w
    return output[:, :out_n].contiguous() if out_n < n else output


def pqx_fp16_prefill(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                      k: float, out_fp32: bool, out_n: int) -> Tensor:
    return _prefill(x, trellis, suh, svh, k, out_fp32, out_n, False)


def pqx_int8_prefill(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                      k: float, out_fp32: bool, out_n: int) -> Tensor:
    return _prefill(x, trellis, suh, svh, k, out_fp32, out_n, True)


def pqx_reconstruct_fwd(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor, sides: str) -> Tensor:
    return reconstruct_rotated_forward(x, trellis, suh, svh, sides=sides)


def pqx_ring_embedding(ids: Tensor, trellis: Tensor, signs: Tensor,
                       hidden: int, k: int, params_dtype: torch.dtype) -> Tensor:
    spec = EmbedRingSpec(trellis.size(0), hidden, signs.size(0), k)
    method = PqxRingEmbeddingMethod(spec)
    method.params_dtype = params_dtype
    return method.embedding(SimpleNamespace(trellis=trellis, signs=signs), ids)


def _dispatch(prefill):
    # vLLM may reuse one compiled graph across both sides of the row limit.
    def run(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
            k: float, out_fp32: bool, out_n: int) -> Tensor:
        if x.size(0) <= MAX_DECODE_ROWS:
            return pqx_gemm_fwd(x, trellis, suh, svh, out_fp32, out_n)
        return prefill(x, trellis, suh, svh, k, out_fp32, out_n)
    return run


def register_custom_ops():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    def gemm(x, trellis, suh, svh, out_fp32, out_n):
        return _output(x, out_n, out_fp32)

    def prefill(x, trellis, suh, svh, k, out_fp32, out_n):
        return _output(x, out_n, out_fp32)

    def reconstruct(x, trellis, suh, svh, sides):
        return _output(x, svh.shape[0], True)

    def embedding(ids, trellis, signs, hidden, k, params_dtype):
        return ids.new_empty((*ids.shape, hidden), dtype=params_dtype)

    for fn, fake in ((pqx_reconstruct_fwd, reconstruct), (pqx_ring_embedding, embedding),
                     (pqx_gemm_fwd, gemm), (pqx_fp16_prefill, prefill),
                     (pqx_int8_prefill, prefill)):
        impl = _dispatch(fn) if fake is prefill else fn
        direct_register_custom_op(fn.__name__, impl, mutates_args=[], fake_impl=fake)
    _REGISTERED = True


def bf16_safe_rescale(x_2d, suh_abs, suh_max, mode="auto"):
    if mode not in RESCALE_MODES:
        raise ValueError(f"unknown BF16 rescale mode {mode}")
    if mode == "off":
        return x_2d.half().contiguous(), None
    x = x_2d.float()
    if mode == "clamp":
        return x.clamp(-65504.0, 65504.0).half().contiguous(), None
    peak = x.abs().amax(-1, keepdim=True).clamp(min=1.0)
    norm = (x.abs() / peak) * (suh_abs / suh_max)
    blocks = norm.unflatten(-1, (-1, PAD_TO)).mean(-1)
    bound = blocks.amax(-1, keepdim=True) * math.sqrt(PAD_TO)
    ratio = (suh_max * torch.maximum(norm.amax(-1, keepdim=True), bound)).clamp(min=1.0) / 49152.0
    s = (peak.double() * ratio.double()).clamp(min=1.0)
    first = s.sqrt().float()
    second = (s / first.double()).float()
    return ((x / first) / second).half().contiguous(), (first, second)


def bf16_unscale(c, scale):
    if scale is None:
        return c.bfloat16()
    first, second = scale
    limit = torch.finfo(torch.bfloat16).max
    return c.float().mul_(first).mul_(second).clamp_(-limit, limit).bfloat16()


def m_bucket(m):
    return 1 << (m - 1).bit_length() if m <= 16 else min(128, (m + 15) // 16 * 16)
