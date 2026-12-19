"""PQX extension calls and graph-visible tensor schemas."""

import itertools
import math
import threading
import weakref

import torch
from torch import Tensor

from ._runtime import get_ext, get_ext_rates_ext, get_mixed_moe_ext
from .ring import _embedding_forward
from .spec_ext import (DEFAULT_TRELLIS_ROTATION, EXTENDED_HALF_RATES, HALF_MASK, LEAF_TRELLIS_FORMATS,
                       MUL1_MULTIPLIER, PAD_TO, QUANT_FORMAT_RTQ1, QUANT_FORMAT_RTQ2, SIDES, STRICT_RATES,
                       TILE, reconstruct_rotated_forward, require, rotation_tokens)
from .tp_spans import pad_128

MAX_RECONSTRUCT_SLICE_N = 32768
EXT_RATES_GEMV_MAX_ROWS = 8
EXT_RATES_PLAN_MAX_ROWS = 16
EXT_RATES_MAX_DIM = 32768
EXT_RATES_SERVING_K2 = (9, 11, 13)
MAX_DECODE_ROWS = 144
CAPTURE_SIZES = (1, 2, 3, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128)
RESCALE_MODES = ("auto", "clamp", "off")
WIRE_DTYPES = dict(trellis=torch.int16, suh=torch.half, svh=torch.half,
                   su=torch.int16, sv=torch.int16, mul1=torch.int32)
_STRICT_WORDS = frozenset(int(k * TILE) for k in STRICT_RATES)
_SQRT_PAD_TO = math.sqrt(PAD_TO)
_BF16_MAX = torch.finfo(torch.bfloat16).max
_REGISTERED = False
# One flat FP16 exl3_gemm scratch per (device, stream), shared by every layer on that stream.
# A captured graph can hold the address of a buffer that later grows, so a replaced buffer stays alive.
_GEMM_SCRATCH, _GEMM_SCRATCH_RETIRED = {}, []


class _ExtRatesHandle:
    __slots__ = ("plan_id", "plan", "ext", "has_mma", "max_rows", "sides", "out_n", "wide", "out_pad",
                 "rotate_in", "rotate_out", "gemv_limit", "gemv_fn", "mma_fn", "device", "__weakref__")

    def __init__(self, plan_id, plan, ext, has_mma, max_rows, sides, out_n, wide, device):
        self.plan_id, self.plan, self.ext, self.has_mma, self.max_rows = plan_id, plan, ext, has_mma, max_rows
        self.device = device
        self.sides, self.out_n, self.wide, self.out_pad = sides, out_n, wide, pad_128(out_n)
        self.rotate_in, self.rotate_out = sides in ("in_out", "in_only"), sides in ("in_out", "out_only")
        self.gemv_limit = min(EXT_RATES_GEMV_MAX_ROWS, max_rows)
        self.gemv_fn, self.mma_fn = getattr(plan, "gemv", None), getattr(plan, "mma", None)


_EXT_RATES_LOCK = threading.Lock()
_EXT_RATES_PLANS = weakref.WeakValueDictionary()
_NEXT_EXT_RATES_ID = itertools.count(1)


def stream_id(device):
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0


def gemm_scratch(x):
    """Return an (m, k) FP16 view of the exl3_gemm Hadamard scratch for x's stream, for any x dtype.
    Grow it only outside capture."""
    m, k = x.shape
    key = (x.device, stream_id(x.device))
    buf = _GEMM_SCRATCH.get(key)
    if buf is None or buf.numel() < m * k:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            return torch.empty((m, k), dtype=torch.float16, device=x.device)
        if buf is not None:
            _GEMM_SCRATCH_RETIRED.append(buf)
        buf = _GEMM_SCRATCH[key] = torch.empty(max(m, MAX_DECODE_ROWS) * k, dtype=torch.float16, device=x.device)
    return buf[:m * k].view(m, k)


def unpack_bitfield_signs(tensor):
    shifts = torch.arange(TILE, device=tensor.device)
    expanded = ((tensor.int().unsqueeze(-1) >> shifts) & 1).flatten()
    return 1.0 - expanded.to(torch.float16) * 2.0


def is_extended_half_rate(s):
    return type(s.bits_per_weight) in (int, float) and s.bits_per_weight in EXTENDED_HALF_RATES


def wire_kinds(s, *, allow_extended_half=False):
    tokens = rotation_tokens(s.name, s.rotation, DEFAULT_TRELLIS_ROTATION)
    extended = is_extended_half_rate(s)
    plan = getattr(s, "plan", None)
    if plan is not None:
        masks = (HALF_MASK,) if extended else (0, HALF_MASK)
        required = getattr(plan, "required_tokens", ())
        require(getattr(plan, "period16_mask", None if extended else 0) in masks
                and not {"period16_mask", "arbitrary_period16_mask"}.intersection(required),
                f"{s.name} unsupported period16_mask")
    elif extended:
        require(getattr(s, "period16_mask", HALF_MASK) == HALF_MASK, f"{s.name} unsupported period16_mask")
    if extended:
        require(allow_extended_half and s.quant_format == QUANT_FORMAT_RTQ1
                and (s.trellis_suffix, s.su_suffix, s.sv_suffix) == ("ext.trellis", "suh", "svh"),
                f"{s.name} extended half rates require dense rtq1 with ext.trellis, suh and svh")
    elif (s.quant_format not in LEAF_TRELLIS_FORMATS or s.quant_format == QUANT_FORMAT_RTQ2
          or s.trellis_suffix not in ("trellis", "ext.trellis") or s.bits_per_weight not in STRICT_RATES
          or (tokens and s.quant_format != QUANT_FORMAT_RTQ1)
          or (s.quant_format == QUANT_FORMAT_RTQ1 and s.trellis_suffix != "ext.trellis")):
        raise ValueError(f"{s.name} unsupported format, rotation or rate")
    return {"trellis": "trellis", s.su_suffix: "suh", s.sv_suffix: "svh", "mul1": "mul1"}


def validate_mul1(t, name):
    if t.dtype != torch.int32 or t.is_neg() or any(step < 0 for step in t.stride()):
        raise ValueError(f"{name}.mul1 invalid dtype or negative view")
    if t.ndim or t.view(torch.uint32).item() != MUL1_MULTIPLIER:
        raise ValueError(f"{name}.mul1 invalid marker")


def load_shard(param, t, s, kind, norm, dim, ranges, *, alloc=None):
    """Check, slice and normalize one wire shard. With alloc(shape, dtype, device), copy it into that storage."""
    def select(axis, unit):
        if len(ranges) == 1 and ranges[0] == (0, t.size(axis) * unit):
            return t
        chunks = [t.narrow(axis, a // unit, (b - a) // unit) for a, b in ranges]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=axis)

    bf16 = kind in ("suh", "svh") and s.rotation["scale_dtype"] == "bf16"
    if kind == "mul1":
        validate_mul1(t, s.name)
    elif (t.dtype != (torch.bfloat16 if bf16 else WIRE_DTYPES[kind]) or t.is_neg()
          or any(step < 0 for step in t.stride())):
        raise ValueError(f"{s.name}.{kind} invalid dtype or negative view")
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
    if alloc is not None and kind != "mul1":
        return alloc(t.shape, t.dtype, param.device).copy_(t)
    if t.device != param.device:
        t = t.to(device=param.device)
    if not t.is_contiguous():
        t = t.contiguous()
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
            or words not in _STRICT_WORDS or (k is not None and words != k * TILE)):
        raise ValueError("invalid PQX dimensions or bits_per_weight")
    _check(x, "x", x, torch.half, (x.size(0), d))
    _check(trellis, "trellis", x, torch.int16, (rows, cols, words))
    _check(suh, "suh", x, torch.half, (d,))
    _check(svh, "svh", x, torch.half, (n,))
    return n


def _output(x, n, fp32):
    return x.new_empty((x.shape[0], n), dtype=torch.float32 if fp32 else torch.float16)


def _info(obj):
    query = getattr(obj, "info", None)
    info = query() if callable(query) else None
    return info if isinstance(info, dict) else {}


def ext_rates_has_mma(ext, plan=None) -> bool:
    pkg = _info(ext).get("ext_rates")
    info = (pkg if isinstance(pkg, dict) else {}) | _info(getattr(ext, "_ext_rates", None)) | _info(plan)
    return not info.get("is_hip", 0) and bool(info.get("has_mma", 0))


def require_ext_rates_dims(in_pad, out_n):
    require(all(type(n) is int and 1 <= n <= EXT_RATES_MAX_DIM for n in (in_pad, out_n)),
            f"ExtRatesPlan requires in_pad and out_n in 1..{EXT_RATES_MAX_DIM}")


def prepare_ext_rates(trellis, suh, svh, k, in_pad, out_n, *, sides, wide=False):
    require_ext_rates_dims(in_pad, out_n)
    require(sides in SIDES, f"Invalid rotation sides {sides}")
    require(type(k) in (int, float) and k in EXTENDED_HALF_RATES, f"ExtRatesPlan does not support K={k}")
    require(isinstance(trellis, Tensor), "ExtRatesPlan requires a trellis tensor")
    k2 = round(2 * float(k))
    out_pad = pad_128(out_n)
    dtype = torch.bfloat16 if wide else torch.half
    _check(trellis, "trellis", trellis, torch.int16, (in_pad // TILE, out_pad // TILE, 8 * k2))
    _check(suh, "suh", trellis, dtype, (in_pad,))
    _check(svh, "svh", trellis, dtype, (out_pad,))
    ext = get_ext_rates_ext()
    serving = getattr(ext, "is_serving_k2", None)
    require(k2 in EXT_RATES_SERVING_K2 and (not callable(serving) or serving(k2)),
            f"ExtRatesPlan cannot serve k2={k2}")
    # Reconstruction uses only the packed weights. Keep wide scales outside the FP16 plan.
    if wide:
        suh, svh = torch.ones(in_pad, dtype=torch.half, device=trellis.device), None
    reconstruct_only = wide or sides not in ("in_out", "in_only")
    requested_rows = 0 if reconstruct_only else EXT_RATES_PLAN_MAX_ROWS
    plan = ext.ExtRatesPlan(trellis=trellis, suh=suh, svh=svh, k2=k2, in_features=in_pad, out_features=out_n,
                            has_out_had=not wide and sides == "in_out", max_rows=requested_rows,
                            out_scale=1.0, out_scale2=1.0)
    info = _info(plan)
    max_rows = info.get("max_rows", requested_rows)
    if reconstruct_only:
        require(type(max_rows) is int and max_rows == 0, f"Invalid ExtRatesPlan max_rows={max_rows}")
        if "has_scratch" in info:
            require(not info["has_scratch"], "reconstruct-only ExtRatesPlan allocated scratch")
    else:
        require(type(max_rows) is int and 1 <= max_rows <= EXT_RATES_PLAN_MAX_ROWS,
                f"Invalid ExtRatesPlan max_rows={max_rows}")
    has_mma = ext_rates_has_mma(ext, plan)
    with _EXT_RATES_LOCK:
        plan_id = next(_NEXT_EXT_RATES_ID)
        handle = _ExtRatesHandle(plan_id, plan, ext, has_mma, max_rows, sides, out_n, wide, trellis.device)
        _EXT_RATES_PLANS[plan_id] = handle
    return handle


def ext_rates_forward(x, handle, suh, svh, out_n, *, sides, fp32, wide=False):
    require(sides in SIDES, f"Invalid rotation sides {sides}")
    require((sides, out_n, wide) == (handle.sides, handle.out_n, handle.wide),
            f"ExtRatesPlan {handle.plan_id} serves sides={handle.sides}, out_n={handle.out_n}, wide={handle.wide}")
    device = handle.device
    if not x.device == suh.device == svh.device == device:
        raise ValueError(f"PQX x, suh and svh require device {device}")
    m, in_pad = x.shape
    out_dtype = torch.float32 if fp32 or wide else torch.half
    if not m:
        return x.new_empty((0, out_n), dtype=out_dtype)
    rotate_in, rotate_out, ext = handle.rotate_in, handle.rotate_out, handle.ext
    if not wide and rotate_in:
        if m <= handle.gemv_limit:
            out = x.new_empty((m, out_n), dtype=out_dtype)
            handle.gemv_fn(x, out)
            return out
        if handle.has_mma:
            out = x.new_empty((m, out_n), dtype=out_dtype)
            step = handle.max_rows
            for start in range(0, m, step):
                handle.mma_fn(x[start:start + step], out[start:start + step])
            return out

    # The raw input reaches had_r_128 directly on this path.
    if rotate_in and not wide:
        _check(x, "x", suh, torch.half, (m, suh.numel()))
    # reconstruct writes W_inner without rotations or scales.
    w = x.new_empty((in_pad, handle.out_pad), dtype=torch.half)
    handle.plan.reconstruct(w, 0, None, False)

    def had(t, pre=None, post=None):
        result = torch.empty_like(t)
        ext.had_r_128(t, result, pre, post, 1.0)
        return result

    if wide:
        xh = x.float() * suh.float()
        y = torch.mm(had(xh) if rotate_in else xh, w.float())
        y = (had(y) if rotate_out else y) * svh.float()
    else:
        xh = had(x, pre=suh) if rotate_in else x * suh
        y = x.new_empty((m, handle.out_pad), dtype=torch.float32)
        ext.hgemm_recon(xh, w, y)
        y = had(y, post=svh) if rotate_out else y * svh.float()
    del w
    if out_n < handle.out_pad:
        y = y[:, :out_n]
    return y.to(dtype=out_dtype, memory_format=torch.contiguous_format).contiguous()


def pqx_ext_rates_fwd(x: Tensor, suh: Tensor, svh: Tensor, out_n: int, sides: str,
                      out_fp32: bool, wide: bool, plan_id: int) -> Tensor:
    with _EXT_RATES_LOCK:
        handle = _EXT_RATES_PLANS.get(plan_id) if type(plan_id) is int else None
    if handle is None:
        raise ValueError(f"Unknown or expired ExtRatesPlan handle {plan_id!r}")
    return ext_rates_forward(x, handle, suh, svh, out_n, sides=sides, fp32=out_fp32, wide=wide)


def gemm_unchecked(gemm, x, trellis, suh, svh, out_fp32, out_n):
    """Run exl3_gemm on operands that _operands already accepted, with x non-empty."""
    if x.device != trellis.device:
        raise ValueError(f"PQX x requires device {trellis.device}")
    n = svh.numel()
    c = _output(x, n, out_fp32)
    gemm(x, trellis, c, suh, gemm_scratch(x), svh, -1, False, True, 0)
    return c[:, :out_n].contiguous() if out_n < n else c


def pqx_gemm_fwd(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                  out_fp32: bool, out_n: int) -> Tensor:
    _operands(x, trellis, suh, svh, out_n)
    if not x.size(0):
        return _output(x, out_n, out_fp32)
    return gemm_unchecked(get_ext().exl3_gemm, x, trellis, suh, svh, out_fp32, out_n)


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
    return _embedding_forward(trellis, signs, ids, hidden, k, params_dtype, None)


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

    def ext_rates(x, suh, svh, out_n, sides, out_fp32, wide, plan_id):
        return _output(x, out_n, out_fp32 or wide)

    for fn, fake in ((pqx_reconstruct_fwd, reconstruct), (pqx_ring_embedding, embedding),
                     (pqx_ext_rates_fwd, ext_rates), (pqx_gemm_fwd, gemm),
                     (pqx_fp16_prefill, prefill), (pqx_int8_prefill, prefill)):
        impl = _dispatch(fn) if fake is prefill else fn
        direct_register_custom_op(fn.__name__, impl, mutates_args=[], fake_impl=fake)
    _REGISTERED = True


def bf16_safe_rescale(x_2d, suh_abs, suh_max, mode="auto", *, suh_norm=None):
    """Return FP16 rows and the FP32 (first, second) factors, or None, for bf16_unscale.

    suh_norm, when given, is the precomputed suh_abs / suh_max. x_2d is never written: the (m, d)
    work happens in place on one private FP32 copy, in the same IEEE operations and order as
    ((x / first) / second) and (|x| / peak) * suh_norm, so the result is bit-exact with them."""
    if mode not in RESCALE_MODES:
        raise ValueError(f"unknown BF16 rescale mode {mode}")
    if mode == "off":
        return x_2d.half().contiguous(), None
    x = x_2d.to(torch.float32, copy=True)
    if mode == "clamp":
        return x.clamp_(-65504.0, 65504.0).half().contiguous(), None
    ax = x.abs()
    peak = ax.amax(-1, keepdim=True).clamp_(min=1.0)
    norm = ax.div_(peak).mul_(suh_abs / suh_max if suh_norm is None else suh_norm)
    blocks = norm.unflatten(-1, (-1, PAD_TO)).mean(-1)
    bound = blocks.amax(-1, keepdim=True) * _SQRT_PAD_TO
    ratio = (suh_max * torch.maximum(norm.amax(-1, keepdim=True), bound)).clamp(min=1.0) / 49152.0
    s = (peak.double() * ratio.double()).clamp(min=1.0)
    first = s.sqrt().float()
    second = (s / first.double()).float()
    return x.div_(first).div_(second).half().contiguous(), (first, second)


def bf16_unscale(c, scale, *, inplace=False, out=None):
    """Return c * first * second, clamped to the BF16 range, as BF16.

    inplace=True lets an FP32 c hold the FP32 product; otherwise c is never written. out, when given,
    is an (m, n) BF16 tensor that receives the result, and the call returns it."""
    if scale is not None:
        first, second = scale
        c = c.float().mul_(first) if inplace or c.dtype != torch.float32 else c * first
        c = c.mul_(second).clamp_(-_BF16_MAX, _BF16_MAX)
    return c.bfloat16() if out is None else out.copy_(c)


# Optional fused BF16 decode kernels of the native extension. PqxLinearMethod binds them once at load,
# from the extension that serves its leaves, and calls them only on eager CUDA decode: never while
# torch.compile traces, which sees only the registered torch.ops.vllm ops. Each one replaces a chain of
# small PyTorch launches and must be bit-exact with it. The wrappers below are the only callers, so each
# ABI is stated once, there.
FUSED_BF16_KERNELS = ("bf16_rescale_to_fp16", "fp32_unscale_to_bf16_into", "pqx_multi_gemv_bf16")


def fused_bf16_kernels(ext):
    """Return each fused BF16 kernel that ext exports, by name. A missing kernel maps to None."""
    return {name: fn if callable(fn := getattr(ext, name, None)) else None for name in FUSED_BF16_KERNELS}


def bf16_safe_rescale_fused(fn, x_2d, suh_abs, suh_max, suh_norm):
    """Run fn = bf16_rescale_to_fp16 in place of bf16_safe_rescale(x_2d, ..., "auto", suh_norm=suh_norm).

    ABI: fn(x_bf16, suh_abs, suh_max, suh_norm, out_fp16, scale_first, scale_second) -> None.
    x_bf16 is the contiguous, 16 B aligned (m, in_pad) BF16 input without a negative bit. suh_abs and
    suh_norm are (in_pad,) FP32 and suh_max is a 0-dim FP32 tensor. fn writes the contiguous
    (m, in_pad) FP16 out_fp16 and the contiguous (m, 1) FP32 scale_first and scale_second."""
    m, d = x_2d.shape
    out = torch.empty((m, d), dtype=torch.float16, device=x_2d.device)
    first, second = torch.empty((2, m, 1), dtype=torch.float32, device=x_2d.device)
    fn(x_2d, suh_abs, suh_max, suh_norm, out, first, second)
    return out, (first, second)


def bf16_unscale_fused(fn, c, scale, out):
    """Run fn = fp32_unscale_to_bf16_into in place of bf16_unscale(c, scale, out=out). Return out.

    ABI: fn(c_fp32, scale_first, scale_second, out_bf16) -> None. c_fp32 is a contiguous (m, n) FP32
    tensor and scale_first and scale_second are the (m, 1) FP32 factors of bf16_safe_rescale. out_bf16
    is an (m, n) BF16 tensor with stride(1) == 1 and stride(0) >= n: either contiguous or the column
    slice out[:, start:end] of a stacked output, so fn must use stride(0) as the row pitch."""
    fn(c, *scale, out)
    return out


def multi_gemv_bf16(fn, x, leaves, total, suh_abs, suh_max, suh_norm, rescale_mode):
    """Run fn = pqx_multi_gemv_bf16: every leaf of a stacked BF16 decode projection in one launch.

    ABI: fn(x_bf16, trellises, suhs, svhs, widths, suh_abs, suh_max, suh_norm, scratch, out_bf16,
    rescale_mode) -> None. x_bf16 is the contiguous, 16 B aligned (m, in_pad) BF16 input without a
    negative bit, with 1 <= m <= MAX_DECODE_ROWS. trellises, suhs, svhs and widths are tuples with the
    packed planes and output width of each leaf, in output order. Each leaf is an exl3_gemm leaf with
    no gain and an FP32 output. suh_abs, suh_max and suh_norm are as for bf16_rescale_to_fp16, and
    rescale_mode is "auto", "clamp" or "off". scratch is gemm_scratch(x_bf16), the (m, in_pad) FP16
    Hadamard scratch of the stream. fn writes the contiguous (m, sum(widths)) BF16 out_bf16,
    bit-exact with the per-leaf path: rescale, exl3_gemm and bf16_unscale for each leaf."""
    out = x.new_empty((x.shape[0], total))
    fn(x, *leaves, suh_abs, suh_max, suh_norm, gemm_scratch(x), out, rescale_mode)
    return out


def m_bucket(m):
    return 1 << (m - 1).bit_length() if m <= 16 else min(128, (m + 15) // 16 * 16)
