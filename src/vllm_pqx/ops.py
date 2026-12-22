"""PQX extension calls and graph-visible tensor schemas."""

import collections
import contextlib
import hashlib
import itertools
import math
import os
import re
import struct
import threading
import weakref
from typing import Optional

import torch
from torch import Tensor

from ._runtime import get_utq_ext, get_ext, get_ext_rates_ext, get_mixed_moe_ext
from .native_dispatch import get_native_fp
from .ring import _embedding_forward
from .runtime_contract import SLAB_ALIGNMENT, utq1_moe_table_bytes
from .spec_ext import (UTQ1_K2, UTQ1_MARKER, UTQ1_WEIGHT, ACTIVATION_FORMAT_BITS, UTQ1_ACTIVATION_FORMATS, DEFAULT_ACTIVATION_BITS, DEFAULT_TRELLIS_ROTATION, EXTENDED_HALF_RATES,
                       HALF_MASK, LEGACY_TRELLIS_FORMATS,
                       MUL1_MULTIPLIER, PAD_TO, QUANT_FORMAT_UTQ1, QUANT_FORMAT_RTQ1, QUANT_FORMAT_RTQ2, SIDES, STRICT_RATES,
                       TILE, assert_activation_precision_monotonic, reconstruct_rotated_forward, require, rotation_tokens)
from .tp_spans import pad_128

MAX_RECONSTRUCT_SLICE_N = 32768
EXT_RATES_GEMV_MAX_ROWS = 8
EXT_RATES_PLAN_MAX_ROWS = 16
EXT_RATES_MAX_DIM = 32768
EXT_RATES_SERVING_K2 = (9, 11, 13)
MAX_DECODE_ROWS = 144
MAX_MULTI_GEMV_LEAVES = 4
CAPTURE_SIZES = (1, 2, 3, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128)
RESCALE_MODES = ("auto", "clamp", "off")
# The limits of the stacked BF16 decode epilogue (pqx_gemv_bf16_epilogue.cuh of pqx_ext): rows, input width,
# leaves, distinct suh tensors, and k2 = 2 * bits per weight (1.5 to 6 bits).
EPILOGUE_MAX_ROWS, EPILOGUE_MAX_K, EPILOGUE_MAX_LEAVES, EPILOGUE_MAX_SUH = 8, 16384, 4, 4
EPILOGUE_MIN_K2, EPILOGUE_MAX_K2 = 3, 12
EPILOGUE_MODES = ("off", "auto", "force")
_INT32_MAX = 2**31 - 1
WIRE_DTYPES = dict(trellis=torch.int16, suh=torch.half, svh=torch.half,
                   su=torch.int16, sv=torch.int16, mul1=torch.int32,
                   utq1_trellis=torch.int16, utq1=torch.int32)
UTQ1_KINDS = {UTQ1_WEIGHT: "trellis", "su": "suh", "sv": "svh", "utq1": "utq1"}
_STRICT_WORDS = frozenset(int(k * TILE) for k in STRICT_RATES)
_SQRT_PAD_TO = math.sqrt(PAD_TO)
_BF16_MAX = torch.finfo(torch.bfloat16).max
_REGISTERED = False
# One flat scratch of each kind per (device, stream), shared by every layer on that stream: the FP16 exl3_gemm
# Hadamard scratch, the FP16 input, (m, 2) FP32 scale and FP32 GEMM output of pqx_multi_gemv_bf16, and the
# FP32 a_had, sa_part and splitk_buf of the stacked epilogue, which shares the scale.
# A captured graph can hold the address of a buffer that later grows, so a replaced buffer stays alive.
_GEMM_SCRATCH, _BF16_SCRATCH, _GEMM_SCRATCH_RETIRED = {}, {}, []
# The splitk_buf bytes of each m = 1..EPILOGUE_MAX_ROWS, by workspace function, k, n_pads, k2s and device.
_EPILOGUE_WORKSPACE = {}


class _ExtRatesHandle:
    __slots__ = ("plan_id", "plan", "ext", "has_mma", "max_rows", "sides", "in_pad", "out_n", "wide", "out_pad",
                 "k2", "rotate_in", "rotate_out", "gemv_limit", "gemv_fn", "mma_fn", "device", "trellis", "suh",
                 "svh", "trellis_id", "svh_id", "suh_ids", "_suh_refs", "__weakref__")

    def __init__(self, plan_id, plan, ext, has_mma, max_rows, sides, in_pad, out_n, wide, k2, trellis, suh, svh):
        self.plan_id, self.plan, self.ext, self.has_mma, self.max_rows = plan_id, plan, ext, has_mma, max_rows
        self.device, self.in_pad, self.k2 = trellis.device, in_pad, k2
        self.sides, self.out_n, self.wide, self.out_pad = sides, out_n, wide, pad_128(out_n)
        self.rotate_in, self.rotate_out = sides in ("in_out", "in_only"), sides in ("in_out", "out_only")
        self.gemv_limit = min(EXT_RATES_GEMV_MAX_ROWS, max_rows)
        self.gemv_fn, self.mma_fn = getattr(plan, "gemv", None), getattr(plan, "mma", None)
        self.trellis, self.suh, self.svh = trellis, suh, svh
        self.trellis_id, self.svh_id = _tensor_identity(trellis), _tensor_identity(svh)
        self.suh_ids, self._suh_refs = {_tensor_identity(suh)}, []


_EXT_RATES_LOCK = threading.Lock()
_EXT_RATES_PLANS = weakref.WeakValueDictionary()
_NEXT_EXT_RATES_ID = itertools.count(1)


def stream_id(device):
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0


def _capturing(x):
    # Query capture on x's device rather than the thread's current device. CPU torch has no capture query.
    if not x.is_cuda:
        return False
    with torch.cuda.device(x.device):
        return torch.cuda.is_current_stream_capturing()


def _flat(pool, key, x, need, numel, dtype):
    """Return the first numel elements of the flat buffer pool[key] on x's device. Outside capture, grow the buffer
    to hold at least need elements; in capture, return None when it holds fewer than numel."""
    buf = pool.get(key)
    if (buf is None or buf.numel() < need) and not _capturing(x):
        if buf is not None:
            _GEMM_SCRATCH_RETIRED.append(buf)
        buf = pool[key] = torch.empty(need, dtype=dtype, device=x.device)
    return None if buf is None or buf.numel() < numel else buf[:numel]


def _pooled(pool, key, x, cols, dtype):
    """Return an (m, cols) view at offset 0 of the flat buffer pool[key], for m = x.shape[0]. Outside capture, grow
    the buffer to hold at least MAX_DECODE_ROWS rows; in capture, return None when it is too small."""
    m = x.shape[0]
    flat = _flat(pool, key, x, max(m, MAX_DECODE_ROWS) * cols, m * cols, dtype)
    return None if flat is None else flat.view(m, cols)


def gemm_scratch(x):
    """Return an (m, k) FP16 view of the exl3_gemm Hadamard scratch for x's stream, for any x dtype."""
    m, k = x.shape
    scratch = _pooled(_GEMM_SCRATCH, (x.device, stream_id(x.device)), x, k, torch.float16)
    return torch.empty((m, k), dtype=torch.float16, device=x.device) if scratch is None else scratch


def multi_gemv_scratch(x, max_n_pad, mode):
    """Return the x_fp16_buf, a_had_buf, scale_buf and c_buf of pqx_multi_gemv_bf16 for the (m, k) x: four
    separate allocations of x's stream, each at offset 0. scale_buf is None unless mode is "auto". In capture, a
    buffer that is too small is None, and the kernel allocates it from the pool of the graph."""
    m, k = x.shape
    key = (x.device, stream_id(x.device))
    return (_pooled(_BF16_SCRATCH, ("x_fp16", *key), x, k, torch.float16),
            _pooled(_GEMM_SCRATCH, key, x, k, torch.float16),
            _pooled(_BF16_SCRATCH, ("scale", *key), x, 2, torch.float32) if mode == "auto" else None,
            _pooled(_BF16_SCRATCH, ("c", *key), x, max_n_pad, torch.float32))


def unpack_bitfield_signs(tensor):
    shifts = torch.arange(TILE, device=tensor.device)
    expanded = ((tensor.int().unsqueeze(-1) >> shifts) & 1).flatten()
    return 1.0 - expanded.to(torch.float16) * 2.0


def is_extended_half_rate(s):
    return (s.quant_format != QUANT_FORMAT_UTQ1 and type(s.bits_per_weight) in (int, float)
            and s.bits_per_weight in EXTENDED_HALF_RATES)


def wire_kinds(s, *, allow_extended_half=False, utq_moe=False):
    if s.quant_format == QUANT_FORMAT_UTQ1:
        return UTQ1_KINDS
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
                and (utq_moe or (s.trellis_suffix, s.su_suffix, s.sv_suffix) == ("ext.trellis", "suh", "svh")),
                f"{s.name} extended half rates require dense rtq1 with ext.trellis, suh and svh")
    elif (s.quant_format not in LEGACY_TRELLIS_FORMATS or s.quant_format == QUANT_FORMAT_RTQ2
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


def validate_utq1_marker(t, name):
    require(t.dtype == torch.int32 and t.ndim == 0 and not t.is_neg(), f"{name}.utq1 invalid marker dtype or shape")
    require(t.item() == UTQ1_MARKER, f"{name}.utq1 invalid marker")


def load_shard(param, t, s, kind, norm, dim, ranges, *, alloc=None, discard=False):
    """Check, slice and normalize one wire shard. With alloc(shape, dtype, device), copy it into that storage."""
    def select(axis, unit):
        if len(ranges) == 1 and ranges[0] == (0, t.size(axis) * unit):
            return t
        chunks = [t.narrow(axis, a // unit, (b - a) // unit) for a, b in ranges]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=axis)

    utq = s.quant_format == QUANT_FORMAT_UTQ1
    if kind == "utq1":
        validate_utq1_marker(t, s.name)
        return None
    bf16 = kind in (("su", "sv") if utq else ("suh", "svh")) and s.rotation["scale_dtype"] == "bf16"
    if kind == "mul1":
        validate_mul1(t, s.name)
    elif (t.dtype != (torch.bfloat16 if bf16 else torch.half if utq and kind in ("su", "sv") else WIRE_DTYPES[kind]) or t.is_neg()
          or any(step < 0 for step in t.stride())):
        raise ValueError(f"{s.name}.{kind} invalid dtype or negative view")
    elif norm == "trellis":
        if t.shape != (s.in_pad // TILE, s.out_pad // TILE, int(TILE * s.bits_per_weight)):
            raise ValueError(f"{s.name}.trellis invalid shape")
        t = select(dim, TILE)
    else:
        axis = 0 if norm == "suh" else 1
        unit = 1 if utq or norm == kind else TILE
        if t.shape != ((s.in_pad, s.out_pad)[axis] // unit,):
            raise ValueError(f"{s.name}.{kind} invalid shape")
        if utq:
            require(torch.isfinite(t).all().item(), f"{s.name}.{kind} nonfinite scale")
        if dim == axis:
            t = select(0, unit)
        if unit == TILE:
            t = unpack_bitfield_signs(t)
    if discard:
        return None
    if alloc is not None and kind != "mul1":
        return alloc(t.shape, t.dtype, param.device).copy_(t)
    if utq:
        return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)
    if t.device != param.device:
        t = t.to(device=param.device)
    if not t.is_contiguous():
        t = t.contiguous()
    return t.clone() if t.data_ptr() % 16 else t


def _tensor_identity(t):
    return (t.device, t.dtype, t.data_ptr(), tuple(t.shape), t.stride(), t.is_neg(), t.is_conj())


def _check(t, name, x, dtype, shape):
    if (not isinstance(t, Tensor) or t.dtype != dtype or t.device != x.device or t.shape != shape
            or not t.is_contiguous() or t.is_neg() or t.is_conj() or (t.numel() and t.data_ptr() % 16)):
        raise ValueError(f"PQX {name} requires aligned contiguous {dtype} {shape} on {x.device}")


def _check_strict_leaf(x, trellis, suh, svh, out_n, k=None):
    if not isinstance(trellis, Tensor) or trellis.ndim != 3:
        raise ValueError("expected 2D x and 3D trellis")
    rows, cols, words = trellis.shape
    d, n = rows * TILE, cols * TILE
    if (d != x.shape[1] or not d or d % PAD_TO or n % PAD_TO or not 0 < out_n <= n
            or words not in _STRICT_WORDS or (k is not None and (type(k) not in (int, float) or words != k * TILE))):
        raise ValueError("invalid PQX dimensions or bits_per_weight")
    _check(trellis, "trellis", x, torch.int16, (rows, cols, words))
    _check(suh, "suh", x, torch.half, (d,))
    _check(svh, "svh", x, torch.half, (n,))
    return n


def _operands(x, trellis, suh, svh, out_n, k=None):
    if x.ndim != 2 or not isinstance(trellis, Tensor) or trellis.ndim != 3:
        raise ValueError("expected 2D x and 3D trellis")
    rows, cols, words = trellis.shape
    d, n = rows * TILE, cols * TILE
    if (not d or d % PAD_TO or n % PAD_TO or not 0 < out_n <= n
            or words not in _STRICT_WORDS or (k is not None and (type(k) not in (int, float) or words != k * TILE))):
        raise ValueError("invalid PQX dimensions or bits_per_weight")
    _check(x, "x", x, torch.half, (x.size(0), d))
    return _check_strict_leaf(x, trellis, suh, svh, out_n, k)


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
    orig_suh, orig_svh = suh, svh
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
        handle = _ExtRatesHandle(plan_id, plan, ext, has_mma, max_rows, sides, in_pad, out_n, wide, k2, trellis,
                                 orig_suh, orig_svh)
        _EXT_RATES_PLANS[plan_id] = handle
    return handle


def register_ext_rates_suh_alias(handle, suh):
    """Record a bit-identical FP16 suh tensor as an accepted alias of handle. It synchronizes."""
    require(isinstance(handle, _ExtRatesHandle) and not handle.wide, "invalid ExtRatesPlan handle")
    _check(suh, "suh", handle.suh, torch.half, (handle.in_pad,))
    require(torch.equal(suh.view(torch.int16), handle.suh.view(torch.int16)),
            f"ExtRatesPlan {handle.plan_id} suh alias mismatch")
    ident = _tensor_identity(suh)
    if ident not in handle.suh_ids:
        handle.suh_ids.add(ident)
        handle._suh_refs.append(suh)


def _check_ext_rates_leaf(x, trellis, suh, svh, out_n, k, plan_id):
    with _EXT_RATES_LOCK:
        handle = _EXT_RATES_PLANS.get(plan_id) if type(plan_id) is int and plan_id > 0 else None
    if handle is None:
        raise ValueError(f"Unknown or expired ExtRatesPlan handle {plan_id!r}")
    if handle.wide or handle.sides != "in_out" or handle.in_pad != x.shape[1] or handle.out_n != out_n:
        raise ValueError(f"ExtRatesPlan {handle.plan_id} serves sides={handle.sides}, in_pad={handle.in_pad}, "
                         f"out_n={handle.out_n}, wide={handle.wide}")
    if handle.device != x.device:
        raise ValueError(f"PQX x, suh and svh require device {handle.device}")
    if type(k) not in (int, float) or k not in EXTENDED_HALF_RATES or round(2 * float(k)) != handle.k2:
        raise ValueError(f"ExtRatesPlan {handle.plan_id} serves k2={handle.k2}, got bits_per_weight={k!r}")
    _check(trellis, "trellis", x, torch.int16, (handle.in_pad // TILE, handle.out_pad // TILE, 8 * handle.k2))
    _check(suh, "suh", x, torch.half, (handle.in_pad,))
    _check(svh, "svh", x, torch.half, (handle.out_pad,))
    if _tensor_identity(trellis) != handle.trellis_id or _tensor_identity(svh) != handle.svh_id:
        raise ValueError(f"ExtRatesPlan {handle.plan_id} does not match supplied trellis or svh")
    if _tensor_identity(suh) not in handle.suh_ids:
        raise ValueError(f"ExtRatesPlan {handle.plan_id} does not match supplied suh")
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
    epilogue_mode()
    with _EXT_RATES_LOCK:
        handle = _EXT_RATES_PLANS.get(plan_id) if type(plan_id) is int else None
    if handle is None:
        raise ValueError(f"Unknown or expired ExtRatesPlan handle {plan_id!r}")
    return ext_rates_forward(x, handle, suh, svh, out_n, sides=sides, fp32=out_fp32, wide=wide)


def _atoi_nonzero(raw: str) -> bool:
    match = re.match(r"\s*([+-]?\d+)", raw)
    return bool(match and int(match.group(1)) != 0)


def int8_gemv_enabled() -> bool:
    """True when EXL3_INT8_GEMV or PQX_INT8_GEMV enables the INT8-activation exl3_gemm path."""
    return (_atoi_nonzero(os.environ.get("EXL3_INT8_GEMV", "0"))
            or _atoi_nonzero(os.environ.get("PQX_INT8_GEMV", "0")))


def assert_a16_decode_env(*, name: str = "") -> None:
    """Fail closed if EXL3_INT8_GEMV / PQX_INT8_GEMV would demote exl3_gemm decode below A16.

    In C++ (exl3_gemv_int8.cu), an unset EXL3_INT8_GEMV defaults to mode 2 (INT8/A8) on CUDA,
    and any C-atoi-nonzero value enables INT8 decode. Seed unset EXL3_INT8_GEMV to "0" before
    extension dispatch and fail closed with RuntimeError when either env var is nonzero.
    """
    if int8_gemv_enabled():
        prefix = f"{name}: " if name else ""
        raise RuntimeError(
            f"{prefix}decode A16 activation invariant violation: "
            f"EXL3_INT8_GEMV={os.environ.get('EXL3_INT8_GEMV')!r}, "
            f"PQX_INT8_GEMV={os.environ.get('PQX_INT8_GEMV')!r} would demote exl3_gemm decode below A16; "
            f"unset or set both to 0"
        )
    os.environ.setdefault("EXL3_INT8_GEMV", "0")


def gemm_unchecked(gemm, x, trellis, suh, svh, out_fp32, out_n):
    """Run exl3_gemm on operands that _operands already accepted, with x non-empty."""
    assert_a16_decode_env(name="exl3_gemm")
    if x.device != trellis.device:
        raise ValueError(f"PQX x requires device {trellis.device}")
    n = svh.numel()
    c = _output(x, n, out_fp32)
    gemm(x, trellis, c, suh, gemm_scratch(x), svh, -1, False, True, 0)
    return c[:, :out_n].contiguous() if out_n < n else c


def pqx_gemm_fwd(x: Tensor, trellis: Tensor, suh: Tensor, svh: Tensor,
                  out_fp32: bool, out_n: int) -> Tensor:
    epilogue_mode()
    assert_a16_decode_env(name="pqx_gemm_fwd")
    _operands(x, trellis, suh, svh, out_n)
    if not x.size(0):
        return _output(x, out_n, out_fp32)
    return gemm_unchecked(get_ext().exl3_gemm, x, trellis, suh, svh, out_fp32, out_n)


def _prefill(x, trellis, suh, svh, k, out_fp32, out_n, int8):
    epilogue_mode()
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
    epilogue_mode()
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


class _Utq1PlanRegistry:
    """Thread-safe weakref registry keyed by deterministic UTQ1 content-key plan IDs.

    Allows multiple live instances with identical content keys (e.g. duplicate checkpoints in one
    process) to coexist without one instance's GC evicting the other, while automatically removing
    the key as soon as all matching handles are garbage-collected.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: dict[str, list[weakref.ref]] = {}

    def register(self, plan_id: str, handle) -> None:
        def _cleanup(dead_ref, key=plan_id):
            with self._lock:
                refs = self._entries.get(key)
                if not refs:
                    return
                alive = [r for r in refs if r is not dead_ref and r() is not None]
                if alive:
                    self._entries[key] = alive
                else:
                    self._entries.pop(key, None)

        ref = weakref.ref(handle, _cleanup)
        with self._lock:
            refs = [r for r in self._entries.get(plan_id, ()) if r() is not None]
            refs.append(ref)
            self._entries[plan_id] = refs

    def get(self, plan_id):
        if type(plan_id) is not str or not plan_id:
            return None
        with self._lock:
            refs = self._entries.get(plan_id)
            if not refs:
                return None
            for ref in reversed(refs):
                handle = ref()
                if handle is not None:
                    return handle
            self._entries.pop(plan_id, None)
            return None

    def __contains__(self, plan_id) -> bool:
        return self.get(plan_id) is not None

    def __len__(self) -> int:
        with self._lock:
            return sum(1 for refs in self._entries.values() if any(r() is not None for r in refs))


_UTQ1_PLANS = _Utq1PlanRegistry()


def _utq1_device_tag(device) -> str:
    if device.type == "cuda" and device.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(device)


_UTQ1_DIGEST_CHUNK_BYTES = 8 * 1024 * 1024


def _utq1_tensor_digest(tensors) -> bytes:
    """Deterministic SHA-256 content digest over 100% of every tensor's metadata and raw bytes.

    Hashes every byte without sampling so two weights differing at any single byte can never share
    a content-key plan ID. CPU tensors are hashed zero-copy; non-CPU tensors are batched up to
    ``_UTQ1_DIGEST_CHUNK_BYTES`` per D2H transfer so MoE layers avoid per-expert sync overhead
    without allocating a full-layer device temporary.
    """
    h = hashlib.sha256()
    pending = []
    pending_bytes = 0

    def _flush():
        nonlocal pending_bytes
        if not pending:
            return
        if len(pending) == 1:
            meta, raw = pending[0]
            h.update(meta)
            if raw.numel():
                h.update(memoryview(raw.contiguous().cpu().numpy()))
        else:
            joined = torch.cat([raw for _, raw in pending]).contiguous().cpu().numpy()
            mv = memoryview(joined)
            offset = 0
            for meta, raw in pending:
                size = raw.numel()
                h.update(meta)
                if size:
                    h.update(mv[offset:offset + size])
                    offset += size
        pending.clear()
        pending_bytes = 0

    for t in tensors:
        raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
        nbytes = raw.numel()
        meta = (
            struct.pack("<QQ", nbytes, len(t.shape))
            + b"".join(struct.pack("<Q", dim) for dim in t.shape)
            + str(t.dtype).encode("ascii")
            + b"\0"
        )
        if nbytes == 0:
            _flush()
            h.update(meta)
        elif raw.device.type == "cpu":
            _flush()
            h.update(meta)
            h.update(memoryview(raw.numpy()))
        elif nbytes > _UTQ1_DIGEST_CHUNK_BYTES:
            _flush()
            h.update(meta)
            for start in range(0, nbytes, _UTQ1_DIGEST_CHUNK_BYTES):
                chunk = raw[start:start + _UTQ1_DIGEST_CHUNK_BYTES]
                h.update(memoryview(chunk.contiguous().cpu().numpy()))
        else:
            if pending_bytes + nbytes > _UTQ1_DIGEST_CHUNK_BYTES:
                _flush()
            pending.append((meta, raw))
            pending_bytes += nbytes
    _flush()
    return h.digest()


def _utq1_plan_key(
    kind: str,
    *,
    device,
    sidecar_sha256: str = "",
    prefix: str = "",
    tp_rank: int = 0,
    tp_size: int = 1,
    ep_rank: int = 0,
    ep_size: int = 1,
    geometry: tuple = (),
    tensors: tuple = (),
) -> str:
    require(kind in ("linear", "moe"), f"UTQ1 invalid plan kind {kind!r}")
    require(isinstance(sidecar_sha256, str) and isinstance(prefix, str), "UTQ1 invalid plan key metadata")
    require(all(type(v) is int for v in (tp_rank, tp_size, ep_rank, ep_size))
            and tp_size >= 1 and 0 <= tp_rank < tp_size and ep_size >= 1 and 0 <= ep_rank < ep_size,
            "UTQ1 invalid plan rank metadata")
    h = hashlib.sha256()
    h.update(b"vllm-pqx.utq1.plan.v1\0")
    for field in (kind, sidecar_sha256, prefix, _utq1_device_tag(device)):
        encoded = field.encode("utf-8")
        h.update(struct.pack("<Q", len(encoded)))
        h.update(encoded)
    h.update(struct.pack("<qqqq", tp_rank, tp_size, ep_rank, ep_size))
    geom_bytes = repr(geometry).encode("utf-8")
    h.update(struct.pack("<Q", len(geom_bytes)))
    h.update(geom_bytes)
    h.update(_utq1_tensor_digest(tensors))
    return f"utq1:{h.hexdigest()}"


class Utq1WorkspacePool:
    """Own eager scratch and fix graph workspace bounds before capture."""

    def __init__(self):
        self.bytes_by_device = {}
        self._eager = {}
        self._lock = threading.Lock()
        self.dispatch = {}
        self._suppress = threading.local()

    @contextlib.contextmanager
    def suppress_dispatch(self):
        depth = getattr(self._suppress, "depth", 0)
        self._suppress.depth = depth + 1
        try:
            yield
        finally:
            self._suppress.depth = depth

    def reserve(self, device, capacity):
        self.bytes_by_device[device] = max(self.bytes_by_device.get(device, 0), capacity)

    def workspace(self, x, need=0, *, capturing=None):
        if _capturing(x) if capturing is None else capturing:
            # PyTorch leases this address from the active graph pool. It also orders reuse within
            # the graph. A graph cannot borrow an address from another stream's eager workspace.
            require(need <= self.bytes_by_device[x.device], "UTQ1 graph workspace exceeds the reserved bound")
            return torch.empty(need, device=x.device, dtype=torch.uint8)
        key = x.device, stream_id(x.device)
        with self._lock:
            reserved = self.bytes_by_device.get(x.device, 0)
            target = max(need, reserved)
            if target == 0:
                return torch.empty(0, device=x.device, dtype=torch.uint8)
            buf = self._eager.get(key)
            if buf is None or buf.numel() < target:
                buf = self._eager[key] = torch.empty(target, device=x.device, dtype=torch.uint8)
            return buf

    def record(self, codec, route):
        if getattr(self._suppress, "depth", 0) > 0:
            return
        with self._lock:
            counts = self.dispatch.setdefault(codec, {"native": 0, "fallback": 0, "plain": 0})
            counts[route] += 1

    def record_many(self, codecs, route):
        if not codecs or getattr(self._suppress, "depth", 0) > 0:
            return
        with self._lock:
            for codec in codecs:
                counts = self.dispatch.setdefault(codec, {"native": 0, "fallback": 0, "plain": 0})
                counts[route] += 1

    def workspace_bytes(self):
        return sum(buf.untyped_storage().nbytes() for buf in self._eager.values())


def utq1_capture_bounds():
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return CAPTURE_SIZES, max(CAPTURE_SIZES)
    cfg = get_current_vllm_config_or_none()
    cc = getattr(cfg, "compilation_config", None)
    sizes = tuple(getattr(cc, "cudagraph_capture_sizes", None) or ())
    max_capture = getattr(cc, "max_cudagraph_capture_size", None) or 0
    scheduler = getattr(cfg, "scheduler_config", None)
    rows = getattr(scheduler, "max_num_batched_tokens", None) or 0
    return sizes, max(1, rows, max_capture, *sizes)


class _Utq1Handle:
    def __init__(self, plan, pool, device, k, n, *, plan_id, rows, selected=None, topk=None, codecs=()):
        require(type(plan_id) is str and plan_id.startswith("utq1:"), "UTQ1 invalid content-key plan ID")
        self.plan, self.pool, self.device = plan, pool, device
        self.k, self.n, self.rows, self.selected, self.topk = k, n, rows, selected, topk
        self.codecs = codecs
        self.act = {}  # {leaf: declared activation format}
        self._need_cache, self._format_cache = {}, {}
        self._empty_work = torch.empty(0, device=device, dtype=torch.uint8)
        capacity = self.need(rows)
        if selected is not None:
            capacity = max(capacity, self.need(rows, selected))
        self._capacity = capacity
        self._eager_rows = rows
        self._eager_cap = capacity
        pool.reserve(device, capacity)
        self.plan_id = plan_id
        _UTQ1_PLANS.register(self.plan_id, self)

    def formats(self, rows=-1):
        """The activation format that each leaf executes in a call of ``rows`` rows; -1 is a long call."""
        if self.topk is not None:
            return ("bf16",) * len(self.act)
        if rows not in self._format_cache:
            if len(self._format_cache) >= 256:
                self._format_cache.clear()
            self._format_cache[rows] = tuple(self.plan.activation_formats(rows))
        return self._format_cache[rows]

    def need(self, rows, selected=-1):
        key = (rows, selected)
        cached = self._need_cache.get(key)
        if cached is not None:
            return cached
        need = self.plan.workspace_bytes(rows, selected) if self.topk is None else self.plan.workspace_bytes(rows)
        require(type(need) is int and need >= 0, "UTQ1 invalid native workspace size")
        if len(self._need_cache) < 256:
            self._need_cache[key] = need
        return need

    def work(self, x, selected=-1):
        m = x.shape[0]
        capturing = _capturing(x)
        if capturing:
            require(m <= self.rows and (selected == -1 or self.selected is not None and selected <= self.selected),
                    "UTQ1 request exceeds the declared capture bounds")
            need = self.need(m, selected)
            if need == 0:
                return self._empty_work
            work = self.pool.workspace(x, need, capturing=True)
        else:
            in_bounds = m <= self._eager_rows and (
                selected == -1 or (self.selected is not None and selected <= self.selected))
            if in_bounds:
                if self._eager_cap == 0 and self.pool.bytes_by_device.get(self.device, 0) == 0:
                    return self._empty_work
                work = self.pool.workspace(x, self._eager_cap, capturing=False)
            else:
                need = self.need(m, selected)
                if selected == -1:
                    self._eager_cap = max(self._eager_cap, need)
                    self._eager_rows = m
                if need == 0 and self.pool.bytes_by_device.get(self.device, 0) == 0:
                    return self._empty_work
                work = self.pool.workspace(x, need, capturing=False)
        require(work.numel() == 0 or self.device.type != "cuda" or work.data_ptr() % SLAB_ALIGNMENT == 0,
                "UTQ1 workspace alignment")
        return work


def _utq1_operands(trellises, su, sv, k2):
    require(trellises and len(trellises) == len(su) == len(sv) == len(k2), "UTQ1 incomplete native operands")
    device = trellises[0].device
    for b, u, v, rate in zip(trellises, su, sv, k2):
        require(all(t.device == device and t.is_contiguous() and not t.is_neg() and not t.is_conj()
                    and t.data_ptr() % 16 == 0 for t in (b, u, v)), "UTQ1 invalid native weight storage")
        require(rate in UTQ1_K2 and u.ndim == v.ndim == 1 and u.numel() > 0 and v.numel() > 0
                and u.numel() % TILE == v.numel() % TILE == 0
                and b.shape == (u.numel() // TILE, v.numel() // TILE, 8 * rate)
                and b.dtype == torch.int16 and u.dtype == v.dtype and u.dtype in (torch.half, torch.bfloat16),
                "UTQ1 invalid native weight geometry or dtype")
    return device


def utq1_activation_format(leaf):
    """The prefill activation format of a UTQ1 leaf as the native plan names it; fp16 and no declaration are A16."""
    if leaf.activation_bits == DEFAULT_ACTIVATION_BITS:
        return "bf16"
    return leaf.activation_format or UTQ1_ACTIVATION_FORMATS[leaf.activation_bits][1]


def require_a16_experts(prefix, leaves):
    """Routed UTQ1 experts run A16 on every route. A declaration of fewer bits is refused before any expert is bound."""
    for leaf in leaves:
        require(leaf.quant_format != QUANT_FORMAT_UTQ1 or utq1_activation_format(leaf) == "bf16",
                f"{prefix} routed experts run A16 activations, but {leaf.name} declares {leaf.activation_format or leaf.activation_bits}")


def prepare_utq1_linear(trellises, su, sv, k2, act, pool, *, names=(), rows, head=False,
                        sidecar_sha256="", prefix="", tp_rank=0, tp_size=1):
    device = _utq1_operands(trellises, su, sv, k2)
    require(1 <= len(k2) <= 4 and all(rate in UTQ1_K2 for rate in k2) and len({u.numel() for u in su}) == 1
            and (not head or len(k2) == 1) and len(act) == len(k2), "UTQ1 invalid linear plan geometry")
    require(not head or act[0] == "bf16", f"{prefix} UTQ1 head needs A16 activations")
    ext = get_utq_ext(device)
    plan = ext.Utq1LinearPlan(trellises, su, sv, k2, act)
    executed = tuple(plan.activation_formats())  # of each leaf: the declared format, or bf16 when this GPU has no kernel for it
    require(len(executed) == len(act), "UTQ1 invalid plan activation modes")
    for want, have in zip(act, executed):
        assert_activation_precision_monotonic(ACTIVATION_FORMAT_BITS[want], ACTIVATION_FORMAT_BITS[have], name=prefix)
    info = plan.info()
    require(isinstance(info, dict) and type(info.get("m_gemv")) is int and info["m_gemv"] > 0,
            "UTQ1 invalid linear plan info")
    expected = _storage_sizes(itertools.chain(trellises, su, sv))
    require(_storage_sizes(plan.resident_tensors()) == expected, "UTQ1 linear resident planes disagree with the ABI")
    k = su[0].numel()
    n = sum(v.numel() for v in sv)
    plan_id = _utq1_plan_key(
        "linear",
        device=device,
        sidecar_sha256=sidecar_sha256,
        prefix=prefix,
        tp_rank=tp_rank,
        tp_size=tp_size,
        geometry=(k, n, bool(head), tuple(int(r) for r in k2), tuple(v.numel() for v in sv), executed),
        tensors=tuple(itertools.chain(trellises, su, sv)),
    )
    handle = _Utq1Handle(plan, pool, device, k, n, plan_id=plan_id, rows=rows, selected=n if head else None)
    names = names or [f"{prefix}#{i}" for i in range(len(act))]
    require(len(names) == len(act), "UTQ1 invalid leaf names")
    handle.info, handle.act = info, dict(zip(names, act))
    return handle


def prepare_utq1_moe(trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit, pool,
                     *, names, rows, codecs, sidecar_sha256="", prefix="", tp_rank=0, tp_size=1, ep_rank=0, ep_size=1):
    device = _utq1_operands(trellises, su, sv, k2)
    require(g2l.device == device and g2l.dtype == torch.long and g2l.ndim == 1 and g2l.is_contiguous()
            and not g2l.is_neg() and g2l.data_ptr() % 16 == 0, "UTQ1 invalid expert map storage")
    plan = get_utq_ext(device).Utq1MoePlan(trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit)
    roles = 2 if activation == "relu2_no_mul" else 3
    expected = _storage_sizes(itertools.chain(trellises, su, sv))
    live = _storage_sizes(plan.resident_tensors())
    map_key, = _storage_sizes((g2l,))
    require(expected.keys() <= live.keys() and map_key in live and all(key[0] == device for key in live)
            and sum(live.values()) - sum(expected.values()) == utq1_moe_table_bytes(len(codec) // roles, roles, g2l.numel()),
            "UTQ1 MoE resident planes, map or device table bytes disagree with the ABI")
    limit_bits = struct.pack("<d", 0.0 if limit == 0 else float(limit))
    plan_id = _utq1_plan_key(
        "moe",
        device=device,
        sidecar_sha256=sidecar_sha256,
        prefix=prefix,
        tp_rank=tp_rank,
        tp_size=tp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
        geometry=(
            int(h), int(i), int(topk), str(activation), limit_bits,
            tuple(int(c) for c in codec), tuple(int(r) for r in k2),
            tuple(int(r) for r in rotation), tuple(str(c) for c in codecs),
        ),
        tensors=tuple(itertools.chain(trellises, su, sv, (g2l,))),
    )
    handle = _Utq1Handle(plan, pool, device, h, h, plan_id=plan_id, rows=rows, topk=topk, codecs=codecs)
    handle.act = {name: "bf16" for name, utq1 in zip(names, codec) if utq1}
    return handle


def _utq1_handle(plan_id, t, *, moe=False):
    h = _UTQ1_PLANS.get(plan_id) if type(plan_id) is str else None
    require(h is not None and (h.topk is not None) == moe, f"UTQ1 invalid plan ID {plan_id!r}")
    require(t.device == h.device, f"UTQ1 expected plan device {h.device}, got {t.device}")
    return h


def _utq1_plain(t):
    if t is None:
        return None
    require(not t.is_neg() and not t.is_conj(), "UTQ1 does not accept negative or conjugate views")
    if t.is_contiguous() and (not t.numel() or t.data_ptr() % 16 == 0):
        return t
    return plain(t, 16)


def _utq1_input(x, handle):
    require(x.ndim == 2 and x.shape[1] == handle.k and x.dtype in (torch.half, torch.bfloat16),
            "UTQ1 invalid activation shape or dtype")
    return _utq1_plain(x)


def _utq1_bias(bias, h, dtype):
    if bias is not None:
        require(bias.shape == (h.n,) and bias.dtype == dtype and bias.device == h.device, "UTQ1 invalid bias")
    return _utq1_plain(bias)


def _utq1_linear_fake(x, plan_id, width, out_fp32, bias):
    return x.new_empty((x.shape[0], width), dtype=torch.float32 if out_fp32 else x.dtype)


def pqx_utq1_linear_fwd(x: Tensor, plan_id: str, width: int, out_fp32: bool, bias: Optional[Tensor]) -> Tensor:
    h = _utq1_handle(plan_id, x)
    require(width == h.n, "UTQ1 output width does not match the plan")
    x = _utq1_input(x, h)
    out = _utq1_linear_fake(x, plan_id, width, out_fp32, bias)
    bias = _utq1_bias(bias, h, out.dtype)
    if out.numel():
        h.plan.run_into(x, out, h.work(x), bias)
        h.pool.record("utq1", "native")
        if set(h.act.values()) != {"bf16"}:        # a plan with a low-bit declaration also counts the format that each leaf ran
            h.pool.record_many([f"utq1_{f}" for f in h.formats(x.shape[0])], "native")
    return out


def _utq1_columns_fake(x, ids, plan_id, out_fp32, bias):
    return _utq1_linear_fake(x, plan_id, ids.shape[-1], out_fp32, bias)


def pqx_utq1_columns_fwd(x: Tensor, ids: Tensor, plan_id: str, out_fp32: bool, bias: Optional[Tensor]) -> Tensor:
    h = _utq1_handle(plan_id, x)
    x = _utq1_input(x, h)
    require(h.selected is not None and ids.device == x.device and ids.dtype == torch.int32
            and (ids.ndim == 1 or ids.ndim == 2 and ids.shape[0] == x.shape[0]), "UTQ1 invalid column selection")
    out = _utq1_columns_fake(x, ids, plan_id, out_fp32, bias)
    bias = _utq1_bias(bias, h, out.dtype)
    if out.numel():
        h.plan.columns_into(x, _utq1_plain(ids), out, h.work(x, ids.shape[-1]), bias)
        h.pool.record("utq1", "native")
    return out


def _utq1_tiles_fake(ids, plan_id, in_features):
    return ids.new_empty((ids.shape[0], in_features, TILE), dtype=torch.half)


def pqx_utq1_tiles_fwd(ids: Tensor, plan_id: str, in_features: int) -> Tensor:
    h = _utq1_handle(plan_id, ids)
    require(h.selected is not None and in_features == h.k and ids.ndim == 1 and ids.dtype == torch.int32,
            "UTQ1 invalid tile selection")
    out = _utq1_tiles_fake(ids, plan_id, in_features)
    if out.numel():
        h.plan.decode_tiles_into(_utq1_plain(ids), out)
        h.pool.record("utq1", "native")
    return out


def _utq1_moe_fake(x, ids, weights, plan_id):
    return x.new_empty(x.shape)


def pqx_utq1_moe_fwd(x: Tensor, ids: Tensor, weights: Tensor, plan_id: str) -> Tensor:
    h = _utq1_handle(plan_id, x, moe=True)
    x = _utq1_input(x, h)
    require(ids.device == weights.device == x.device and ids.shape == weights.shape == (x.shape[0], h.topk)
            and ids.dtype in (torch.int32, torch.int64)
            and weights.dtype in (torch.half, torch.bfloat16, torch.float32), "UTQ1 invalid routing inputs")
    out = _utq1_moe_fake(x, ids, weights, plan_id)
    if out.numel():
        h.plan.run_into(x, _utq1_plain(ids), _utq1_plain(weights), out, h.work(x))
        h.pool.record_many(h.codecs, "native")
    return out


def _native_fp_linear_fake(x, weight, weight_scale, fmt, prefill, decode_rows, hw_rows):
    return x.new_empty((x.shape[0], weight.shape[0]))


def pqx_native_fp_linear_fwd(x: Tensor, weight: Tensor, weight_scale: Tensor, fmt: str, prefill: str,
                             decode_rows: int, hw_rows: int) -> Tensor:
    """Run one native FP8 slice. The row count selects the backend here, at run time: vLLM drops the guards of a
    compiled graph, so a branch in traced code would serve every batch size with the backend of the first trace."""
    if x.shape[0] <= decode_rows:
        backend = "gemv"
    elif prefill == "hw_fp8" and x.shape[0] >= hw_rows and weight.shape[0] % TILE == weight.shape[1] % TILE == 0:
        backend = "auto"  # hw_fp8, or dequant_blas when the call is not eligible (for example in graph capture)
    else:
        backend = "dequant_blas"
    return get_native_fp(x.device).native_fp_linear(x, weight, weight_scale, fmt, backend=backend)


def _resident_storages(tensors):
    seen = set()
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = tensor.device, storage.data_ptr()
        if storage.nbytes() and key not in seen:
            seen.add(key)
            yield key, storage.nbytes(), tensor


def _storage_sizes(tensors):
    return {key: size for key, size, _ in _resident_storages(tensors)}


def resident_tensors(mod, *, recurse=True):
    """Return one owning tensor per live storage across mod (and submodules when recurse=True).

    Workspace is a separate scope. Shared backing storage across submodules is deduplicated once.
    """
    modules = mod.modules() if recurse else (mod,)
    tensors = itertools.chain.from_iterable(
        itertools.chain(
            sub.parameters(recurse=False),
            sub.buffers(recurse=False),
            *(h.plan.resident_tensors() for h in getattr(sub, "_pqx_utq1_plans", ())),
            *(p.resident_tensors() for p in getattr(sub, "_pqx_native_fp_plans", ())),
        )
        for sub in modules
    )
    return tuple(t for _, _, t in _resident_storages(tensors))


def utq1_route_census(mod):
    """Return bind-time static route counts across mod and its submodules.

    Route selection is fixed at process_weights_after_loading, so this census
    is exact across eager, torch.compile, and CUDA/HIP graph replay.
    """
    result = {}
    for sub in mod.modules():
        for codec, route in getattr(sub, "_pqx_routes", ()):
            counts = result.setdefault(codec, {"native": 0, "fallback": 0, "plain": 0})
            counts[route] += 1
    return result


def utq1_activation_census(mod, rows=-1):
    """{leaf: (declared, executed)} of the activation format of every UTQ1 leaf, routed experts included, in a call of ``rows`` rows.

    -1 is a long prefill call. The executed format is A16 when this GPU has no kernel for the declared one or the call is short.
    """
    return {leaf: (declared, executed) for sub in mod.modules() for h in getattr(sub, "_pqx_utq1_plans", ())
            for (leaf, declared), executed in zip(h.act.items(), h.formats(rows))}


def utq1_dispatch_counts(mod, *, reset=False):
    """Return eager-only plugin forward dispatches excluding bind-time warmup.

    Compiled and graph-replayed serving gates should read utq1_route_census(mod).
    """
    pool = getattr(mod, "_pqx_utq1_workspace", None)
    if pool is None:
        return {}
    with pool._lock:
        result = {codec: dict(counts) for codec, counts in pool.dispatch.items()}
        if reset:
            pool.dispatch.clear()
    return result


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

    def bf16_linear(x, trellises, suhs, svhs, widths, ks, fp32_flags, int8_prefills, suh_abs, suh_max, suh_norm,
                    mode, bias, plan_ids=None):
        return x.new_empty((x.shape[0], sum(widths)), dtype=torch.bfloat16)

    def bf16_rescale(x, suh_abs, suh_max, suh_norm, mode):
        return (x.new_empty(x.shape, dtype=torch.float16),
                x.new_empty((x.shape[0] if mode == "auto" else 0, 2), dtype=torch.float32))

    def bf16_unscale_into(y, scale, width, bias):
        return y.new_empty((y.shape[0], width), dtype=torch.bfloat16)

    def moe_prep(x, topk_ids, topk_weights, g2l, local_e, hi):
        m, topk = topk_ids.shape
        return (x.new_empty((m, hi or pad_128(x.shape[-1])), dtype=torch.half),
                x.new_empty((m, topk), dtype=torch.int64), x.new_empty((m, topk), dtype=torch.half))

    def moe_swiglu(gate, up, layout, limit, slot_w, sel, down_suh, i_pad, out_dtype):
        return gate.new_empty((gate.shape[0], _moe_swiglu_cols(gate, layout, down_suh, i_pad)),
                              dtype=_OUT_DTYPES.get(out_dtype, torch.half))

    def moe_reduce(expert_out, sel, rw, slot_map, pre_weighted, scale, shared, hidden_size):
        return expert_out.new_empty((sel.shape[0], hidden_size or expert_out.shape[-1]), dtype=torch.bfloat16)

    for fn, fake in ((pqx_utq1_linear_fwd, _utq1_linear_fake), (pqx_utq1_columns_fwd, _utq1_columns_fake),
                     (pqx_utq1_tiles_fwd, _utq1_tiles_fake), (pqx_utq1_moe_fwd, _utq1_moe_fake),
                     (pqx_native_fp_linear_fwd, _native_fp_linear_fake),
                     (pqx_reconstruct_fwd, reconstruct), (pqx_ring_embedding, embedding),
                     (pqx_ext_rates_fwd, ext_rates), (pqx_gemm_fwd, gemm),
                     (pqx_fp16_prefill, prefill), (pqx_int8_prefill, prefill),
                     (pqx_bf16_linear_fwd, bf16_linear), (pqx_bf16_rescale_fwd, bf16_rescale),
                     (pqx_bf16_unscale_fwd, bf16_unscale_into), (pqx_moe_bf16_prep_fwd, moe_prep),
                     (pqx_moe_swiglu_clamp_fwd, moe_swiglu), (pqx_moe_weighted_reduce_bf16_fwd, moe_reduce)):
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


def scale_factors(scale):
    """Return the (m, 1) FP32 first and second factors of a scale: an (m, 2) tensor or a (first, second) pair."""
    return scale.split(1, dim=1) if isinstance(scale, Tensor) else scale


def _span(t):
    """Return the [start, end) byte addresses that t can read or write, from its sizes and strides."""
    if not t.numel():
        return 0, 0
    start = t.data_ptr()
    return start, start + (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))) * t.element_size()


def _overlap(a, b):
    if a.device != b.device or a.is_meta:
        return False
    (a0, a1), (b0, b1) = _span(a), _span(b)
    return a0 < b1 and b0 < a1


def _unique_elements(t):
    if t.is_neg() or t.is_conj():
        return False
    if not t.numel():
        return True
    extent = 1
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size > 1:
            if stride < extent:
                return False
            extent += (size - 1) * stride
    return True


def _can_mutate_in_place(c, *others):
    """True when c has no negative or conjugate bit, each element of c has its own bytes, and no tensor of others
    shares a byte range with c. It reads only metadata, so it never synchronizes. Under torch.compile it reads no
    layout and returns False."""
    if torch.compiler.is_compiling() or not _unique_elements(c):
        return False
    return not any(isinstance(t, Tensor) and _overlap(c, t) for t in others)


def _validate_bf16_unscale_out(out, first, second):
    if not _unique_elements(out):
        raise ValueError("PQX bf16_unscale out requires unique non-negated elements")
    if (first is not None and _overlap(out, first)) or (second is not None and _overlap(out, second)):
        raise ValueError("PQX bf16_unscale out must not overlap scale")


@torch.library.custom_op("pqx::_check_bf16_unscale_out", mutates_args=())
def _check_bf16_unscale_out_op(out: Tensor, first: Optional[Tensor], second: Optional[Tensor]) -> Tensor:
    _validate_bf16_unscale_out(out, first, second)
    return out.new_empty(0, dtype=torch.int8)


@_check_bf16_unscale_out_op.register_fake
def _(out: Tensor, first: Optional[Tensor], second: Optional[Tensor]) -> Tensor:
    return out.new_empty(0, dtype=torch.int8)


@torch.library.custom_op("pqx::_write_bf16_unscale_out", mutates_args=("out",))
def _write_bf16_unscale_out_op(out: Tensor, src: Tensor, token: Tensor, check_src_overlap: bool) -> None:
    _ = token
    out.copy_(src.clone() if check_src_overlap and _overlap(src, out) else src)


@_write_bf16_unscale_out_op.register_fake
def _(out: Tensor, src: Tensor, token: Tensor, check_src_overlap: bool) -> None:
    return None


def bf16_unscale(c, scale, *, inplace=False, out=None):
    """Return c * first * second, clamped to the BF16 range, as BF16. scale is as for scale_factors, or None.

    inplace=True lets an FP32 c hold the FP32 product when c owns its bytes. With internal overlap, a negative bit,
    or bytes shared with the scale or out, the product goes to a new tensor. Otherwise c is never written, and the
    result never shares storage with c. out, when given, is a BF16 tensor of c's shape and device, with unique
    non-negated elements and disjoint from scale, that receives the result, and the call returns it."""
    compiling = torch.compiler.is_compiling()
    first, second = scale_factors(scale) if scale is not None else (None, None)
    t_first = first if isinstance(first, Tensor) else None
    t_second = second if isinstance(second, Tensor) else None
    token = None
    if out is not None:
        if (not isinstance(out, Tensor) or out.dtype != torch.bfloat16
                or out.shape != c.shape or out.device != c.device):
            raise ValueError(f"PQX bf16_unscale out requires bfloat16 {tuple(c.shape)} on {c.device}")
        if compiling:
            token = _check_bf16_unscale_out_op(out, t_first, t_second)
        else:
            _validate_bf16_unscale_out(out, t_first, t_second)
    if scale is not None:
        mutate = c.dtype != torch.float32 or (inplace and _can_mutate_in_place(c, first, second, out))
        c = c.float().mul_(first) if mutate else c * first
        c = c.mul_(second).clamp_(-_BF16_MAX, _BF16_MAX)
    if out is None:
        return c.clone() if c.dtype == torch.bfloat16 and not inplace else c.bfloat16()
    if compiling:
        _write_bf16_unscale_out_op(out, c, token, scale is None)
        return out
    return out.copy_(c.clone() if scale is None and _overlap(c, out) else c)


def plain(t, align=1):
    """Return t, or a copy of it, as a native kernel reads it: contiguous, with no negative or conjugate bit, and
    aligned to align bytes. None stays None."""
    if t is not None:
        t = t.contiguous().resolve_neg().resolve_conj()
        if t.data_ptr() % align:
            t = t.clone()
    return t


# Optional fused BF16 kernels of the native extension. Each replaces a chain of small PyTorch launches with the
# same IEEE operations. The native rescale sums each 128-column block in its own order, so an "auto" scale above 1
# can differ from the PyTorch one in the last bits. PqxLinearMethod binds the kernels once at load for eager CUDA,
# and the registered pqx_bf16_* ops look them up when they run, so torch.compile and CUDA graphs execute them too.
# The wrappers below are the only callers, so each ABI is stated once, there.
EPILOGUE_KERNELS = ("pqx_bf16_rescale_had128", "pqx_stacked_gemv_bf16", "pqx_stacked_gemv_bf16_workspace_bytes")
FUSED_BF16_KERNELS = ("bf16_rescale_to_fp16", "fp32_unscale_to_bf16_into", "pqx_multi_gemv_bf16", *EPILOGUE_KERNELS)


def fused_bf16_kernels(ext):
    """Return each fused BF16 kernel that ext exports, by name. A missing kernel maps to None."""
    return {name: fn if callable(fn := getattr(ext, name, None)) else None for name in FUSED_BF16_KERNELS}


def epilogue_fns(kernels):
    """Return the three stacked epilogue kernels of fused_bf16_kernels, or None unless ext exports all three."""
    fns = tuple(kernels[name] for name in EPILOGUE_KERNELS)
    return fns if all(fns) else None


def epilogue_mode():
    """Return VLLM_PQX_EPILOGUE: "off", "auto" (the default) or "force". It is read at each call."""
    mode = os.environ.get("VLLM_PQX_EPILOGUE", "auto")
    if mode not in EPILOGUE_MODES:
        raise ValueError(f"Invalid VLLM_PQX_EPILOGUE={mode}")
    return mode


def epilogue_enabled(auto, *, mode=None):
    """True when VLLM_PQX_EPILOGUE selects the stacked epilogue for a call that it serves, with auto the "auto"
    choice of epilogue_auto for that call."""
    if mode is None:
        mode = epilogue_mode()
    elif mode not in EPILOGUE_MODES:
        raise ValueError(f"Invalid VLLM_PQX_EPILOGUE={mode}")
    return mode == "force" or (mode == "auto" and auto)


def epilogue_auto(is_hip, k, k2s, out_cols):
    """The "auto" choice: the geometries where decode A/Bs of the two stacked launches against the per-leaf path
    favored the stacked launches. A half-bit leaf has an odd k2. On ROCm: 3 or more leaves with k <= 2048, or a
    half-bit leaf with 65536 or more output columns. On CUDA: 3 or more leaves, and a half-bit leaf with k and the
    output columns at most 4096, or 4 leaves with k <= 2048 and at most 1024 output columns."""
    leaves, half = len(k2s), any(k2 & 1 for k2 in k2s)
    if is_hip:
        return (leaves >= 3 and k <= 2048) or (half and out_cols >= 65536)
    return leaves >= 3 and ((half and k <= 4096 and out_cols <= 4096)
                            or (leaves == 4 and k <= 2048 and out_cols <= 1024))


def epilogue_max_rows(widths):
    """Return the largest 1..EPILOGUE_MAX_ROWS row count whose total output elements fit int32."""
    total = sum(widths)
    return min(EPILOGUE_MAX_ROWS, _INT32_MAX // total) if total > 0 else 0


def epilogue_fits(k, n_pads, k2s, widths, *, m=1, num_suh=None):
    """True when pqx_stacked_gemv_bf16 serves m rows of a (m, k) input through leaves of these padded widths, k2
    and widths: the bounds of pqx_epilogue_check_desc for the actual row count m and distinct suh count num_suh."""
    suh_count = len(k2s) if num_suh is None else num_suh
    return (type(m) is int and 1 <= m <= EPILOGUE_MAX_ROWS and type(suh_count) is int
            and 1 <= suh_count <= EPILOGUE_MAX_SUH and 0 < k <= EPILOGUE_MAX_K and k % PAD_TO == 0
            and 1 <= len(k2s) <= EPILOGUE_MAX_LEAVES and len(n_pads) == len(k2s) == len(widths)
            and all(EPILOGUE_MIN_K2 <= k2 <= EPILOGUE_MAX_K2 and 0 < n <= n_pad and n_pad % PAD_TO == 0
                    and k // TILE * (n_pad // TILE) * 4 * k2 <= _INT32_MAX for n_pad, k2, n in zip(n_pads, k2s, widths))
            and max(sum(n_pads), suh_count * m * k, m * sum(widths)) <= _INT32_MAX)


def ext_is_hip(ext):
    """True when the native extension ext, or its _C module, reports a ROCm build."""
    info = _info(ext)
    c = info.get("C")
    return bool((c if isinstance(c, dict) else {}).get("is_hip") or info.get("is_hip")
                or _info(getattr(ext, "_C", None)).get("is_hip"))


def epilogue_plan(ext, device, k, trellises, svhs, widths, *, m=1):
    """Return the n_pads, k2s and "auto" choice of mul1 leaves that rotate both sides, when the stacked epilogue of
    ext serves m rows of a (m, k) BF16 input on device through them, else None. A ROCm build needs 32-lane waves."""
    if len(trellises) != len(svhs) or len(trellises) != len(widths) or not all(
            b.ndim == 3 and b.shape[2] % 8 == 0 and b.shape[:2] == (k // TILE, v.numel() // TILE)
            for b, v in zip(trellises, svhs)):
        return None
    n_pads, k2s = tuple(v.numel() for v in svhs), tuple(b.shape[2] // 8 for b in trellises)
    if not epilogue_fits(k, n_pads, k2s, widths, m=m):
        return None
    hip = ext_is_hip(ext)
    if hip and device.type == "cuda" and getattr(torch.cuda.get_device_properties(device), "warp_size", 32) != 32:
        return None
    return n_pads, k2s, epilogue_auto(hip, k, k2s, sum(widths))


def canonical_suhs(suhs):
    """Return each suh as the first one with the same FP16 bits, so -0.0 and +0.0 differ. It synchronizes."""
    out = []
    for u in suhs:
        out.append(next((c for c in out if c.shape == u.shape
                         and torch.equal(c.view(torch.int16), u.view(torch.int16))), u))
    return out


def dedup_suhs(suhs):
    """Return the distinct suh tensors, by dtype, device, address, shape, strides and view flags, and the index of
    each leaf's among them. It reads only metadata, so it never synchronizes."""
    keys = [_tensor_identity(u) for u in suhs]
    order = list(dict.fromkeys(keys))
    return [suhs[keys.index(key)] for key in order], [order.index(key) for key in keys]


def epilogue_workspace(fn, k, n_pads, k2s, device):
    """Return the splitk_buf bytes of each m = 1..EPILOGUE_MAX_ROWS from the workspace function fn, with the
    split-K that the kernel chooses on device."""
    index = device.index or 0
    key = (fn, k, tuple(n_pads), tuple(k2s), index)
    sizes = _EPILOGUE_WORKSPACE.get(key)
    if sizes is None:
        sizes = _EPILOGUE_WORKSPACE[key] = tuple(fn(m, k, list(n_pads), list(k2s), index, 0)
                                                 for m in range(1, EPILOGUE_MAX_ROWS + 1))
    return sizes


def epilogue_scratch(x, num_suh, workspace, n_pads, k2s, mode):
    """Return the a_had, sa_part, out_scale and splitk_buf of the stacked epilogue for the (m, k) x: separate
    allocations of x's stream, each at offset 0. Outside capture, each grows for EPILOGUE_MAX_ROWS rows, and
    splitk_buf for the largest workspace of any 1..EPILOGUE_MAX_ROWS rows, since the workspace is not monotonic
    in m. In capture nothing grows: a_had or sa_part too small raises, and out_scale or splitk_buf too small is
    None, so the kernel refuses rather than allocates. out_scale is None unless mode is "auto", and splitk_buf is
    None when m needs none."""
    m, k = x.shape
    key, blocks = (x.device, stream_id(x.device)), k // PAD_TO
    a_had = _flat(_BF16_SCRATCH, ("a_had", *key), x, num_suh * EPILOGUE_MAX_ROWS * k, num_suh * m * k,
                  torch.float32)
    sa_part = _flat(_BF16_SCRATCH, ("sa_part", *key), x, num_suh * EPILOGUE_MAX_ROWS * blocks,
                    num_suh * m * blocks, torch.float32)
    if a_had is None or sa_part is None:
        raise RuntimeError("PQX fused epilogue scratch a_had and sa_part was not preallocated before graph capture. "
                           "Run PqxLinearMethod.warmup or an eager decode on the capture stream first")
    words = [-(-size // 4) for size in epilogue_workspace(workspace, k, n_pads, k2s, x.device)]
    splitk = _flat(_BF16_SCRATCH, ("splitk", *key), x, max(words), words[m - 1], torch.float32) if max(words) else None
    return (a_had.view(num_suh, m, k), sa_part.view(num_suh, m, blocks),
            _pooled(_BF16_SCRATCH, ("scale", *key), x, 2, torch.float32) if mode == "auto" else None,
            splitk if words[m - 1] else None)


def epilogue_gemv_bf16(fns, x, trellises, suhs, a_had_idx, svhs, widths, col_offsets, n_pads, k2s, suh_abs, suh_max,
                       mode, bias):
    """Return every leaf of a BF16 projection, plus bias, from the two launches of the stacked epilogue, as a new
    (m, sum(widths)) BF16 tensor.

    ABI: fns is (rescale, stacked, workspace). rescale(x_bf16, suhs, a_had, sa_part, suh_abs, suh_max, mode,
    out_scale) -> scale or None writes a_had[j] = had128(fp16(x) * suhs[j]) in FP32 and its 128-column block sums
    sa_part[j]. stacked(a_had, sa_part, trellises, svhs, widths, col_offsets, a_had_idx, out_bf16, scale, biases,
    splitk_buf, ksplit) -> None writes leaf i, from a_had[a_had_idx[i]], into the columns col_offsets[i] to
    col_offsets[i] + widths[i] of out_bf16. workspace(m, k, n_pads, k2s, device, ksplit) -> the splitk_buf bytes.
    ksplit 0 lets the kernel choose. x is the plain (m, k) BF16 input with 1 <= m <= EPILOGUE_MAX_ROWS, and the
    leaves pass epilogue_plan. suhs are the 1 to EPILOGUE_MAX_SUH distinct suh tensors. Only "auto" takes suh_abs
    and suh_max and writes a scale. bias is a plain (sum(widths),) BF16 tensor or None. The scratch is
    epilogue_scratch(x, ...)."""
    rescale, stacked, workspace = fns
    auto = mode == "auto"
    a_had, sa_part, out_scale, splitk = epilogue_scratch(x, len(suhs), workspace, n_pads, k2s, mode)
    scale = rescale(x, suhs, a_had, sa_part, suh_abs if auto else None, suh_max if auto else None, mode, out_scale)
    out = x.new_empty((x.shape[0], sum(widths)), dtype=torch.bfloat16)
    biases = None if bias is None else [bias[c:c + n] for c, n in zip(col_offsets, widths)]
    stacked(a_had, sa_part, trellises, svhs, widths, col_offsets, a_had_idx, out,
            (out_scale if scale is None else scale) if auto else None, biases, splitk, 0)
    return out


def bf16_safe_rescale_fused(fn, x, suh_abs, suh_max, suh_norm, mode):
    """Return bf16_safe_rescale(x, suh_abs, suh_max, mode, suh_norm=suh_norm) with the scale as one (m, 2) FP32
    tensor, or None unless mode is "auto".

    ABI: fn(x_bf16, suh_abs, suh_max, mode, out_fp16, out_scale) -> (x_fp16, scale or None) does it in one
    launch; without fn, PyTorch does. x is a plain (m, k) BF16 tensor. Only "auto" takes suh_abs, (k,) FP32, and
    suh_max, 0-dim FP32, and only "auto" writes a scale."""
    if fn is None:
        x16, scale = bf16_safe_rescale(x, suh_abs, suh_max, mode, suh_norm=suh_norm)
        return x16, None if scale is None else torch.cat(scale, dim=1)
    auto = mode == "auto"
    return fn(x, suh_abs if auto else None, suh_max if auto else None, mode, None, None)


def bf16_unscale_fused(fn, y, scale, out, col, width, bias, *, inplace=False):
    """Write bf16_unscale(y[:, :width], scale) + bias into the columns col:col + width of out and return out.

    ABI: fn(y, scale, out_bf16, col_offset, bias, width) -> None does it in one launch, for an FP32 y, or an FP16
    y with no scale; without fn, PyTorch does, and inplace=True lets it write y. y is a plain (m, >= width)
    tensor, scale the (m, 2) FP32 scale or None, out_bf16 a contiguous (m, >= col + width) BF16 tensor and bias a
    plain (width,) BF16 tensor or None. The bias adds in BF16: bf16(fp32(out) + fp32(bias))."""
    if fn is not None and (y.dtype == torch.float32 or (y.dtype == torch.float16 and scale is None)):
        fn(y, scale, out, col, bias, width)
        return out
    view = out[:, col:col + width]
    bf16_unscale(y[:, :width], scale, inplace=inplace, out=view)
    if bias is not None:
        view.add_(bias)
    return out


def multi_gemv_bf16(fn, x, trellises, suhs, svhs, widths, fp32_flags, suh_abs, suh_max, mode, bias):
    """Return every leaf of a BF16 projection, plus bias, from one launch of fn, as a new (m, sum(widths)) BF16
    tensor.

    ABI: fn(x_bf16, trellises, suhs, svhs, widths, fp32_flags, out_bf16, suh_abs, suh_max, mode, bias, mcg, mul1,
    x_fp16_buf, a_had_buf, scale_buf, c_buf) -> None. x is the plain (m, k) BF16 input with 1 <= m <=
    MAX_DECODE_ROWS. The 1 to MAX_MULTI_GEMV_LEAVES leaves are exl3_gemm leaves with no gain, in output order,
    each with its packed planes, output width and FP32 output flag. Only "auto" takes suh_abs and suh_max. bias
    is a plain (sum(widths),) BF16 tensor or None. The scratch is multi_gemv_scratch(x, ...)."""
    assert_a16_decode_env(name="multi_gemv_bf16")
    out = x.new_empty((x.shape[0], sum(widths)), dtype=torch.bfloat16)
    auto = mode == "auto"
    fn(x, trellises, suhs, svhs, widths, fp32_flags, out, suh_abs if auto else None, suh_max if auto else None,
       mode, bias, False, True, *multi_gemv_scratch(x, max(v.numel() for v in svhs), mode))
    return out


def _check_auto_scales(x, suh_abs, suh_max, suh_norm):
    k = x.shape[1]
    for name, t, shapes in (("suh_abs", suh_abs, ((k,),)), ("suh_max", suh_max, ((), (1,)))):
        if (not isinstance(t, Tensor) or t.dtype != torch.float32 or t.device != x.device
                or t.shape not in shapes or not t.is_contiguous() or t.is_neg() or t.is_conj()):
            raise ValueError(f"PQX {name} requires contiguous float32 {shapes} on {x.device}")
    if suh_norm is not None and (not isinstance(suh_norm, Tensor) or suh_norm.dtype != torch.float32
                                 or suh_norm.device != x.device or suh_norm.shape != (k,)):
        raise ValueError(f"PQX suh_norm requires float32 ({k},) on {x.device}")


def pqx_bf16_linear_fwd(x: Tensor, trellises: list[Tensor], suhs: list[Tensor], svhs: list[Tensor],
                        widths: list[int], ks: list[float], fp32_flags: list[bool], int8_prefills: list[bool],
                        suh_abs: Optional[Tensor], suh_max: Optional[Tensor], suh_norm: Optional[Tensor],
                        mode: str, bias: Optional[Tensor], plan_ids: Optional[list[int]] = None) -> Tensor:
    """Return the (m, k) BF16 x through mul1 leaves with no gain that rotate both sides, plus bias, as one
    (m, sum(widths)) BF16 tensor. plan_ids[i], when given, is the ExtRatesPlan handle of leaf i, or 0 for an
    exl3_gemm leaf; without plan_ids every leaf is an exl3_gemm leaf.

    Decode rows that the stacked epilogue serves and VLLM_PQX_EPILOGUE selects take its two launches. Other decode
    rows of 1 to MAX_MULTI_GEMV_LEAVES exl3_gemm leaves take one pqx_multi_gemv_bf16 launch. Other rows, or an
    extension without these kernels, rescale x once and write each leaf into its columns."""
    epilogue_setting = epilogue_mode()
    plan_ids = [0] * len(trellises) if plan_ids is None else plan_ids
    leaves = (trellises, suhs, svhs, widths, ks, fp32_flags, int8_prefills, plan_ids)
    if mode not in RESCALE_MODES:
        raise ValueError(f"unknown BF16 rescale mode {mode}")
    if not trellises or len(set(map(len, leaves))) != 1:
        raise ValueError("PQX BF16 projection needs one trellis, suh, svh, width, rate and flag per leaf")
    if any(type(n) is not int or n <= 0 for n in widths):
        raise ValueError("PQX BF16 projection requires positive integer leaf widths")
    total = sum(widths)
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.shape[1] or x.shape[1] % PAD_TO
            or bias is not None and (bias.dtype != torch.bfloat16 or bias.shape != (total,)
                                     or bias.device != x.device)):
        raise ValueError(f"PQX BF16 projection requires a 2D BF16 x and no bias or a ({total},) BF16 bias")
    if mode == "auto":
        _check_auto_scales(x, suh_abs, suh_max, suh_norm)
    handles = []
    for b, u, v, n, k, _, _, plan_id in zip(*leaves):
        if type(plan_id) is not int or plan_id < 0:
            raise ValueError(f"Unknown or expired ExtRatesPlan handle {plan_id!r}")
        if plan_id:
            handles.append(_check_ext_rates_leaf(x, b, u, v, n, k, plan_id))
        else:
            _check_strict_leaf(x, b, u, v, n, k)
            handles.append(None)
    m = x.shape[0]
    if not m:
        return x.new_empty((0, total), dtype=torch.bfloat16)
    x, bias = plain(x, 16), plain(bias)
    ext = get_ext()
    kernels = fused_bf16_kernels(ext)
    if (m <= EPILOGUE_MAX_ROWS and (fns := epilogue_fns(kernels))
            and (plan := epilogue_plan(ext, x.device, x.shape[1], trellises, svhs, widths, m=m))
            and epilogue_enabled(plan[2], mode=epilogue_setting)):
        unique, index = dedup_suhs(suhs)
        return epilogue_gemv_bf16(fns, x, trellises, unique, index, svhs, widths,
                                  list(itertools.accumulate(widths[:-1], initial=0)), *plan[:2], suh_abs, suh_max,
                                  mode, bias)
    multi = kernels["pqx_multi_gemv_bf16"]
    if m <= MAX_DECODE_ROWS and multi is not None and len(trellises) <= MAX_MULTI_GEMV_LEAVES and not any(plan_ids):
        return multi_gemv_bf16(multi, x, trellises, suhs, svhs, widths, fp32_flags, suh_abs, suh_max, mode, bias)
    x16, scale = bf16_safe_rescale_fused(kernels["bf16_rescale_to_fp16"], x, suh_abs, suh_max, suh_norm, mode)
    out, col = x.new_empty((m, total), dtype=torch.bfloat16), 0
    for (b, u, v, n, k, fp32, int8, _), handle in zip(zip(*leaves), handles):
        # Each leaf keeps its padded columns, and the unscale crops them.
        fp32 = fp32 or scale is not None
        if handle is not None:
            y = ext_rates_forward(x16, handle, u, v, n, sides="in_out", fp32=fp32)
        else:
            y = (pqx_gemm_fwd(x16, b, u, v, fp32, v.numel()) if m <= MAX_DECODE_ROWS
                 else _prefill(x16, b, u, v, k, fp32, v.numel(), int8))
        bf16_unscale_fused(kernels["fp32_unscale_to_bf16_into"], y, scale, out, col, n,
                           None if bias is None else bias[col:col + n], inplace=True)
        col += n
    return out


def pqx_bf16_rescale_fwd(x: Tensor, suh_abs: Optional[Tensor], suh_max: Optional[Tensor],
                         suh_norm: Optional[Tensor], mode: str) -> tuple[Tensor, Tensor]:
    """Return bf16_safe_rescale_fused of the BF16 x: FP16 x and its (m, 2) FP32 scale, or a (0, 2) scale unless
    mode is "auto"."""
    epilogue_mode()
    x = plain(x, 16)
    x16, scale = bf16_safe_rescale_fused(fused_bf16_kernels(get_ext())["bf16_rescale_to_fp16"], x, suh_abs,
                                         suh_max, suh_norm, mode)
    return x16, x.new_empty((0, 2), dtype=torch.float32) if scale is None else scale


def pqx_bf16_unscale_fwd(y: Tensor, scale: Optional[Tensor], width: int, bias: Optional[Tensor]) -> Tensor:
    """Return bf16_unscale(y[:, :width], scale) + bias as a new (m, width) BF16 tensor."""
    epilogue_mode()
    y = plain(y)
    out = y.new_empty((y.shape[0], width), dtype=torch.bfloat16)
    return bf16_unscale_fused(fused_bf16_kernels(get_ext())["fp32_unscale_to_bf16_into"], y, plain(scale), out, 0,
                              width, plain(bias))


def m_bucket(m):
    return 1 << (m - 1).bit_length() if m <= 16 else min(128, (m + 15) // 16 * 16)


# Optional fused MoE kernels of the native extension. A ROCm build serves them with 32-lane waves only. Each wrapper
# below validates its operands, then runs the kernel, or the PyTorch form of the same FP32 operations when the kernel
# is absent or VLLM_PQX_MOE_FUSED is "off". The wrappers always pass output buffers, so the kernels never allocate.
MOE_FUSED_KERNELS = ("pqx_moe_bf16_prep", "pqx_moe_swiglu_clamp", "pqx_moe_weighted_reduce_bf16")
MOE_FUSED_MODES = ("off", "auto", "force")
_MOE_MAX_COLS = 1 << 20


def moe_fused_mode():
    """Return VLLM_PQX_MOE_FUSED: "off", "auto" (the default) or "force". It is read at each call."""
    mode = os.environ.get("VLLM_PQX_MOE_FUSED", "auto")
    if mode not in MOE_FUSED_MODES:
        raise ValueError(f"Invalid VLLM_PQX_MOE_FUSED={mode}")
    return mode


def fused_moe_kernels(ext):
    """Return each fused MoE kernel that ext exports, by name. A missing kernel maps to None."""
    return {name: fn if callable(fn := getattr(ext, name, None)) else None for name in MOE_FUSED_KERNELS}


def moe_fused_supported(ext, device):
    """True unless ext is a ROCm build and device has waves other than 32 lanes."""
    return not (ext_is_hip(ext) and device.type == "cuda"
                and getattr(torch.cuda.get_device_properties(device), "warp_size", 32) != 32)


def moe_fused_fn(name, device):
    """Return the kernel name for device as VLLM_PQX_MOE_FUSED selects it: None for "off", None when "auto" finds no
    kernel, and a refusal when "force" finds none."""
    if (mode := moe_fused_mode()) == "off":
        return None
    try:
        ext = get_ext()
        fn = fused_moe_kernels(ext)[name] if moe_fused_supported(ext, device) else None
    except ImportError:
        fn = None
    if fn is None and mode == "force":
        raise RuntimeError(f"VLLM_PQX_MOE_FUSED=force but pqx_ext cannot serve {name} on {device}")
    return fn


def _moe_check(t, name, dtypes, shape, device, *, align=None, contiguous=True):
    if t.dtype not in dtypes or tuple(t.shape) != tuple(shape) or t.device != device:
        raise ValueError(f"{name} must be {tuple(shape)} {'|'.join(map(str, dtypes))} on {device}, "
                         f"got {tuple(t.shape)} {t.dtype} on {t.device}")
    need_align = t.element_size() if align is None else align
    if t.is_neg() or t.is_conj() or (t.numel() and t.data_ptr() % need_align):
        raise ValueError(f"{name} must be {need_align} B aligned and without a negative or conjugate bit")
    if contiguous:
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    elif t.ndim == 2:
        rows, cols = t.shape
        if (cols > 1 and t.stride(1) != 1) or (rows > 1 and t.stride(0) < cols):
            raise ValueError(f"{name} must have unit column stride and row stride >= {cols}, got strides {t.stride()}")


def _moe_outputs(outs, ins):
    """Refuse an output that overlaps another output or any input."""
    outs = [(n, t) for n, t in outs if t is not None]
    for i, (name, t) in enumerate(outs):
        for other, u in [*outs[:i], *ins]:
            if u is not None and _overlap(t, u):
                raise ValueError(f"{name} overlaps {other}")


def _moe_cols(value, name, low, *defaults):
    cols = value or next((d for d in defaults if d), 0) or pad_128(low)
    if type(cols) is not int or cols % PAD_TO or not low <= cols <= _MOE_MAX_COLS:
        raise ValueError(f"{name}={cols} must be a multiple of {PAD_TO} in [{low}, {_MOE_MAX_COLS}]")
    return cols


def moe_bf16_prep(fn, x, topk_ids, topk_weights, g2l, local_e, hi=0, *, out_x16=None, out_sel=None, out_rw=None):
    """Return (x16, sel, rw): x clamped to +-65504 as FP16 with zero columns [H, hi), the local expert of each slot
    (-1 for an ID outside g2l or a foreign expert) and FP16 routing weights."""
    if x.ndim != 2 or x.dtype not in (torch.bfloat16, torch.half) or not 1 <= x.shape[1] <= _MOE_MAX_COLS:
        raise ValueError(f"x must be (M, H) BF16 or FP16 with 1 <= H <= {_MOE_MAX_COLS}")
    (m, h), dev = x.shape, x.device
    if topk_ids.ndim != 2 or topk_ids.shape[0] != m or not 1 <= topk_ids.shape[1] <= 32:
        raise ValueError("topk_ids must be (M, topk) with 1 <= topk <= 32")
    topk = topk_ids.shape[1]
    _moe_check(topk_ids, "topk_ids", (torch.int32, torch.int64), (m, topk), dev, contiguous=False)
    _moe_check(topk_weights, "topk_weights", (torch.float32, torch.bfloat16, torch.half), (m, topk), dev,
               contiguous=False)
    if g2l.ndim != 1:
        raise ValueError("g2l must be 1D")
    _moe_check(g2l, "g2l", (torch.int64,), g2l.shape, dev)
    _moe_check(x, "x", (x.dtype,), x.shape, dev, contiguous=False)
    if type(local_e) is not int or not 1 <= local_e <= g2l.numel():
        raise ValueError(f"local_e={local_e} must be in [1, {g2l.numel()}]")
    hi = _moe_cols(hi, "hi", h, out_x16.shape[-1] if out_x16 is not None and out_x16.ndim == 2 else 0)
    outs = [("out_x16", out_x16), ("out_sel", out_sel), ("out_rw", out_rw)]
    for (name, t), dtype, cols, align in zip(outs, (torch.half, torch.int64, torch.half), (hi, topk, topk), (16, 8, 2)):
        if t is not None:
            _moe_check(t, name, (dtype,), (m, cols), dev, align=align)
    _moe_outputs(outs, [("x", x), ("topk_ids", topk_ids), ("topk_weights", topk_weights), ("g2l", g2l)])
    out_x16 = x.new_empty((m, hi), dtype=torch.half) if out_x16 is None else out_x16
    out_sel = x.new_empty((m, topk), dtype=torch.int64) if out_sel is None else out_sel
    out_rw = x.new_empty((m, topk), dtype=torch.half) if out_rw is None else out_rw
    if fn is not None:
        fn(x, topk_ids, topk_weights, g2l, local_e, hi, out_x16, out_sel, out_rw)
        return out_x16, out_sel, out_rw
    if m:
        out_x16[:, :h].copy_(x.resolve_neg().float().clamp(-65504.0, 65504.0) if x.dtype == torch.bfloat16
                             else x.resolve_neg())
        out_x16[:, h:].zero_()
        ids, n = topk_ids.long(), g2l.numel()
        local = g2l.resolve_neg()[ids.clamp(0, n - 1)]
        out_sel.copy_(torch.where((ids >= 0) & (ids < n) & (local >= 0) & (local < local_e), local, -1))
        out_rw.copy_(topk_weights.resolve_neg())
    return out_x16, out_sel, out_rw


_SWIGLU_LAYOUTS = ("separate", "concat", "interleave")
_OUT_DTYPES = {"float16": torch.half, "bfloat16": torch.bfloat16}
_FLOATS = (torch.float32, torch.half, torch.bfloat16)


def moe_swiglu_limit(limit):
    """Return limit as the float32 clamp of pqx_moe_swiglu_clamp: 0.0 (no clamp) or finite and positive."""
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0.0:
        raise ValueError(f"limit={limit!r} must be 0.0 or a finite positive float32")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", float(limit)))[0]
    except OverflowError:
        f32 = math.inf
    if not (limit == 0 or (math.isfinite(f32) and f32 > 0.0)):
        raise ValueError(f"limit={limit!r} must be 0.0 or a finite positive float32")
    return f32


def _had128(v):
    h = v.reshape(-1, PAD_TO)
    for step in (1, 2, 4, 8, 16, 32, 64):
        h = h.view(-1, PAD_TO // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2)
    return h.reshape_as(v) * (1.0 / _SQRT_PAD_TO)


def moe_swiglu_clamp(fn, gate, up=None, *, layout="separate", limit=0.0, slot_w=None, sel=None, down_suh=None,
                     i_pad=0, out_dtype="", out=None):
    """Return w * silu(min(g, limit)) * clamp(u, -limit, limit) per row, as (rows, i_pad) FP16 or BF16 with zero
    columns [I, i_pad). The clamp is before SiLU and keeps NaN; limit 0.0 clamps nothing. With sel and down_suh,
    the kernel returns had128(v * down_suh[sel[row]]) and zero rows whose sel is outside [0, local_E)."""
    if layout not in _SWIGLU_LAYOUTS:
        raise ValueError(f"layout={layout!r} must be one of {_SWIGLU_LAYOUTS}")
    if (up is None) == (layout == "separate"):
        raise ValueError(f"layout={layout!r} {'needs' if up is None else 'refuses'} up")
    if gate.ndim != 2 or gate.dtype not in _FLOATS:
        raise ValueError("gate must be 2D FP32, FP16 or BF16")
    (rows, cols), dev = gate.shape, gate.device
    if layout != "separate" and cols % 2:
        raise ValueError(f"layout={layout!r} needs an even gate width")
    inter = cols if layout == "separate" else cols // 2
    _moe_check(gate, "gate", (gate.dtype,), gate.shape, dev, contiguous=False)
    if up is not None:
        _moe_check(up, "up", (gate.dtype,), gate.shape, dev, contiguous=False)
    limit = moe_swiglu_limit(limit)
    if slot_w is not None:
        _moe_check(slot_w, "slot_w", _FLOATS, (rows,), dev, align=slot_w.element_size())
    if (sel is None) != (down_suh is None):
        raise ValueError("sel and down_suh go together")
    if down_suh is not None and down_suh.ndim != 2:
        raise ValueError("down_suh must be (local_E, I_pad)")
    i_pad = _moe_cols(i_pad, "i_pad", inter, out.shape[-1] if out is not None and out.ndim == 2 else 0,
                      down_suh.shape[1] if down_suh is not None else 0)
    if down_suh is not None:
        _moe_check(sel, "sel", (torch.int64,), (rows,), dev, align=8)
        _moe_check(down_suh, "down_suh", (torch.half,), (max(down_suh.shape[0], 1), i_pad), dev, align=8)
    if out_dtype not in ("", *_OUT_DTYPES):
        raise ValueError(f"out_dtype={out_dtype!r} must be '', 'float16' or 'bfloat16'")
    dtype = (_OUT_DTYPES[out_dtype] if out_dtype
             else (out.dtype if out is not None and out.dtype in (torch.half, torch.bfloat16) else torch.half))
    if out is not None:
        _moe_check(out, "out", (dtype,), (rows, i_pad), dev, align=8, contiguous=False)
        if rows > 1 and out.stride(0) % 4:
            raise ValueError("out needs unit column stride and a row stride that is a multiple of 4")
    _moe_outputs([("out", out)], [("gate", gate), ("up", up), ("slot_w", slot_w), ("sel", sel),
                                  ("down_suh", down_suh)])
    out = gate.new_empty((rows, i_pad), dtype=dtype) if out is None else out
    if fn is not None:
        fn(gate, up, layout, limit, slot_w, sel, down_suh, i_pad, out_dtype or str(dtype).split(".")[-1], out)
        return out
    if not rows:
        return out
    g = gate.resolve_neg().float()
    if layout == "separate":
        u = up.resolve_neg().float()
    elif layout == "concat":
        g, u = g[:, :inter], g[:, inter:]
    else:
        g, u = g[:, 0::2], g[:, 1::2]
    if limit:
        g, u = torch.where(g > limit, limit, g), u.clamp(-limit, limit)
    core = (g / (1.0 + torch.exp(-g))) * u
    if slot_w is not None:
        core = slot_w.resolve_neg().float()[:, None] * core
    if down_suh is not None:
        padded = core.new_zeros((rows, i_pad))
        padded[:, :inter] = core
        active = (sel >= 0) & (sel < down_suh.shape[0])
        scales = down_suh.resolve_neg()[sel.clamp(0, down_suh.shape[0] - 1)].float()
        padded = _had128(torch.where(active[:, None], padded * scales, 0.0))
        out.copy_(padded)
        return out
    out[:, :inter].copy_(core)
    out[:, inter:].zero_()
    return out


def moe_weighted_reduce_bf16(fn, expert_out, sel, rw=None, *, slot_map=None, pre_weighted=False, scale=None,
                             shared=None, hidden_size=0, out=None):
    """Return BF16 (M, H): the FP32 sum over slots 0..topk-1 with sel >= 0 (and rw != 0 unless pre_weighted) of
    rw * expert_out[row] (expert_out[row] when pre_weighted), unscaled by scale, plus shared, rounded once. The row
    of slot (i, k) is slot_map[i, k], else i * topk + k; an active slot whose row is out of range gives NaN."""
    if expert_out.ndim != 2 or expert_out.dtype not in (torch.float32, torch.half):
        raise ValueError("expert_out must be 2D FP32 or FP16")
    if sel.ndim != 2 or not 1 <= sel.shape[1] <= 32:
        raise ValueError("sel must be (M, topk) with 1 <= topk <= 32")
    (m, topk), dev, eo_rows = sel.shape, expert_out.device, expert_out.shape[0]
    h = hidden_size or (out.shape[-1] if out is not None and out.ndim == 2 else expert_out.shape[1])
    if type(h) is not int or not 1 <= h <= expert_out.shape[1]:
        raise ValueError(f"hidden_size={h} must be in [1, {expert_out.shape[1]}]")
    _moe_check(expert_out, "expert_out", (expert_out.dtype,), expert_out.shape, dev, contiguous=False)
    if expert_out.stride(1) != 1:
        raise ValueError("expert_out needs unit column stride")
    _moe_check(sel, "sel", (torch.int64,), (m, topk), dev, align=8)
    if pre_weighted and rw is not None:
        raise ValueError("pre_weighted refuses rw")
    if not pre_weighted and m and rw is None:
        raise ValueError("rw is required unless pre_weighted")
    if rw is not None:
        _moe_check(rw, "rw", (torch.half, torch.float32), (m, topk), dev, align=rw.element_size())
    if slot_map is not None:
        _moe_check(slot_map, "slot_map", (torch.int64,), (m, topk), dev, align=8)
    elif eo_rows < m * topk:
        raise ValueError(f"expert_out has {eo_rows} rows, fewer than M * topk = {m * topk}")
    if scale is not None:
        _moe_check(scale, "scale", (torch.float32,), (m, 2), dev, align=4)
    if shared is not None:
        _moe_check(shared, "shared", (torch.bfloat16, torch.float32), (m, h), dev, contiguous=False)
    if out is not None:
        _moe_check(out, "out", (torch.bfloat16,), (m, h), dev, contiguous=False)
    _moe_outputs([("out", out)], [("expert_out", expert_out), ("sel", sel), ("rw", rw), ("slot_map", slot_map),
                                  ("scale", scale), ("shared", shared)])
    out = expert_out.new_empty((m, h), dtype=torch.bfloat16) if out is None else out
    if fn is not None:
        fn(expert_out, sel, rw, slot_map, pre_weighted, scale, shared, h, out)
        return out
    if not m:
        return out
    rows = slot_map if slot_map is not None else torch.arange(m * topk, device=dev).view(m, topk)
    acc = expert_out.new_zeros((m, h), dtype=torch.float32)
    for k in range(topk):
        active = sel[:, k] >= 0
        if not pre_weighted:
            active &= rw[:, k] != 0
        row = rows[:, k]
        if eo_rows:
            y = expert_out.resolve_neg()[row.clamp(0, eo_rows - 1), :h].float()
            y = torch.where(((row >= 0) & (row < eo_rows))[:, None], y, math.nan)
        else:
            y = expert_out.new_full((m, h), math.nan, dtype=torch.float32)
        acc = torch.where(active[:, None], acc + (y if pre_weighted else rw[:, k, None].float() * y), acc)
    if scale is not None:
        acc = ((acc * scale[:, :1]) * scale[:, 1:]).clamp(-_BF16_MAX, _BF16_MAX)
    if shared is not None:
        acc = acc + shared.resolve_neg().float()
    out.copy_(acc)
    return out


def pqx_moe_bf16_prep_fwd(x: Tensor, topk_ids: Tensor, topk_weights: Tensor, g2l: Tensor, local_e: int,
                          hi: int) -> tuple[Tensor, Tensor, Tensor]:
    fn = moe_fused_fn("pqx_moe_bf16_prep", x.device)
    hi = hi or pad_128(x.shape[-1])
    m, topk = topk_ids.shape
    return moe_bf16_prep(fn, x, topk_ids, topk_weights, g2l, local_e, hi,
                         out_x16=plain(x.new_empty((m, hi), dtype=torch.half), 16),
                         out_sel=x.new_empty((m, topk), dtype=torch.int64),
                         out_rw=x.new_empty((m, topk), dtype=torch.half))


def pqx_moe_swiglu_clamp_fwd(gate: Tensor, up: Optional[Tensor], layout: str, limit: float, slot_w: Optional[Tensor],
                             sel: Optional[Tensor], down_suh: Optional[Tensor], i_pad: int, out_dtype: str) -> Tensor:
    fn = moe_fused_fn("pqx_moe_swiglu_clamp", gate.device)
    if out_dtype not in ("", *_OUT_DTYPES):
        raise ValueError(f"out_dtype={out_dtype!r} must be '', 'float16' or 'bfloat16'")
    i_pad = _moe_swiglu_cols(gate, layout, down_suh, i_pad)
    out = gate.new_empty((gate.shape[0], i_pad), dtype=_OUT_DTYPES.get(out_dtype, torch.half))
    return moe_swiglu_clamp(fn, gate, up, layout=layout, limit=limit, slot_w=slot_w, sel=sel, down_suh=down_suh,
                            i_pad=i_pad, out_dtype=out_dtype, out=out)


def pqx_moe_weighted_reduce_bf16_fwd(expert_out: Tensor, sel: Tensor, rw: Optional[Tensor], slot_map: Optional[Tensor],
                                     pre_weighted: bool, scale: Optional[Tensor], shared: Optional[Tensor],
                                     hidden_size: int) -> Tensor:
    fn = moe_fused_fn("pqx_moe_weighted_reduce_bf16", expert_out.device)
    out = expert_out.new_empty((sel.shape[0], hidden_size or expert_out.shape[-1]), dtype=torch.bfloat16)
    return moe_weighted_reduce_bf16(fn, expert_out, sel, rw, slot_map=slot_map, pre_weighted=pre_weighted,
                                    scale=scale, shared=shared, hidden_size=hidden_size, out=out)


def _moe_swiglu_cols(gate, layout, down_suh, i_pad):
    inter = gate.shape[-1] if layout == "separate" else gate.shape[-1] // 2
    return i_pad or (down_suh.shape[-1] if down_suh is not None else pad_128(max(inter, 1)))
