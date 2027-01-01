"""PQX extension calls and graph-visible tensor schemas."""

import contextlib
import dataclasses
import hashlib
import itertools
import logging
import math
import os
import struct
import threading
import weakref
from typing import Optional

import torch
from torch import Tensor

from ._runtime import get_ext, get_urtq_ext, require_abi2, require_keywords
from .native_dispatch import get_native_fp
from .ring import _decode as _ring_decode, _embedding_forward
from .runtime_contract import MX_MOE_PASS_ROWS, SLAB_ALIGNMENT, mxl1_moe_table_bytes, urtq1_moe_table_bytes
from .spec_ext import (
    ACTIVATION_FORMAT_BITS,
    DEFAULT_ACTIVATION_BITS,
    QUANT_FORMAT_URTQ1,
    TILE,
    URTQ1_ACTIVATION_FORMATS,
    QUARTER_SCHEDULES,
    QUARTER_TOKEN,
    URTQ1_K2,
    URTQ1_K4,
    URTQ1_MARKER,
    URTQ1_WEIGHT,
    Urtq1LeafPlanV2,
    assert_activation_precision_monotonic,
    bpw_to_k4,
    check_plan_words,
    k2_of,
    require,
)
from .tp_spans import pad_128
from .uva_gather import (TRITON_FALLBACK, UVA_BACKEND_ENV, NativeUvaTable, _capturing_device,
                         parse_uva_backend, probe_uva_capability)

CAPTURE_SIZES = (1, 2, 3, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128)
WIRE_DTYPES = dict(
    trellis=torch.int16,
    suh=torch.half,
    svh=torch.half,
    su=torch.half,
    sv=torch.half,
    urtq1_trellis=torch.int16,
    mxl1_trellis=torch.int16,
    mxl1_plane=torch.int16,
    urtq1=torch.int32,
)
URTQ1_KINDS = {URTQ1_WEIGHT: "trellis", "su": "suh", "sv": "svh", "urtq1": "urtq1"}
_REGISTERED = False


def stream_id(device):
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0


def _capturing(x):
    # Query capture on x's device rather than the thread's current device. CPU torch has no capture query.
    if not x.is_cuda:
        return False
    return _capturing_device(x.device)


def plain(t, align=1):
    """Return t, or a copy of it, as a native kernel reads it: contiguous, with no negative or conjugate bit, and
    aligned to align bytes. None stays None."""
    if t is not None:
        t = t.contiguous().resolve_neg().resolve_conj()
        if t.data_ptr() % align:
            t = t.clone()
    return t


def wire_kinds(s):
    require(s.quant_format == QUANT_FORMAT_URTQ1, f"{s.name} unsupported trellis quant_format {s.quant_format!r}")
    return URTQ1_KINDS


def validate_urtq1_marker(t, name):
    require(t.dtype == torch.int32 and t.ndim == 0 and not t.is_neg(), f"{name}.urtq1 invalid marker dtype or shape")
    require(t.item() == URTQ1_MARKER, f"{name}.urtq1 invalid marker")


def load_shard(param, t, s, kind, norm, dim, ranges, *, alloc=None, discard=False):
    """Check, slice and normalize one URTQ1 wire shard. With alloc(shape, dtype, device), copy it into that storage."""
    require(s.quant_format == QUANT_FORMAT_URTQ1, f"{s.name} unsupported trellis quant_format {s.quant_format!r}")

    def select(axis, unit):
        if len(ranges) == 1 and ranges[0] == (0, t.size(axis) * unit):
            return t
        chunks = [t.narrow(axis, a // unit, (b - a) // unit) for a, b in ranges]
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=axis)

    if kind == "urtq1":
        validate_urtq1_marker(t, s.name)
        return None
    bf16 = kind in ("su", "sv") and s.rotation["scale_dtype"] == "bf16"
    expected_dtype = torch.bfloat16 if bf16 else (torch.half if kind in ("su", "sv") else WIRE_DTYPES[kind])
    if t.dtype != expected_dtype or t.is_neg() or any(step < 0 for step in t.stride()):
        raise ValueError(f"{s.name}.{kind} invalid dtype or negative view")
    if norm == "trellis":
        # A PQX 1.0 shard can be sliced before its serving plan exists.
        q = bpw_to_k4(s.bits_per_weight, canonical=isinstance(s.plan, Urtq1LeafPlanV2))
        require(q == s.plan.k4 if s.plan else q not in QUARTER_SCHEDULES, f"{s.name} urtq1 plan mismatch")
        if t.shape != (s.in_pad // TILE, s.out_pad // TILE, 4 * q):
            raise ValueError(f"{s.name}.trellis invalid shape")
        t = select(dim, TILE)
    else:
        axis = 0 if norm == "suh" else 1
        if t.shape != ((s.in_pad, s.out_pad)[axis],):
            raise ValueError(f"{s.name}.{kind} invalid shape")
        require(torch.isfinite(t).all().item(), f"{s.name}.{kind} nonfinite scale")
        if dim == axis:
            t = select(0, 1)
    if discard:
        return None
    if alloc is not None:
        return alloc(t.shape, t.dtype, param.device).copy_(t)
    return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)


def pqx_ring_embedding(ids: Tensor, trellis: Tensor, signs: Tensor,
                       hidden: int, k: int, params_dtype: torch.dtype) -> Tensor:
    return _embedding_forward(trellis, signs, ids, hidden, k, params_dtype, None)


def _ple_decode_fake(packed: Tensor, head_bias: Tensor, k: int, row_dim: int, out_dtype: torch.dtype) -> Tensor:
    return packed.new_empty((packed.shape[0], row_dim), dtype=out_dtype)


def pqx_ple_decode(packed: Tensor, head_bias: Tensor, k: int, row_dim: int, out_dtype: torch.dtype) -> Tensor:
    if packed.size(0) == 0:
        return packed.new_empty((0, row_dim), dtype=out_dtype)
    return _ring_decode(packed, k, None, head_bias, row_dim, False, out_dtype, None, validate_heads=False)


_VLLM_PLE_NGRAM_IDS = None


def _resolve_vllm_ple_ngram_ids(*, required: bool = True):
    """Locate upstream vLLM's ple_ngram_ids kernel (common/nvidia/amd) once and cache the callable."""
    global _VLLM_PLE_NGRAM_IDS
    if _VLLM_PLE_NGRAM_IDS is None:
        fn = None
        try:
            from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids as fn
        except ImportError:
            pass
        if not callable(fn):
            try:
                from vllm.models.qwen4_exp.nvidia.ngram_embedding import ple_ngram_ids as fn
            except ImportError:
                pass
        if not callable(fn):
            try:
                from vllm.models.qwen4_exp.nvidia.ple_layer import ple_ngram_ids as fn
            except ImportError:
                pass
        if not callable(fn):
            try:
                from vllm.models.qwen4_exp.amd.ple_layer import ple_ngram_ids as fn
            except ImportError:
                pass
        if callable(fn):
            _VLLM_PLE_NGRAM_IDS = fn
    if required:
        require(callable(_VLLM_PLE_NGRAM_IDS), "vllm qwen4_exp ple_ngram_ids kernel is unavailable")
    return _VLLM_PLE_NGRAM_IDS


def _ple_ngram_ids_fake(
    input_ids: Tensor,
    query_start_loc: Tensor,
    ngram_context: Tensor,
    layer_multipliers: Tensor,
    ngram_heads_vocab_sizes: Tensor,
    ngram_heads_offsets: Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> Tensor:
    return input_ids.new_empty(
        (input_ids.reshape(-1).shape[0], ngram_heads_offsets.shape[0]),
        dtype=torch.int64,
    )


def _run_ple_ngram_ids(
    input_ids: Tensor,
    query_start_loc: Tensor,
    ngram_context: Tensor,
    layer_multipliers: Tensor,
    ngram_heads_vocab_sizes: Tensor,
    ngram_heads_offsets: Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    *,
    output: Optional[Tensor] = None,
) -> Tensor:
    flat = input_ids.reshape(-1)
    num_heads = int(ngram_heads_offsets.shape[0])
    require(
        heads_per_ngram > 0 and ngram_context.ndim == 2 and ngram_context.shape[1] * heads_per_ngram == num_heads,
        "pqx_ple_ngram_ids head count mismatch",
    )
    out = flat.new_empty((flat.shape[0], num_heads), dtype=torch.int64) if output is None else output
    require(
        out.shape == (flat.shape[0], num_heads) and out.dtype == torch.int64,
        "pqx_ple_ngram_ids invalid output buffer",
    )
    if flat.shape[0] == 0:
        return out
    fn = _resolve_vllm_ple_ngram_ids()
    res = fn(
        input_ids=flat,
        query_start_loc=query_start_loc,
        ngram_context=ngram_context,
        layer_multipliers=layer_multipliers,
        ngram_heads_vocab_sizes=ngram_heads_vocab_sizes,
        ngram_heads_offsets=ngram_heads_offsets,
        eos_token_id=eos_token_id,
        heads_per_ngram=heads_per_ngram,
        output=out,
    )
    return out if res is None else res


def pqx_ple_ngram_ids(
    input_ids: Tensor,
    query_start_loc: Tensor,
    ngram_context: Tensor,
    layer_multipliers: Tensor,
    ngram_heads_vocab_sizes: Tensor,
    ngram_heads_offsets: Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> Tensor:
    """Dynamo-opaque custom op wrapping upstream vLLM's ple_ngram_ids Triton kernel with explicit companion tensors."""
    return _run_ple_ngram_ids(
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        eos_token_id,
        heads_per_ngram,
    )


_UVA_EMBED_KERNEL = None


def _uva_block_config(hidden_size: int) -> tuple[int, int]:
    """Select power-of-2 BLOCK_D in [64, 1024] and num_warps matching row width (e.g. D=33/65 PLE int16 rows)."""
    block_d = 64
    while block_d < hidden_size and block_d < 1024:
        block_d <<= 1
    num_warps = 2 if block_d <= 128 else (4 if block_d <= 256 else 8)
    return block_d, num_warps


def _uva_canary_rows(rows: int, row_bytes: int) -> list[int]:
    """Probe endpoints, midpoint, and 4/8/16 GiB byte-crossing rows so 64-bit UVA indexing is proven at load."""
    probes = [0, rows // 2, rows - 1]
    total_bytes = rows * row_bytes
    if row_bytes > 0:
        for boundary in (4 << 30, 8 << 30, 16 << 30):
            if total_bytes > boundary:
                idx = boundary // row_bytes
                probes.extend((max(0, idx - 1), min(rows - 1, idx), min(rows - 1, idx + 1)))
    return list(dict.fromkeys(r for r in probes if 0 <= r < rows))


def _get_uva_embed_kernel():
    global _UVA_EMBED_KERNEL
    if _UVA_EMBED_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _uva_embed_gather_kernel(
            ids_ptr,
            w_uva_ptr,
            out_ptr,
            V,
            D: tl.constexpr,
            BLOCK_D: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            col_block = tl.program_id(1).to(tl.int64)
            d64 = tl.full((), D, tl.int64)
            tok_id = tl.load(ids_ptr + row).to(tl.int64)
            offs = col_block * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
            in_bounds = (tok_id >= 0) & (tok_id < V)
            mask = (offs < D) & in_bounds
            val = tl.load(w_uva_ptr + tok_id * d64 + offs, mask=mask, other=0)
            tl.store(out_ptr + row * d64 + offs, val, mask=(offs < D))

        _UVA_EMBED_KERNEL = _uva_embed_gather_kernel
    return _UVA_EMBED_KERNEL


def _uva_embedding_fake(
    ids: Tensor,
    w_uva: Tensor,
    binding_id: str = "",
    weight: Optional[Tensor] = None,
) -> Tensor:
    if binding_id:
        entry = _verify_uva_binding(binding_id)
        if weight is not None:
            require(
                weight.device.type == "cpu"
                and tuple(weight.shape) == entry.key[1]
                and weight.dtype == entry.key[2]
                and weight.is_contiguous(),
                "host_ram embed_tokens supplied weight metadata mismatch",
            )
    return ids.new_empty((*ids.shape, w_uva.shape[1]), dtype=w_uva.dtype)


def _verify_uva_call(binding_id: str, w_uva: Tensor, weight: Optional[Tensor] = None):
    if not binding_id:
        return
    entry = _verify_uva_binding(binding_id)
    require(
        int(w_uva.data_ptr()) == int(entry.view.data_ptr())
        and tuple(w_uva.shape) == tuple(entry.view.shape)
        and w_uva.dtype == entry.view.dtype
        and w_uva.device == entry.view.device
        and (entry.native_plan is None or w_uva.untyped_storage() is entry.view.untyped_storage()),
        "host_ram embed_tokens UVA view pointer mismatch against binding",
    )
    if weight is not None:
        require(
            not weight.is_meta
            and weight.device.type == "cpu"
            and weight.is_contiguous()
            and not weight.is_neg()
            and not weight.is_conj(),
            "host_ram embed_tokens supplied weight must be a materialized contiguous CPU tensor",
        )
        cur_key, cur_storage = _uva_cache_key(weight, entry.key[6])
        require(
            _uva_cache_matches(entry, cur_key, cur_storage),
            "host_ram embed_tokens supplied weight does not match UVA binding",
        )
    return entry


def pqx_uva_embedding(
    ids: Tensor,
    w_uva: Tensor,
    binding_id: str = "",
    weight: Optional[Tensor] = None,
) -> Tensor:
    entry = _verify_uva_call(binding_id, w_uva, weight)
    native = entry is not None and entry.native_plan is not None
    require(ids.is_cuda and w_uva.is_cuda,
            "pqx_uva_embedding requires accelerator ids and UVA-mapped weight tensor (no CPU-sync fallback)")
    require(ids.device == w_uva.device,
            f"pqx_uva_embedding device mismatch: ids={ids.device} vs w_uva={w_uva.device}")
    require(ids.dtype in (torch.int32, torch.int64), f"pqx_uva_embedding unsupported ids dtype {ids.dtype}")
    require(w_uva.ndim == 2 and w_uva.is_contiguous() and not w_uva.is_neg() and not w_uva.is_conj(),
            "pqx_uva_embedding requires contiguous 2D UVA weight tensor")
    require(w_uva.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.int16),
            f"pqx_uva_embedding unsupported weight dtype {w_uva.dtype}")
    vocab_size, hidden_size = int(w_uva.shape[0]), int(w_uva.shape[1])
    require((native or vocab_size > 0) and hidden_size > 0, "pqx_uva_embedding invalid UVA weight shape")
    orig_shape = ids.shape
    flat = ids.reshape(-1).resolve_neg().resolve_conj()
    if not flat.is_contiguous():
        flat = flat.contiguous()
    n = flat.numel()
    out = torch.empty((n, hidden_size), dtype=w_uva.dtype, device=ids.device)
    if n > 0 and native:
        entry.native_plan.gather_into(flat, out, oob_policy=entry.oob_policy)
    elif n > 0:
        kernel = _get_uva_embed_kernel()
        block_d, num_warps = _uva_block_config(hidden_size)
        grid = (n, (hidden_size + block_d - 1) // block_d)
        with torch.cuda.device(ids.device):
            kernel[grid](flat, w_uva, out, vocab_size, D=hidden_size, BLOCK_D=block_d, num_warps=num_warps)
    return out.reshape(*orig_shape, hidden_size)


_UVA_CACHE_LOCK = threading.RLock()
_UVA_BINDING_COUNTER = itertools.count(1)
_UVA_BINDING_REGISTRY: dict[str, weakref.ref] = {}


@dataclasses.dataclass(frozen=True)
class _UvaCacheEntry:
    key: tuple
    view: Tensor
    detached: Tensor
    storage: object
    storage_cdata: object
    param_ref: object
    owner_ref: object
    weight_attr: Optional[str]
    binding_id: str
    frozen: bool = False
    native_plan: object = None
    backend: str = "triton"
    row_offset: int = 0
    oob_policy: int = 0
    requested_backend: str = "auto"


def _register_uva_binding(entry: _UvaCacheEntry) -> None:
    bid = entry.binding_id

    def _cleanup(dead_ref, key=bid):
        with _UVA_CACHE_LOCK:
            if _UVA_BINDING_REGISTRY.get(key) is dead_ref:
                _UVA_BINDING_REGISTRY.pop(key, None)

    ref = weakref.ref(entry, _cleanup)
    with _UVA_CACHE_LOCK:
        _UVA_BINDING_REGISTRY[bid] = ref


def _unregister_uva_binding(binding_id: str) -> None:
    if not binding_id:
        return
    with _UVA_CACHE_LOCK:
        _UVA_BINDING_REGISTRY.pop(binding_id, None)


def _verify_uva_binding(binding_id: str) -> _UvaCacheEntry:
    with _UVA_CACHE_LOCK:
        ref = _UVA_BINDING_REGISTRY.get(binding_id)
        entry = ref() if ref is not None else None
    require(entry is not None, "host_ram embed_tokens UVA binding is missing or invalidated")
    c_key = entry.key
    c_storage = entry.storage
    require(
        int(entry.detached.data_ptr()) == c_key[0]
        and int(c_storage.data_ptr()) == c_key[5]
        and int(c_storage.nbytes()) == c_key[3],
        "host_ram embed_tokens retained storage changed since UVA view binding",
    )
    live_owner = entry.owner_ref() if entry.owner_ref is not None else None
    if live_owner is not None:
        with _UVA_CACHE_LOCK:
            cur_cached = getattr(live_owner, "_pqx_uva_weight_cache", None)
        require(cur_cached is entry, "host_ram embed_tokens UVA binding was replaced or invalidated")
        if entry.weight_attr is not None:
            owner_weight = getattr(live_owner, entry.weight_attr, None)
            require(
                isinstance(owner_weight, torch.Tensor)
                and not owner_weight.is_meta
                and not _is_fake_tensor(owner_weight),
                "host_ram embed_tokens storage changed since UVA view binding",
            )
            cur_key, cur_storage = _uva_cache_key(owner_weight, c_key[6])
            require(
                _uva_cache_matches(entry, cur_key, cur_storage),
                "host_ram embed_tokens storage changed since UVA view binding",
            )
    live_weight = entry.param_ref() if entry.param_ref is not None else None
    if isinstance(live_weight, torch.Tensor) and not live_weight.is_meta and not _is_fake_tensor(live_weight):
        cur_key, cur_storage = _uva_cache_key(live_weight, c_key[6])
        require(
            _uva_cache_matches(entry, cur_key, cur_storage),
            "host_ram embed_tokens storage changed since UVA view binding",
        )
    return entry


def _make_canary_ids(rows, dev: torch.device) -> Tensor:
    return torch.tensor(rows, dtype=torch.int64, device=dev)


def _uva_cache_key(weight: Tensor, dev: torch.device):
    storage = weight.untyped_storage()
    return (
        int(weight.data_ptr()),
        tuple(weight.shape),
        weight.dtype,
        int(storage.nbytes()),
        int(weight.storage_offset()),
        int(storage.data_ptr()),
        dev,
        tuple(weight.stride()),
    ), storage


def _uva_cache_matches(entry: _UvaCacheEntry, key: tuple, storage) -> bool:
    if entry.key != key:
        return False
    if (int(entry.detached.data_ptr()) != key[0]
            or int(entry.storage.nbytes()) != key[3]
            or int(entry.storage.data_ptr()) != key[5]):
        return False
    cur_cdata = getattr(storage, "_cdata", None)
    if entry.storage_cdata is not None or cur_cdata is not None:
        if entry.storage_cdata != cur_cdata:
            return False
    return True


def _close_uva_cache_entry(entry, *, sync_device=True):
    if entry.native_plan is not None:
        entry.native_plan.close(sync_device=sync_device)
    elif sync_device and entry.view.is_cuda:
        if _capturing_device(entry.view.device):
            raise RuntimeError("Close a UVA binding outside graph capture")
        if torch.cuda.is_available():
            torch.cuda.synchronize(entry.view.device)
    _unregister_uva_binding(entry.binding_id)


def invalidate_host_ram_uva_view(owner, *, allow_frozen: bool = False, sync_device=True) -> None:
    if owner is None:
        return
    with _UVA_CACHE_LOCK:
        cached = getattr(owner, "_pqx_uva_weight_cache", None)
        if cached is not None:
            if cached.frozen and not allow_frozen:
                raise RuntimeError(
                    "host_ram embed_tokens UVA binding is frozen; pass allow_frozen=True only during explicit teardown"
                )
            _close_uva_cache_entry(cached, sync_device=sync_device)
        if hasattr(owner, "_pqx_uva_weight_cache"):
            owner._pqx_uva_weight_cache = None


def _is_fake_tensor(t) -> bool:
    try:
        from torch._subclasses.fake_tensor import FakeTensor
        return isinstance(t, FakeTensor)
    except ImportError:
        return False


def _make_uva_descriptor_view(cols, dtype, dev):
    return torch.empty((0, cols), dtype=dtype, device=dev)


def _require_discrete_triton_device(dev, requested):
    try:
        prop = torch.cuda.get_device_properties(dev)
    except (RuntimeError, AssertionError):
        if torch.cuda.is_available():
            raise
        return
    # Some SoC drivers report an integrated GPU as discrete.
    flag = getattr(prop, "is_integrated", None)
    if ((flag is not False and flag != 0)
            or (getattr(prop, "major", None), getattr(prop, "minor", None)) == (12, 1)
            or str(getattr(prop, "gcnArchName", "")).split(":")[0].lower() in ("gfx1150", "gfx1151")):
        raise RuntimeError(f"PQX_UVA_BACKEND={requested} unavailable: uma_prohibited")


def _triton_uva_view(weight, dev):
    rows, cols = weight.shape
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    with torch.cuda.device(dev):
        view = get_accelerator_view_from_cpu_tensor(weight)
    require(view.is_cuda and view.device == dev and view.shape == weight.shape and view.dtype == weight.dtype
            and view.is_contiguous() and not view.is_neg() and not view.is_conj(),
            "host_ram embed_tokens UVA view device/shape/dtype mismatch")
    if _capturing(view):
        raise RuntimeError(
            "host_ram embed_tokens UVA view must be bound and canary-verified outside graph capture"
        )
    # Load-time canary gather (row 0, midpoint V//2, last row V-1, plus 4/8/16 GiB byte-crossing rows
    # when table exceeds 4 GiB): proves 64-bit UVA mapping resolves to exact pinned CPU bytes on CUDA
    # and ROCm before first forward / graph capture.
    canary_rows = _uva_canary_rows(rows, cols * weight.element_size())
    canary_ids = _make_canary_ids(canary_rows, dev)
    got = pqx_uva_embedding(canary_ids, view).cpu().contiguous().view(torch.uint8)
    expected = (weight.index_select(0, torch.tensor(canary_rows, dtype=torch.int64, device="cpu"))
                .contiguous().view(torch.uint8))
    require(torch.equal(got, expected),
            "host_ram embed_tokens UVA canary mismatch against CPU weight (invalid pinned-host UVA mapping)")
    return view


def ensure_host_ram_uva_view(
    owner,
    weight: Tensor,
    target_device: torch.device,
    *,
    freeze: bool = False,
    weight_attr: Optional[str] = None,
    row_offset=0,
    oob_policy=0,
    backend=None,
    ext=None,
    topology=None,
) -> Tensor:
    """Bind the plan and verify its canary once, before capture. A cache hit only reads metadata."""
    requested = parse_uva_backend(backend if backend is not None else os.environ.get(UVA_BACKEND_ENV))
    if requested == "staged":
        raise RuntimeError("PQX_UVA_BACKEND=staged disables UVA zero-copy binding")
    if topology is not None and getattr(topology, "is_uma", None) is not False:
        raise RuntimeError(f"PQX_UVA_BACKEND={requested} unavailable: uma_prohibited")
    require(type(oob_policy) is int and oob_policy in (0, 1), "invalid UVA OOB policy")
    require(not weight.is_meta and weight.device.type == "cpu" and weight.ndim == 2,
            "host_ram embed_tokens weight must be a materialized 2D CPU tensor")
    require(weight.is_contiguous() and not weight.is_neg() and not weight.is_conj(),
            "host_ram embed_tokens weight must be contiguous with non-negative strides")
    require(weight.is_pinned(),
            "host_ram embed_tokens on accelerator requires pinned host memory for zero-copy UVA gather")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    require(rows > 0 and cols > 0, "host_ram embed_tokens weight must be non-empty")
    dev = torch.device(target_device)
    require(dev.type == "cuda", f"host_ram embed_tokens UVA view requires cuda/hip device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    require(type(row_offset) is int and 0 <= row_offset <= (1 << 63) - rows, "invalid UVA row_offset")
    key, storage = _uva_cache_key(weight, dev)

    def reuse():
        cached = getattr(owner, "_pqx_uva_weight_cache", None)
        if cached is None:
            return None
        if ((cached.requested_backend, cached.row_offset, cached.oob_policy) == (requested, row_offset, oob_policy)
                and _uva_cache_matches(cached, key, storage)):
            if freeze and not cached.frozen:
                cached = dataclasses.replace(cached, frozen=True)
                owner._pqx_uva_weight_cache = cached
                _register_uva_binding(cached)
            return cached.view
        if cached.frozen:
            raise RuntimeError("host_ram embed_tokens UVA binding is frozen; weight storage changed after load")
        return None

    with _UVA_CACHE_LOCK:
        existing = reuse()
        if existing is not None:
            return existing
    if _capturing_device(dev):
        raise RuntimeError("host_ram embed_tokens UVA view must be bound and canary-verified outside graph capture")
    native_plan = None
    cap = probe_uva_capability(dev, ext=ext, topology=topology, backend=requested)
    if requested == "triton":
        if cap.available and cap.reason not in ("eligible", "backend_disabled"):
            raise RuntimeError(f"PQX_UVA_BACKEND=triton unavailable: {cap.reason}")
    else:
        raw16 = weight.dtype in (torch.bfloat16, torch.float16, torch.int16)
        if not raw16 and (requested == "native" or weight.dtype != torch.float32):
            raise RuntimeError("native UVA raw16 requires bfloat16, float16 or int16")
        if not cap.eligible and (requested == "native" or cap.reason not in TRITON_FALLBACK):
            raise RuntimeError(f"PQX_UVA_BACKEND={requested} unavailable: {cap.reason}")
        if raw16 and cap.eligible:
            require(owner is not None, "native UVA requires a persistent owner")
            view = _make_uva_descriptor_view(cols, weight.dtype, dev)
            native_plan = NativeUvaTable.from_raw16(weight, dev, row_offset=row_offset, ext=ext,
                                                   topology=topology, capturing_fn=_capturing_device)
    if native_plan is None:
        require(row_offset == 0, "a UVA row_offset requires the native backend")
        _require_discrete_triton_device(dev, requested)
        view = _triton_uva_view(weight, dev)
        level = logging.WARNING if requested == "auto" else logging.INFO
        logging.getLogger(__name__).log(level, "UVA backend=triton reason=%s device=%s", cap.reason, dev)
    if owner is None:
        return view
    try:
        try:
            owner_ref = weakref.ref(owner)
        except TypeError:
            owner_ref = None
        if weight_attr is None and getattr(owner, "weight", None) is weight:
            weight_attr = "weight"
        entry = _UvaCacheEntry(
            key=key, view=view, detached=weight.detach(), storage=storage,
            storage_cdata=getattr(storage, "_cdata", None), param_ref=weakref.ref(weight),
            owner_ref=owner_ref, weight_attr=weight_attr, binding_id=f"uva:{next(_UVA_BINDING_COUNTER)}",
            frozen=bool(freeze), native_plan=native_plan, backend="native" if native_plan else "triton",
            row_offset=row_offset, oob_policy=oob_policy, requested_backend=requested,
        )
        with _UVA_CACHE_LOCK:
            if _capturing_device(dev):
                raise RuntimeError("host_ram embed_tokens UVA view must be bound and canary-verified outside graph capture")
            require(_uva_cache_matches(entry, *_uva_cache_key(weight, dev)),
                    "host_ram embed_tokens storage changed during UVA canary verification")
            existing = reuse()
            if existing is not None:
                return existing
            invalidate_host_ram_uva_view(owner)
            owner._pqx_uva_weight_cache = entry
            _register_uva_binding(entry)
            native_plan = None  # The published entry now owns the plan.
        return view
    finally:
        if native_plan is not None:
            native_plan.close()


def host_ram_embedding_forward(ids: Tensor, weight: Tensor, *, owner=None) -> Tensor:
    """Use the bound UVA backend on CUDA or HIP. CPU callers use the local embedding."""
    if torch.compiler.is_compiling():
        # Zero locks / .data_ptr() / .untyped_storage() / weakref on the TorchDynamo trace path:
        # _uva_embedding_fake (compile-time) and pqx_uva_embedding (runtime) verify binding_id.
        cached = getattr(owner, "_pqx_uva_weight_cache", None) if owner is not None else None
        require(cached is not None,
                "host_ram embed_tokens requires pre-bound UVA view before torch.compile")
        c_key = cached.key
        require(ids.device == c_key[6],
                f"host_ram embed_tokens compiled path requires ids on {c_key[6]}, got {ids.device}")
        require(tuple(weight.shape) == c_key[1] and weight.dtype == c_key[2],
                "host_ram embed_tokens weight shape/dtype changed since UVA view binding")
        return torch.ops.vllm.pqx_uva_embedding(ids, cached.view, cached.binding_id, weight)
    require(not weight.is_meta and weight.device.type == "cpu" and weight.ndim == 2,
            "host_ram embed_tokens weight moved off CPU")
    dest = ids.device
    if dest.type == "cpu":
        return torch.nn.functional.embedding(ids, weight)
    require(dest.type == "cuda", f"host_ram embed_tokens unsupported device {dest}")
    cached = getattr(owner, "_pqx_uva_weight_cache", None)
    settings = dict(row_offset=cached.row_offset, oob_policy=cached.oob_policy,
                    backend=cached.requested_backend) if cached is not None else {}
    w_uva = ensure_host_ram_uva_view(owner, weight, dest, **settings)
    cached = getattr(owner, "_pqx_uva_weight_cache", None)
    if cached is not None and cached.native_plan is not None:
        return pqx_uva_embedding(ids, w_uva, cached.binding_id, weight)
    return pqx_uva_embedding(ids, w_uva)


def moe_swiglu_limit(limit):
    """Return limit as the float32 clamp: 0.0 (no clamp) or finite and positive."""
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0.0:
        raise ValueError(f"limit={limit!r} must be 0.0 or a finite positive float32")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", float(limit)))[0]
    except OverflowError:
        f32 = math.inf
    if not (limit == 0 or (math.isfinite(f32) and f32 > 0.0)):
        raise ValueError(f"limit={limit!r} must be 0.0 or a finite positive float32")
    return f32


class _Urtq1PlanRegistry:
    """Thread-safe weakref registry keyed by deterministic URTQ1 content-key plan IDs.

    Allows multiple live instances with identical content keys (e.g. duplicate checkpoints in one
    process) to coexist without one instance's GC evicting the other, while automatically removing
    the key as soon as all matching handles are garbage-collected.
    """

    def __init__(self):
        # RLock prevents single-thread self-deadlock if cyclic GC invokes a weakref _cleanup
        # callback on the same thread while register/get/__len__ already holds _lock.
        self._lock = threading.RLock()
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

    def get(self, plan_id, *, owner=None):
        """Return the newest live handle. With owner, return only the handle of the instance whose planes are in that storage."""
        if type(plan_id) is not str or not plan_id:
            return None
        with self._lock:
            refs = self._entries.get(plan_id)
            if not refs:
                return None
            for ref in reversed(refs):
                handle = ref()
                if handle is not None and (owner is None or handle.owner == owner):
                    return handle
            if owner is None:
                self._entries.pop(plan_id, None)
            return None

    def __contains__(self, plan_id) -> bool:
        return self.get(plan_id) is not None

    def __len__(self) -> int:
        with self._lock:
            snapshot = tuple(self._entries.values())
            return sum(1 for refs in snapshot if any(r() is not None for r in refs))


_URTQ1_PLANS = _Urtq1PlanRegistry()


def _urtq1_device_tag(device) -> str:
    if device.type == "cuda" and device.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(device)


_URTQ1_DIGEST_CHUNK_BYTES = 8 * 1024 * 1024


def _urtq1_tensor_digest(tensors) -> bytes:
    """Deterministic SHA-256 content digest over 100% of every tensor's metadata and raw bytes.

    Hashes every byte without sampling so two weights differing at any single byte can never share
    a content-key plan ID. CPU tensors are hashed zero-copy; non-CPU tensors are batched up to
    ``_URTQ1_DIGEST_CHUNK_BYTES`` per D2H transfer so MoE layers avoid per-expert sync overhead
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
        elif nbytes > _URTQ1_DIGEST_CHUNK_BYTES:
            _flush()
            h.update(meta)
            for start in range(0, nbytes, _URTQ1_DIGEST_CHUNK_BYTES):
                chunk = raw[start:start + _URTQ1_DIGEST_CHUNK_BYTES]
                h.update(memoryview(chunk.contiguous().cpu().numpy()))
        else:
            if pending_bytes + nbytes > _URTQ1_DIGEST_CHUNK_BYTES:
                _flush()
            pending.append((meta, raw))
            pending_bytes += nbytes
    _flush()
    return h.digest()


def _urtq1_plan_key(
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
    require(kind in ("linear", "moe"), f"URTQ1 invalid plan kind {kind!r}")
    require(isinstance(sidecar_sha256, str) and isinstance(prefix, str), "URTQ1 invalid plan key metadata")
    require(all(type(v) is int for v in (tp_rank, tp_size, ep_rank, ep_size))
            and tp_size >= 1 and 0 <= tp_rank < tp_size and ep_size >= 1 and 0 <= ep_rank < ep_size,
            "URTQ1 invalid plan rank metadata")
    h = hashlib.sha256()
    h.update(b"vllm-pqx.urtq1.plan.v1\0")
    for field in (kind, sidecar_sha256, prefix, _urtq1_device_tag(device)):
        encoded = field.encode("utf-8")
        h.update(struct.pack("<Q", len(encoded)))
        h.update(encoded)
    h.update(struct.pack("<qqqq", tp_rank, tp_size, ep_rank, ep_size))
    geom_bytes = repr(geometry).encode("utf-8")
    h.update(struct.pack("<Q", len(geom_bytes)))
    h.update(geom_bytes)
    h.update(_urtq1_tensor_digest(tensors))
    return f"urtq1:{h.hexdigest()}"


class Urtq1WorkspacePool:
    """Keep one eager buffer per device. The first stream and host thread own it."""

    def __init__(self):
        self.bytes_by_device = {}
        self._eager = {}
        self._lock = threading.Lock()
        self.dispatch = {}
        self._suppress = threading.local()

    def __getstate__(self):
        # Process-local CUDA scratch buffers, locks, and thread-local counters
        # must not be serialized when vLLM spawns an EngineCore subprocess.
        return {}

    def __setstate__(self, state):
        self.__init__()

    @contextlib.contextmanager
    def suppress_dispatch(self):
        depth = getattr(self._suppress, "depth", 0)
        self._suppress.depth = depth + 1
        try:
            yield
        finally:
            self._suppress.depth = depth

    def reserve(self, device, capacity):
        with self._lock:
            self.bytes_by_device[device] = max(self.bytes_by_device.get(device, 0), capacity)

    def workspace(self, x, need=0, *, capturing=None, size_for_rows=None, selected=-1):
        if _capturing(x) if capturing is None else capturing:
            require(need <= self.bytes_by_device[x.device], "URTQ1 graph workspace exceeds the reserved bound")
        else:
            owner = stream_id(x.device), threading.get_ident()
            with self._lock:
                reserved = self.bytes_by_device.get(x.device, 0)
                key, buf = self._eager.get(x.device, (owner, None))
                if key == owner and 0 < need <= reserved:
                    if buf is None or buf.numel() < reserved:
                        buf = torch.empty(reserved, device=x.device, dtype=torch.uint8)
                        self._eager[x.device] = owner, buf
                    return buf
            # Warmup on the capture stream only needs this batch, even for a long prefill plan.
            if size_for_rows is not None:
                need = size_for_rows(x.shape[0], selected)
        # PyTorch orders transient reuse on the calling stream or in the active graph pool.
        return torch.empty(need, device=x.device, dtype=torch.uint8)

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
        with self._lock:
            return sum(buf.untyped_storage().nbytes() for _, buf in self._eager.values())


def urtq1_capture_bounds():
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


class _Urtq1Handle:
    def __init__(self, plan, pool, device, k, n, *, plan_id, rows, selected=None, topk=None, codecs=(), owner=None):
        require(type(plan_id) is str and plan_id.startswith("urtq1:"), "URTQ1 invalid content-key plan ID")
        self.plan, self.pool, self.device, self.owner = plan, pool, device, owner
        self.k, self.n, self.rows, self.selected, self.topk = k, n, rows, selected, topk
        self.codecs = codecs
        self.act = {}  # {leaf: declared activation format}
        self._has_lowbit_act = False
        self._need_cache, self._format_cache = {}, {}
        self._empty_work = torch.empty(0, device=device, dtype=torch.uint8)
        capacity = self.need(rows)
        if selected is not None:
            capacity = max(capacity, self.need(rows, selected))
        self._capacity = capacity
        self._eager_rows = rows
        pool.reserve(device, capacity)
        self.plan_id = plan_id
        _URTQ1_PLANS.register(self.plan_id, self)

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
        require(type(need) is int and need >= 0, "URTQ1 invalid native workspace size")
        if len(self._need_cache) < 256:
            self._need_cache[key] = need
        return need

    def work(self, x, selected=-1):
        m = x.shape[0]
        capturing = _capturing(x)
        valid_selection = selected == -1 or self.selected is not None and selected <= self.selected
        if capturing:
            require(m <= self.rows and valid_selection, "URTQ1 request exceeds the declared capture bounds")
        limit = self._eager_rows if selected == -1 else self.rows
        in_bounds = not capturing and m <= limit and valid_selection
        need = self._capacity if in_bounds else self.need(m, selected)
        # A monotone plan can cover more rows at the same capacity. Never increase the retained byte bound.
        if not capturing and not in_bounds and selected == -1 and need <= self._capacity:
            self._eager_rows = m
        if need == 0:
            return self._empty_work
        work = self.pool.workspace(x, need, capturing=capturing, size_for_rows=self.need if in_bounds else None,
                                   selected=selected)
        require(work.numel() == 0 or self.device.type != "cuda" or work.data_ptr() % SLAB_ALIGNMENT == 0,
                "URTQ1 workspace alignment")
        return work


def uses_abi2(leaves):
    """Select one ABI for a layer before TP or EP removes any leaf."""
    return any(s.quant_format == QUANT_FORMAT_URTQ1 and s.plan.k4 in QUARTER_SCHEDULES for s in leaves)


def plan_rates(abi2, k4):
    if abi2:
        return {"k2": None, "k4": k4}
    return {"k2": [k2_of(q) for q in k4]}


def _urtq1_operands(trellises, su, sv, k2, k4):
    require((k2 is None) != (k4 is None), "URTQ1 requires one rate unit")
    rates = k4 if k4 is not None else k2
    require(trellises and len(trellises) == len(su) == len(sv) == len(rates), "URTQ1 incomplete native operands")
    device = trellises[0].device
    for b, u, v, rate in zip(trellises, su, sv, rates):
        require(all(t.device == device and t.is_contiguous() and not t.is_neg() and not t.is_conj()
                    and t.data_ptr() % 16 == 0 for t in (b, u, v)), "URTQ1 invalid native weight storage")
        require(type(rate) is int and rate in (URTQ1_K4 if k4 is not None else URTQ1_K2), "invalid URTQ1 rate")
        q = rate if k4 is not None else 2 * rate
        require(u.ndim == v.ndim == 1 and u.numel() > 0 and v.numel() > 0
                and u.numel() % TILE == v.numel() % TILE == 0
                and b.shape == (u.numel() // TILE, v.numel() // TILE, 4 * q)
                and b.dtype == torch.int16 and u.dtype == v.dtype and u.dtype in (torch.half, torch.bfloat16),
                "URTQ1 invalid native weight geometry or dtype")
        if k4 is not None:
            check_plan_words(u.numel(), v.numel(), q)
    ext = get_urtq_ext(device)
    if k4 is not None:
        require_abi2(ext)
    return device, ext, (QUARTER_TOKEN, tuple(k4)) if k4 is not None else tuple(k2)


def urtq1_activation_format(leaf):
    """The prefill activation format of a URTQ1 leaf as the native plan names it; fp16 and no declaration are A16."""
    if leaf.activation_bits == DEFAULT_ACTIVATION_BITS:
        return "bf16"
    return leaf.activation_format or URTQ1_ACTIVATION_FORMATS[leaf.activation_bits][1]


def require_a16_role(prefix, role, leaves):
    """Output heads and routed experts of each format run A16 on every route. A declaration of fewer bits is refused at bind."""
    for leaf in leaves:
        require(leaf.activation_bits == DEFAULT_ACTIVATION_BITS,
                f"{prefix} {role} run A16 activations, but {leaf.name} declares {leaf.activation_format or leaf.activation_bits}")


def prepare_urtq1_linear(trellises, su, sv, k2, act, pool, *, k4=None, names=(), rows, head=False, grouped=False,
                        sidecar_sha256="", prefix="", tp_rank=0, tp_size=1):
    device, ext, rate_key = _urtq1_operands(trellises, su, sv, k2, k4)
    require(1 <= len(su) <= 4 and len({u.numel() for u in su}) == 1 and len(act) == len(su)
            and (not head or len(su) == 1 and k4 is None), "URTQ1 invalid linear plan geometry")
    require(not (head or grouped) or all(a == "bf16" for a in act), f"{prefix} URTQ1 {'head' if head else 'grouped plan'} needs A16 activations")
    options = {"grouped": True} if grouped else {}
    if k4 is not None:
        require(sum(v.numel() for v in sv) < 2**31 - 64, "URTQ1 output width must fit int32")
        plan = ext.Urtq1LinearPlanV2(trellises, su, sv, act, k4=k4, **options)
    else:
        plan = ext.Urtq1LinearPlan(trellises, su, sv, k2, act, **options)
    executed = tuple(plan.activation_formats())  # of each leaf: the declared format, or bf16 when this GPU has no kernel for it
    require(len(executed) == len(act), "URTQ1 invalid plan activation modes")
    for want, have in zip(act, executed):
        assert_activation_precision_monotonic(ACTIVATION_FORMAT_BITS[want], ACTIVATION_FORMAT_BITS[have], name=prefix)
    info = plan.info()
    require(isinstance(info, dict) and type(info.get("m_gemv")) is int and info["m_gemv"] > 0,
            "URTQ1 invalid linear plan info")
    expected = _storage_sizes(itertools.chain(trellises, su, sv))
    require(_storage_sizes(plan.resident_tensors()) == expected, "URTQ1 linear resident planes disagree with the ABI")
    k = su[0].numel() * (len(su) if grouped else 1)                   # a grouped plan reads one input per leaf
    n = sum(v.numel() for v in sv)
    plan_id = _urtq1_plan_key(
        "linear",
        device=device,
        sidecar_sha256=sidecar_sha256,
        prefix=prefix,
        tp_rank=tp_rank,
        tp_size=tp_size,
        geometry=(k, n, bool(head), bool(grouped), rate_key, tuple(v.numel() for v in sv), executed),
        tensors=tuple(itertools.chain(trellises, su, sv)),
    )
    handle = _Urtq1Handle(plan, pool, device, k, n, plan_id=plan_id, rows=rows, selected=n if head else None)
    names = names or [f"{prefix}#{i}" for i in range(len(act))]
    require(len(names) == len(act), "URTQ1 invalid leaf names")
    handle.info, handle.act = info, dict(zip(names, act))
    handle._has_lowbit_act = any(fmt != "bf16" for fmt in act)
    return handle


def prepare_urtq1_moe(trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit, pool,
                     *, names, rows, codecs, k4=None, reference=False, round_expert_bf16=True, sidecar_sha256="", prefix="", tp_rank=0, tp_size=1,
                     ep_rank=0, ep_size=1):
    """reference applies w before the down projection. Without round_expert_bf16 no expert output is cast to BF16, so the
    output must be FP32: it can be a part of a sum over TP ranks."""
    require(reference or round_expert_bf16, "URTQ1 MoE has no unrounded plan with w after the down projection")
    device, ext, rate_key = _urtq1_operands(trellises, su, sv, k2, k4)
    require(g2l.device == device and g2l.dtype == torch.long and g2l.ndim == 1 and g2l.is_contiguous()
            and not g2l.is_neg() and g2l.data_ptr() % 16 == 0, "URTQ1 invalid expert map storage")
    roles = 2 if activation == "relu2_no_mul" else 3
    options = {"reference": True, "round_expert_bf16": round_expert_bf16} if reference else {}
    if k4 is not None:
        require(len(k4) == len(codec) == len(rotation) == len(names) and len(k4) % roles == 0
                and all(type(c) is int and c == 1 for c in codec) and all(type(r) is int and r == 0 for r in rotation)
                and all((u.numel(), v.numel()) == ((i, h) if j % roles == roles - 1 else (h, i))
                        for j, (u, v) in enumerate(zip(su, sv))), "invalid URTQ1 ABI 2 roles")
        plan = ext.Urtq1MoePlanV2(trellises, su, sv, codec, rotation, g2l, h, i, topk, activation, limit,
                                  k4=k4, **options)
    else:
        plan = ext.Urtq1MoePlan(trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit, **options)
    expected = _storage_sizes(itertools.chain(trellises, su, sv))
    live = _storage_sizes(plan.resident_tensors())
    map_key, = _storage_sizes((g2l,))
    require(expected.keys() <= live.keys() and map_key in live and all(key[0] == device for key in live)
            and sum(live.values()) - sum(expected.values()) == urtq1_moe_table_bytes(len(codec) // roles, roles, g2l.numel()),
            "URTQ1 MoE resident planes, map or device table bytes disagree with the ABI")
    limit_bits = struct.pack("<d", 0.0 if limit == 0 else float(limit))
    plan_id = _urtq1_plan_key(
        "moe",
        device=device,
        sidecar_sha256=sidecar_sha256,
        prefix=prefix,
        tp_rank=tp_rank,
        tp_size=tp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
        geometry=(
            int(h), int(i), int(topk), str(activation), limit_bits, bool(reference), bool(round_expert_bf16),
            tuple(int(c) for c in codec), rate_key,
            tuple(int(r) for r in rotation), tuple(str(c) for c in codecs),
        ),
        tensors=tuple(itertools.chain(trellises, su, sv, (g2l,))),
    )
    handle = _Urtq1Handle(plan, pool, device, h, h, plan_id=plan_id, rows=rows, topk=topk, codecs=codecs, owner=_storage_key(trellises[0]))
    handle.act = {name: "bf16" for name, urtq1 in zip(names, codec) if urtq1}
    handle.fp32_only = not round_expert_bf16
    return handle


def plan_ref(h):
    """What a call passes as its plan_id. Two copies of one checkpoint have equal IDs, so eager code, also during graph capture,
    passes its own handle. A compiled graph can hold only the ID."""
    return h.plan_id if torch.compiler.is_compiling() else h


def _urtq1_handle(plan_id, t, *, moe=False, owner=None):
    h = plan_id if isinstance(plan_id, _Urtq1Handle) else _URTQ1_PLANS.get(plan_id, owner=owner)
    require(h is not None and (h.topk is not None) == moe, f"URTQ1 invalid plan ID {plan_id!r}")
    require(t.device == h.device, f"URTQ1 expected plan device {h.device}, got {t.device}")
    return h


def _urtq1_plain(t):
    if t is None:
        return None
    require(not t.is_neg() and not t.is_conj(), "URTQ1 does not accept negative or conjugate views")
    if t.is_contiguous() and (not t.numel() or t.data_ptr() % 16 == 0):
        return t
    return plain(t, 16)


def _urtq1_input(x, handle):
    require(x.ndim == 2 and x.shape[1] == handle.k and x.dtype in (torch.half, torch.bfloat16),
            "URTQ1 invalid activation shape or dtype")
    return _urtq1_plain(x)


def _urtq1_bias(bias, h, dtype):
    if bias is not None:
        require(bias.shape == (h.n,) and bias.dtype == dtype and bias.device == h.device, "URTQ1 invalid bias")
    return _urtq1_plain(bias)


def _urtq1_linear_fake(x, plan_id, width, out_fp32, bias):
    return x.new_empty((x.shape[0], width), dtype=torch.float32 if out_fp32 else x.dtype)


def pqx_urtq1_linear_fwd(x: Tensor, plan_id: str, width: int, out_fp32: bool, bias: Optional[Tensor]) -> Tensor:
    h = _urtq1_handle(plan_id, x)
    require(width == h.n, "URTQ1 output width does not match the plan")
    x = _urtq1_input(x, h)
    out = _urtq1_linear_fake(x, plan_id, width, out_fp32, bias)
    bias = _urtq1_bias(bias, h, out.dtype)
    if out.numel():
        h.plan.run_into(x, out, h.work(x), bias)
        h.pool.record("urtq1", "native")
        if h._has_lowbit_act:  # a plan with a low-bit declaration also counts the format that each leaf ran
            h.pool.record_many([f"urtq1_{f}" for f in h.formats(x.shape[0])], "native")
    return out


def _urtq1_columns_fake(x, ids, plan_id, out_fp32, bias):
    return _urtq1_linear_fake(x, plan_id, ids.shape[-1], out_fp32, bias)


def pqx_urtq1_columns_fwd(x: Tensor, ids: Tensor, plan_id: str, out_fp32: bool, bias: Optional[Tensor]) -> Tensor:
    h = _urtq1_handle(plan_id, x)
    x = _urtq1_input(x, h)
    require(h.selected is not None and ids.device == x.device and ids.dtype == torch.int32
            and (ids.ndim == 1 or ids.ndim == 2 and ids.shape[0] == x.shape[0]), "URTQ1 invalid column selection")
    out = _urtq1_columns_fake(x, ids, plan_id, out_fp32, bias)
    bias = _urtq1_bias(bias, h, out.dtype)
    if out.numel():
        h.plan.columns_into(x, _urtq1_plain(ids), out, h.work(x, ids.shape[-1]), bias)
        h.pool.record("urtq1", "native")
    return out


def _urtq1_tiles_fake(ids, plan_id, in_features):
    return ids.new_empty((ids.shape[0], in_features, TILE), dtype=torch.half)


def pqx_urtq1_tiles_fwd(ids: Tensor, plan_id: str, in_features: int) -> Tensor:
    h = _urtq1_handle(plan_id, ids)
    require(h.selected is not None and in_features == h.k and ids.ndim == 1 and ids.dtype == torch.int32,
            "URTQ1 invalid tile selection")
    out = _urtq1_tiles_fake(ids, plan_id, in_features)
    if out.numel():
        h.plan.decode_tiles_into(_urtq1_plain(ids), out)
        h.pool.record("urtq1", "native")
    return out


def _urtq1_moe_fake(x, ids, weights, plan_id, out_fp32=False):
    return x.new_empty(x.shape, dtype=torch.float32 if out_fp32 else x.dtype)


def _urtq1_moe(h, x, ids, weights, out_fp32):
    require(out_fp32 or not h.fp32_only, "URTQ1 MoE partial sums need an FP32 output")
    x = _urtq1_input(x, h)
    require(ids.device == weights.device == x.device and ids.shape == weights.shape == (x.shape[0], h.topk)
            and ids.dtype in (torch.int32, torch.int64)
            and weights.dtype in (torch.half, torch.bfloat16, torch.float32), "URTQ1 invalid routing inputs")
    out = _urtq1_moe_fake(x, ids, weights, h.plan_id, out_fp32)
    if out.numel():
        h.plan.run_into(x, _urtq1_plain(ids), _urtq1_plain(weights), out, h.work(x))
    return out


def pqx_urtq1_moe_fwd(x: Tensor, ids: Tensor, weights: Tensor, plan_id: str, out_fp32: bool = False) -> Tensor:
    return _urtq1_moe(_urtq1_handle(plan_id, x, moe=True), x, ids, weights, out_fp32)


def _mxl1_plan(device, name, *methods):
    """get_urtq_ext refuses a device that is not CUDA or HIP, another ABI, and a GPU outside the native targets of its backend."""
    plan = getattr(get_urtq_ext(device), name, None)
    require(callable(plan) and all(callable(getattr(plan, m, None)) for m in methods),
            f"MXL1 requires pqx_ext.{name} with {', '.join(methods)}")
    return plan


def require_mxl1(device):
    return _mxl1_plan(device, "Mxfp4LatticePlan", "run_into", "decode_into", "resident_tensors")


def require_mxl1_moe(device):
    require_mxl1(device)
    return _mxl1_plan(device, "Mxfp4MoePlan", "run_into", "workspace_bytes", "resident_tensors")


_MXL1_PLANS = _Urtq1PlanRegistry()


class Mxl1Handle:
    """Bind one linear, or the (w1, w3, w2) triples of the routed experts of one layer in local order."""

    def __init__(self, layer, name, pairs, experts=(), *, global_num_experts=0, topk=0, act_limit=0.0, round_expert=True,
                 pool=None, rows=0):
        trellises, planes = map(list, zip(*pairs))
        self.device = trellises[0].device
        self.k, self.n = (size * TILE for size in trellises[0].shape[:2])
        self.experts, self.topk, self.round_expert = experts, topk, round_expert
        self.pool, self.capture_rows, self.owner = pool, rows, _storage_key(trellises[0])
        with torch.inference_mode(False):
            if experts:
                local = {e: i for i, e in enumerate(experts)}
                g2l = torch.tensor([local.get(e, -1) for e in range(global_num_experts)], dtype=torch.int64, device=self.device)
                self.plan = require_mxl1_moe(self.device)(trellises, planes, g2l, self.k, self.n, topk, limit=act_limit,
                                                          round_expert_bf16=round_expert)
                pool.reserve(self.device, self.plan.workspace_bytes(min(rows, MX_MOE_PASS_ROWS)))
            else:
                self.plan = require_mxl1(self.device)(*trellises, *planes)
        owned, live = map(_storage_sizes, (trellises, self.resident_tensors()))
        added = sum(p.nbytes for p in planes) + mxl1_moe_table_bytes(len(experts), global_num_experts)
        require(owned.keys() <= live.keys() and all(device == self.device for device, _ in live)
                and sum(live.values()) - sum(owned.values()) == added, "MXL1 resident planes or tables disagree with the ABI")
        key = _urtq1_plan_key("moe" if experts else "linear", device=self.device, prefix=name, tensors=(*trellises, *planes),
                              geometry=(experts, global_num_experts, topk, act_limit, round_expert))
        self.plan_id = "mxl1:" + key.split(":")[1]
        _MXL1_PLANS.register(self.plan_id, self)
        layer._pqx_mxl1_plans = (*getattr(layer, "_pqx_mxl1_plans", ()), self)

    def resident_tensors(self):
        return self.plan.resident_tensors()

    def work(self, x):
        """Lease the shared workspace for one pass."""
        capturing = _capturing(x)
        require(not capturing or len(x) <= self.capture_rows, "MXL1 request exceeds the declared capture bounds")
        return self.pool.workspace(x, self.plan.workspace_bytes(len(x)), capturing=capturing)


def _mxl1_linear_fake(x, plan_id, width, out_fp32):
    return x.new_empty((x.shape[0], width), dtype=torch.float32 if out_fp32 else x.dtype)


def pqx_mxl1_linear_fwd(x: Tensor, plan_id: str, width: int, out_fp32: bool) -> Tensor:
    h = plan_id if isinstance(plan_id, Mxl1Handle) else _MXL1_PLANS.get(plan_id)
    require(h is not None and not h.experts and x.device == h.device and x.ndim == 2 and x.dtype == torch.bfloat16
            and (x.shape[1], width) == (h.k, h.n), "invalid MXL1 linear inputs")
    out = _mxl1_linear_fake(x, plan_id, width, out_fp32)
    scratch = None if out_fp32 else x.new_empty((min(len(x), MX_MOE_PASS_ROWS), width), dtype=torch.float32)
    for start in range(0, len(x), MX_MOE_PASS_ROWS):
        part = slice(start, start + MX_MOE_PASS_ROWS)
        dst = out[part]
        y = dst if out_fp32 else scratch[:len(dst)]
        h.plan.run_into(_urtq1_plain(x[part]), y)
        if not out_fp32:
            dst.copy_(y)
    return out


def _expert_mid(gate, up, weights):
    act = torch.nn.functional.silu(gate.float().clamp_max(10)) * up.float().clamp(-10, 10)
    return (act * weights.reshape(-1, 1).float()).to(torch.bfloat16)


def _mx_linear_fake(x, weight, scale, out_fp32):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32 if out_fp32 else x.dtype)


def pqx_mx_linear_fwd(x: Tensor, weight: Tensor, scale: Tensor, out_fp32: bool) -> Tensor:
    from .mx import project

    require(x.ndim == weight.ndim == 2 and x.dtype == torch.bfloat16 and x.shape[1] == weight.shape[1]
            and x.device == weight.device == scale.device and weight.dtype == scale.dtype == torch.uint8
            and weight.is_contiguous() and scale.is_contiguous() and all(d > 0 and d % 32 == 0 for d in weight.shape)
            and scale.shape == (weight.shape[0] // 32, weight.shape[1] // 32), "invalid MXFP8 operands")
    out = _mx_linear_fake(x, weight, scale, out_fp32)
    project(x, weight, scale, out)
    return out


def _mx_moe_fake(x, ids, weights, slab, offsets, width, round_expert, plan_id, mxl1_id=""):
    return x.new_empty(x.shape, dtype=torch.float32)


def pqx_mxfp4_moe_fwd(x: Tensor, ids: Tensor, weights: Tensor, slab: Tensor, offsets: Tensor, width: int,
                      round_expert: bool, plan_id: str, mxl1_id: str = "") -> Tensor:
    require(x.device == ids.device == weights.device == slab.device == offsets.device
            and x.ndim == ids.ndim == 2 and ids.shape == weights.shape and ids.shape[0] == x.shape[0]
            and x.dtype == torch.bfloat16 and width > 0 and width % 32 == x.shape[1] % 32 == 0
            and 0 < ids.shape[1] <= 32 and slab.dtype == torch.uint8 and offsets.dtype == torch.int64
            and slab.ndim == offsets.ndim == 1 and slab.is_contiguous() and offsets.is_contiguous()
            and ids.dtype in (torch.int32, torch.int64) and weights.dtype in (torch.half, torch.bfloat16, torch.float32),
            "invalid MX routing inputs")
    # Two copies of one layer share their plan IDs. Each copy has its own slab, and a graph must hold the planes of its own copy.
    lattice = _MXL1_PLANS.get(mxl1_id, owner=_storage_key(slab)) if mxl1_id else None
    require(not mxl1_id or lattice is not None and lattice.experts and lattice.device == x.device
            and (lattice.k, lattice.n, lattice.topk, lattice.round_expert) == (x.shape[1], width, ids.shape[1], round_expert),
            "invalid MXL1 group")
    require(lattice is None or len(x) <= lattice.capture_rows or not _capturing(x), "MXL1 request exceeds the declared capture bounds")
    require(offsets.numel() or lattice is not None, "missing expert groups")
    if 0 < len(x) <= MX_MOE_PASS_ROWS:
        return _mx_moe_pass(x, ids, weights, slab, offsets, width, round_expert, plan_id, lattice)
    out = x.new_empty(x.shape, dtype=torch.float32)
    for start in range(0, len(x), MX_MOE_PASS_ROWS):
        part = slice(start, start + MX_MOE_PASS_ROWS)
        out[part].copy_(_mx_moe_pass(x[part], ids[part], weights[part], slab, offsets, width, round_expert, plan_id, lattice))
    return out


def _mx_moe_pass(x, ids, weights, slab, offsets, width, round_expert, plan_id, lattice=None):
    rows, h = x.shape
    topk, slots = ids.shape[1], ids.numel()
    if plan_id:
        # One term per slot. The URTQ1 plan writes zero to the slots of its peers, and each peer writes only its own slots.
        peer = _urtq1_handle(plan_id, x, moe=True, owner=_storage_key(slab))
        terms = _urtq1_moe(peer, x.repeat_interleave(topk, 0), ids.reshape(-1, 1), weights.reshape(-1, 1), True)
    else:
        terms = x.new_zeros((slots, h), dtype=torch.float32)
    if offsets.numel():
        _mx_terms(x, ids, weights, slab, offsets, width, round_expert, terms)
    if lattice is not None:
        lattice.plan.run_into(_urtq1_plain(x), _urtq1_plain(ids), _urtq1_plain(weights), terms, lattice.work(x))
    total, *rest = terms.view(rows, topk, h).unbind(1)
    for term in rest:
        total = total + term
    return total.contiguous()


def _mx_terms(x, ids, weights, slab, offsets, width, round_expert, terms):
    from .mx import project

    topk, slots = ids.shape[1], ids.numel()
    experts, order, count = ids.masked_fill(weights == 0, -1).contiguous(), None, None
    if slots > offsets.numel():
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

        # Give padded IDs a separate block. The projection skips that block.
        e = offsets.numel()
        experts = torch.where((experts >= 0) & (experts < e), experts, e)
        order, experts, count = moe_align_block_size(experts, 16, e + 1, pad_sorted_ids=True)
    routes = offsets, experts, order, count
    gu = x.new_zeros((slots, 2 * width))
    project(x, slab, None, gu, routing=(*routes, topk), role=0)
    mid = _expert_mid(*gu.chunk(2, 1), weights)
    project(mid, slab, None, terms, routing=(*routes, 1), role=1 if round_expert else 2)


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


def _storage_key(tensor):
    """Two live tensors with bytes have equal keys only if they share one storage."""
    return tensor.device, tensor.untyped_storage().data_ptr()


def _resident_storages(tensors):
    seen = set()
    for tensor in tensors:
        storage, key = tensor.untyped_storage(), _storage_key(tensor)
        if storage.nbytes() and key not in seen:
            seen.add(key)
            yield key, storage.nbytes(), tensor


def _storage_sizes(tensors):
    return {key: size for key, size, _ in _resident_storages(tensors)}


def resident_tensors(mod, *, recurse=True, device=None):
    """Return one owning tensor per live storage across mod (and submodules when recurse=True).

    Workspace is a separate scope. Shared backing storage across submodules is deduplicated once.
    When ``device`` is provided (e.g. ``"cuda"`` or ``"cpu"``), filters to storages on that device.
    """
    modules = mod.modules() if recurse else (mod,)
    tensors = itertools.chain.from_iterable(
        itertools.chain(
            sub.parameters(recurse=False),
            sub.buffers(recurse=False),
            *(h.resident_tensors() for h in getattr(sub, "_pqx_mxl1_plans", ())),
            *(h.plan.resident_tensors() for h in getattr(sub, "_pqx_urtq1_plans", ())),
            *(p.resident_tensors() for p in getattr(sub, "_pqx_native_fp_plans", ())),
        )
        for sub in modules
    )
    want = torch.device(device) if device is not None else None
    out = []
    for _, _, t in _resident_storages(tensors):
        if want is not None:
            if t.device.type != want.type:
                continue
            if want.index is not None and t.device.index != want.index:
                continue
        out.append(t)
    return tuple(out)


def resident_bytes_by_device(mod, *, recurse=True) -> dict[str, int]:
    """Return deduplicated live storage bytes partitioned by device string (e.g. ``cuda:0`` vs ``cpu``)."""
    totals: dict[str, int] = {}
    for t in resident_tensors(mod, recurse=recurse):
        k = str(t.device)
        totals[k] = totals.get(k, 0) + int(t.untyped_storage().nbytes())
    return totals


def urtq1_route_census(mod):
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


def urtq1_activation_census(mod, rows=-1):
    """{leaf: (declared, executed)} of the activation format of every URTQ1 leaf, routed experts included, in a call of ``rows`` rows.

    -1 is a long prefill call. The executed format is A16 when this GPU has no kernel for the declared one or the call is short.
    """
    return {leaf: (declared, executed) for sub in mod.modules() for h in getattr(sub, "_pqx_urtq1_plans", ())
            for (leaf, declared), executed in zip(h.act.items(), h.formats(rows))}


def urtq1_dispatch_counts(mod, *, reset=False):
    """Return eager-only plugin forward dispatches excluding bind-time warmup.

    Compiled and graph-replayed serving gates should read urtq1_route_census(mod).
    """
    pool = getattr(mod, "_pqx_urtq1_workspace", None)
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

    def embedding(ids, trellis, signs, hidden, k, params_dtype):
        return ids.new_empty((*ids.shape, hidden), dtype=params_dtype)

    for fn, fake in (
        (pqx_urtq1_linear_fwd, _urtq1_linear_fake),
        (pqx_urtq1_columns_fwd, _urtq1_columns_fake),
        (pqx_urtq1_tiles_fwd, _urtq1_tiles_fake),
        (pqx_urtq1_moe_fwd, _urtq1_moe_fake),
        (pqx_mxfp4_moe_fwd, _mx_moe_fake),
        (pqx_mx_linear_fwd, _mx_linear_fake),
        (pqx_mxl1_linear_fwd, _mxl1_linear_fake),
        (pqx_native_fp_linear_fwd, _native_fp_linear_fake),
        (pqx_ring_embedding, embedding),
        (pqx_ple_decode, _ple_decode_fake),
        (pqx_ple_ngram_ids, _ple_ngram_ids_fake),
        (pqx_uva_embedding, _uva_embedding_fake),
    ):
        direct_register_custom_op(fn.__name__, fn, mutates_args=[], fake_impl=fake)
    _REGISTERED = True
