"""Bind immutable pinned tables at load time. Stop graph replay before close()."""

import logging
import os
import weakref
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Literal

from .spec_ext import require
from .tier_planner import HardwareTopology, PlacementPlan, detect_hardware_topology
from .tiering import _choice

UVA_GATHER_ABI_VERSION = 1
CODEC_RAW16, CODEC_FP8_E8M0, CODEC_FP8_ROWSCALE = 0, 1, 2
OOB_ZERO_MASK, OOB_SENTINEL_MINUS1 = 0, 1
UVA_BACKEND_ENV = "PQX_UVA_BACKEND"
ENGRAM_UVA_POLICY_ENV = "PQX_ENGRAM_UVA_POLICY"
ENGRAM_UVA_MAX_BYTES_ENV = "PQX_ENGRAM_UVA_MAX_BYTES"
TRITON_FALLBACK = ("ext_unavailable", "abi_mismatch")
_TRITON_REASONS = (*TRITON_FALLBACK, "backend_disabled")
logger = logging.getLogger(__name__)
_FACTORIES = ("from_raw16", "from_fp8_e8m0", "from_fp8_rowscale")
_FORWARDS = ("uva_embed_gather_fwd", "uva_fp8_e8m0_gather_dequant_fwd", "uva_fp8_rowscale_gather_dequant_fwd")


def parse_uva_backend(raw):
    return _choice(UVA_BACKEND_ENV, ("auto", "native", "triton", "staged"), raw)


def parse_engram_uva_policy(raw):
    return _choice(ENGRAM_UVA_POLICY_ENV, ("disabled", "pinned_host_uva"), raw)


def resolve_backend(backend):
    return parse_uva_backend(os.environ.get(UVA_BACKEND_ENV) if backend is None else backend)


class _Incompatible(RuntimeError):
    pass


def _check_abi(ext):
    for name in ("UVA_GATHER_ABI_VERSION", "CODEC_RAW16", "CODEC_FP8_E8M0", "CODEC_FP8_ROWSCALE",
                 "OOB_ZERO_MASK", "OOB_SENTINEL_MINUS1"):
        value = getattr(ext, name, None)
        if type(value) is not int or value != globals()[name]:
            raise _Incompatible(f"pqx_ext.uva_gather ABI mismatch: expected {name}={globals()[name]}, got {value!r}")
    for name in ("uva_device_capabilities", "validate_discrete_uva_topology", "UvaRowTablePlan", *_FORWARDS):
        if not callable(getattr(ext, name, None)):
            raise _Incompatible(f"pqx_ext.uva_gather missing {name}")
    for name in _FACTORIES:
        if not callable(getattr(ext.UvaRowTablePlan, name, None)):
            raise _Incompatible(f"pqx_ext.uva_gather missing UvaRowTablePlan.{name}")
    return ext


def get_uva_gather_ext(*, required: bool = False):
    try:
        return _check_abi(import_module("pqx_ext.uva_gather"))
    except _Incompatible:
        if required:
            raise
    except Exception as exc:
        if required:
            raise RuntimeError(f"pqx_ext.uva_gather unavailable: {exc}") from exc
    return None


@dataclass(frozen=True)
class UvaCapability:
    available: bool
    eligible: bool
    reason: str
    is_hip: bool | None = None
    device_index: int | None = None
    device_name: str | None = None
    is_uma: bool | None = None
    integrated: int | None = None
    unified_addressing: int | None = None
    can_map_host_memory: int | None = None
    discrete_uva_eligible: bool | None = None
    abi_version: int | None = None


def _device(device):
    import torch

    if type(device) is int:
        return torch.device("cuda", device)
    dev = torch.device("cuda" if device is None else device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _capturing_device(dev):
    import torch

    if dev.type != "cuda":
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


def probe_uva_capability(device=None, *, ext=None, topology=None, backend=None) -> UvaCapability:
    if topology is not None and getattr(topology, "is_uma", None) is not False:
        return UvaCapability(False, False, "uma_prohibited", is_uma=getattr(topology, "is_uma", None))
    resolved = resolve_backend(backend)
    if resolved == "staged":
        return UvaCapability(False, False, "backend_disabled")
    try:
        dev = _device(device)
        if dev.type != "cuda" or dev.index is None or not 0 <= dev.index <= 127:
            return UvaCapability(False, False, "not_cuda_device")
    except Exception:
        return UvaCapability(False, False, "not_cuda_device")
    try:
        ext = get_uva_gather_ext(required=True) if ext is None else _check_abi(ext)
        if ext is None:
            raise ImportError("pqx_ext.uva_gather unavailable")
    except Exception as exc:
        reason = "abi_mismatch" if isinstance(exc, _Incompatible) else "ext_unavailable"
        logger.warning("UVA %s on %s: %s", reason, dev, exc)
        return UvaCapability(False, False, "backend_disabled" if resolved == "triton" else reason,
                             device_index=dev.index)
    failed = UvaCapability(True, False, "capability_probe_failed", device_index=dev.index,
                           abi_version=UVA_GATHER_ABI_VERSION)
    try:
        caps = ext.uva_device_capabilities(dev.index)
        flags = ("integrated", "unified_addressing", "can_map_host_memory", "discrete_uva_eligible")
        if (type(caps["is_hip"]) is not bool or type(caps["device_index"]) is not int
                or caps["device_index"] != dev.index or not isinstance(caps["device_name"], str)
                or any(type(caps[k]) not in (bool, int) or caps[k] not in (0, 1) for k in flags)):
            return replace(failed, reason="invalid_capabilities")
        cap = replace(failed, **{k: caps[k] for k in (*flags, "is_hip", "is_uma", "device_name")})
        if cap.is_uma is not False:
            return replace(cap, reason="uma_prohibited")
        if cap.integrated:
            return replace(cap, reason="integrated_gpu_prohibited")
        if not cap.can_map_host_memory:
            return replace(cap, reason="cannot_map_host_memory")
        if not cap.is_hip and not cap.unified_addressing:
            return replace(cap, reason="cuda_unified_addressing_required")
        if not cap.discrete_uva_eligible:
            return replace(cap, reason="discrete_uva_ineligible")
        verdict = ext.validate_discrete_uva_topology(caps)
        if verdict is not None and verdict is not True:
            return replace(cap, reason="topology_validation_failed")
        if resolved == "triton":
            return replace(cap, reason="backend_disabled")
        return replace(cap, eligible=True, reason="eligible")
    except (KeyError, TypeError):
        return replace(failed, reason="invalid_capabilities")
    except Exception as exc:
        logger.warning("UVA capability probe failed on %s: %s", dev, exc)
        return failed


def require_discrete_uva_capability(device=None, **kwargs) -> UvaCapability:
    cap = probe_uva_capability(device, **kwargs)
    if not cap.eligible:
        raise RuntimeError(f"native UVA unavailable: {cap.reason}")
    return cap


def _pinned(tensor, name):
    import torch

    require(isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.device.type == "cpu"
            and tensor.layout == torch.strided and not tensor.is_nested and tensor.is_contiguous()
            and not tensor.is_neg() and not tensor.is_conj() and tensor.is_pinned(),
            f"UVA {name} must be a contiguous pinned CPU tensor")


_UNFENCED = []


class _Binding:
    """Keep both planes until the native reader fence succeeds, including on a retry."""

    def __init__(self, plan, planes):
        self.plan = plan
        self.planes = tuple((t.detach(), t.untyped_storage()) for t in planes)

    def close(self, sync_device):
        plan = self.plan
        if plan is None:
            return
        plan.close(sync_device=sync_device)
        self.plan, self.planes = None, ()

    def finalize(self):
        try:
            self.close(True)
        except BaseException:
            _UNFENCED.append(self)  # No owner remains to retry a failed fence.


class NativeUvaTable:
    @classmethod
    def from_raw16(cls, weight, device, *, row_offset=0, run_canary=True, ext=None, topology=None, capturing_fn=None):
        return cls(CODEC_RAW16, weight, None, device, row_offset, run_canary, ext, topology, capturing_fn)

    @classmethod
    def from_fp8_e8m0(cls, weight, scale, device, *, row_offset=0, run_canary=True, ext=None, topology=None, capturing_fn=None):
        return cls(CODEC_FP8_E8M0, weight, scale, device, row_offset, run_canary, ext, topology, capturing_fn)

    @classmethod
    def from_fp8_rowscale(cls, weight, row_scale, device, *, row_offset=0, run_canary=True, ext=None, topology=None, capturing_fn=None):
        return cls(CODEC_FP8_ROWSCALE, weight, row_scale, device, row_offset, run_canary, ext, topology, capturing_fn)

    def __init__(self, codec, weight, scale, device, row_offset, run_canary, ext, topology, capturing_fn):
        import torch

        self.device = _device(device)
        self._capturing = capturing_fn or _capturing_device
        self._require_eager()
        ext = get_uva_gather_ext(required=True) if ext is None else ext
        require_discrete_uva_capability(self.device, ext=ext, topology=topology, backend="native")
        _pinned(weight, "weight")
        require(weight.ndim == 2 and min(weight.shape) > 0, "UVA weight needs shape [V,D] with V,D > 0")
        self.rows, self.dim = weight.shape
        require(type(row_offset) is int and 0 <= row_offset <= (1 << 63) - self.rows, "invalid UVA row_offset")
        if codec == CODEC_RAW16:
            require(weight.dtype in (torch.bfloat16, torch.float16, torch.int16), "UVA raw16 requires bfloat16, float16 or int16")
            planes, self.out_dtype = (weight,), weight.dtype
        else:
            require(weight.dtype in (torch.uint8, torch.float8_e4m3fn), "UVA FP8 requires uint8 or float8_e4m3fn")
            _pinned(scale, "scale")
            if codec == CODEC_FP8_E8M0:
                require(self.dim % 32 == 0 and scale.dtype == torch.uint8 and scale.shape == (self.rows, self.dim // 32),
                        "UVA E8M0 requires uint8 [V,D/32] and D % 32 == 0")
            else:
                require(scale.dtype == torch.float32 and scale.shape == (self.rows,), "UVA row scales must be float32 [V]")
            planes, self.out_dtype = (weight, scale), torch.bfloat16
        self._forward = getattr(ext, _FORWARDS[codec])
        bind = getattr(ext.UvaRowTablePlan, _FACTORIES[codec])
        plan = bind(*planes, self.device.index, row_offset=row_offset, run_canary=run_canary)
        self._binding = _Binding(plan, planes)
        self._finalizer = weakref.finalize(self, self._binding.finalize)
        logger.info("UVA backend=native reason=eligible device=%s codec=%s", self.device, codec)

    def _require_eager(self):
        if self._capturing(self.device):
            raise RuntimeError("Bind or close a UVA table outside graph capture")

    @property
    def closed(self):
        return self._binding.plan is None

    def close(self, *, sync_device=True):
        if not self.closed:
            self._require_eager()
            self._binding.close(sync_device)
            self._finalizer.detach()

    def gather_into(self, row_ids, out, *, oob_policy=OOB_ZERO_MASK, oob_count=None):
        import torch

        if self.closed:
            raise RuntimeError("UVA table is closed")
        require(row_ids.device == self.device and row_ids.dtype in (torch.int32, torch.int64),
                "UVA row_ids must be int32 or int64 on the bound device")
        require(out.device == self.device and out.shape == (*row_ids.shape, self.dim) and out.dtype == self.out_dtype,
                "invalid UVA out device, shape or dtype")
        return self._forward(row_ids, self._binding.plan, out, oob_policy=oob_policy, oob_count=oob_count)

    def gather(self, row_ids, *, oob_policy=OOB_ZERO_MASK, oob_count=None):
        import torch

        out = torch.empty((*row_ids.shape, self.dim), dtype=self.out_dtype, device=row_ids.device)
        return self.gather_into(row_ids, out, oob_policy=oob_policy, oob_count=oob_count)


def UvaFp8RowScaleTable(weight, row_scale, device, **kwargs):
    """Bind an FP8 embedding or PLE table with one FP32 scale per row."""
    return NativeUvaTable.from_fp8_rowscale(weight, row_scale, device, **kwargs)


@dataclass(frozen=True)
class EngramUvaPolicy:
    mode: Literal["disabled", "pinned_host_uva"] = "disabled"
    max_table_bytes: int | None = None
    min_host_free_bytes: int = 0

    def __post_init__(self):
        require(self.mode is not None, "missing Engram UVA policy")
        parse_engram_uva_policy(self.mode)
        for n in (self.min_host_free_bytes, 0 if self.max_table_bytes is None else self.max_table_bytes):
            require(type(n) is int and n >= 0, "Engram byte limits must be non-negative integers")

    @classmethod
    def from_env(cls):
        mode = parse_engram_uva_policy(os.environ.get(ENGRAM_UVA_POLICY_ENV))
        raw = os.environ.get(ENGRAM_UVA_MAX_BYTES_ENV) if mode != "disabled" else None
        if raw is not None:
            require(raw.isascii() and raw.isdecimal(), f"{ENGRAM_UVA_MAX_BYTES_ENV} must be a non-negative integer")
        return cls(mode, None if raw is None else int(raw), min_host_free_bytes=1 << 30)

    def refusal(self, table_bytes, host_free_bytes):
        if self.mode == "disabled":
            return "engram_uva_disabled_by_default_p2_1"
        if self.max_table_bytes is not None and table_bytes > self.max_table_bytes:
            return "engram_uva_max_bytes_exceeded"
        if host_free_bytes < table_bytes + self.min_host_free_bytes:
            return "insufficient_host_memory"
        return None


@dataclass(frozen=True)
class UvaTableActivation:
    table_name: str
    table_kind: str
    tier_id: str
    planned_gather_mode: str
    runtime_backend: Literal["resident_device", "native_uva", "triton_uva", "staged"]
    reason: str
    capability: UvaCapability | None = None


def _has_triton_mapper():
    try:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        import triton
        return callable(get_accelerator_view_from_cpu_tensor) and callable(triton.jit)
    except Exception:
        return False


def resolve_tier_plan_activations(plan: PlacementPlan, topology: HardwareTopology, *, device=None, ext=None,
                                  backend=None, engram_policy=None, triton_uva_available=None) -> dict[str, UvaTableActivation]:
    """Resolve one snapshot. Never substitute a mapper after a negative hardware probe."""
    backend = resolve_backend(backend)
    policy = engram_policy or EngramUvaPolicy.from_env()
    cap = None

    def activate(a):
        nonlocal cap, triton_uva_available

        def result(route, reason, probe=None):
            return UvaTableActivation(a.name, a.kind, a.tier_id, a.gather_mode, route, reason, probe)

        if a.tier_id == "device":
            return result("resident_device", "resident_device")
        if a.tier_id != "pinned_host":
            return result("staged", a.gather_mode)
        if getattr(topology, "is_uma", None) is not False:
            raise RuntimeError(f"{a.name}: uma_prohibited")
        engram = a.kind == "engram"
        if engram:
            reason = policy.refusal(a.table_bytes, topology.host_free_bytes)
            if reason:
                if policy.mode != "disabled" and backend == "native":
                    raise RuntimeError(f"{a.name}: {reason}")
                return result("staged", reason)
        if a.gather_mode != "uva_zero_copy":
            return result("staged", a.gather_mode)
        if backend == "staged":
            return result("staged", "backend_forced_staged")
        if cap is None:
            cap = probe_uva_capability(device, topology=topology, ext=ext, backend=backend)
        if cap.eligible:
            return result("native_uva", cap.reason, cap)
        if not engram and backend in ("auto", "triton") and cap.reason in _TRITON_REASONS:
            if triton_uva_available is None:
                triton_uva_available = _has_triton_mapper()
            if triton_uva_available:
                return result("triton_uva", cap.reason, cap)
        if backend in ("native", "triton"):
            reason = "triton_unavailable" if cap.reason == "backend_disabled" else cap.reason
            raise RuntimeError(f"{a.name}: {UVA_BACKEND_ENV}={backend} unavailable: {reason}")
        return result("staged", cap.reason, cap)

    return {a.name: activate(a) for a in plan.assignments}


def detect_uva_hardware_topology(*, device=None, ext=None, backend=None, triton_uva_available=None, **kwargs) -> HardwareTopology:
    h = detect_hardware_topology(device=device, **kwargs)
    resolved = resolve_backend(backend)
    cap = probe_uva_capability(device, topology=h, ext=ext, backend=resolved)
    uma = h.is_uma
    if cap.integrated == 1 or cap.is_uma is True:
        uma = True
    elif cap.reason == "uma_prohibited":
        uma = True if h.is_uma is True else None
    triton_ok = (uma is False and resolved in ("auto", "triton") and cap.reason in _TRITON_REASONS
                 and (triton_uva_available if triton_uva_available is not None else _has_triton_mapper()))
    return replace(h, uva_supported=h.uva_supported and uma is False and (cap.eligible or triton_ok), is_uma=uma)
