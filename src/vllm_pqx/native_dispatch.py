"""Hardware capability discovery, optional pqx_ext.native_fp hooks, and native 4/8-bit dispatch."""

from __future__ import annotations

import contextlib
import inspect
import math
import weakref
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .delegate import DelegateKey, declared_activation_bits, fwht_128
from .runtime_contract import (
    DECODE_M_THRESHOLD,
    HW_FP4_M_THRESHOLD,
    HW_FP8_M_THRESHOLD,
    NATIVE_FP_ABI_VERSION,
    SILICON_PROFILES,
)
from .spec_ext import (
    DEFAULT_NATIVE_ROTATION,
    NATIVE_FORMATS,
    PAD_TO,
    require,
    validate_native_layout,
)


@dataclass(frozen=True)
class HardwareProfile:
    arch: str
    backend: str
    is_uma: bool
    has_hw_fp4: bool
    has_hw_fp8: bool
    has_native_fp: bool
    has_hw_mxfp4: bool = False
    decode_m_threshold: int = DECODE_M_THRESHOLD
    hw_fp8_m_threshold: int = HW_FP8_M_THRESHOLD
    hw_fp4_m_threshold: int = HW_FP4_M_THRESHOLD


@dataclass(frozen=True)
class NativeDispatchPlan:
    decode_backend: str  # "gemv" | "stock_vllm"
    prefill_backend: str  # "hw_fp4" | "hw_fp8" | "dequant_blas" | "stock_vllm"
    fallback_prefill_backend: str  # "dequant_blas" | "stock_vllm"
    decode_m_threshold: int
    hw_m_threshold: int
    route_kind: str  # "native"


_NATIVE_FP_OVERRIDE: Any = None
_PROFILE_OVERRIDE: HardwareProfile | None = None
_SENTINEL = object()


@contextlib.contextmanager
def native_fp_override(mod):
    """Temporarily override the optional pqx_ext.native_fp hook (for deterministic tests)."""
    global _NATIVE_FP_OVERRIDE
    prev = _NATIVE_FP_OVERRIDE
    _NATIVE_FP_OVERRIDE = _SENTINEL if mod is None else mod
    try:
        yield
    finally:
        _NATIVE_FP_OVERRIDE = prev


@contextlib.contextmanager
def hardware_profile_override(profile: HardwareProfile | None):
    """Temporarily override detected HardwareProfile (for deterministic multi-arch tests)."""
    global _PROFILE_OVERRIDE
    prev = _PROFILE_OVERRIDE
    _PROFILE_OVERRIDE = profile
    try:
        yield
    finally:
        _PROFILE_OVERRIDE = prev


def _validate_native_fp_module(mod) -> Any | None:
    if mod is None:
        return None
    if getattr(mod, "NATIVE_FP_ABI_VERSION", None) != NATIVE_FP_ABI_VERSION:
        return None
    if not callable(getattr(mod, "native_fp_linear", None)):
        return None
    return mod


def get_native_fp(device: torch.device | int | None = None):
    """Return the optional pqx_ext.native_fp (or pqx_metal.native_fp) module if installed and ABI v1."""
    if _NATIVE_FP_OVERRIDE is _SENTINEL:
        return None
    if _NATIVE_FP_OVERRIDE is not None:
        return _validate_native_fp_module(_NATIVE_FP_OVERRIDE)
    dev_type = device.type if isinstance(device, torch.device) else None
    if dev_type == "mps":
        try:
            import pqx_metal.native_fp as metal_mod
            return _validate_native_fp_module(metal_mod)
        except Exception:
            return None
    try:
        import pqx_ext.native_fp as mod
        return _validate_native_fp_module(mod)
    except Exception:
        return None


def profile_for_arch(arch: str, *, has_native_fp: bool = False) -> HardwareProfile:
    """Build a HardwareProfile from a canonical architecture key."""
    require(arch in SILICON_PROFILES, f"unknown silicon profile {arch!r}")
    entry = SILICON_PROFILES[arch]
    return HardwareProfile(
        arch=entry["arch"],
        backend=entry["backend"],
        is_uma=bool(entry["is_uma"]),
        has_hw_fp4=bool(entry["has_hw_fp4"]),
        has_hw_mxfp4=bool(entry["has_hw_mxfp4"]),
        has_hw_fp8=bool(entry["has_hw_fp8"]),
        has_native_fp=bool(has_native_fp),
        decode_m_threshold=int(entry["decode_m_threshold"]),
        hw_fp8_m_threshold=int(entry["hw_fp8_m_threshold"]),
        hw_fp4_m_threshold=int(entry["hw_fp4_m_threshold"]),
    )


def _normalize_cuda_arch(major: int, minor: int) -> str:
    if (major, minor) == (12, 1):
        return "sm_121a"
    return f"sm_{major}{minor}"


def detect_hardware_profile(
    device: torch.device | int | None = None,
    *,
    native_fp_mod: Any = None,
) -> HardwareProfile:
    """Dynamically detect active silicon capabilities (zero hardcoded hostnames)."""
    if _PROFILE_OVERRIDE is not None:
        return _PROFILE_OVERRIDE

    dev: torch.device
    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, int) and device >= 0 and torch.cuda.is_available():
        dev = torch.device("cuda", device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    # Resolve the active device BEFORE selecting the extension so implicit MPS loads pqx_metal.native_fp.
    mod = _validate_native_fp_module(native_fp_mod) if native_fp_mod is not None else get_native_fp(dev)
    has_native_fp = mod is not None

    arch = "cpu"
    backend = "cpu"
    is_uma = False
    has_hw_fp4 = False
    has_hw_mxfp4 = False
    has_hw_fp8 = False
    decode_m = DECODE_M_THRESHOLD
    fp8_m = HW_FP8_M_THRESHOLD
    fp4_m = HW_FP4_M_THRESHOLD

    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        is_hip = bool(getattr(torch.version, "hip", None))
        prop_integrated = getattr(props, "is_integrated", None)
        is_uma = bool(prop_integrated) if prop_integrated is not None else False
        if is_hip:
            backend = "rocm"
            raw_arch = str(getattr(props, "gcnArchName", "") or "")
            arch = raw_arch.split(":", 1)[0] or f"gfx_{props.major}{props.minor}"
            has_hw_fp4 = False
            has_hw_mxfp4 = False
            # RDNA 4 (gfx12xx) and CDNA3+ (gfx94x/gfx95x) provide hardware FP8 tensor/WMMA ops.
            has_hw_fp8 = arch.startswith(("gfx12", "gfx94", "gfx95"))
            if arch in SILICON_PROFILES and SILICON_PROFILES[arch]["is_uma"]:
                is_uma = True
        else:
            backend = "cuda"
            major, minor = int(props.major), int(props.minor)
            arch = _normalize_cuda_arch(major, minor)
            has_hw_fp4 = major >= 10
            # GB10 (sm_121a) cuBLASLt supports NVFP4 (VEC16_UE4M3) but not MXFP4 (VEC32_UE8M0).
            has_hw_mxfp4 = (
                bool(SILICON_PROFILES[arch]["has_hw_mxfp4"])
                if arch in SILICON_PROFILES
                else (major >= 10 and (major, minor) != (12, 1))
            )
            has_hw_fp8 = major >= 9 or (major == 8 and minor >= 9)
            # Authoritative UMA topology (e.g., GB10 sm_121a): never misclassify as discrete
            # when PyTorch DeviceProperties omits is_integrated.
            if arch in SILICON_PROFILES and SILICON_PROFILES[arch]["is_uma"]:
                is_uma = True
    elif dev.type == "mps":
        arch = "apple_metal"
        backend = "metal"
        is_uma = True
        has_hw_fp4 = False
        has_hw_mxfp4 = False
        has_hw_fp8 = False

    if mod is not None and callable(getattr(mod, "native_fp_capabilities", None)):
        try:
            dev_idx = dev.index if (dev.type == "cuda" and dev.index is not None) else -1
            caps = mod.native_fp_capabilities(dev_idx)
            if isinstance(caps, dict):
                if "has_hw_fp4" in caps:
                    has_hw_fp4 = bool(caps["has_hw_fp4"])
                if "has_hw_mxfp4" in caps:
                    has_hw_mxfp4 = bool(caps["has_hw_mxfp4"])
                elif "has_hw_fp4" in caps and not has_hw_fp4:
                    has_hw_mxfp4 = False
                if "has_hw_fp8" in caps:
                    has_hw_fp8 = bool(caps["has_hw_fp8"])
                if "is_uma" in caps:
                    # Never downgrade authoritative UMA silicon (e.g. sm_121a / gfx1151 / mps) to discrete.
                    is_uma = bool(caps["is_uma"]) or (arch in SILICON_PROFILES and bool(SILICON_PROFILES[arch]["is_uma"]))
                if "decode_m_threshold" in caps:
                    decode_m = int(caps["decode_m_threshold"])
                if "hw_fp8_m_threshold" in caps:
                    fp8_m = int(caps["hw_fp8_m_threshold"])
                if "hw_fp4_m_threshold" in caps:
                    fp4_m = int(caps["hw_fp4_m_threshold"])
        except Exception:
            pass

    return HardwareProfile(
        arch=arch,
        backend=backend,
        is_uma=is_uma,
        has_hw_fp4=has_hw_fp4,
        has_hw_mxfp4=has_hw_mxfp4,
        has_hw_fp8=has_hw_fp8,
        has_native_fp=has_native_fp,
        decode_m_threshold=decode_m,
        hw_fp8_m_threshold=fp8_m,
        hw_fp4_m_threshold=fp4_m,
    )


def hw_supports_format(profile: HardwareProfile, key: DelegateKey) -> bool:
    """True when the silicon has native hardware tensor-core support for key's wire format."""
    fmt = key.quant_format
    if fmt == "mxfp8_e5m2":
        raise NotImplementedError("vLLM CompressedTensorsW8A8Mxfp8 requires float8_e4m3fn for MXFP8")
    if fmt == "nvfp4":
        return profile.has_hw_fp4
    if fmt == "mxfp4":
        return profile.has_hw_mxfp4
    if fmt == "mxfp8_e4m3":
        # Hardware UE8M0 microscaling FP8 requires Blackwell-class UE8M0 MX tensor cores.
        return profile.has_hw_mxfp4
    if fmt == "fp8_e4m3":
        return profile.has_hw_fp8
    raise ValueError(f"unsupported native quant_format {fmt!r}")


def plan_native_dispatch(
    key: DelegateKey,
    profile: HardwareProfile,
    *,
    stock_supported: bool = False,
    activation_bits: int | None = None,
) -> NativeDispatchPlan:
    """Resolve hardware-maximal decode/prefill dispatch, failing closed if unsupported.

    ``activation_bits`` is the declared activation precision of the leaf: a hardware route below it is not eligible.

    Never silently falls back to an unquantized FP64 reference path.
    """
    validate_native_layout(
        key.quant_format,
        key.scale_strategy,
        key.group_size,
        key.block_structure,
        key.weight_scale_name,
        key.has_input_global_scale,
    )
    hw_ok = hw_supports_format(profile, key)
    if profile.has_native_fp:
        fmt = key.quant_format
        # WS-16 native_fp hw_fp8_gemm_into supports fp8_e4m3_channel only;
        # block-128 FP8 and MXFP8 route prefill to dequant_blas (W8A16).
        floor = activation_bits or 0
        if fmt in ("nvfp4", "mxfp4") and hw_ok and floor <= 4:
            prefill = "hw_fp4"
            hw_m = profile.hw_fp4_m_threshold
        elif fmt == "fp8_e4m3" and key.scale_strategy == "channel" and hw_ok and floor <= 8:
            prefill = "hw_fp8"
            hw_m = profile.hw_fp8_m_threshold
        else:
            prefill = "dequant_blas"
            hw_m = 0
        return NativeDispatchPlan(
            decode_backend="gemv",
            prefill_backend=prefill,
            fallback_prefill_backend="dequant_blas",
            decode_m_threshold=profile.decode_m_threshold,
            hw_m_threshold=hw_m,
            route_kind="native",
        )
    if stock_supported and hw_ok:
        return NativeDispatchPlan(
            decode_backend="stock_vllm",
            prefill_backend="stock_vllm",
            fallback_prefill_backend="stock_vllm",
            decode_m_threshold=profile.decode_m_threshold,
            hw_m_threshold=0,
            route_kind="native",
        )
    raise NotImplementedError(
        f"native format {key.quant_format} ({key.scale_strategy}) cannot be served on {profile.arch}: "
        f"silicon lacks hardware support (has_hw_fp4={profile.has_hw_fp4}, "
        f"has_hw_mxfp4={profile.has_hw_mxfp4}, has_hw_fp8={profile.has_hw_fp8}) "
        f"and pqx_ext.native_fp (ABI v{NATIVE_FP_ABI_VERSION}) is unavailable"
    )


def native_leaf_kinds(spec) -> dict[str, str]:
    """Return checkpoint-mapped parameter kinds -> normalized kind names for a native LeafSpec."""
    require(spec.quant_format in NATIVE_FORMATS and spec.plan is not None,
            f"{spec.name} expected validated native leaf")
    weight_kind = "weight_packed" if spec.quant_format in ("nvfp4", "mxfp4") else "weight"
    scale_kind = spec.plan.weight_scale_name
    kinds = {weight_kind: weight_kind, scale_kind: scale_kind}
    if spec.quant_format == "nvfp4":
        kinds["weight_global_scale"] = "weight_global_scale"
    if spec.plan.has_input_global_scale:
        kinds["input_global_scale"] = "input_global_scale"
    if spec.plan.is_rotated:
        sides = spec.rotation["sides"]
        if sides in ("in_only", "in_out"):
            kinds["suh"] = "suh"
        if sides in ("out_only", "in_out"):
            kinds["svh"] = "svh"
    return kinds


def native_placeholder_dtype(kind: str, params_dtype: torch.dtype) -> torch.dtype:
    if kind == "weight_packed":
        return torch.uint8
    if kind in ("weight_scale", "weight_scale_inv", "weight_global_scale", "input_global_scale"):
        return torch.float32
    if kind in ("suh", "svh"):
        return params_dtype
    return params_dtype


def check_native_partition(spec, dim: int, segments, full_widths, total: int, prefix: str) -> None:
    """Validate TP alignment constraints for a native leaf across all partition segments."""
    fmt = spec.quant_format
    plan = spec.plan
    if dim == 0:
        if fmt == "nvfp4":
            for first, width in segments:
                require(first % 16 == 0 and width % 16 == 0,
                        f"{prefix} {spec.name} row TP split needs 16-col alignment for nvfp4")
        elif fmt in ("mxfp4", "mxfp8_e4m3"):
            for first, width in segments:
                require(first % 32 == 0 and width % 32 == 0,
                        f"{prefix} {spec.name} row TP split needs 32-col alignment for {fmt}")
        elif plan.weight_scale_name == "weight_scale_inv":
            for (first, width), full_width in zip(segments, full_widths):
                if full_width > width:
                    require(first % PAD_TO == 0 and (width % PAD_TO == 0 or first + width == total),
                            f"{prefix} {spec.name} row TP split needs {PAD_TO}-col alignment for block FP8")
        if plan.is_rotated and spec.rotation["sides"] in ("in_only", "in_out"):
            for first, width in segments:
                require(first % PAD_TO == 0 and width % PAD_TO == 0,
                        f"{prefix} {spec.name} rotated row TP split needs {PAD_TO}-col alignment")
    else:
        if plan.weight_scale_name == "weight_scale_inv":
            for (first, width), full_width in zip(segments, full_widths):
                if full_width > width:
                    require(first % PAD_TO == 0 and (width % PAD_TO == 0 or first + width == total),
                            f"{prefix} {spec.name} column TP split needs {PAD_TO}-row alignment for block FP8")
        if plan.is_rotated and spec.rotation["sides"] in ("out_only", "in_out"):
            for first, width in segments:
                require(first % PAD_TO == 0 and width % PAD_TO == 0,
                        f"{prefix} {spec.name} rotated column TP split needs {PAD_TO}-row alignment")


def _slice_along(tensor: torch.Tensor, dim: int, ranges) -> torch.Tensor:
    if len(ranges) == 1:
        start, end = ranges[0]
        return tensor[start:end] if dim == 0 else tensor[:, start:end]
    parts = [tensor[s:e] if dim == 0 else tensor[:, s:e] for s, e in ranges]
    return torch.cat(parts, dim=dim)


def load_native_shard(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    spec,
    kind: str,
    dim: int,
    ranges,
    *,
    discard: bool = False,
) -> torch.Tensor | None:
    """Validate and TP-slice one native leaf tensor onto param.device."""
    fmt = spec.quant_format
    plan = spec.plan
    d_full, n_full = plan.in_features, plan.out_features
    require(not loaded_weight.is_neg() and not loaded_weight.is_conj(),
            f"{spec.name}.{kind} invalid negated/conjugated view")

    if kind == "weight_packed":
        require(fmt in ("nvfp4", "mxfp4") and loaded_weight.dtype == torch.uint8
                and tuple(loaded_weight.shape) == (n_full, d_full // 2),
                f"{spec.name}.{kind} invalid packed weight storage")
        if discard:
            return None
        if dim == 1:
            t = _slice_along(loaded_weight, 0, ranges)
        else:
            t = _slice_along(loaded_weight, 1, tuple((s // 2, e // 2) for s, e in ranges))
        return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)

    if kind == "weight":
        expected_dtype = torch.float8_e5m2 if fmt == "mxfp8_e5m2" else torch.float8_e4m3fn
        require(fmt in ("fp8_e4m3", "mxfp8_e4m3", "mxfp8_e5m2") and loaded_weight.dtype == expected_dtype
                and tuple(loaded_weight.shape) == (n_full, d_full),
                f"{spec.name}.{kind} invalid FP8 weight storage")
        require(bool(torch.isfinite(loaded_weight.float()).all().item()),
                f"{spec.name}.{kind} non-finite FP8 weight values")
        if discard:
            return None
        t = _slice_along(loaded_weight, 0 if dim == 1 else 1, ranges)
        return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)

    if kind == "weight_scale":
        if fmt == "fp8_e4m3":
            require(loaded_weight.dtype == torch.float32
                    and tuple(loaded_weight.shape) in ((n_full,), (n_full, 1)),
                    f"{spec.name}.{kind} invalid FP8 channel scale storage")
            require(bool(torch.isfinite(loaded_weight).all().item()),
                    f"{spec.name}.{kind} non-finite FP8 channel scale")
            if discard:
                return None
            t = _slice_along(loaded_weight, 0, ranges) if dim == 1 else loaded_weight
            return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)
        if fmt == "nvfp4":
            require(loaded_weight.dtype == torch.float8_e4m3fn
                    and tuple(loaded_weight.shape) == (n_full, d_full // 16),
                    f"{spec.name}.{kind} invalid NVFP4 scale storage")
            require(bool(torch.isfinite(loaded_weight.float()).all().item()),
                    f"{spec.name}.{kind} non-finite NVFP4 group scale")
            if discard:
                return None
            if dim == 1:
                t = _slice_along(loaded_weight, 0, ranges)
            else:
                t = _slice_along(loaded_weight, 1, tuple((s // 16, e // 16) for s, e in ranges))
            return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)
        if fmt in ("mxfp4", "mxfp8_e4m3", "mxfp8_e5m2"):
            require(loaded_weight.dtype == torch.uint8
                    and tuple(loaded_weight.shape) == (n_full, d_full // 32),
                    f"{spec.name}.{kind} invalid MX scale storage")
            require(bool((loaded_weight != 0xFF).all().item()),
                    f"{spec.name}.{kind} invalid E8M0 scale byte 0xFF")
            if discard:
                return None
            if dim == 1:
                t = _slice_along(loaded_weight, 0, ranges)
            else:
                t = _slice_along(loaded_weight, 1, tuple((s // 32, e // 32) for s, e in ranges))
            return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)
        raise ValueError(f"{spec.name} unexpected weight_scale for {fmt}")

    if kind == "weight_scale_inv":
        expected_shape = (math.ceil(n_full / PAD_TO), math.ceil(d_full / PAD_TO))
        require(fmt == "fp8_e4m3" and loaded_weight.dtype == torch.float32
                and tuple(loaded_weight.shape) == expected_shape,
                f"{spec.name}.{kind} invalid FP8 block scale storage")
        require(bool(torch.isfinite(loaded_weight).all().item()),
                f"{spec.name}.{kind} non-finite FP8 block scale")
        if discard:
            return None
        blk_ranges = tuple((s // PAD_TO, math.ceil(e / PAD_TO)) for s, e in ranges)
        t = _slice_along(loaded_weight, 0 if dim == 1 else 1, blk_ranges)
        return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)

    if kind in ("weight_global_scale", "input_global_scale"):
        require(fmt == "nvfp4" and loaded_weight.dtype == torch.float32
                and tuple(loaded_weight.shape) == (1,),
                f"{spec.name}.{kind} invalid NVFP4 global scale storage")
        val = float(loaded_weight.item())
        require(math.isfinite(val) and val > 0.0, f"{spec.name}.{kind} must be finite and > 0")
        if discard:
            return None
        return loaded_weight.to(device=param.device, copy=True, memory_format=torch.contiguous_format)

    if kind in ("suh", "svh"):
        expected_dtype = torch.bfloat16 if spec.rotation["scale_dtype"] == "bf16" else torch.half
        full_len = d_full if kind == "suh" else n_full
        require(loaded_weight.dtype == expected_dtype and tuple(loaded_weight.shape) == (full_len,),
                f"{spec.name}.{kind} invalid rotation scale storage")
        require(bool(torch.isfinite(loaded_weight).all().item()), f"{spec.name}.{kind} non-finite rotation scale")
        if discard:
            return None
        sliced = (dim == 0 and kind == "suh") or (dim == 1 and kind == "svh")
        t = _slice_along(loaded_weight, 0, ranges) if sliced else loaded_weight
        return t.to(device=param.device, copy=True, memory_format=torch.contiguous_format)

    raise ValueError(f"{spec.name} unknown native shard kind {kind!r}")


_DELEGATED_SUBLAYER_TYPES: weakref.WeakKeyDictionary[type, type] = weakref.WeakKeyDictionary()


def _shapes_channel_equiv(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """True when two shapes are 1D/column-vector equivalents: (N,) <-> (N, 1)."""
    return (
        len(a) in (1, 2)
        and len(b) in (1, 2)
        and a[0] == b[0]
        and (len(a) == 1 or a[1] == 1)
        and (len(b) == 1 or b[1] == 1)
    )


def _delegated_sublayer_type(base_cls: type) -> type:
    cached = _DELEGATED_SUBLAYER_TYPES.get(base_cls)
    if cached is not None:
        return cached

    class Linear(base_cls):
        def __init__(self, input_size: int, output_size: int, params_dtype: torch.dtype):
            nn.Module.__init__(self)
            self.tp_size = 1
            self.tp_rank = 0
            self.input_size = input_size
            self.output_size = output_size
            self.input_size_per_partition = input_size
            self.output_size_per_partition = output_size
            self.output_partition_sizes = [output_size]
            self.logical_widths = [output_size]
            self.params_dtype = params_dtype
            self.orig_dtype = params_dtype
            self.skip_bias_add = True
            self.has_bias = False
            self.quant_config = None
            self.gather_output = False
            self.return_bias = False
            self.reduce_results = False

        def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
            if param.dtype != loaded_weight.dtype:
                raise RuntimeError(
                    f"delegated weight_loader dtype mismatch: param={param.dtype} vs loaded={loaded_weight.dtype}"
                )
            p_shape, l_shape = tuple(param.shape), tuple(loaded_weight.shape)
            if p_shape == l_shape:
                param.data.copy_(loaded_weight)
                return
            if _shapes_channel_equiv(p_shape, l_shape):
                param.data.copy_(loaded_weight.reshape(p_shape))
                return
            raise RuntimeError(
                f"delegated weight_loader shape mismatch: param={p_shape} vs loaded={l_shape}"
            )

    Linear.__qualname__ = "Linear"
    _DELEGATED_SUBLAYER_TYPES[base_cls] = Linear
    return Linear


@contextlib.contextmanager
def _default_torch_dtype(dtype: torch.dtype):
    """Temporarily set torch default dtype to match model params_dtype during stock vLLM scheme init.

    Stock vLLM schemes (e.g., CompressedTensorsW8A8Fp8.__init__) capture `self.out_dtype =
    torch.get_default_dtype()`, assuming they run inside vLLM's model-init default-dtype guard.
    Because PqxLinearMethod binds delegated slices lazily inside process_weights_after_loading(),
    restoring params_dtype as default dtype during get_quant_method/create_weights prevents
    float32 out_dtype leaks (which hipBLASLt rowwise _scaled_mm rejects on ROCm).
    """
    prev = torch.get_default_dtype()
    if prev == dtype or not dtype.is_floating_point:
        yield
        return
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _make_delegated_sublayer(input_size: int, output_size: int, params_dtype: torch.dtype):
    """Build a stock-vLLM-compatible Linear(ColumnParallelLinear) sublayer for native target matching."""
    from vllm.model_executor.layers import linear as vllm_linear

    base_cls = getattr(vllm_linear, "ColumnParallelLinear", None) or vllm_linear.LinearBase
    cls = _delegated_sublayer_type(base_cls)
    return cls(input_size, output_size, params_dtype)


def _create_weights_accepts_weight_loader(create_weights_fn) -> bool:
    try:
        params = inspect.signature(create_weights_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "weight_loader" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    )


def _build_stock_w8a8_fp8_channel_config(native_registry):
    """Build stock vLLM dynamic per-token W8A8 FP8 config for ROCm/backends lacking W8A16 FP8 Marlin."""
    from .delegate import _stock_config

    args = {
        "format": "float-quantized",
        "config_groups": {
            "native": {
                "targets": ["Linear", "ParallelLMHead"],
                "weights": {
                    "type": "float",
                    "num_bits": 8,
                    "dynamic": False,
                    "symmetric": True,
                    "strategy": "channel",
                },
                "input_activations": {
                    "type": "float",
                    "num_bits": 8,
                    "dynamic": True,
                    "symmetric": True,
                    "strategy": "token",
                },
            },
        },
    }
    factory = getattr(native_registry, "_factory", _stock_config)
    cfg = factory("CompressedTensorsConfig", args)
    for mapper in getattr(native_registry, "_mappers", ()):
        cfg.apply_vllm_mapper(mapper)
    return cfg


def _load_into_sublayer(sub_layer: nn.Module, tensors: dict[str, torch.Tensor], device: torch.device, prefix: str) -> None:
    """Transfer every required native tensor into a stock-delegated sublayer, failing closed on missing targets."""
    for name, value in tensors.items():
        if not hasattr(sub_layer, name):
            raise RuntimeError(
                f"{prefix}: delegated stock sublayer is missing required destination parameter/buffer {name!r}"
            )
        param = getattr(sub_layer, name)
        if not isinstance(param, torch.Tensor):
            raise RuntimeError(f"{prefix}: delegated destination {name!r} is not a Tensor ({type(param).__name__})")
        if param.device != device:
            raise RuntimeError(f"{prefix}: delegated destination {name!r} on {param.device}, expected {device}")
        p_shape, v_shape = tuple(param.shape), tuple(value.shape)
        value_to_load = value.reshape(p_shape) if (
            param.dtype == value.dtype and p_shape != v_shape and _shapes_channel_equiv(p_shape, v_shape)
        ) else value
        loader = getattr(param, "weight_loader", None)
        if callable(loader):
            loader(param, value_to_load)
        else:
            if tuple(param.shape) != tuple(value_to_load.shape) or param.dtype != value_to_load.dtype:
                raise RuntimeError(
                    f"{prefix}: delegated destination {name!r} contract mismatch "
                    f"param=({tuple(param.shape)}, {param.dtype}) vs value=({tuple(value_to_load.shape)}, {value_to_load.dtype})"
                )
            param.data.copy_(value_to_load)


def _format_for_native_fp(key: DelegateKey) -> tuple[str, str | None]:
    if key.quant_format == "fp8_e4m3":
        if key.weight_scale_name == "weight_scale_inv":
            return "fp8_e4m3_block", "block"
        return "fp8_e4m3_channel", "channel"
    return key.quant_format, None


class NativeSliceRunner:
    """Executes one local (K, N) native 4-bit/8-bit projection with hardware-maximal dispatch."""

    def __init__(
        self,
        key: DelegateKey,
        plan: NativeDispatchPlan,
        local_k: int,
        local_n: int,
        *,
        native_fp_mod=None,
        weight: torch.Tensor | None = None,
        weight_scale: torch.Tensor | None = None,
        weight_global_scale: torch.Tensor | None = None,
        input_global_scale: torch.Tensor | None = None,
        stock_layer: nn.Module | None = None,
        stock_method: Any = None,
        suh: torch.Tensor | None = None,
        svh: torch.Tensor | None = None,
    ):
        self.key = key
        self.plan = plan
        self.local_k = local_k
        self.local_n = local_n
        self.native_fp_mod = native_fp_mod
        self.weight = weight
        self.weight_scale = weight_scale
        self.weight_global_scale = weight_global_scale
        self.input_global_scale = input_global_scale
        self.stock_layer = stock_layer
        self.stock_method = stock_method
        self.suh = suh
        self.svh = svh
        self._fmt, self._scale_strategy = _format_for_native_fp(key)
        self.route_kind = plan.route_kind
        self.last_backend: str | None = None

    def select_backend(self, m: int) -> str:
        if self.plan.decode_backend == "stock_vllm":
            return "stock_vllm"
        if m <= self.plan.decode_m_threshold:
            return self.plan.decode_backend
        prefill = self.plan.prefill_backend
        if prefill == "hw_fp4":
            if m >= self.plan.hw_m_threshold and self.local_k % 32 == 0 and self.local_n % 16 == 0:
                return "hw_fp4"
            return self.plan.fallback_prefill_backend
        if prefill == "hw_fp8":
            if m >= self.plan.hw_m_threshold and self.local_k % 16 == 0 and self.local_n % 16 == 0:
                return "hw_fp8"
            return self.plan.fallback_prefill_backend
        return prefill

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if self.suh is not None:
            x = fwht_128(x.float() * self.suh.float()).to(orig_dtype)
        m = x.shape[0]
        backend = self.select_backend(m)
        self.last_backend = backend
        if backend == "stock_vllm":
            y = self.stock_method.apply(self.stock_layer, x, bias=None)
        else:
            # For HW tensor-core routes, pass backend="auto" so WS-16 applies its exact
            # hardware/capture eligibility checks with accelerated dequant_blas fallback
            # instead of raising on forced backend refusal (e.g., NVFP4 during CUDA graph capture).
            call_backend = "auto" if backend in ("hw_fp4", "hw_fp8") else backend
            y = self.native_fp_mod.native_fp_linear(
                x,
                self.weight,
                self.weight_scale,
                self._fmt,
                weight_global_scale=self.weight_global_scale,
                input_global_scale=self.input_global_scale,
                scale_strategy=self._scale_strategy,
                backend=call_backend,
                validate_scales=False,
            )
        if self.svh is not None:
            y = (fwht_128(y.float()) * self.svh.float()).to(orig_dtype)
        return y if y.dtype == orig_dtype else y.to(orig_dtype)


def build_native_slice_runner(
    spec,
    layer: nn.Module,
    slot_index: int | str,
    device: torch.device,
    local_k: int,
    local_n: int,
    params_dtype: torch.dtype,
    *,
    profile: HardwareProfile,
    native_registry=None,
    native_fp_mod=None,
    prefix: str = "",
    tensors: dict[str, torch.Tensor] | None = None,
    buffer_prefix: str = "_pqx",
) -> NativeSliceRunner:
    """Bind one loaded native slice to pqx_ext.native_fp or stock vLLM delegation, failing closed otherwise."""
    key = spec.delegate_key
    mod = _validate_native_fp_module(native_fp_mod) if native_fp_mod is not None else get_native_fp(device)
    eff_profile = profile if (mod is not None) == profile.has_native_fp else HardwareProfile(
        arch=profile.arch,
        backend=profile.backend,
        is_uma=profile.is_uma,
        has_hw_fp4=profile.has_hw_fp4,
        has_hw_mxfp4=profile.has_hw_mxfp4,
        has_hw_fp8=profile.has_hw_fp8,
        has_native_fp=mod is not None,
        decode_m_threshold=profile.decode_m_threshold,
        hw_fp8_m_threshold=profile.hw_fp8_m_threshold,
        hw_fp4_m_threshold=profile.hw_fp4_m_threshold,
    )
    activation_bits = declared_activation_bits(spec, native_registry.tokens if native_registry is not None else ())
    plan = plan_native_dispatch(key, eff_profile, stock_supported=native_registry is not None,
                                activation_bits=activation_bits)

    def fetch(kind: str) -> torch.Tensor | None:
        if tensors is not None:
            return tensors.get(kind)
        return getattr(layer, f"{buffer_prefix}_{kind}_{slot_index}", None)

    weight_kind = "weight_packed" if spec.quant_format in ("nvfp4", "mxfp4") else "weight"
    scale_kind = spec.plan.weight_scale_name
    weight = fetch(weight_kind)
    scale = fetch(scale_kind)
    gscale = fetch("weight_global_scale")
    iscale = fetch("input_global_scale")
    suh = fetch("suh")
    svh = fetch("svh")
    require(weight is not None and scale is not None, f"{prefix} missing native weight or scale")
    require(weight.device == device and scale.device == device, f"{prefix} native tensors must reside on {device}")
    if spec.quant_format == "nvfp4":
        require(gscale is not None and gscale.device == device, f"{prefix} missing nvfp4 weight_global_scale")
    if spec.plan.has_input_global_scale:
        require(iscale is not None and iscale.device == device, f"{prefix} missing nvfp4 input_global_scale")
    if suh is not None:
        require(suh.device == device, f"{prefix} suh must reside on {device}")
    if svh is not None:
        require(svh.device == device, f"{prefix} svh must reside on {device}")

    if plan.decode_backend == "stock_vllm":
        with _default_torch_dtype(params_dtype):
            sub_layer = _make_delegated_sublayer(local_k, local_n, params_dtype)
            stock_method = native_registry.get_quant_method(key, sub_layer, prefix or spec.name, rotation=None,
                                                            leaf_activation_bits=activation_bits)
            cw_kwargs = (
                {"weight_loader": sub_layer.weight_loader}
                if _create_weights_accepts_weight_loader(stock_method.create_weights)
                else {}
            )
            try:
                with torch.device(device):
                    stock_method.create_weights(
                        sub_layer, local_k, [local_n], local_k, local_n, params_dtype, **cw_kwargs
                    )
            except ValueError:
                # ROCm gfx1201 stock vLLM has no W8A16 FP8 Marlin kernel; retry with dynamic per-token W8A8 FP8.
                # W8A8 decodes at A8, so a leaf with an activation contract cannot use it.
                if not (
                    activation_bits is None
                    and key.quant_format == "fp8_e4m3"
                    and key.scale_strategy == "channel"
                    and key.weight_scale_name == "weight_scale"
                    and eff_profile.has_hw_fp8
                ):
                    raise
                sub_layer = _make_delegated_sublayer(local_k, local_n, params_dtype)
                w8a8_cfg = _build_stock_w8a8_fp8_channel_config(native_registry)
                stock_method = w8a8_cfg.get_quant_method(sub_layer, prefix or spec.name)
                if stock_method is None or type(stock_method).__name__.startswith("Unquantized"):
                    raise NotImplementedError(f"{prefix or spec.name} no native W8A8 FP8 method for {key.quant_format}")
                cw_kwargs = (
                    {"weight_loader": sub_layer.weight_loader}
                    if _create_weights_accepts_weight_loader(stock_method.create_weights)
                    else {}
                )
                with torch.device(device):
                    stock_method.create_weights(
                        sub_layer, local_k, [local_n], local_k, local_n, params_dtype, **cw_kwargs
                    )
        sub_layer.to(device)
        payload = {weight_kind: weight, scale_kind: scale}
        if gscale is not None:
            payload["weight_global_scale"] = gscale
        if iscale is not None:
            payload["input_global_scale"] = iscale
        _load_into_sublayer(sub_layer, payload, device, prefix or spec.name)
        stock_method.process_weights_after_loading(sub_layer)
        # Release ONLY transferred staging buffers (never suh/svh!) AFTER transfer & post-load succeed.
        if tensors is None:
            for kind in payload:
                buf_name = f"{buffer_prefix}_{kind}_{slot_index}"
                if buf_name in layer._buffers:
                    del layer._buffers[buf_name]
        else:
            for kind in payload:
                tensors.pop(kind, None)
        layer.add_module(f"_pqx_native_sub_{slot_index}", sub_layer)
        return NativeSliceRunner(
            key,
            plan,
            local_k,
            local_n,
            stock_layer=sub_layer,
            stock_method=stock_method,
            suh=suh,
            svh=svh,
        )

    return NativeSliceRunner(
        key,
        plan,
        local_k,
        local_n,
        native_fp_mod=mod,
        weight=weight,
        weight_scale=scale,
        weight_global_scale=gscale,
        input_global_scale=iscale,
        suh=suh,
        svh=svh,
    )
