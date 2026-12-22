"""Resolve optional native extensions and transitional environment variables."""

import os
import warnings

_WARNED = set()
MOE_BACKENDS = ("stock_coop", "rdna_moe", "optionb")
RDNA_MOE_SYMBOLS = ("rdna_moe", "rdna_moe_fits", "rdna_moe_prewarm")


def reset_warnings():
    _WARNED.clear()


def _deprecated(old, new, once=True):
    if not once or old not in _WARNED:
        warnings.warn(f"{old} is deprecated. Use {new}.", DeprecationWarning, stacklevel=3)
        _WARNED.add(old)


def env_with_fallback(primary, legacy=None, default=None, *, warn_once=True):
    if primary in os.environ:
        return os.environ[primary]
    if legacy and legacy in os.environ:
        _deprecated(legacy, primary, warn_once)
        return os.environ[legacy]
    return default


def _seed_int8_gemv_env():
    # Both pqx_ext and exllamav3_ext read EXL3_INT8_GEMV (defaulting to INT8 mode 2 if unset).
    os.environ.setdefault("EXL3_INT8_GEMV", os.getenv("PQX_INT8_GEMV", "0"))


def get_ext():
    _seed_int8_gemv_env()
    try:
        import pqx_ext
        return pqx_ext
    except ImportError:
        if os.getenv("PQX_DISABLE_LEGACY_EXT") == "1":
            raise
    try:
        import exllamav3_ext
    except ImportError as error:
        raise ImportError("Install pqx_ext or the prebuilt exllamav3_ext wheel for this PyTorch build") from error
    _deprecated("exllamav3_ext", "pqx_ext")
    return exllamav3_ext


UTQ1_ABI_VERSION = 1
UTQ1_CUDA_TARGETS = frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121a"))
UTQ1_ROCM_TARGETS = frozenset(("gfx1201", "gfx1151", "gfx1100"))
_UTQ1_METHODS = {
    "Utq1LinearPlan": ("workspace_bytes", "run_into", "columns_into", "decode_tiles_into",
                       "resident_tensors", "info", "activation_formats"),
    "Utq1MoePlan": ("workspace_bytes", "run_into", "resident_tensors"),
}


def get_utq_ext(device):
    import torch

    _seed_int8_gemv_env()
    try:
        import pqx_ext
    except ImportError as error:
        raise ImportError("UTQ1 requires pqx_ext with the UTQ1 ABI") from error
    abi = getattr(pqx_ext, "UTQ1_ABI_VERSION", None)
    if type(abi) is not int or abi != UTQ1_ABI_VERSION:
        raise ImportError(f"UTQ1 requires pqx_ext ABI {UTQ1_ABI_VERSION}, found {abi!r}")
    for name, methods in _UTQ1_METHODS.items():
        cls = getattr(pqx_ext, name, None)
        if not callable(cls) or not all(callable(getattr(cls, method, None)) for method in methods):
            missing = [method for method in methods if not callable(getattr(cls, method, None))]
            raise ImportError(f"UTQ1 requires a newer pqx_ext: pqx_ext.{name} has no {', '.join(missing)}")
    target = getattr(pqx_ext, "utq1_target", None)
    if not callable(target):
        raise ImportError("UTQ1 requires pqx_ext.utq1_target")
    if device.type != "cuda":
        raise ValueError(f"UTQ1 cannot serve on {device}")
    allowed = UTQ1_ROCM_TARGETS if torch.version.hip else UTQ1_CUDA_TARGETS
    index = device.index if device.index is not None else torch.cuda.current_device()
    if (actual := target(index)) not in allowed:
        expected = ", ".join(sorted(allowed))
        raise ValueError(f"UTQ1 target for {device} is {actual!r}, expected one of {{{expected}}}")
    return pqx_ext


def get_ext_rates_ext():
    _seed_int8_gemv_env()
    cause = None
    try:
        import pqx_ext
        if hasattr(pqx_ext, "ExtRatesPlan"):
            return pqx_ext
    except ImportError as error:
        cause = error
    raise ImportError("Install pqx_ext >= 0.2.0 for extended half-rate (4.5/5.5/6.5) ExtRatesPlan support") from cause


def get_mixed_moe_ext():
    _seed_int8_gemv_env()
    try:
        import pqx_ext
        if hasattr(pqx_ext, "MixedRateMoEPlan") or hasattr(pqx_ext, "OptionBMoePlan"):
            return pqx_ext
    except ImportError:
        pass
    try:
        import pqx_moe_ext
        return pqx_moe_ext
    except ImportError:
        if os.getenv("PQX_DISABLE_LEGACY_EXT") != "1":
            try:
                import optionb_moe_ext
            except ImportError:
                pass
            else:
                _deprecated("optionb_moe_ext", "pqx_ext")
                return optionb_moe_ext
    raise ImportError("Install a mixed-rate MoE extension (pqx_ext, pqx_moe_ext or legacy optionb_moe_ext)")


def _has_rdna_moe(ext):
    return all(callable(getattr(ext, name, None)) for name in RDNA_MOE_SYMBOLS)


def recommend_moe_backend(is_mixed_k: bool, *, ext=None) -> str:
    if type(is_mixed_k) is not bool:
        raise TypeError("is_mixed_k must be a bool")
    override = os.getenv("PQX_MOE_BACKEND", "auto")
    if override not in ("auto", *MOE_BACKENDS):
        raise ValueError(f"Invalid PQX_MOE_BACKEND={override}")
    if override != "auto":
        if is_mixed_k and override in ("stock_coop", "rdna_moe"):
            raise ValueError(f"PQX_MOE_BACKEND={override} does not support mixed-rate MoE")
        if not is_mixed_k and override == "optionb":
            raise NotImplementedError("PQX_MOE_BACKEND=optionb is only supported for mixed-rate MoE")
        if override == "rdna_moe" and not _has_rdna_moe(ext):
            missing = ", ".join(name for name in RDNA_MOE_SYMBOLS if not callable(getattr(ext, name, None)))
            raise NotImplementedError(f"PQX_MOE_BACKEND=rdna_moe requires an extension exporting callable {missing}")
        return override

    recommend = getattr(ext, "recommend_moe_backend", None)
    rec = recommend(is_mixed_k) if callable(recommend) else ("optionb" if is_mixed_k else "stock_coop")
    if rec not in MOE_BACKENDS:
        raise ValueError(f"Unknown MoE backend recommendation {rec!r}")
    if is_mixed_k:
        if rec != "optionb":
            raise ValueError(f"{rec} does not support mixed-rate MoE")
        return rec
    return "rdna_moe" if rec == "rdna_moe" and _has_rdna_moe(ext) else "stock_coop"
