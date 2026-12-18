"""Resolve optional native extensions and transitional environment variables."""

import os
import warnings

_WARNED = set()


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
