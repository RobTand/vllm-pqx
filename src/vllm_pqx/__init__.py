"""vLLM general plugin entry point."""

_REGISTERED = False
_ALIAS_REGISTERED = False


def register():
    global _REGISTERED, _ALIAS_REGISTERED
    import os
    import warnings

    from vllm.model_executor.layers import quantization
    from .config import PqxConfig
    from .spec_ext import COMPAT_QUANT_METHOD, QUANT_METHOD

    if not _REGISTERED:
        quantization.register_quantization_config(QUANT_METHOD)(PqxConfig)
        _REGISTERED = True
    if _ALIAS_REGISTERED or os.getenv("PQX_REGISTER_EXL3_ALIAS") != "1":
        return
    try:
        if COMPAT_QUANT_METHOD in getattr(quantization, "QUANTIZATION_METHODS", ()):
            raise ValueError("already registered")
        quantization.register_quantization_config(COMPAT_QUANT_METHOD)(PqxConfig)
    except (KeyError, ValueError, RuntimeError) as error:
        warnings.warn(f"Cannot register exl3 alias: {error}", RuntimeWarning, stacklevel=2)
    else:
        _ALIAS_REGISTERED = True
