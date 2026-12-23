"""vLLM general plugin entry point."""

_REGISTERED = False


def register():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.layers import quantization
    from .config import PqxConfig
    from .spec_ext import QUANT_METHOD

    quantization.register_quantization_config(QUANT_METHOD)(PqxConfig)
    _REGISTERED = True
