"""vLLM general plugin entry point."""

_REGISTERED = False


def register():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.layers import quantization
    from . import dsv41  # noqa: F401 - declares the fixed tensors of deepseek_v41 checkpoints
    from . import loader  # Registers --load-format pqx.
    from .config import PqxConfig
    from .qwen4_model import register_qwen4
    from .spec_ext import QUANT_METHOD

    quantization.register_quantization_config(QUANT_METHOD)(PqxConfig)
    register_qwen4()
    _REGISTERED = True
