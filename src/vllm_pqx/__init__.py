"""vLLM general plugin entry point."""

__version__ = "0.3.1"
_REGISTERED = False


def register():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.layers import quantization
    from . import loader  # Registers --load-format pqx.
    from .config import PqxConfig
    from .dsv41_model import register_dsv41  # Its import declares the fixed tensors of deepseek_v41 checkpoints.
    from .qwen4_model import register_qwen4
    from .spec_ext import QUANT_METHOD

    quantization.register_quantization_config(QUANT_METHOD)(PqxConfig)
    register_qwen4()
    register_dsv41()
    _REGISTERED = True
