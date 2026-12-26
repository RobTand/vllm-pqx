"""Resolve native pqx_ext extensions for PQX v1.0 serving."""

URTQ1_ABI_VERSION = 1
URTQ1_CUDA_TARGETS = frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121a"))
URTQ1_ROCM_TARGETS = frozenset(("gfx1201", "gfx1151", "gfx1100"))
_URTQ1_METHODS = {
    "Urtq1LinearPlan": ("workspace_bytes", "run_into", "columns_into", "decode_tiles_into",
                       "resident_tensors", "info", "activation_formats"),
    "Urtq1MoePlan": ("workspace_bytes", "run_into", "resident_tensors"),
}


def require_keywords(ext, name):
    """Refuse an older pqx_ext before a weight is read. pybind11 writes the signature of a constructor in its docstring."""
    import inspect
    import re

    from .runtime_contract import PLAN_KEYWORDS, PQX_EXT_VERSION

    plan, names = getattr(ext, name), PLAN_KEYWORDS[name]
    try:
        parameters = inspect.signature(plan).parameters
        missing = [n for n in names if n not in parameters and not any(p.kind is p.VAR_KEYWORD for p in parameters.values())]
    except ValueError:
        text = getattr(plan.__init__, "__doc__", None) or ""
        missing = [n for n in names if not re.search(rf"\b{n}: ", text)]
    if missing:
        raise ImportError(f"pqx_ext {getattr(ext, '__version__', '')} {name} has no {', '.join(missing)}; install pqx-ext>={PQX_EXT_VERSION}")


def get_ext():
    try:
        import pqx_ext
        return pqx_ext
    except ImportError as error:
        raise ImportError("Install the pqx_ext build for this PyTorch version") from error


def get_urtq_ext(device):
    import torch

    try:
        import pqx_ext
    except ImportError as error:
        raise ImportError("URTQ1 requires pqx_ext with the URTQ1 ABI") from error
    abi = getattr(pqx_ext, "URTQ1_ABI_VERSION", None)
    if type(abi) is not int or abi != URTQ1_ABI_VERSION:
        raise ImportError(f"URTQ1 requires pqx_ext ABI {URTQ1_ABI_VERSION}, found {abi!r}")
    for name, methods in _URTQ1_METHODS.items():
        cls = getattr(pqx_ext, name, None)
        if not callable(cls) or not all(callable(getattr(cls, method, None)) for method in methods):
            missing = [method for method in methods if not callable(getattr(cls, method, None))]
            raise ImportError(f"URTQ1 requires a newer pqx_ext: pqx_ext.{name} has no {', '.join(missing)}")
    target = getattr(pqx_ext, "urtq1_target", None)
    if not callable(target):
        raise ImportError("URTQ1 requires pqx_ext.urtq1_target")
    if device.type != "cuda":
        raise ValueError(f"URTQ1 cannot serve on {device}")
    allowed = URTQ1_ROCM_TARGETS if torch.version.hip else URTQ1_CUDA_TARGETS
    index = device.index if device.index is not None else torch.cuda.current_device()
    if (actual := target(index)) not in allowed:
        expected = ", ".join(sorted(allowed))
        raise ValueError(f"URTQ1 target for {device} is {actual!r}, expected one of {{{expected}}}")
    return pqx_ext
