"""Resolve native pqx_ext extensions for PQX serving."""

from .runtime_contract import URTQ1_CUDA_TARGETS, URTQ1_ROCM_TARGETS

URTQ1_ABI_VERSION = 1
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

    plan, names = getattr(ext, name), PLAN_KEYWORDS[name.removesuffix("V2")]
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


def require_abi2(ext=None):
    """Check both ABI 2 plans before the loader opens a shard."""
    import inspect
    import re

    if ext is None:
        ext = get_ext()
    versions = getattr(ext, "URTQ1_ABI_VERSIONS", (1,))
    if (type(getattr(ext, "URTQ1_ABI_VERSION", None)) is not int or ext.URTQ1_ABI_VERSION != 1
            or type(versions) is not tuple or not all(type(v) is int for v in versions)
            or 1 not in versions or 2 not in versions):
        raise ImportError("PQX 1.1 requires pqx_ext URTQ1 ABI 2 alongside ABI 1")
    for base, methods in _URTQ1_METHODS.items():
        name = base + "V2"
        plan = getattr(ext, name, None)
        if not callable(plan) or not all(callable(getattr(plan, m, None)) for m in methods):
            raise ImportError(f"PQX 1.1 requires ABI 2 plan pqx_ext.{name}")
        try:
            param = inspect.signature(plan).parameters.get("k4")
            valid = param is not None and param.kind is inspect.Parameter.KEYWORD_ONLY
        except (ValueError, TypeError):
            valid = re.search(r"\*,[^)]*\bk4: ", plan.__init__.__doc__ or "")
        if not valid:
            raise ImportError(f"PQX 1.1 requires keyword-only k4 on pqx_ext.{name}")
    return ext


def get_urtq_ext(device, *, abi_version=1):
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
    if abi_version == 2:
        require_abi2(pqx_ext)
    elif abi_version != 1:
        raise ImportError(f"unsupported URTQ1 ABI {abi_version}")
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
