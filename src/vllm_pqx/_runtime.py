"""Resolve native pqx_ext extensions for PQX v1.0 serving."""

UTQ1_ABI_VERSION = 1
UTQ1_CUDA_TARGETS = frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121a"))
UTQ1_ROCM_TARGETS = frozenset(("gfx1201", "gfx1151", "gfx1100"))
_UTQ1_METHODS = {
    "Utq1LinearPlan": ("workspace_bytes", "run_into", "columns_into", "decode_tiles_into",
                       "resident_tensors", "info", "activation_formats"),
    "Utq1MoePlan": ("workspace_bytes", "run_into", "resident_tensors"),
}


def get_ext():
    try:
        import pqx_ext
        return pqx_ext
    except ImportError as error:
        raise ImportError("Install the pqx_ext build for this PyTorch version") from error


def get_utq_ext(device):
    import torch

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
