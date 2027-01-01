"""MXL1 correctness gate for each native CUDA and ROCm target. Use the matching pqx-ext wheel and stock vLLM.

Dense MXL1, routed MXL1, and routed URTQ1 with MXL1 run eagerly and in a real CUDA or HIP graph on the current device.
MXFP4 and MXFP8 need SM121: check_dsv41_mxl1_sm121.py covers MXFP4 beside MXL1, and check_dsv41_sm121.py covers MXFP8."""

import tempfile
from pathlib import Path

import torch

from check_dsv41_mxl1_sm121 import check, provenance
from vllm_pqx import ops
from vllm_pqx.runtime_contract import MXL1_RUNTIME_CONTRACT
from vllm_pqx.spec_ext import MXL1

LAYERS = (MXL1,)*3, (MXL1, "urtq1", MXL1)


if __name__ == "__main__":
    import pqx_ext

    device = torch.device("cuda", torch.cuda.current_device())
    target = pqx_ext.urtq1_target(device.index)
    assert target in MXL1_RUNTIME_CONTRACT["targets"], target
    ops.require_mxl1_moe(device)
    assert torch.cuda.get_allocator_backend() == "native"
    provenance()
    print(device, target, torch.cuda.get_device_name(device))
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        check(Path(root), device, LAYERS)
        torch.cuda.synchronize(device)
    print("PASS", target, "MXL1")
