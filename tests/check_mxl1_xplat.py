"""MXL1 correctness gate for each native CUDA and ROCm target. Use the matching pqx-ext wheel and stock vLLM.

Dense MXL1, routed MXL1, and routed URTQ1 with MXL1 run eagerly and in a real CUDA or HIP graph. MXFP4 and MXFP8 peers need
SM121, so check_dsv41_mxl1_sm121.py has them."""

import tempfile
from pathlib import Path

import torch

import _mxl1
from check_dsv41_mxl1_sm121 import check
from vllm_pqx import ops
from vllm_pqx.runtime_contract import MXL1_RUNTIME_CONTRACT
from vllm_pqx.spec_ext import MXL1

LAYERS = (MXL1,)*3, (MXL1, "urtq1", MXL1)


if __name__ == "__main__":
    import pqx_ext

    target = pqx_ext.urtq1_target(0)
    assert target in MXL1_RUNTIME_CONTRACT["targets"], target
    ops.require_mxl1_moe(torch.device("cuda:0"))
    assert torch.cuda.get_allocator_backend() == "native" and _mxl1.contract_digest() == _mxl1.CONTRACT_SHA256
    print(ops.__file__, pqx_ext.__file__, pqx_ext.info(), torch.__version__, torch.cuda.get_device_name(0))
    print("MXL1_RUNTIME_CONTRACT", _mxl1.CONTRACT_SHA256)
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        check(Path(root), "cuda", LAYERS)
        torch.cuda.synchronize()
    print("PASS", target, "MXL1")
