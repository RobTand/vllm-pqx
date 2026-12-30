"""GPU correctness gate for source weights. Run only in the pinned vLLM image on SM121."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from _checkpoint import MODEL, configured, dense, write
from _urtq1 import QUARTER, V11, decode_k4
from vllm_pqx import ops
from vllm_pqx.config import PqxConfig
from vllm_pqx.grouped_linear import PqxGroupedLinearMethod, group_leaves
from vllm_pqx.linear import PqxLinearMethod
from vllm_pqx.moe import PqxMoEMethod
from vllm_pqx.spec_ext import MOE_FP32_PARTIAL_TOKEN, MOE_REFERENCE_TOKEN, MX_TOKEN, MXFP4, MXFP8
from vllm_pqx.stacked_linear import urtq1_stack_leaves

BF = torch.bfloat16
FFN, GROUP = "layers.0.ffn.experts", "layers.0.attn.wo_a"


def plane(t, dtype):
    return dtype, list(t.shape), t.contiguous().view(torch.uint8).numpy().tobytes()


def artifact(root, data, formats, token, *, v11=False):
    def metadata(storage):
        for name, fmt in formats.items():
            storage[name]["quant_format"] = fmt

    tokens = [token, MX_TOKEN] + ([QUARTER, "per_expert_mixed_k"] if v11 else [])
    write(root, data, tokens=tokens, changes=V11 if v11 else {}, edit=metadata, config=dict(tie_word_embeddings=False))
    cfg = configured(SimpleNamespace(config=PqxConfig), root)
    cfg.joins_moe_fp32 = True
    cfg._claim(cfg.checkpoint.leaves)
    return cfg, load_file(root / MODEL)


def census(cfg, layer, size, routes):
    cfg.verify_complete_consumption(require_writes=True)
    actual = ops.resident_bytes_by_device(layer)
    assert actual == {str(next(layer.parameters()).device): size}, (actual, size)
    got = ops.urtq1_route_census(layer)
    assert got == {k: dict(native=n, plain=p, fallback=0) for k, (n, p) in routes.items()}, got
    print(json.dumps(dict(delta_bytes=0, storage=actual, routes=got)), flush=True)


def routed(root, tp, rank, device):
    token = MOE_REFERENCE_TOKEN if tp == 1 else MOE_FP32_PARTIAL_TOKEN
    data, formats = {}, {}
    # One nonzero input and output per rank in the URTQ1 expert. Decode the raw all-zero tile independently.
    z = float(decode_k4(bytes(56), [2, 2, 2, 1])[0][0, 0])
    for role, code in zip(("w1", "w3", "w2"), (0x21, 0xB4, 0x53)):
        k, n = (128*tp, 128) if role == "w2" else (128, 128*tp)
        mx, urtq = f"{FFN}.0.{role}", f"{FFN}.1.{role}"
        formats[mx] = MXFP4
        w = torch.zeros(n, k//2, dtype=torch.uint8)
        w[:, ::64] = code
        data[mx + ".weight"] = plane(w, "I8")
        data[mx + ".scale"] = plane(torch.full((n, k//32), 127, dtype=torch.uint8), "F8_E8M0")
        data.update(dense(urtq, 1.75, d=k, n=n))
        for suffix, length in ((".su", k), (".sv", n)):
            scale = torch.zeros(length, dtype=torch.half)
            scale[::128] = 1
            data[urtq + suffix] = plane(scale, "F16")
    cfg, tensors = artifact(root, data, formats, token, v11=True)
    layer = torch.nn.Module()
    layer.load_weights = lambda items: (_ for _ in ()).throw(ValueError(next(iter(items))[0]))
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    layer.swiglu_limit = 10.
    moe = SimpleNamespace(num_experts=2, num_local_experts=2, experts_per_token=2, activation="silu",
                          is_act_and_mul=True, tp_size=tp, tp_rank=rank)
    method = PqxMoEMethod(moe, cfg.checkpoint.leaves, prefix=FFN, config=cfg)
    with torch.device(device):
        method.create_weights(layer, 2, 128, 128, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(tensors.items())
    list(layer.load_weights((key.removeprefix(FFN + "."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    census(cfg, layer, 3*(8192+512+3584+256+256)+148+32, {MXFP4: (3, 0), "urtq1": (3, 0)})
    for m in (1, 37):
        x = torch.zeros(m, 128, device=device, dtype=BF)
        x[:, 0], x[:, 1] = torch.arange(m, device=device) % 4 + 1, .5
        ids = torch.tensor([[1, 0]], device=device).expand(m, 2)
        weights = torch.tensor([[.317, .683]], device=device).expand(m, 2)
        a, b = x[:, 0].float(), x[:, 1].float()

        def term(gate, up, route, down):
            g = gate.to(BF).float().clamp_max(10)
            u = up.to(BF).float().clamp(-10, 10)
            mid = (route * (torch.nn.functional.silu(g) * u)).to(BF).float()
            y = down * mid
            return y.to(BF).float() if tp == 1 else y

        expected = term(.5*a + b, 2*a - 1.5*b, weights[:, 1], 4.5)[:, None].expand_as(x).clone()
        expected[:, 0] += term(z*a, z*a, weights[:, 0], z)
        got = method.apply(layer, x, weights, ids)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        print(f"PASS mixed {token} TP{tp} rank={rank} rows={m}", flush=True)


def projections(root, device):
    data, formats = {}, {}
    down, head = "layers.0.ffn.shared_experts.w2", "lm_head"
    for i in range(8):
        name = f"{GROUP}.g{i}"
        formats[name] = MXFP8 if i % 2 == 0 else "bf16"
        matrix = torch.eye(128)*(i+1)
        if i % 2:
            data[name + ".weight"] = plane(matrix.to(BF), "BF16")
        else:
            data[name + ".weight"] = plane(matrix.to(torch.float8_e4m3fn), "F8_E4M3")
            data[name + ".scale"] = plane(torch.full((4, 4), 126, dtype=torch.uint8), "F8_E8M0")
    formats.update({down: MXFP8, head: "bf16"})
    data[down + ".weight"] = plane(torch.ones(128, 256).to(torch.float8_e4m3fn), "F8_E4M3")
    data[down + ".scale"] = plane(torch.full((4, 8), 127, dtype=torch.uint8), "F8_E8M0")
    data[head + ".weight"] = plane(torch.ones(128, 128, dtype=BF), "BF16")
    cfg, tensors = artifact(root, data, formats, MOE_FP32_PARTIAL_TOKEN)
    leaves = cfg.checkpoint.leaves
    owner = torch.nn.Module()
    group = owner.group = torch.nn.Module()
    group.tp_rank, group.tp_size, group.n_local_groups = 1, 2, 4
    method = PqxGroupedLinearMethod(group_leaves(leaves, GROUP), prefix=GROUP, config=cfg)
    with torch.device(device):
        method.create_weights(group, 128, [512], 128, 1024, BF)
    params = dict(group.named_parameters())
    for key, t in tensors.items():
        if key.startswith(GROUP + "."):
            p = params[key.removeprefix(GROUP + ".")]
            p.weight_loader(p, t)
    method.process_weights_after_loading(group)
    x = torch.arange(1, 5, device=device).view(1, 4, 1).expand(37, 4, 128).to(BF)
    assert torch.equal(method.project(group, x), x * torch.tensor([2.5, 6, 3.5, 8], device=device)[None, :, None])
    for name in (down, head):
        layer = torch.nn.Module()
        owner.add_module(name.split(".")[-1], layer)
        layer.tp_rank, layer.tp_size = (1, 2) if name == down else (0, 1)
        proj = PqxLinearMethod(urtq1_stack_leaves([leaves[name]]), prefix=name, is_lm_head=name == head,
                               config=cfg, partition_modes=("row" if name == down else "column",))
        proj.out_fp32 = True
        with torch.device(device):
            proj.create_weights(layer, 128, [128], 256 if name == down else 128, 128, BF)
        for kind, p in layer.named_parameters():
            p.weight_loader(p, tensors[f"{name}.{kind}"])
        proj.process_weights_after_loading(layer)
        x = torch.zeros(37, 128, dtype=BF, device=device)
        x[:, 0], x[:, 1] = 1, 2**-9
        y = proj.apply(layer, x)
        assert y.dtype == torch.float32 and (y == 1 + 2**-9).all()
    census(cfg, owner, 3*(16384+16+32768), {MXFP8: (3, 0), "bf16": (0, 3)})
    print("PASS mixed wo_a, TP2 shared partial and BF16 logits", flush=True)


if __name__ == "__main__":
    import pqx_ext
    from check_dsv41_tiles import check

    assert pqx_ext.urtq1_target(0) == "sm_121a" and torch.cuda.get_device_capability() == (12, 1)
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        check("cuda", 64, 128)
        for tp, rank in ((1, 0), (2, 0), (2, 1)):
            routed(Path(root), tp, rank, "cuda")
        projections(Path(root), "cuda")
        torch.cuda.synchronize()
    print("PASS SM121 source weights", flush=True)
