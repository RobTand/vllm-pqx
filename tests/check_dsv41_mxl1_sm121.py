"""SM121 correctness gate. Use the pinned pqx-ext wheel and stock vLLM."""

import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

import _mxl1
from _checkpoint import MODEL, configured, dense, write
from _urtq1 import QUARTER, V11, decode_k4
from check_dsv41_sm121 import BF, FFN, census, plane
from vllm_pqx import ops
from vllm_pqx.config import PqxConfig
from vllm_pqx.linear import PqxLinearMethod
from vllm_pqx.moe import PqxMoEMethod
from vllm_pqx.runtime_contract import MXL1_RUNTIME_CONTRACT
from vllm_pqx.spec_ext import MOE_FP32_PARTIAL_TOKEN, MOE_REFERENCE_TOKEN, MX_TOKEN, MXFP4, MXL1, MXL1_TOKEN


def artifact(root, data, formats, token, mixed=False):
    def metadata(storage):
        for name, rate in formats.items():
            if rate == MXFP4:
                storage[name].update(quant_format=rate)
            else:
                storage[name].update(quant_format=MXL1, bits_per_weight=rate)

    tokens = [token, MXL1_TOKEN] + ([QUARTER, MX_TOKEN, "per_expert_mixed_k", "split_gate_up_k"] if mixed else [])
    write(root, data, tokens=tokens, changes=V11 if mixed else {}, edit=metadata, config=dict(tie_word_embeddings=False))
    cfg = configured(SimpleNamespace(config=PqxConfig), root)
    cfg.joins_moe_fp32 = True
    cfg._claim(cfg.checkpoint.leaves)
    return cfg, load_file(root/MODEL)


def dense_gate(root, q, device):
    name = "layers.0.attn.wq_a"
    parts, ref = _mxl1.source(name, 128, 144, q, seed=q)
    data = {key: plane(t, "I16") for key, t in parts.items()}
    cfg, tensors = artifact(root, data, {name: 3 if q == 12 else q/4}, MOE_REFERENCE_TOKEN)
    layer = torch.nn.Module()
    method = PqxLinearMethod([cfg.checkpoint.leaves[name]], prefix=name, config=cfg)
    with torch.device(device):
        method.create_weights(layer, 128, [144], 128, 144, BF)
    for kind, p in layer.named_parameters():
        p.weight_loader(p, tensors[name+"."+kind])
    method.process_weights_after_loading(layer)
    census(cfg, layer, sum(t.nbytes for t in tensors.values()), {MXL1: (1, 0)})
    h, = layer._pqx_mxl1_plans
    expected = ref.to(device).bfloat16()
    decoded = torch.empty(144, 128, dtype=BF, device=device)
    h.plans[0].decode_into(decoded)
    assert torch.equal(decoded.T.view(torch.int16), expected.view(torch.int16))
    x = torch.eye(128, dtype=BF, device=device)
    y = method.apply(layer, x)
    assert y.stride() == (144, 1) and torch.equal(y, expected)
    assert ops.urtq1_dispatch_counts(layer) == {MXL1: dict(native=1, plain=0, fallback=0)}
    bound = torch.ops.vllm.pqx_mxl1_linear_fwd(x, h.plan_id, 144, True)
    assert bound.stride() == (144, 1) and torch.equal(bound, expected.float())
    print("PASS dense MXL1 q", q)


def routed(root, tp, rank, device, rows=(1, 37, 2051)):
    import pqx_ext

    token = MOE_REFERENCE_TOKEN if tp == 1 else MOE_FP32_PARTIAL_TOKEN
    data, formats, local, expected_planes = {}, {}, {}, []
    d = 256
    size = 3*(32768 + 2048 + 14336 + 512 + 512) + 148 + 2*3*8
    z = float(decode_k4(bytes(56), [2, 2, 2, 1])[0][0, 0])
    for r, q, code in zip(("w1", "w3", "w2"), (10, 13, 15), (0x21, 0xB4, 0x53)):
        k, n = (d*tp, d) if r == "w2" else (d, d*tp)
        name, urtq, mx = (f"{FFN}.{i}.{r}" for i in range(3))
        formats[name], formats[mx] = q/4, MXFP4
        scales = torch.full((n, k//32), 124, dtype=torch.uint8)
        scales[1::2] += 1
        scales[d:] += 1
        scales[:, d//32:] += 1
        scales[0, 0] = 122
        packed = torch.zeros(n, k//2, dtype=torch.uint8)
        cpu = pqx_ext.mxfp4_plane(scales, packed)
        tr = torch.zeros(k//16, n//16, 4*q, dtype=torch.int16)
        data[name+".mxl1_plane"], data[name+".mxl1_trellis"] = plane(cpu, "I16"), plane(tr, "I16")
        shard = scales.chunk(tp, int(r == "w2"))[rank].contiguous()
        expected_planes.append(pqx_ext.mxfp4_plane(shard, torch.zeros(d, d//2, dtype=torch.uint8)))
        size += d*d*q//32 + expected_planes[-1].nbytes
        # An all-zero ring has one state. All-zero source nibbles give the reach floor.
        level = float(_mxl1.matrix(torch.zeros(1, 1, 4*q, dtype=torch.int16),
                                   torch.full((16, 1), 127, dtype=torch.uint8).numpy(), {127: 3.53125})[0, 0])
        assert level != 0
        local[r] = (level * torch.exp2(shard.float()-127)).repeat_interleave(32, 1).to(device)
        w = torch.zeros(n, k//2, dtype=torch.uint8)
        w[:, ::d//2] = code
        data[mx+".weight"] = plane(w, "I8")
        data[mx+".scale"] = plane(torch.full_like(scales, 127), "F8_E8M0")
        data.update(dense(urtq, 1.75, d=k, n=n))
        for suffix, length in ((".su", k), (".sv", n)):
            scale = torch.zeros(length, dtype=torch.half)
            scale[::d] = 1
            data[urtq+suffix] = plane(scale, "F16")
    cfg, tensors = artifact(root, data, formats, token, mixed=True)
    layer = torch.nn.Module()
    layer.load_weights = lambda items: (_ for _ in ()).throw(ValueError(next(iter(items))[0]))
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    layer.swiglu_limit = 10.
    moe = SimpleNamespace(num_experts=3, num_local_experts=3, experts_per_token=3, activation="silu",
                          is_act_and_mul=True, tp_size=tp, tp_rank=rank)
    method = PqxMoEMethod(moe, cfg.checkpoint.leaves, prefix=FFN, config=cfg)
    with torch.device(device):
        method.create_weights(layer, 3, d, d, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(tensors.items()))
    list(layer.load_weights((key.removeprefix(FFN+"."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    census(cfg, layer, size, {MXL1: (3, 0), MXFP4: (3, 0), "urtq1": (3, 0)})
    h, = layer._pqx_mxl1_plans
    for actual, expected in zip(h.planes, expected_planes, strict=True):
        assert torch.equal(actual.cpu(), expected)
    assert not ops.urtq1_dispatch_counts(layer)
    if device == "cuda":
        print(json.dumps(dict(tp=tp, rank=rank, allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                              activation=ops.urtq1_activation_census(layer))))
    for m in rows:
        x = torch.zeros(m, d, dtype=BF, device=device)
        x[:, 0] = (torch.arange(m, device=device) % 4 + 1) * .125
        ids = torch.tensor([[2, 0, 1]], device=device).repeat(m, 1)
        ids[1::3, 1] = -1
        weights = torch.tensor([[.25, .5, .125]], device=device).expand(m, 3)
        a = x[:, :1].float()

        def mid(g, u, p):
            return (torch.nn.functional.silu(g.bfloat16().float().clamp_max(10)) *
                    u.bfloat16().float().clamp(-10, 10) * p).bfloat16()

        act = mid(a*local["w1"][:, 0], a*local["w3"][:, 0], .5)
        y = act.float() @ local["w2"].T
        y[1::3] = 0
        u = z*mid(a*z, a*z, .125).float()
        mx = 4.5*mid(a*.5, a*2, .25).float()
        if tp == 1:
            y, u, mx = (t.bfloat16().float() for t in (y, u, mx))
        y[:, :1] += u
        y += mx
        got = method.apply(layer, x, weights, ids)
        assert got.stride() == (d, 1) and got.dtype == torch.float32
        torch.testing.assert_close(got, y, rtol=0, atol=0)
        counts = ops.urtq1_dispatch_counts(layer, reset=True)
        assert counts == {c: dict(native=(m+2047)//2048, plain=0, fallback=0) for c in (MXL1, "urtq1", MXFP4)}
        print(f"PASS mixed MXL1 TP{tp} rank={rank} rows={m} boundary={token}")


if __name__ == "__main__":
    import pqx_ext

    assert pqx_ext.urtq1_target(0) == "sm_121a" and torch.cuda.get_device_capability() == (12, 1)
    print(pqx_ext.__file__, pqx_ext.info(), torch.__version__)
    digest = hashlib.sha256(json.dumps(MXL1_RUNTIME_CONTRACT, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "7bc917e4891d2c1f2533702fd8be7fd59904956ad0e90a7df045762cf0edc776"
    print("MXL1_RUNTIME_CONTRACT", digest)
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        for q in _mxl1.WIDTHS:
            dense_gate(Path(root), q, "cuda")
        for tp, rank in ((1, 0), (2, 0), (2, 1)):
            routed(Path(root), tp, rank, "cuda")
        torch.cuda.synchronize()
    print("PASS SM121 MXL1")
