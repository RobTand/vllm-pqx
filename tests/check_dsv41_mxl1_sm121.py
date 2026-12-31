"""SM121 correctness gate. Use the pinned pqx-ext wheel and stock vLLM."""

import gc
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


MIB = 1 << 20
ALLOCATED_LIMIT, CACHE_LIMIT = 256*MIB, 128*MIB


def baseline(device):
    if device == "cuda":
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return torch.cuda.memory_allocated()


def verify_memory(before, sizes, workspace, allocated, reserved, peak_allocated, peak_reserved):
    expected = sum((n + 511) // 512 * 512 for n in (*sizes, workspace))
    assert allocated - before == expected, ("unexpected CUDA allocation", allocated - before, expected)
    assert 0 <= reserved - allocated <= CACHE_LIMIT, ("reserved slack", reserved, allocated)
    assert allocated <= peak_allocated <= ALLOCATED_LIMIT, ("peak allocated", peak_allocated)
    assert max(reserved, peak_allocated) <= peak_reserved <= ALLOCATED_LIMIT + CACHE_LIMIT, ("peak reserved", peak_reserved)
    assert peak_reserved - peak_allocated <= CACHE_LIMIT, ("peak slack", peak_reserved, peak_allocated)


def verify_layer(layer, before, tp=1, rank=0, rows=0, topk=0):
    slots = min(rows, 2048) * topk
    expected = {f"{FFN}.1.{r}": ("bf16", "bf16") for r in ("w1", "w3", "w2")} if topk else {}
    activation = ops.urtq1_activation_census(layer, rows=slots or -1)
    assert activation == expected, ("activation census", activation, expected)
    workspace = 0
    if topk:
        handle, = layer._pqx_urtq1_plans
        workspace = handle.plan.workspace_bytes(handle.rows)  # A larger call must not keep more workspace.
        assert layer._pqx_urtq1_workspace.workspace_bytes() == workspace, "URTQ1 workspace"
    if before is None:
        return
    torch.cuda.synchronize()
    sizes = [t.untyped_storage().nbytes() for t in ops.resident_tensors(layer, device="cuda")]
    stats = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                 peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    print(json.dumps(dict(tp=tp, rank=rank, rows=rows, activation=activation, sizes=sizes, workspace=workspace,
                          before=before, allocated_limit=ALLOCATED_LIMIT, cache_limit=CACHE_LIMIT, **stats)), flush=True)
    verify_memory(before, sizes, workspace, **stats)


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
    before = baseline(device)
    with torch.device(device):
        method.create_weights(layer, 128, [144], 128, 144, BF)
    for kind, p in layer.named_parameters():
        p.weight_loader(p, tensors[name+"."+kind])
    method.process_weights_after_loading(layer)
    census(cfg, layer, sum(t.nbytes for t in tensors.values()), {MXL1: (1, 0)})
    verify_layer(layer, before)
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
    del bound, expected, decoded, x, y
    verify_layer(layer, before, rows=128)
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
        scales = torch.full((n, k//32), 124 + (r == "w3"), dtype=torch.uint8)
        scales[1::2] += 1
        scales[d:] += 1
        scales[:, d//32:] += 1
        scales[0, -1] = 123
        packed = torch.zeros(n, k//2, dtype=torch.uint8)
        cpu = pqx_ext.mxfp4_plane(scales, packed)
        tr = torch.randint(-32768, 32768, (k//16, n//16, 4*q), dtype=torch.int16,
                           generator=torch.Generator().manual_seed(41 + q))
        data[name+".mxl1_plane"], data[name+".mxl1_trellis"] = plane(cpu, "I16"), plane(tr, "I16")
        shard = scales.chunk(tp, int(r == "w2"))[rank].contiguous()
        expected_planes.append(pqx_ext.mxfp4_plane(shard, torch.zeros(d, d//2, dtype=torch.uint8)))
        size += d*d*q//32 + expected_planes[-1].nbytes
        # Decode the source slice independently on CPU. Zero source nibbles give the stretch floor.
        table = {e: 3.53125*2.**(e-127) for e in shard.unique().tolist()}
        local[r] = _mxl1.matrix(tr.chunk(tp, int(r != "w2"))[rank], shard.numpy(), table)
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
    before = baseline(device)
    with torch.device(device):
        method.create_weights(layer, 3, d, d, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(tensors.items()))
    list(layer.load_weights((key.removeprefix(FFN+"."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    census(cfg, layer, size, {MXL1: (3, 0), MXFP4: (3, 0), "urtq1": (3, 0)})
    verify_layer(layer, before, tp, rank, topk=3)
    h, = layer._pqx_mxl1_plans
    for actual, expected in zip(h.planes, expected_planes, strict=True):
        assert torch.equal(actual.cpu(), expected)
    assert not ops.urtq1_dispatch_counts(layer)
    for m in rows:
        x = torch.zeros(m, d, dtype=BF)
        # CUDA expf can differ from the CPU by 2 ULP. That full error moves the BF16 midpoint for gates of -1/64
        # and 1/128 by one step. An error of 1 ULP moves none. Keep the comparison exact.
        x[:, 0] = (torch.arange(m) % 4 + 1) * .125
        ids = torch.tensor([[2, 0, 1]]).repeat(m, 1)
        ids[1::3, 1] = -1
        weights = torch.tensor([[.25, .5, .125]]).expand(m, 3)
        a = x[:, :1].float()

        def mid(g, u, p):
            return (torch.nn.functional.silu(g.bfloat16().float().clamp_max(10)) *
                    u.bfloat16().float().clamp(-10, 10) * p).bfloat16()

        act = mid(a*local["w1"][0], a*local["w3"][0], .5)
        y = (act.double() @ local["w2"].double()).float()
        y[1::3] = 0
        u = z*mid(a*z, a*z, .125).float()
        mx = 4.5*mid(a*.5, a*2, .25).float()
        if tp == 1:
            y, u, mx = (t.bfloat16().float() for t in (y, u, mx))
        else:
            assert (y != y.bfloat16().float()).any(), "fixture must expose premature TP rounding"
        y[:, :1] += u
        y += mx
        got = method.apply(layer, x.to(device), weights.to(device), ids.to(device))
        assert got.stride() == (d, 1) and got.dtype == torch.float32
        torch.testing.assert_close(got.cpu(), y, rtol=0, atol=0, msg=lambda s: "mixed MXL1 output: " + s)
        del got
        verify_layer(layer, before, tp, rank, m, 3)
        counts = ops.urtq1_dispatch_counts(layer, reset=True)
        assert counts == {c: dict(native=(m+2047)//2048, plain=0, fallback=0) for c in (MXL1, "urtq1", MXFP4)}
        print(f"PASS mixed MXL1 TP{tp} rank={rank} rows={m} boundary={token}")


if __name__ == "__main__":
    import pqx_ext

    assert Path(ops.__file__).resolve().parent == Path("/pqx/src/vllm_pqx")
    assert Path(pqx_ext.__file__).resolve().parent == Path("/scratch/ext/pqx_ext")
    assert torch.cuda.get_allocator_backend() == "native"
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
