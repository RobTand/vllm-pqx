"""DSV4.1 source planes, local ownership and arithmetic at the two MoE boundaries."""

import functools
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from jsonschema import Draft202012Validator

import _native
from _checkpoint import MODEL, QCFG, configured, write
from _urtq1 import QUARTER, V11, payload, tensors
from test_dsv41 import FFN, PARTIAL, REFERENCE, ROLES, WO_A, grouped_layer
from test_urtq1_runtime import abi2, urtq_native
from vllm_pqx import dsv41_model as dm, ops, tp_spans
from vllm_pqx.runtime_contract import DSV41_NATIVE_CONTRACT, dsv41_moe_table_bytes, dsv41_native_bytes, stacked_launch_structure
from vllm_pqx.spec_ext import MX_TOKEN, MXFP4, MXFP8

BF = torch.bfloat16
SCALE = torch.float8_e8m0fnu
FP8 = torch.float8_e4m3fn
TAGS = {BF: "BF16", SCALE: "F8_E8M0", FP8: "F8_E4M3", torch.int8: "I8"}
SHARED = "layers.0.ffn.shared_experts.w2"


def test_solver_inventory():
    assert dsv41_native_bytes(MXFP4, 32, 32, wire=True) == 544
    assert dsv41_native_bytes(MXFP4, 32, 32) == 768
    assert dsv41_native_bytes(MXFP4, 5120, 2304) == 6266880
    assert dsv41_native_bytes(MXFP8, 6144, 25600) == 157440000
    assert dsv41_native_bytes("bf16", 6144, 25600) == 314572800
    assert dsv41_moe_table_bytes(1, 2, 3) == 196
    assert dsv41_moe_table_bytes(0, 384, 384) == 3072
    with pytest.raises(ValueError, match="EP=1"):
        dsv41_moe_table_bytes(0, 1, 384)
    with pytest.raises(ValueError, match="EP=1"):
        dsv41_moe_table_bytes(1, 2, 3, ep_size=2)
    assert stacked_launch_structure(("urtq1", MXFP8, "bf16")) == dict(
        admitted=True, reason=None, urtq_plans=1, plain_slots=1, native_leaves=1)
    assert not stacked_launch_structure((MXFP8, "fp8_e4m3"))["admitted"]
    with pytest.raises(ValueError, match="expert counts"):
        dsv41_moe_table_bytes(2, 1, 2)


def checkpoint(runtime, root, planes, formats, *, token=REFERENCE, mixed=True, capability=True, edit=None, tp=1):
    data = {key: (TAGS[t.dtype], list(t.shape), t.contiguous().view(torch.uint8).numpy().tobytes())
            for key, t in planes.items() if t.dtype in TAGS}
    for key, rate in formats.items():
        if type(rate) in (int, float):
            k, n = (32*tp, 32) if key.endswith(".w2") else (32, 32*tp)
            data.update(payload(key, k, n, rate, seed=9))

    def metadata(storage):
        for key, fmt in formats.items():
            if type(fmt) is str:
                storage[key].update(quant_format=fmt)
        if edit:
            edit(storage)

    tokens = ([token] if token else []) + (["per_expert_mixed_k"] if mixed else [])
    if capability and any(fmt in (MXFP4, MXFP8) for fmt in formats.values()):
        tokens.append(MX_TOKEN)
    quarter = any(type(rate) is float for rate in formats.values())
    if quarter:
        tokens.append(QUARTER)
    write(root, data, tokens=tokens, edit=metadata, changes=V11 if quarter else {}, config=dict(tie_word_embeddings=False))
    cfg = configured(runtime, root)
    cfg.joins_moe_fp32 = True
    return cfg, planes | tensors({k: t for k, t in data.items() if t[0] not in TAGS.values()})


def dense(name, matrix):
    n, k = matrix.shape
    scales = torch.arange(n * k // 1024, dtype=torch.uint8).reshape(n // 32, k // 32) % 4 + 125
    return {name + ".weight": matrix.to(FP8), name + ".scale": scales.view(SCALE)}


def packed(name, n=32, k=32, code=0x21):
    raw = torch.zeros(n, k // 2, dtype=torch.uint8)
    raw[:, ::16] = code
    scale = torch.full((n, k // 32), 126, dtype=torch.uint8)
    scale[::2, ::2] = 127
    return {name + ".weight": raw.view(torch.int8), name + ".scale": scale.view(SCALE)}


def project(x, weight, scale, out, *, routing=None, role=-1):
    """CPU stand-in for the tile kernel. Read only the selected expert from the actual slab."""
    if routing is None:
        factors = scale.view(SCALE).float().repeat_interleave(32, 0).repeat_interleave(32, 1)
        out.copy_(x.float() @ (weight.view(FP8).float() * factors).T)
        return
    offsets, experts, slots, count, topk = routing
    if slots is not None:
        assert int(count) == slots.numel() == 16*experts.numel()
        expanded = torch.full((out.shape[0] + 1,), -1, dtype=experts.dtype)
        expanded[slots.long()] = experts.repeat_interleave(16)
        experts = expanded[:-1]
    n, k = out.size(1) // (2 if role == 0 else 1), x.size(1)
    values, starts = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]), offsets.tolist()
    size, gap = n*k//2, ((n*k//2 + 255)//256)*256

    @functools.cache
    def matrix(expert, j):
        pos = starts[expert] + j*(gap + ((n*k//32 + 255)//256)*256)
        codes, factors = weight[pos:pos + size].long(), weight[pos + gap:pos + gap + n*k//32].view(SCALE).float()
        return (values[torch.stack((codes & 15, codes >> 4), -1)].view(-1, 32) * factors[:, None]).reshape(n, k)

    for i, expert in enumerate(experts.flatten().tolist()):
        if 0 <= expert < len(starts) and starts[expert] >= 0:
            for j in (2,) if role else (0, 1):
                y = matrix(expert, j) @ x[i // topk].float()
                out[i, (j % 2)*n:(j % 2 + 1)*n] = y.to(BF) if role == 1 else y


@pytest.fixture
def native(runtime, monkeypatch):
    def align(ids, block, groups, *, pad_sorted_ids):
        assert 0 <= ids.min() and ids.max() < groups and block == 16 and pad_sorted_ids
        order, experts = [], []
        for e in range(groups):
            rows = (ids.flatten() == e).nonzero().flatten().tolist()
            order += rows + [ids.numel()] * (-len(rows) % block)
            experts += [e] * ((len(rows) + block - 1) // block)
        return torch.IntTensor(order), torch.IntTensor(experts), torch.IntTensor([len(order)])

    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.moe_align_block_size", SimpleNamespace(moe_align_block_size=align))
    monkeypatch.setitem(sys.modules, "vllm_pqx.mx", SimpleNamespace(project=project))
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: _native.extension())
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1,), 1))
    return runtime


def routed(runtime, root, token, *, mapping=None, tp=1, rank=0, pure=False, rate=2, mixed=True, ep=1, edit=None):
    planes, formats = {}, {}
    for e in range(3):
        for role, code in zip(ROLES, (0x21, 0xB4, 0x53)):
            name = f"{FFN}.{e}.{role}"
            if e == 1 and not pure:
                formats[name] = rate
            else:
                formats[name] = MXFP4
                n, k = (32, 32*tp) if role == "w2" else (32*tp, 32)
                planes.update(packed(name, n, k, code=code if e == 0 else code ^ 0x80))
                if tp == 2:
                    scales = planes[name + ".scale"].view(torch.uint8)
                    scales.chunk(2, int(role == "w2"))[1].add_(1)
    if edit:
        edit(planes)
    cfg, stored = checkpoint(runtime, root, planes, formats, token=token, tp=tp, mixed=mixed)
    layer = runtime.experts(num_experts=3, topk=3, expert_map=mapping)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = ROLES
    layer.swiglu_limit = 10.0
    layer.moe_config.tp_rank, layer.moe_config.tp_size = rank, tp
    layer.moe_config.ep_size = ep
    layer.load_weights = lambda weights: pytest.fail(f"unexpected stock route {next(iter(weights))[0]}")
    method = cfg.get_quant_method(layer, FFN)
    method.create_weights(layer, layer.moe_config.num_local_experts, 32, 32, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(stored.items()))
    list(layer.load_weights((key.removeprefix(FFN + "."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    return layer, method, cfg, stored


@pytest.mark.parametrize("token", [REFERENCE, PARTIAL])
@pytest.mark.parametrize("a,b", [(1., 2.), (40., 0.), (0., 20.)])
def test_routed_native_terms_and_ownership(native, tmp_path, token, a, b):
    layer, method, cfg, data = routed(native, tmp_path, token, mapping=[2, 0, 1])
    ids = torch.tensor([[2, 0, 1]])
    weights = torch.tensor([[.317, .703, .481]])
    x = torch.arange(1, 33).view(1, -1).to(BF)
    x[0, 0], x[0, 1] = a, b
    total = torch.zeros(1, 32)
    for e, w in enumerate((.703, .481, .317)):
        if e == 1:
            def mat(r):
                return _native.matrix(*(data[f"{FFN}.1.{r}.{s}"] for s in ("ext.trellis", "su", "sv")))
            gate, up = [(x.float() @ mat(r)).to(BF).float() for r in ("w1", "w3")]
            down = mat("w2")
        else:
            # The two nonzero columns are the low and high nibbles. Odd rows use half the scale.
            s = torch.tensor([[1., .5] * 16])
            sign = 1 if e == 0 else -1
            gate, up = (.5*a + sign*b) * s, (2*a - sign*1.5*b) * s
            down = torch.zeros(32, 32)
            down[0], down[1] = 1.5 * s, sign*3 * s
        mid = (w * (torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10))).to(BF)
        y = mid.float() @ down
        total += y.to(BF).float() if token == REFERENCE else y
    assert ops.urtq1_dispatch_counts(layer) == {}
    got = method.apply(layer, x, weights, ids)
    assert got.dtype == torch.float32 and torch.equal(got, total)
    assert ops.urtq1_dispatch_counts(layer) == {c: dict(native=1, fallback=0, plain=0) for c in (MXFP4, "urtq1")}
    # Each 32x32 MX role holds 512 + 32 bytes. The slab rounds the second slot to 256.
    # Each URTQ1 role holds 256 + 64 + 64 bytes. It uses three 256-byte slots.
    assert ops.resident_bytes_by_device(layer) == {"cpu": 7108}
    routes = ops.urtq1_route_census(layer)
    assert routes == {MXFP4: dict(native=6, fallback=0, plain=0), "urtq1": dict(native=3, fallback=0, plain=0)}
    assert set(ops.urtq1_activation_census(layer)) == {f"{FFN}.1.{r}" for r in ROLES}
    for key, (state, kept, count) in cfg.rank_ledger().items():
        assert (state, kept) == ("held", 0 if key.endswith(".urtq1") else count)


@pytest.mark.parametrize("pure", [False, True])
def test_no_rank_local_presum_before_expert_reduction(native, tmp_path, pure):
    a, b, c = torch.tensor([2**24, 1, -(2**24)], dtype=torch.float32)
    assert (a + b + c).item() == 0 and (a + (b + c)).item() == 1
    for ep, placement in ((2, [0, -1, -1]), (2, [-1, 0, 1]), (2, None), (1, [-1, 0, 1])):
        with pytest.raises(ValueError, match="EP=1"):
            routed(native, tmp_path, REFERENCE, pure=pure, mapping=placement, ep=ep)


def test_mx_sums_in_global_id_order(native, tmp_path):
    def cancellation(planes):
        for e in range(3):
            for role in ROLES:
                key = f"{FFN}.{e}.{role}"
                planes[key + ".weight"][:, 0] = 10 if (e, role) == (2, "w2") else 2
                planes[key + ".scale"].view(torch.uint8).fill_(151 if role == "w2" and e != 1 else 127)

    layer, method, _, _ = routed(native, tmp_path, REFERENCE, pure=True, edit=cancellation)
    x = torch.ones(4, 32, dtype=BF)
    ids = torch.tensor([[1, 2, 0]]).expand(4, 3)
    weights = torch.cat((torch.eye(3), torch.ones(1, 3))) / torch.nn.functional.silu(torch.tensor(1.))
    y = method.apply(layer, x, weights, ids)
    assert torch.equal(y, torch.tensor([1, -(2**24), 2**24, 0]).view(-1, 1).expand_as(y))


def test_all_mx_has_no_trellis_plan(native, tmp_path):
    layer, method, _, _ = routed(native, tmp_path, REFERENCE, pure=True)
    assert layer._pqx_urtq1_plans == () and method._urtq_handle is None
    assert ops.resident_bytes_by_device(layer) == {"cpu": 6936}
    assert layer._pqx_moe_mx_offsets.tolist() == [0, 2304, 4608]
    assert ops.urtq1_dispatch_counts(layer) == {}
    method.apply(layer, torch.ones(1, 32, dtype=BF), torch.ones(1, 3), torch.arange(3)[None])
    assert ops.urtq1_dispatch_counts(layer) == {MXFP4: dict(native=1, fallback=0, plain=0)}


def test_prefill_agrees_with_decode_for_padded_slots(native, tmp_path):
    layer, method, _, _ = routed(native, tmp_path, REFERENCE, mapping=[1, 0, 2])
    ids = torch.tensor([[2, 0, 1], [0, -1, 2], [1, 2, -1]] * 7, dtype=torch.int32)
    weights = torch.tensor([[.25, .625, .125]]).expand_as(ids)
    x = torch.arange(21*32).view(21, 32).remainder(5).to(BF)
    expected = torch.cat([method.apply(layer, a, b, c) for a, b, c in zip(x.split(1), weights.split(1), ids.split(1))])
    assert expected.any() and torch.equal(method.apply(layer, x, weights, ids), expected)


@pytest.mark.parametrize("token", [REFERENCE, PARTIAL])
def test_mixed_capture_and_pass_bound(native, tmp_path, monkeypatch, token):
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1,), 8192))
    layer, method, _, _ = routed(native, tmp_path, token)
    assert method._urtq_handle.rows == 6144  # 2,048 tokens, three routes per token.
    x = torch.arange(2051*32).view(32, -1).remainder(13).to(BF).t()
    ids = torch.full((len(x), 3), -1)
    ids[::13] = ids[2047:] = torch.arange(3)
    weights = torch.tensor([[.125, .57, .305]]).expand_as(ids)
    args = layer._pqx_moe_slab_0, layer._pqx_moe_mx_offsets, 32, token == REFERENCE, method._urtq_handle.plan_id
    one_pass = ops._mx_moe_pass(x, ids, weights, *args)
    assert one_pass[:2048].any() and one_pass[2048:].any()
    seen = []
    single = ops._mx_moe_pass

    def observe(part, *rest):
        seen.append(len(part))
        return single(part, *rest)

    monkeypatch.setattr(ops, "_mx_moe_pass", observe)
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    ops.urtq1_dispatch_counts(layer, reset=True)
    got = method.apply(layer, x, weights, ids)
    assert seen == [2048, 3] and torch.equal(got, one_pass)
    assert ops.urtq1_dispatch_counts(layer) == {c: dict(native=2, fallback=0, plain=0) for c in (MXFP4, "urtq1")}
    for m in (0, 3, len(x)):
        fake = ops._mx_moe_fake(x[:m], ids[:m], weights[:m], *args)
        real = method.apply(layer, x[:m], weights[:m], ids[:m])
        assert fake.shape == real.shape == (m, 32) and fake.dtype == real.dtype == torch.float32
        assert fake.stride() == real.stride() == (32, 1)


def test_a_mixed_layer_finds_its_trellis_plan_by_its_slab(native, tmp_path, monkeypatch):
    """Two copies of a layer share the plan ID. Here the URTQ1 plan is the only plan of the call."""
    seen, run = [], _native.MoePlan.run_into
    (old, a, *_), (new, b, *_) = (routed(native, tmp_path, REFERENCE) for _ in range(2))
    handles = a._urtq_handle, b._urtq_handle
    assert handles[0].plan_id == handles[1].plan_id
    plans, call = [h.plan for h in handles], (new._pqx_moe_slab_0, b._mx_offsets.clone(), 32, True, handles[0].plan_id)
    monkeypatch.setattr(_native.MoePlan, "run_into", lambda self, *args: (seen.append(self), run(self, *args)))
    x, weights, ids = torch.ones(1, 32, dtype=BF), torch.ones(1, 3), torch.arange(3)[None]
    for layer, method, plan in ((old, a, plans[0]), (new, b, plans[1])):
        method.apply(layer, x, weights, ids)
        assert seen.pop() is plan and not seen
    del new, b, layer, method, handles
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_mxfp4_moe_fwd(x, ids, weights, *call)
    a.apply(old, x, weights, ids)
    assert seen.pop() is plans[0] and not seen


def test_short_capture_reserves_every_routed_slot(native, tmp_path, monkeypatch):
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1,), 7))
    layer, method, _, _ = routed(native, tmp_path, REFERENCE)
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    x = torch.ones(8, 32, dtype=BF)
    ids = torch.arange(3).expand(8, -1)
    assert method.apply(layer, x[:7], torch.ones(7, 3), ids[:7]).any()
    with pytest.raises(ValueError, match="capture bounds"):
        method.apply(layer, x, torch.ones(8, 3), ids)


def test_v11_tp2_mixed_expert_planes(native, abi2, tmp_path):
    layer, method, cfg, data = routed(native, tmp_path, PARTIAL, rank=1, tp=2, rate=1.75)
    schema = json.loads((Path(__file__).parents[1] / "docs/pqx_config.schema.json").read_text())
    Draft202012Validator(schema).validate(json.loads((tmp_path / QCFG).read_text()))
    plan = method._urtq_handle.plan
    assert plan.g2l.tolist() == [-1, 0, -1] and plan.topk == 1
    assert plan.tables[1][0, :, 0].tolist() == [7, 7, 7]
    for role in ROLES:
        for kind in ("weight", "scale"):
            key = f"{FFN}.0.{role}.{kind}"
            t = data[key].view(torch.uint8).chunk(2, int(role == "w2"))[1]
            assert torch.equal(getattr(layer, f"_pqx_moe_{role}_{kind}_0"), t)
            assert cfg.rank_ledger()[key] == ("held", t.numel(), 2*t.numel())
    assert ops.resident_bytes_by_device(layer) == {"cpu": 7108}
    x = torch.zeros(1, 32, dtype=BF)
    x[0, 0] = 1
    y = method.apply(layer, x, torch.tensor([[.73, 0., 0.]]), torch.tensor([[0, -1, -1]]))
    a, b = (.73 * torch.nn.functional.silu(torch.tensor([1., .5])) * torch.tensor([4., 2.])).to(BF).float()
    assert torch.equal(y, (1.5*a + 3*b) * torch.tensor([[1., 1.] * 16]))


def test_require_mixed_capability(native, tmp_path):
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        routed(native, tmp_path, REFERENCE, mixed=False)


def linear(cfg, layer, name, stored, k, n, *, size=1, rank=0, row=False, head=False):
    layer.tp_size, layer.tp_rank = size, rank
    method = layer.quant_method = cfg.get_quant_method(layer, name)
    method.create_weights(layer, k // size if row else k, [n if row else n // size], k, n, BF)
    for key, value in stored.items():
        param = getattr(layer, key.split(".")[-1])
        param.weight_loader(param, value)
    if head:
        logits = SimpleNamespace(head_dtype=BF)
        model = SimpleNamespace(language_model=SimpleNamespace(lm_head=layer, logits_processor=logits),
                                _pqx_config=cfg, _model_module=SimpleNamespace(PPMissingLayer=type(None)))
        dm._PqxDeepseekV41._fp32_logits(model)
        assert logits.head_dtype is None
    elif row:
        dm._fp32_output(layer, name)
    method.process_weights_after_loading(layer)
    return method


@pytest.mark.parametrize("fmt", [MXFP8, "bf16"])
def test_shared_down_keeps_fp32_partial(native, tmp_path, fmt):
    matrix = torch.zeros(32, 64)
    matrix[:, 0], matrix[:, 1], matrix[:, 32] = 1, 1, -1
    planes = dense(SHARED, matrix) if fmt == MXFP8 else {SHARED + ".weight": matrix.to(BF)}
    x = torch.zeros(1, 64, dtype=BF)
    x[0, 0], x[0, 1], x[0, 32] = 1, 2**-9, 1
    if fmt == MXFP8:
        planes[SHARED + ".scale"] = torch.full((1, 2), 127, dtype=torch.uint8).view(SCALE)
    parts = []
    for rank in range(2):
        cfg, data = checkpoint(native, tmp_path, planes, {SHARED: fmt})
        layer = native.linear.RowParallelLinear()
        method = linear(cfg, layer, SHARED, data, 64, 32, size=2, rank=rank, row=True)
        y = method.apply(layer, x.chunk(2, 1)[rank])
        assert y.dtype == torch.float32 and torch.equal(y, torch.full_like(y, (1 + 2**-9, -1)[rank]))
        assert ops.resident_bytes_by_device(layer) == {"cpu": 1025 if fmt == MXFP8 else 2048}
        parts.append(y)
    assert torch.equal(sum(parts), torch.full_like(y, 2**-9))


def test_mixed_groups_and_remote_discards(native, tmp_path):
    planes, fmt = {}, {}
    for g in range(8):
        name = f"{WO_A}.g{g}"
        fmt[name] = (MXFP8, 2, 2, "bf16")[g % 4]
        if fmt[name] == MXFP8:
            planes.update(dense(name, torch.eye(32) * (g + 1)))
        if fmt[name] == "bf16":
            planes[name + ".weight"] = torch.eye(32, dtype=BF) * (g + 1)
    cfg, data = checkpoint(native, tmp_path, planes, fmt)
    layer = grouped_layer(native, 2, 1)
    method = cfg.get_quant_method(layer, WO_A)
    method.create_weights(layer, 32, [128], 32, 256, BF)
    params = dict(layer.named_parameters())
    for key, t in data.items():
        param = params[key.removeprefix(WO_A + ".").replace("ext.trellis", "urtq1_trellis")]
        param.weight_loader(param, t)
    method.process_weights_after_loading(layer)
    x = torch.arange(1, 5).view(1, 4, 1).expand(2, 4, 32).to(BF)
    assert ops.urtq1_dispatch_counts(layer) == {}
    result = method.project(layer, x)
    assert ops.urtq1_dispatch_counts(layer) == {c: dict(native=1, fallback=0, plain=0) for c in (MXFP8, "urtq1")}
    assert (result[:, 0] == 1.25).all() and (result[:, 3] == 32).all()
    for g in (5, 6):
        w = _native.matrix(*(data[f"{WO_A}.g{g}.{s}"] for s in ("ext.trellis", "su", "sv")))
        assert torch.equal(result[:, g-4], (x[:, g-4].float() @ w).to(BF))
    assert set(cfg.discarded_keys) == {k for k in data if int(k.split(".g")[1][0]) < 4}
    assert ops.resident_bytes_by_device(layer) == {"cpu": 3841}
    assert ops.urtq1_route_census(layer) == {
        MXFP8: dict(native=1, fallback=0, plain=0), "bf16": dict(native=0, fallback=0, plain=1),
        "urtq1": dict(native=2, fallback=0, plain=0)}


@pytest.mark.parametrize("first", [True, False])
def test_fused_wqa_wkv_slot_order(native, tmp_path, first):
    q, kv = "layers.0.attn.wq_a", "layers.0.attn.wkv"
    mx, encoded = (q, kv) if first else (kv, q)
    cfg, data = checkpoint(native, tmp_path, dense(mx, torch.eye(32)), {mx: MXFP8, encoded: 2})
    layer = native.linear.MergedColumnParallelLinear()
    cfg.packed_modules_mapping = {"fused_wqa_wkv": ["wq_a", "wkv"]}
    method = cfg.get_quant_method(layer, "layers.0.attn.fused_wqa_wkv")
    method.create_weights(layer, 32, [32, 32], 32, 64, BF)
    for key, t in cfg.get_checkpoint_weight_mapper().apply(reversed(data.items())):
        param = getattr(layer, key.rsplit(".", 1)[1])
        param.weight_loader(param, t, int(key.startswith(kv)))
    method.process_weights_after_loading(layer)
    x = torch.eye(32, dtype=BF)
    w = _native.matrix(*(data[f"{encoded}.{s}"] for s in ("ext.trellis", "su", "sv"))).to(BF)
    assert torch.equal(method.apply(layer, x), torch.cat((x/4, w) if first else (w, x/4), dim=1))
    assert ops.urtq1_dispatch_counts(layer) == {c: dict(native=1, fallback=0, plain=0) for c in (MXFP8, "urtq1")}
    assert ops.resident_bytes_by_device(layer) == {"cpu": 1409}


def test_engram_keeps_paired_source_rows(native, tmp_path):
    name = "layers.14.engram.wkv"
    planes = dense(name, torch.eye(64))
    cfg, data = checkpoint(native, tmp_path, planes, {name: MXFP8})
    layer = native.linear.ColumnParallelLinear()
    method = linear(cfg, layer, name, data, 64, 64, size=2, rank=1)
    assert ops.resident_bytes_by_device(layer) == {"cpu": 2050}
    assert torch.equal(method.apply(layer, torch.eye(64, dtype=BF)), (torch.eye(64)[:, 32:] * 2).to(BF))
    assert ops.urtq1_dispatch_counts(layer, reset=True) == {MXFP8: dict(native=1, fallback=0, plain=0)}
    assert ops.urtq1_dispatch_counts(layer) == {}
    desc = cfg.checkpoint.leaves[name]
    header, length = tp_spans.read_safetensors_header(tmp_path / MODEL)
    spans = tp_spans.plan_leaf_spans(desc, header, length, axis="col", tp_size=2, tp_rank=1)
    assert [s.length_bytes for s in spans] == [2048, 2]
    schema = json.loads((Path(__file__).parents[1] / "docs/pqx_config.schema.json").read_text())
    Draft202012Validator(schema).validate(json.loads((tmp_path / QCFG).read_text()))
    assert DSV41_NATIVE_CONTRACT["routes"][MXFP8] == "native"


def test_bf16_head_keeps_unrounded_logits(native, tmp_path):
    cfg, data = checkpoint(native, tmp_path, {"lm_head.weight": torch.ones(32, 32, dtype=BF)}, {"lm_head": "bf16"})
    cfg.apply_vllm_mapper(dm.names_mapper())
    layer = native.head()
    method = linear(cfg, layer, "language_model.lm_head", data, 32, 32, head=True)
    x = torch.zeros(1, 32, dtype=BF)
    x[0, :2] = torch.tensor([1, 2**-9])
    y = method.apply(layer, x)
    assert y.dtype == torch.float32 and (y == 1 + 2**-9).all()
    assert ops.resident_bytes_by_device(layer) == {"cpu": 2048}


@pytest.mark.parametrize("compact", [False, True])
def test_only_explicit_bf16_uses_pqx(native, tmp_path, compact):
    raw, chosen = "layers.0.attn.indexer.wq_b", "layers.0.ffn.shared_experts.w2"
    named = chosen, "layers.0.attn.wq_b", "layers.2.attn.indexer.wq_b", "layers.1.engram.wkv"  # A compact URTQ1 release names each one.
    planes = {k + ".weight": torch.eye(32, dtype=BF) for k in (raw, *named, "lm_head")}
    cfg, _ = checkpoint(native, tmp_path, planes, dict.fromkeys(named, "bf16"))
    if compact:
        path = tmp_path / QCFG
        q = json.loads(path.read_text())
        storage = q.pop("tensor_storage")
        path.write_text(json.dumps(q | dict(leaf_defaults={"quant_format": "bf16"}, leaf_overrides={k: storage[k] for k in named})))
        cfg = configured(native, tmp_path)
        cfg.joins_moe_fp32 = True
    cfg.apply_vllm_mapper(dm.names_mapper())
    get = lambda name: cfg.get_quant_method(native.linear.ColumnParallelLinear(), dm.TEXT + name)
    assert all(isinstance(get(k), native.linear.UnquantizedLinearMethod) for k in (raw, *named[1:]))
    assert isinstance(get("layers.0.ffn.shared_experts.down_proj"), native.method)
    head = native.head()
    head.quant_method = cfg.get_quant_method(head, "language_model.lm_head")
    assert head.quant_method is None
    text = SimpleNamespace(lm_head=head, logits_processor=SimpleNamespace(head_dtype=BF))
    dm._PqxDeepseekV41._fp32_logits(SimpleNamespace(language_model=text, _pqx_config=cfg,
                                                     _model_module=SimpleNamespace(PPMissingLayer=type(None))))
    assert text.logits_processor.head_dtype == torch.float32


def test_dsv41_mapper_records_each_source_once(native, tmp_path):
    name = "layers.1.engram.wkv"
    planes = dense(name, torch.eye(32)) | {"lm_head.weight": torch.eye(32, dtype=BF)}
    cfg, data = checkpoint(native, tmp_path, planes, {name: MXFP8, "lm_head": "bf16"})
    cfg.apply_vllm_mapper(dm.names_mapper())

    class Stock(torch.nn.Module):
        def load_weights(self, weights):
            loaded = set()
            for key, tensor in dm.names_mapper().apply(weights):
                param = self.get_parameter(key)
                param.weight_loader(param, tensor)
                loaded.add(key)
            return loaded

    class Model(dm._PqxDeepseekV41, Stock):
        pass

    model = Model.__new__(Model)
    Stock.__init__(model)
    model._pqx_config, model._pqx_tables = cfg, {}
    for prefix in cfg.checkpoint.leaves:
        module = model
        for part in prefix.split("."):
            if not hasattr(module, part):
                cls = {"lm_head": native.head, "wkv": native.linear.ColumnParallelLinear}.get(part, torch.nn.Module)
                module.add_module(part, cls())
            module = getattr(module, part)
        module.quant_method = cfg.get_quant_method(module, prefix)
        module.quant_method.create_weights(module, 32, [32], 32, 32, BF)
    assert model.load_weights(data.items()) == {"language_model.lm_head.weight",
        "language_model.model.layers.1.engram.wkv.weight", "language_model.model.layers.1.engram.wkv.scale"}
    assert cfg.rank_ledger() == {key: ("held", t.numel(), t.numel()) for key, t in data.items()}
    assert ops.resident_bytes_by_device(model) == {"cpu": 3073}


@pytest.mark.parametrize("case,match", [("role", "invalid mxfp8_32x32 role"), ("grid", "scale grid"),
    ("missing", "scale grid"), ("capability", "undeclared"), ("boundary", "boundary"), ("low", "fields"),
    ("incomplete", "complete expert"), ("bias", "scale grid"), ("rotation", "fields")])
def test_reject_ambiguous_mx(native, tmp_path, case, match):
    name = "lm_head" if case == "role" else SHARED
    planes = dense(name, torch.eye(32))
    fmt = {name: MXFP8}
    if case == "grid":
        planes[name + ".scale"] = torch.zeros(32, 1, dtype=SCALE)
    if case == "missing":
        del planes[name + ".scale"]
    if case == "bias":
        planes[name + ".bias"] = torch.zeros(32, dtype=BF)
    if case == "incomplete":
        name = FFN + ".0.w1"
        planes, fmt = packed(name), {name: MXFP4}
    def edit(storage):
        if case == "low":
            storage[name]["activation_bits"] = 8
        if case == "rotation":
            storage[name]["rotation"] = {"kind": "hadamard"}
    with pytest.raises(ValueError, match=match):
        checkpoint(native, tmp_path, planes, fmt, edit=edit, token=None if case == "boundary" else REFERENCE, capability=case != "capability")


@pytest.mark.parametrize("peer", ["bf16", "fp8_e4m3"])
@pytest.mark.parametrize("mx_first", [False, True])
def test_metadata_refuses_unsupported_expert_peers(native, tmp_path, peer, mx_first):
    data, formats = {}, {}
    for e in range(2):
        for role in ROLES:
            name = f"{FFN}.{e}.{role}"
            if (e == 0) == mx_first:
                formats[name] = dict(quant_format=MXFP4)
                data[name + ".weight"] = "I8", [32, 16], bytes(512)
                data[name + ".scale"] = "F8_E8M0", [32, 1], bytes([127])*32
            elif peer == "bf16":
                formats[name] = dict(quant_format=peer)
                data[name + ".weight"] = "BF16", [32, 32], bytes(2048)
            else:
                formats[name] = dict(quant_format=peer, scale_strategy="channel")
                data[name + ".weight"] = "F8_E4M3", [32, 32], bytes(1024)
                data[name + ".weight_scale"] = "F32", [32, 1], bytes(128)
    write(tmp_path, data, tokens=[REFERENCE, MX_TOKEN, "native_fp8_fp4"], edit=lambda storage: storage.update(formats))
    with pytest.raises(ValueError, match="only URTQ1 peers"):
        configured(native, tmp_path)


@pytest.mark.parametrize("v11", [False, True])
@pytest.mark.parametrize("fmt", [MXFP4, MXFP8])
def test_schema_requires_boundary_and_plain_mx_override(tmp_path, v11, fmt):
    from _urtq1 import descriptor

    validator = Draft202012Validator(json.loads((Path(__file__).parents[1] / "docs/pqx_config.schema.json").read_text()))
    write(tmp_path, changes=V11 if v11 else {}, tokens=[MX_TOKEN, REFERENCE] + ([QUARTER] if v11 else []))
    q = json.loads((tmp_path / QCFG).read_text())
    del q["tensor_storage"]
    validator.validate(q)
    assert not validator.is_valid(dict(q, must_understand=[t for t in q["must_understand"] if t != REFERENCE]))
    for inherited in (False, True):
        q["leaf_defaults"] = {"quant_format": fmt} if inherited else {}
        mx = {} if inherited else {"quant_format": fmt}
        q["leaf_overrides"] = {"other": descriptor(1.75 if v11 else 2), SHARED: mx}
        validator.validate(q)
        for key, value in (("activation_bits", 16), ("activation_format", "bf16"), ("rotation", {"kind": "none"})):
            mx[key] = value
            assert not validator.is_valid(q)
            del mx[key]


@pytest.mark.parametrize("fmt,lo,hi", [(MXFP4, 1, 252), (MXFP8, 3, 246)])
def test_scale_code_endpoints(native, tmp_path, fmt, lo, hi):
    from vllm_pqx.native_dispatch import load_mx_shard

    if fmt == MXFP4:
        _, _, cfg, data = routed(native, tmp_path, REFERENCE)
        name = FFN + ".0.w1"
    else:
        name = SHARED
        cfg, data = checkpoint(native, tmp_path, dense(name, torch.eye(32)), {name: MXFP8})
    leaf = cfg.checkpoint.leaves[name]
    plane = data[name + ".scale"]
    for code in (lo, hi, lo - 1, hi + 1):
        plane.view(torch.uint8).fill_(code)
        args = (plane, plane, leaf, "scale", 0, [(0, 32)])
        if code in (lo, hi):
            assert (load_mx_shard(*args) == code).all()
        else:
            with pytest.raises(ValueError, match="unsafe UE8M0"):
                load_mx_shard(*args)


@pytest.mark.parametrize("kind", ["scale", "weight"])
def test_refuse_nan_before_binding(native, tmp_path, kind):
    planes = dense(SHARED, torch.eye(32))
    planes[SHARED + "." + kind].view(torch.uint8)[0, 0] = 255
    cfg, data = checkpoint(native, tmp_path, planes, {SHARED: MXFP8})
    layer = native.linear.RowParallelLinear()
    with pytest.raises(ValueError, match="unsafe UE8M0|non-finite"):
        linear(cfg, layer, SHARED, data, 32, 32, row=True)
    assert ops.urtq1_route_census(layer) == {}


@pytest.fixture
def reference_boundary_v2(native, abi2, monkeypatch):
    # Use the ABI 2 tile decoder with the reference boundary arithmetic.
    class ReferenceV2(abi2.Urtq1MoePlanV2):
        expert = _native.MoePlan.expert
        run_into = _native.MoePlan.run_into

        def __init__(self, *args, k4, reference, round_expert_bf16):
            super().__init__(*args, k4=k4, reference=reference, round_expert_bf16=round_expert_bf16)
            self.reference, self.rounds = reference, round_expert_bf16

    monkeypatch.setattr(abi2, "Urtq1MoePlanV2", ReferenceV2)
    return abi2


def test_sm121_gate_artifacts_on_cpu(reference_boundary_v2, tmp_path):
    import check_dsv41_sm121 as gate

    for tp, rank in ((1, 0), (2, 0), (2, 1)):
        gate.routed(tmp_path, tp, rank, "cpu")
    gate.projections(tmp_path, "cpu")
