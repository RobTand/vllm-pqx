import math
import re
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_pqx import ops, spec
from vllm_pqx.spec_ext import URTQ1_MARKER, Urtq1LeafPlan

from _checkpoint import configured, dense, write
from _urtq1 import QUARTER, V11, checkpoint, descriptor, payload, tensors
from test_urtq1_runtime import ALL_RATES, Q_VALUES, LinearV2, MoeV2, abi2, urtq_native

PARENTS = {"model.layers.0.conv.conv.weight": ("BF16", [128, 1, 3], bytes(768)),
           "model.layers.2.feed_forward.expert_bias": ("F32", [2], bytes(8))}
PREFIX = "mlp.experts"
DEFAULT = ("gate_proj", "up_proj", "down_proj")
LFM = ("w1", "w3", "w2")
UNIFORM = [(3, 3), (3, 3)]
MIXED = [(4, 3), (2.5, 4)]
SLAB = "_pqx_moe_slab_"
PLANES = ("trellis", "suh", "svh")


def expert_data(rates=UNIFORM, names=DEFAULT, prefix=PREFIX):
    return {key: value for e, (gu, down) in enumerate(rates)
            for proj, k in zip(names, (gu, gu, down)) if proj
            for key, value in dense(f"{prefix}.{e}.{proj}", k).items()}


def _urtq1_leaf(name, k, d, n, *, scale_dtype="fp16"):
    k2 = int(round(2 * k))
    rot = dict(kind="none", block_size=0, sides="none", scale_dtype=scale_dtype)
    tokens = frozenset({"urtq1", "custom_rotation"} | ({"bf16_scales"} if scale_dtype == "bf16" else set()))
    plan = Urtq1LeafPlan(d, n, k2, 8 * k2, scale_dtype, tokens)
    return spec.LeafSpec(
        name, "urtq1", k, d, n, logical_shape=(d, n),
        trellis_suffix="ext.trellis", su_suffix="su", sv_suffix="sv",
        rotation=rot, plan=plan,
    )


def make_method(layer, rates=UNIFORM, names=DEFAULT, **kwargs):
    from vllm_pqx.moe import PqxMoEMethod

    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = names
    moe = layer.moe_config
    width = moe.intermediate_size_per_partition * moe.tp_size
    hidden = moe.hidden_dim
    leaves = {}
    for e, (gu, down) in enumerate(rates):
        for proj, k in zip(names, (gu, gu, down)):
            if proj:
                name = f"{PREFIX}.{e}.{proj}"
                d, n = (width, hidden) if proj == names[2] else (hidden, width)
                leaves[name] = _urtq1_leaf(name, k, d, n)
    return PqxMoEMethod(moe, leaves, prefix=PREFIX, **kwargs)


def create(layer, method, dtype=torch.bfloat16):
    c = layer.moe_config
    method.create_weights(layer, c.num_local_experts, c.hidden_dim,
                          c.intermediate_size_per_partition, dtype)


def send(layer, e, sid, kind, value):
    name = ("w2_" if sid == "w2" else "w13_") + kind
    p = getattr(layer, name)
    return p.weight_loader(param=p, loaded_weight=value, weight_name=name,
                           shard_id=sid, expert_id=e, return_success=True)


def load(layer, method, rates=UNIFORM, dtype=torch.bfloat16):
    create(layer, method, dtype=dtype)
    c = layer.moe_config
    width = c.tp_size * c.intermediate_size_per_partition
    hidden = c.hidden_dim
    marker = torch.tensor(URTQ1_MARKER, dtype=torch.int32)
    for e, (gu, down) in enumerate(rates):
        local = layer._map_global_expert_id_to_local_expert_id(e) != -1
        for sid, k in zip(("w1", "w3", "w2"), (gu, gu, down)):
            if sid == "w3" and not c.is_act_and_mul:
                continue
            d, n = (width, hidden) if sid == "w2" else (hidden, width)
            shape = (d // 16, n // 16, int(16 * k))
            t = torch.arange(d * n // 256 * shape[-1], dtype=torch.int32).short().view(shape)
            assert send(layer, e, sid, "urtq1_trellis", t) is local
            assert send(layer, e, sid, "su", torch.arange(d + 1, dtype=torch.half)[1:]) is local
            assert send(layer, e, sid, "sv", torch.arange(n + 1, dtype=torch.half)[1:]) is local
            assert send(layer, e, sid, "urtq1", marker) is local
    method.process_weights_after_loading(layer)


class _FakeUrtq1MoePlan:
    def __init__(self, trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit):
        self.trellises, self.su, self.sv = list(trellises), list(su), list(sv)
        self.codec, self.k2, self.rotation = list(codec), list(k2), list(rotation)
        self.g2l, self.h, self.i, self.topk = g2l, h, i, topk
        self.activation, self.limit = activation, limit
        self.roles = 2 if activation == "relu2_no_mul" else 3
        self.experts = sum(e != -1 for e in g2l.tolist())
        self.tables = [
            torch.empty((self.experts, self.roles, 3), dtype=torch.int64, device=g2l.device),
            torch.empty((self.experts, self.roles, 6), dtype=torch.int32, device=g2l.device),
            torch.empty((self.experts,), dtype=torch.int32, device=g2l.device),
        ]
        self.calls = []

    def workspace_bytes(self, rows):
        return 0

    def resident_tensors(self):
        return [*self.trellises, *self.su, *self.sv, self.g2l, *self.tables]

    def run_into(self, x, ids, weights, out, work):
        self.calls.append((tuple(x.shape), tuple(ids.shape), x.dtype, self.activation, self.limit))
        result = torch.zeros_like(out, dtype=torch.float32)
        for row, routes in enumerate(ids.tolist()):
            for j, e in enumerate(routes):
                if not 0 <= e < self.g2l.numel():
                    continue
                local = self.g2l[e].item()
                w = float(weights[row, j].item())
                if local < 0 or w == 0.0:
                    continue
                if self.activation == "silu" and self.limit:
                    g, u = x[row].float(), x[row].float().flip(-1)
                    act = nn.functional.silu(g.clamp(max=self.limit)) * u.clamp(-self.limit, self.limit)
                    result[row].add_(act * w)
                else:
                    k_sum = sum(self.k2[local * self.roles:(local + 1) * self.roles]) / 2.0
                    result[row].add_(x[row].float() * w * k_sum)
        out.copy_(result)


@pytest.fixture
def urtq_moe(monkeypatch):
    plans = []

    def make_plan(*args, **kwargs):
        plan = _FakeUrtq1MoePlan(*args, **kwargs)
        plans.append(plan)
        return plan

    ext = SimpleNamespace(
        URTQ1_ABI_VERSION=1,
        urtq1_target=lambda index: "sm_121a",
        Urtq1MoePlan=make_plan,
        plans=plans,
    )
    monkeypatch.setitem(sys.modules, "pqx_ext", ext)
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    return ext


@pytest.mark.parametrize("suffix", ["expert_bias", "e_score_correction_bias"])
def test_router_bias(tmp_path, suffix):
    key = "router." + suffix
    data = {key: ("F32", [2], bytes(8))}
    spec.load_and_validate_checkpoint(write(tmp_path, data))
    with pytest.raises(ValueError, match=suffix):
        spec.load_and_validate_checkpoint(write(tmp_path, {key: ("F32", [1, 2], bytes(8))}))
    data["router.weight"] = ("BF16", [2, 128], bytes(512))
    if suffix == "e_score_correction_bias":
        data["router.bias"] = ("F16", [2], bytes(4))
        spec.load_and_validate_checkpoint(write(tmp_path, data))
        data[key] = ("F16", [3], bytes(6))
    with pytest.raises(ValueError, match=suffix):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


def test_lfm25_consumption(runtime, tmp_path):
    dense_ff, routed_ff = (f"model.layers.{i}.feed_forward" for i in (0, 2))
    data = dense(dense_ff + ".w1") | dense(dense_ff + ".w3")
    data[routed_ff + ".gate.weight"] = ("BF16", [2, 128], bytes(512))
    data.update(expert_data(prefix=routed_ff + ".experts", names=LFM))
    data.update(PARENTS)
    cfg = configured(runtime, write(tmp_path, data))
    rename = {".conv.": ".short_conv."}
    cfg.apply_vllm_mapper(runtime.mapper(orig_to_new_substr=rename))
    model = nn.Module()
    model.model = nn.Module()
    model.model.hf_to_vllm_mapper = runtime.mapper(
        orig_to_new_substr=rename | {"expert_bias": "gate.e_score_correction_bias"})
    layers = model.model.layers = nn.ModuleList(nn.Module() for _ in range(3))
    layers[0].short_conv = nn.Module()
    layers[0].short_conv.conv = nn.Conv1d(128, 128, 3, groups=128, bias=False)
    layers[0].feed_forward = nn.Module()
    w13 = layers[0].feed_forward.w13 = runtime.linear.MergedColumnParallelLinear()
    assert len(cfg.get_quant_method(w13, dense_ff + ".w13").leaf_specs) == 2
    ff = layers[2].feed_forward = nn.Module()
    ff.gate = nn.Linear(128, 2, bias=False)
    ff.experts = nn.Module()
    ff.experts.routed_experts = runtime.experts()
    bias = ff.gate.e_score_correction_bias = nn.Parameter(torch.zeros(2))
    ff.experts.routed_experts.e_score_correction_bias = bias
    layer = ff.experts.routed_experts
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = LFM
    method = cfg.get_quant_method(layer, routed_ff + ".experts")
    assert not method.is_monolithic and not method.supports_eplb
    assert method.get_fused_moe_quant_config(layer) is None
    cfg.verify_complete_consumption(model)
    del ff.gate.e_score_correction_bias
    with pytest.raises(ValueError, match="feed_forward"):
        cfg.verify_complete_consumption(model)
    ff.gate.e_score_correction_bias = bias
    del layers[0].short_conv.conv
    with pytest.raises(ValueError, match="short_conv.conv"):
        cfg.verify_complete_consumption(model)


@pytest.mark.parametrize("names", [DEFAULT, LFM])
@pytest.mark.parametrize("pair", [(3, 3), (2.5, 4)])
def test_uniform(runtime, urtq_moe, names, pair):
    layer = runtime.experts()
    rates = [pair] * 2
    method = make_method(layer, rates, names)
    load(layer, method, rates)
    assert not method.is_mixed
    assert all(not p.numel() and not p.requires_grad for p in layer.parameters())
    assert all(not key.startswith("_pqx") for key in layer.state_dict())
    plan = urtq_moe.plans[-1]
    x = torch.ones(4, 128, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0]], dtype=torch.int32).expand(4, -1)
    rw = torch.ones(4, 2)
    assert method.apply(layer, x[:0], rw[:0], ids[:0]).shape == (0, 128)
    out = method.apply(layer, x, rw, ids)
    want_scalar = 2 * (2 * pair[0] + pair[1])
    assert out.dtype == torch.bfloat16 and out.shape == (4, 128) and (out == want_scalar).all()
    assert plan.k2 == [int(2 * pair[0]), int(2 * pair[0]), int(2 * pair[1])] * 2


def test_mixed(runtime, urtq_moe, tmp_path):
    data = expert_data(MIXED)
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        configured(runtime, write(tmp_path, data))
    cfg = configured(runtime, write(tmp_path, data, tokens=("per_expert_mixed_k",)))
    layer = runtime.experts()
    method = cfg.get_quant_method(layer, PREFIX)
    load(layer, method, MIXED)
    assert method.is_mixed
    plan = urtq_moe.plans[-1]
    assert method.rates == [(8, 6), (5, 8)]
    assert plan.k2 == [8, 8, 6, 5, 5, 8]
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, -1], [-1, 5]], dtype=torch.int32)
    rw = torch.tensor([[0.5, 0.25], [1.0, 0.5], [0.5, 0.5]])
    out = method.apply(layer, x, rw, ids)
    # Expert 0 k-sum = 4+4+3 = 11, Expert 1 k-sum = 2.5+2.5+4 = 9.
    assert out[0, 0].item() == pytest.approx(0.5 * 11 + 0.25 * 9)
    assert out[1, 0].item() == pytest.approx(9.0)
    assert (out[2] == 0).all()


def test_ep(runtime, urtq_moe):
    layer = runtime.experts(4, expert_map=[1, -1, 0, -1])
    rates = UNIFORM * 2
    method = make_method(layer, rates)
    load(layer, method, rates)
    assert layer._pqx_moe_g2l.tolist() == [1, -1, 0, -1]
    plan = urtq_moe.plans[-1]
    assert plan.experts == 2 and plan.g2l.tolist() == [1, -1, 0, -1]
    x = torch.ones(3, 128, dtype=torch.half)
    out = method.apply(layer, x, torch.ones(3, 2), torch.tensor([[0, 1], [2, 3], [-1, 4]]))
    assert out[0, 0].item() == pytest.approx(9.0) and out[1, 0].item() == pytest.approx(9.0) and (out[2] == 0).all()
    assert send(layer, 1, "w1", "urtq1", None) is False


def test_tp(runtime, urtq_moe):
    layer = runtime.experts()
    layer.moe_config.tp_size, layer.moe_config.tp_rank = 2, 1
    method = make_method(layer)
    load(layer, method)
    for role in ("w1", "w3", "w2"):
        trellis = getattr(layer, f"_pqx_moe_{role}_trellis_0")
        assert trellis.is_contiguous() and trellis.shape == (8, 8, 48)
        assert trellis[0, 0, 0] == (3072 if role == "w2" else 384)
        for side in ("suh", "svh"):
            scale = getattr(layer, f"_pqx_moe_{role}_{side}_0")
            assert scale.shape == (128,)
            assert scale[0] == (129 if (side == "suh") == (role == "w2") else 1)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("ep", [False, True])
def test_mixed_tp(runtime, urtq_moe, size, ep):
    rates = MIXED * (2 if ep else 1)
    mapping = [1, -1, -1, 0] if ep else [0, 1]
    width = 256
    for rank in range(size):
        layer = runtime.experts(len(rates), expert_map=mapping if ep else None)
        c = layer.moe_config
        c.tp_size, c.tp_rank, c.ep_size = size, rank, 2 if ep else 1
        c.intermediate_size_per_partition = width
        method = make_method(layer, rates)
        load(layer, method, rates)
        assert layer._pqx_ready and layer._pqx_moe_g2l.tolist() == mapping
        plan = urtq_moe.plans[-1]
        assert plan.i == width and plan.experts == 2
        start = rank * width
        for local in range(2):
            gu, down = rates[mapping.index(local)]
            for role, k in (("w1", gu), ("w3", gu), ("w2", down)):
                row = role == "w2"
                words = int(16 * k)
                d, n = (size * width, 128) if row else (128, size * width)
                b = torch.arange(d * n // 256 * words, dtype=torch.int32).short().view(d // 16, n // 16, words)
                tiles = slice(start // 16, (start + width) // 16)
                expected = {"trellis": b[tiles] if row else b[:, tiles]}
                for suffix, split in (("suh", row), ("svh", not row)):
                    first, count = (start, width) if split else (0, 128)
                    expected[suffix] = torch.arange(first + 1, first + count + 1, dtype=torch.half)
                for suffix, value in expected.items():
                    t = getattr(layer, f"_pqx_moe_{role}_{suffix}_{local}")
                    assert torch.equal(t, value) and t.is_contiguous()


@pytest.mark.parametrize("size,rank", [(True, 0), (1, False), (0, 0), (-1, 0), (2, -1), (2, 2)])
def test_invalid_tp(runtime, size, rank):
    layer = runtime.experts()
    layer.moe_config.tp_size, layer.moe_config.tp_rank = size, rank
    with pytest.raises(ValueError, match="tp_rank=.*tp_size="):
        create(layer, make_method(layer))


def test_unaligned_tp(runtime):
    layer = runtime.experts()
    layer.moe_config.tp_size, layer.moe_config.intermediate_size_per_partition = 2, 24
    with pytest.raises(ValueError, match="urtq1_unaligned_shard"):
        create(layer, make_method(layer))


def test_gateless_and_gelu(runtime, urtq_moe):
    layer = runtime.experts()
    layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
    layer.moe_config.is_act_and_mul = False
    method = make_method(layer, names=("up_proj", None, "down_proj"))
    load(layer, method)
    assert not method.gated and method.act_id == 2
    assert urtq_moe.plans[-1].activation == "relu2_no_mul" and urtq_moe.plans[-1].roles == 2
    x = torch.ones(1, 128, dtype=torch.half)
    out = method.apply(layer, x, torch.ones(1, 2), torch.tensor([[0, 1]]))
    assert out.shape == (1, 128) and (out == 12).all()

    gelu_layer = runtime.experts()
    gelu_layer.moe_config.activation = "gelu_tanh"
    gelu_method = make_method(gelu_layer)
    load(gelu_layer, gelu_method)
    assert gelu_method.act_id == 1 and urtq_moe.plans[-1].activation == "gelu_tanh"


@pytest.mark.parametrize("names", [DEFAULT, LFM])
def test_split_gate_up(runtime, urtq_moe, tmp_path, names):
    data = expert_data(names=names)
    up_name = f"{PREFIX}.0.{names[1]}"
    split_data = data | dense(up_name, 4)
    # Without split_gate_up_k token, checkpoint validation refuses.
    with pytest.raises(ValueError, match="split_gate_up_k"):
        spec.load_and_validate_checkpoint(write(tmp_path, split_data))
    # With split_gate_up_k (and per_expert_mixed_k because expert 0 up_proj differs from expert 1 up_proj), admitted!
    cfg = configured(runtime, write(tmp_path, split_data, tokens=("split_gate_up_k", "per_expert_mixed_k")))
    layer = runtime.experts()
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = names
    method = cfg.get_quant_method(layer, PREFIX)
    assert method.shards["w1", 0][0].bits_per_weight == 3 and method.shards["w3", 0][0].bits_per_weight == 4


@pytest.mark.parametrize("field,value", [
    ("activation", "gelu"), ("activation", "swigluoai"), ("activation", "relu2"),
    ("apply_router_weight_on_input", True), ("has_bias", True), ("enable_eplb", True),
    ("swiglu_alpha", 1), ("swiglu_beta", 0)])
def test_unsupported(runtime, field, value):
    layer = runtime.experts()
    setattr(layer if hasattr(layer, field) else layer.moe_config, field, value)
    with pytest.raises(NotImplementedError, match=field):
        create(layer, make_method(layer))


@pytest.mark.parametrize("case", ["bias", "missing"])
def test_invalid_expert_group(runtime, tmp_path, case):
    data = expert_data()
    name = PREFIX + ".0.gate_proj"
    if case == "bias":
        data[name + ".bias"] = ("F16", [128], bytes(256))
    else:
        for key in dense(name):
            del data[key]
    cfg = configured(runtime, write(tmp_path, data))
    with pytest.raises((ValueError, NotImplementedError), match=case):
        cfg.get_quant_method(runtime.experts(), PREFIX)
    assert not cfg._claimed_leaves and not cfg._claimed_modules


def test_shard_errors(runtime):
    layer = runtime.experts()
    method = make_method(layer)
    create(layer, method)
    with pytest.raises(ValueError, match="missing"):
        method.process_weights_after_loading(layer)
    with pytest.raises(ValueError, match="ready"):
        method.apply(layer, torch.empty(0, 128), None, None)
    with pytest.raises(ValueError, match="shard"):
        layer.w13_su.weight_loader(layer.w13_su, None, shard_id="w2", expert_id=0)
    for kind, t in (("urtq1", torch.tensor(0, dtype=torch.int32)),
                    ("urtq1", torch.tensor([URTQ1_MARKER], dtype=torch.int32)),
                    ("su", torch.ones(128)), ("su", torch.ones(127, dtype=torch.half)),
                    ("su", torch._neg_view(torch.ones(128, dtype=torch.half))),
                    ("urtq1_trellis", torch.ones(8, 8, 64, dtype=torch.int16))):
        with pytest.raises(ValueError, match="urtq1|su|trellis"):
            send(layer, 0, "w1", kind, t)
    assert send(layer, 0, "w1", "sv", torch.ones(128, dtype=torch.half))
    with pytest.raises(ValueError, match="duplicate"):
        send(layer, 0, "w1", "sv", torch.ones(128, dtype=torch.half))


def test_inputs(runtime, urtq_moe):
    layer = runtime.experts()
    layer.moe_config.activation = "gelu_tanh"
    method = make_method(layer)
    load(layer, method)
    x = torch.ones(1, 128, dtype=torch.half)
    ids, rw = torch.tensor([[0, 1]]), torch.ones(1, 2)
    for args in ((x.float(), rw, ids), (x[:, :-1], rw, ids), (x[0], rw, ids),
                 (x, rw, ids[:0]), (x, rw[:, :1], ids), (x, rw[:, :1], ids[:, :1])):
        with pytest.raises(ValueError):
            method.apply(layer, *args)
    out = method.apply(layer, x, rw, ids)
    assert out.shape == (1, 128)


def test_invalid_shapes(runtime):
    layer = runtime.experts()
    layer.moe_config.hidden_dim = 126
    with pytest.raises(ValueError, match="shape|urtq1_unaligned_shard"):
        create(layer, make_method(layer))
    layer = runtime.experts()
    method = make_method(layer)
    layer.moe_config.hidden_dim = 256
    with pytest.raises(ValueError, match="shape"):
        create(layer, method)
    layer = runtime.experts(expert_map=[0, 0])
    with pytest.raises(ValueError, match="expert map"):
        create(layer, make_method(layer))


def test_expert_markers(runtime, tmp_path, monkeypatch):
    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    method = cfg.get_quant_method(layer, PREFIX)
    create(layer, method)
    marker = torch.tensor(URTQ1_MARKER, dtype=torch.int32)
    for bad in (marker.long(), marker + 1, marker.reshape(1), torch._neg_view(marker)):
        with pytest.raises(ValueError, match=r"\.urtq1 invalid"):
            send(layer, 0, "w1", "urtq1", bad)
    assert not cfg.written_keys and not method.loaded
    monkeypatch.setattr(ops, "load_shard", lambda *args: pytest.fail("unexpected marker copy"))
    for expert in range(2):
        for role, proj in zip(("w1", "w3", "w2"), DEFAULT):
            assert send(layer, expert, role, "urtq1", marker)
            assert (role, "urtq1", expert) in method.loaded
            group = "w2" if role == "w2" else "w13"
            assert cfg.written_keys[f"{PREFIX}.{expert}.{proj}.urtq1"] == (f"{PREFIX}.{group}_urtq1", role)
    assert not any("_urtq1_" in name for name, _ in layer.named_buffers(remove_duplicate=False))


def test_expert_writes(runtime, tmp_path, urtq_moe):
    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    method = cfg.get_quant_method(layer, PREFIX)
    load(layer, method)
    assert cfg.written_keys.keys() == expert_data().keys()
    cfg.verify_complete_consumption(layer, require_writes=True)


def aligned(nbytes):
    return -(-nbytes // 256) * 256


def slab_owners(layer, method):
    """Map each slab index to the (start, end, key) byte spans of the planes it holds."""
    slabs = [b for name, b in layer.named_buffers() if name.startswith(SLAB)]
    owners = {}
    for key, view in method._plane_views.items():
        start = view.data_ptr()
        end = start + view.numel() * view.element_size()
        hits = [i for i, b in enumerate(slabs) if b.data_ptr() <= start and end <= b.data_ptr() + b.numel()]
        assert len(hits) == 1 and (start - slabs[hits[0]].data_ptr()) % 256 == 0 and view.is_contiguous(), key
        assert view.device.type != "cuda" or start % 256 == 0, key
        assert view.untyped_storage().data_ptr() == slabs[hits[0]].untyped_storage().data_ptr()
        assert getattr(layer, "_pqx_moe_{}_{}_{}".format(*key)) is view
        owners.setdefault(hits[0], []).append((start, end, key))
    for spans in owners.values():
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    names = {name for name, _ in layer.named_buffers(remove_duplicate=False)} | layer.state_dict().keys()
    assert not any(re.fullmatch(r"_pqx_moe_w[123]_(trellis|suh|svh)_[0-9]+", name) for name in names)
    assert not any(name.startswith(SLAB) for name in layer.state_dict())
    return slabs, owners


@pytest.mark.parametrize("case", ["uniform", "mixed", "tp", "ep", "gateless"])
def test_slab_arena(runtime, urtq_moe, case):
    layer = runtime.experts(4, expert_map=[1, -1, 0, -1]) if case == "ep" else runtime.experts()
    rates = MIXED if case == "mixed" else UNIFORM * (2 if case == "ep" else 1)
    names = DEFAULT
    if case == "tp":
        layer.moe_config.tp_size, layer.moe_config.tp_rank = 2, 1
    if case == "gateless":
        layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
        layer.moe_config.is_act_and_mul = False
        names = ("up_proj", None, "down_proj")
    method = make_method(layer, rates, names)
    load(layer, method, rates)
    roles = ("w1", "w2") if case == "gateless" else ("w1", "w3", "w2")
    assert method._plane_views.keys() == {(r, p, i) for r in roles for p in PLANES for i in range(2)}
    slabs, owners = slab_owners(layer, method)
    assert len(slabs) == 1 and slabs[0].numel() == sum(aligned(e - s) for s, e, _ in owners[0])


def test_slab_buffer_count(runtime, urtq_moe):
    layer = runtime.experts(32)
    rates = UNIFORM * 16
    method = make_method(layer, rates)
    load(layer, method, rates)
    slabs, owners = slab_owners(layer, method)
    assert len(slabs) == 1 and len(owners[0]) == len(method._plane_views) == 32 * 3 * len(PLANES)
    small = runtime.experts()
    load(small, make_method(small))
    assert len(dict(layer.named_buffers())) == len(dict(small.named_buffers()))


def test_single_exact_slab_no_chunk_cap(runtime, urtq_moe):
    layer = runtime.experts(32)
    rates = UNIFORM * 16
    method = make_method(layer, rates)
    load(layer, method, rates)
    slabs, owners = slab_owners(layer, method)
    assert len(slabs) == 1 and list(owners) == [0]
    spans = owners[0]
    used = sum(aligned(e - s) for s, e, _ in spans)
    assert slabs[0].numel() == used
    trellis = torch.arange(3072, dtype=torch.int32).short().view(8, 8, 48)
    scale = torch.arange(129, dtype=torch.half)[1:]
    for _, _, key in spans:
        assert torch.equal(method._plane_views[key], trellis if key[1] == "trellis" else scale)


def test_expert_map_mutation_rejected(runtime, urtq_moe):
    layer = runtime.experts(2, expert_map=[0, 1])
    method = make_method(layer, MIXED)
    create(layer, method)
    marker = torch.tensor(URTQ1_MARKER, dtype=torch.int32)
    for e, (gu, down) in enumerate(MIXED):
        for role, k in (("w1", gu), ("w3", gu), ("w2", down)):
            send(layer, e, role, "urtq1_trellis", torch.zeros(8, 8, int(16 * k), dtype=torch.int16))
            send(layer, e, role, "su", torch.ones(128, dtype=torch.half))
            send(layer, e, role, "sv", torch.ones(128, dtype=torch.half))
            send(layer, e, role, "urtq1", marker)
    layer.expert_map = [1, 0]
    with pytest.raises(ValueError, match="expert map"):
        method.process_weights_after_loading(layer)
    assert not layer._pqx_ready and not method._ready
    layer2 = runtime.experts(2, expert_map=[0, 1])
    method2 = make_method(layer2, MIXED)
    create(layer2, method2)
    layer2.expert_map = [1, 0]
    with pytest.raises(ValueError, match="expert map"):
        send(layer2, 0, "w1", "urtq1", marker)


@pytest.mark.parametrize("value", [-1.0, True, False, math.nan, math.inf, 1e-46, 1e40, "10.0", [10.0], "conflict"])
def test_invalid_swiglu_limit(runtime, tmp_path, value):
    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    layer.swiglu_limit = 10.0 if value == "conflict" else value
    if value == "conflict":
        layer.moe_config.swiglu_limit = 7.0
    with pytest.raises(ValueError, match="conflicting swiglu_limit|limit="):
        cfg.get_quant_method(layer, PREFIX)
    assert not cfg._claimed_leaves and not cfg._claimed_modules


@pytest.mark.parametrize("activation", ["gelu_tanh", "relu2_no_mul"])
def test_swiglu_limit_requires_silu(runtime, activation):
    layer = runtime.experts()
    gated = activation == "gelu_tanh"
    layer.moe_config.activation, layer.moe_config.is_act_and_mul = activation, gated
    layer.swiglu_limit = 10.0
    with pytest.raises(NotImplementedError, match="swiglu_limit requires silu activation"):
        create(layer, make_method(layer, names=DEFAULT if gated else ("up_proj", None, "down_proj")))


@pytest.mark.parametrize("owner", ["layer", "moe_config", "moe_parallel_config"])
def test_swiglu_limit(runtime, urtq_moe, owner):
    pairs = torch.tensor([(20, 15), (10.5, -12), (0.5, 25), (-14, 30), (12, 3), (-2, -11), (1.5, -0.75)])
    row = torch.zeros(128)
    row[:len(pairs)], row[-len(pairs):] = pairs[:, 0], pairs[:, 1].flip(0)
    x = (row + torch.arange(4)[:, None] / 8).half()
    ids, rw = torch.tensor([[0, 1]]).expand(4, -1), torch.ones(4, 2)
    outs = {}
    for limit in (10.0, None):
        layer = runtime.experts()
        layer.moe_config.moe_parallel_config = SimpleNamespace()
        target = {"layer": layer, "moe_config": layer.moe_config}.get(owner, layer.moe_config.moe_parallel_config)
        target.swiglu_limit = limit
        method = make_method(layer, UNIFORM)
        load(layer, method, UNIFORM)
        assert method.supports_swiglu_limit and (method.swiglu_limit, method.act_limit) == (limit, limit or 0.0)
        assert urtq_moe.plans[-1].limit == (limit or 0.0)
        outs[limit] = method.apply(layer, x, rw, ids)
    g, u = x.float(), x.float().flip(-1)
    reference = nn.functional.silu(g.clamp(max=10.0)) * torch.clamp(u, -10.0, 10.0) * 2
    assert torch.equal(outs[10.0], reference.half())


def _make_routed_experts_v030(runtime, num_experts=2, *, topk=2, expert_map=None,
                              layer_name=PREFIX, names=DEFAULT, extra_non_pqx=None):
    """Simulate vLLM 0.30.0.dev0 RoutedExperts.load_weights, where dim() == 3 misclassifies 3D trellis as fused."""
    class RoutedExpertsV030(runtime.experts):
        def __init__(self):
            super().__init__(num_experts=num_experts, topk=topk, expert_map=expert_map)
            self.layer_name = layer_name
            self.ckpt_gate_proj_name, self.ckpt_up_proj_name, self.ckpt_down_proj_name = names
            self.shared_expert_online_loader = None
            self.delegated = []

        def get_expert_mapping(self, include_fused=False):
            w13, w2 = "experts.w13_", "experts.w2_"
            gate, up, down = self.ckpt_gate_proj_name, self.ckpt_up_proj_name, self.ckpt_down_proj_name
            mapping = []
            if include_fused:
                if not self.moe_config.is_act_and_mul:
                    gate_up, w13_shards = gate, ("w1",)
                elif (gate, up) == ("gate_proj", "up_proj"):
                    gate_up, w13_shards = "gate_up_proj", ("w1", "w3")
                elif (gate, up) == ("w1", "w3"):
                    gate_up, w13_shards = "w13", ("w1", "w3")
                else:
                    gate_up, w13_shards = None, ()
                if gate_up is not None:
                    mapping.extend((f"{w13}weight", f"experts.{gate_up}", chunk, sid)
                                   for chunk, sid in enumerate(w13_shards))
                    mapping.append((f"{w2}weight", f"experts.{down}", 0, "w2"))
                    if self.moe_config.is_act_and_mul:
                        mapping.extend((w13, f"experts.{e}.{gate_up}.", e, sid)
                                       for e in range(self.moe_config.num_experts) for sid in ("w1", "w3"))
            roles = [("w1", gate), ("w2", down)]
            if self.moe_config.is_act_and_mul:
                roles.insert(1, ("w3", up))
            for e in range(self.moe_config.num_experts):
                for sid, proj in roles:
                    mapping.append((w2 if sid == "w2" else w13, f"experts.{e}.{proj}.", e, sid))
            return mapping

        def load_weights(self, weights):
            expert_mapping = self.get_expert_mapping(include_fused=True)
            for expert_name, loaded_weight in weights:
                self.delegated.append(expert_name)
                if extra_non_pqx and expert_name in extra_non_pqx:
                    extra_non_pqx[expert_name](loaded_weight)
                    yield expert_name
                    continue
                qual_name = f"{self.layer_name}.{expert_name.replace('.base_layer.', '.')}"
                is_fused = loaded_weight.dim() == 3
                matched = False
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in qual_name:
                        if matched and is_fused:
                            break
                        continue
                    matched = True
                    mapped = qual_name.replace(weight_name, param_name)
                    if not mapped.endswith(".bias"):
                        mapped = mapped.replace(".w13_weight.", ".w13_").replace(".w2_weight.", ".w2_")
                    attr = mapped.removeprefix(f"{self.layer_name}.")
                    if self.shared_expert_online_loader is not None:
                        attr = self.shared_expert_online_loader.redirect_param_name(attr, shard_id, expert_id)
                    param = getattr(self, attr, None)
                    if param is None:
                        if attr.endswith(("w13_bias", "w2_bias")):
                            continue
                        raise AttributeError(
                            f"Layer {self.layer_name} has no parameter {attr!r} for checkpoint weight {qual_name!r}"
                        )
                    if is_fused:
                        if shard_id in {"w1", "w3"} and self.moe_config.is_act_and_mul:
                            experts_shard = loaded_weight.chunk(2, dim=1)[expert_id]
                        else:
                            experts_shard = loaded_weight
                        start = 0
                    else:
                        experts_shard = loaded_weight.unsqueeze(0)
                        start = expert_id
                    for eid, loaded_expert in enumerate(experts_shard.unbind(), start=start):
                        if param.weight_loader(param=param, loaded_weight=loaded_expert, weight_name=mapped,
                                               shard_id=shard_id, expert_id=eid, return_success=True):
                            yield attr

    return RoutedExpertsV030()


def _expert_stream_items(rates, names, width, *, gated=True, raw_ext=True, lora=False):
    items = []
    marker = torch.tensor(URTQ1_MARKER, dtype=torch.int32)
    mid = ".base_layer." if lora else "."
    trellis_suffix = "ext.trellis" if raw_ext else "urtq1_trellis"
    for e, (gu, down) in enumerate(rates):
        for sid, proj, k in zip(("w1", "w3", "w2"), names, (gu, gu, down)):
            if sid == "w3" and not gated:
                continue
            d, n = (width, 128) if sid == "w2" else (128, width)
            words = int(16 * k)
            trellis = torch.arange(d * n // 256 * words, dtype=torch.int32).short().view(d // 16, n // 16, words)
            items.append((f"{e}.{proj}{mid}{trellis_suffix}", trellis))
            items.append((f"{e}.{proj}{mid}su", torch.arange(d + 1, dtype=torch.half)[1:]))
            items.append((f"{e}.{proj}{mid}sv", torch.arange(n + 1, dtype=torch.half)[1:]))
            items.append((f"{e}.{proj}{mid}urtq1", marker))
    return items


@pytest.mark.parametrize("case", ["lfm_uniform", "mixed_mapped", "mixed_direct", "tp_lora", "gateless"])
def test_routed_experts_v030_3d_trellis_load_weights(runtime, urtq_moe, tmp_path, case):
    lfm_prefix = "model.layers.10.feed_forward.experts"
    if case == "lfm_uniform":
        prefix, names, rates, gated, use_mapper, tp, lora = (
            lfm_prefix, LFM, UNIFORM, True, False, (1, 0), False)
    elif case == "mixed_mapped":
        prefix, names, rates, gated, use_mapper, tp, lora = (
            PREFIX, DEFAULT, MIXED, True, True, (1, 0), False)
    elif case == "mixed_direct":
        prefix, names, rates, gated, use_mapper, tp, lora = (
            PREFIX, DEFAULT, MIXED, True, False, (1, 0), False)
    elif case == "tp_lora":
        prefix, names, rates, gated, use_mapper, tp, lora = (
            PREFIX, ("proj.gate", "proj.up", "proj.down"), UNIFORM, True, False, (2, 1), True)
    else:
        prefix, names, rates, gated, use_mapper, tp, lora = (
            PREFIX, ("up_proj", None, "down_proj"), UNIFORM, False, False, (1, 0), False)

    layer = _make_routed_experts_v030(runtime, len(rates), layer_name=prefix, names=names)
    layer.moe_config.tp_size, layer.moe_config.tp_rank = tp
    if not gated:
        layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
        layer.moe_config.is_act_and_mul = False

    cfg = None
    if case in ("lfm_uniform", "mixed_mapped", "mixed_direct"):
        data = expert_data(rates, names=names, prefix=prefix)
        tokens = ("per_expert_mixed_k",) if rates is MIXED else ()
        cfg = configured(runtime, write(tmp_path, data, tokens=tokens))
        method = cfg.get_quant_method(layer, prefix)
    else:
        method = make_method(layer, rates, names=names)
    create(layer, method)

    width = layer.moe_config.tp_size * layer.moe_config.intermediate_size_per_partition
    items = _expert_stream_items(rates, names, width, gated=gated, raw_ext=True, lora=lora)
    if use_mapper:
        mapper = cfg.get_checkpoint_weight_mapper()
        full_stream = ((f"{prefix}.{k}", v) for k, v in items)
        stream = ((k.removeprefix(f"{prefix}."), v) for k, v in mapper.apply(full_stream))
    else:
        stream = (item for item in items)

    loaded = list(layer.load_weights(stream))
    assert not layer.delegated
    assert len(loaded) == len(items)
    expected_params = {("w2_" if sid == "w2" else "w13_") + kind
                       for sid in (("w1", "w3", "w2") if gated else ("w1", "w2"))
                       for kind in ("urtq1_trellis", "su", "sv", "urtq1")}
    assert set(loaded) == expected_params
    assert all(not key.startswith("_pqx") for key in layer.state_dict())

    method.process_weights_after_loading(layer)
    assert layer._pqx_ready
    if cfg is not None:
        cfg.verify_complete_consumption(layer, require_writes=True)
    if case == "tp_lora":
        for role in ("w1", "w3", "w2"):
            trellis = getattr(layer, f"_pqx_moe_{role}_trellis_0")
            assert trellis.is_contiguous() and trellis.shape == (8, 8, 48)
            assert trellis[0, 0, 0] == (3072 if role == "w2" else 384)
    if case == "lfm_uniform":
        probe = _make_routed_experts_v030(runtime, len(rates), layer_name=prefix, names=names)
        probe_method = make_method(probe, rates, names=names)
        create(probe, probe_method)
        mapped_item = (items[0][0].replace(".ext.trellis", ".urtq1_trellis"), items[0][1])
        with pytest.raises(ValueError, match="invalid shape"):
            list(probe._pqx_orig_load_weights([mapped_item]))
        assert not probe_method.loaded


def test_routed_experts_v030_ep_non_pqx_and_fail_closed(runtime, urtq_moe):
    ep_rates = UNIFORM * 2
    ep_layer = _make_routed_experts_v030(runtime, 4, expert_map=[1, -1, 0, -1], names=LFM)
    ep_method = make_method(ep_layer, ep_rates, names=LFM)
    create(ep_layer, ep_method)
    ep_items = _expert_stream_items(ep_rates, LFM, 128)
    ep_loaded = list(ep_layer.load_weights(item for item in ep_items))
    assert not ep_layer.delegated
    assert len(ep_loaded) == 2 * 3 * 4
    ep_method.process_weights_after_loading(ep_layer)
    assert ep_layer._pqx_ready and ep_layer._pqx_moe_g2l.tolist() == [1, -1, 0, -1]

    ep_mut = _make_routed_experts_v030(runtime, 4, expert_map=[1, -1, 0, -1], names=LFM)
    create(ep_mut, make_method(ep_mut, ep_rates, names=LFM))
    ep_mut.expert_map = [0, -1, 1, -1]
    with pytest.raises(ValueError, match="expert map changed"):
        list(ep_mut.load_weights([ep_items[0]]))

    seen_aux = []
    layer = _make_routed_experts_v030(
        runtime, 2, names=LFM, extra_non_pqx={"aux_scale": lambda t: seen_aux.append(t)}
    )
    method = make_method(layer, UNIFORM, names=LFM)
    create(layer, method)
    aux_t = torch.ones(4)
    assert list(layer.load_weights([("0.w1.bias", torch.zeros(128)), ("aux_scale", aux_t)])) == ["aux_scale"]
    assert layer.delegated == ["0.w1.bias", "aux_scale"] and seen_aux == [aux_t]
    for bad_non_pqx in (("0.w1.weight", torch.zeros(128, 128)), ("0.w1.unknown", torch.zeros(128))):
        with pytest.raises(AttributeError):
            list(layer.load_weights([bad_non_pqx]))

    redir_calls = []
    redir_param = nn.Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)
    redir_param.weight_loader = lambda **kw: (redir_calls.append(kw), True)[1]
    layer.register_parameter("redir_w13_urtq1_trellis", redir_param)
    layer.shared_expert_online_loader = SimpleNamespace(
        redirect_param_name=lambda name, sid, eid: f"redir_{name}" if eid == 0 and sid == "w1" else "missing_param"
    )
    t3d = torch.zeros((8, 8, 48), dtype=torch.int16)
    assert list(layer.load_weights([("0.w1.ext.trellis", t3d)])) == ["redir_w13_urtq1_trellis"]
    assert len(redir_calls) == 1 and redir_calls[0]["shard_id"] == "w1" and redir_calls[0]["expert_id"] == 0
    with pytest.raises(AttributeError, match="missing_param"):
        list(layer.load_weights([("1.w1.ext.trellis", t3d)]))
    layer.shared_expert_online_loader = None

    fc = _make_routed_experts_v030(runtime, 2, names=LFM)
    fc_method = make_method(fc, UNIFORM, names=LFM)
    create(fc, fc_method)
    for bad_name, bad_tensor in (
        ("w13.ext.trellis", t3d), ("gate_up_proj.ext.trellis", t3d), ("w2.ext.trellis", t3d),
        ("0.w13.ext.trellis", t3d), ("0.gate_up_proj.ext.trellis", t3d), ("0.w1.foo.ext.trellis", t3d),
        ("ext.trellis", t3d), ("00.w1.ext.trellis", t3d), ("-1.w1.ext.trellis", t3d),
        ("0.w4.ext.trellis", t3d), ("0.w1.ext.su", torch.ones(128, dtype=torch.half)),
        ("99.w1.ext.trellis", t3d),
        ("0.w1.su", torch.ones(8, dtype=torch.int16)),
        ("0.w1.ext.trellis", torch.zeros((8, 384), dtype=torch.int16)),
        ("0.w1.ext.trellis", torch.zeros((1, 8, 8, 48), dtype=torch.int16)),
    ):
        with pytest.raises(ValueError):
            list(fc.load_weights([(bad_name, bad_tensor)]))
    assert not fc.delegated and not fc_method.loaded

    ext_fc = _make_routed_experts_v030(runtime, 2, names=DEFAULT)
    ext_method = make_method(ext_fc, UNIFORM, names=DEFAULT)
    create(ext_fc, ext_method)
    assert list(ext_fc.load_weights([("0.gate_proj.urtq1_trellis", t3d)])) == ["w13_urtq1_trellis"]
    with pytest.raises(ValueError, match="duplicate"):
        list(ext_fc.load_weights([("0.gate_proj.ext.trellis", t3d)]))
    with pytest.raises(ValueError, match="missing"):
        ext_method.process_weights_after_loading(ext_fc)

    legacy_layer = runtime.experts()
    create(legacy_layer, make_method(legacy_layer, UNIFORM))
    assert not hasattr(legacy_layer, "load_weights") and not hasattr(legacy_layer, "_pqx_orig_load_weights")

    idem = _make_routed_experts_v030(runtime, 2, names=LFM)
    idem_method = make_method(idem, UNIFORM, names=LFM)
    create(idem, idem_method)
    orig_ref = idem._pqx_orig_load_weights
    create(idem, idem_method)
    assert idem._pqx_orig_load_weights is orig_ref
    assert len(list(idem.load_weights(_expert_stream_items(UNIFORM, LFM, 128)))) == 2 * 3 * 4
    assert not idem.delegated


def _bind_v11_experts(runtime, root, mapping, experts, *, hidden=16):
    """Load rank 1 of a TP=2 layer. Each expert lists the rates in producer role order."""
    roles = len(experts[0])
    names = LFM if roles == 3 else ("w1", "w2")
    layer = runtime.experts(num_experts=len(experts), expert_map=mapping)
    c = layer.moe_config
    c.hidden_dim, c.intermediate_size_per_partition, c.tp_size, c.tp_rank = hidden, 16, 2, 1
    if roles == 2:
        c.activation, c.is_act_and_mul, layer.ckpt_up_proj_name = "relu2_no_mul", False, None
    layer.load_weights = lambda ws: iter(())
    data, leaves = {}, {}
    for e, rates in enumerate(experts):
        for r, (role, rate) in enumerate(zip(names, rates)):
            name = f"{PREFIX}.{e}.{role}"
            k, n = (32, hidden) if role == "w2" else (hidden, 32)
            if rate is None:
                data[name + ".weight"] = ("BF16", [n, k], bytes(k * n * 2))
                leaves[name] = {"quant_format": "bf16"}
            else:
                scale = "bf16" if role == "w2" else "fp16"
                data.update(payload(name, k, n, rate, scale, seed=e * 3 + r))
                leaves[name] = descriptor(rate, scale)
    checkpoint(root, data, leaves, tokens=(QUARTER, "per_expert_mixed_k", "split_gate_up_k"), changes=V11)
    cfg = configured(runtime, root)
    method = layer.quant_method = cfg.get_quant_method(layer, PREFIX)
    create(layer, method)
    mapped = cfg.get_checkpoint_weight_mapper().apply(tensors(data).items())
    list(layer.load_weights(reversed([(k.removeprefix(PREFIX + "."), v) for k, v in mapped])))
    method.process_weights_after_loading(layer)
    return layer


@pytest.mark.parametrize("rate,q", tuple(zip(ALL_RATES, Q_VALUES)))
@pytest.mark.parametrize("roles", [2, 3])
def test_v11_moe_role_order_and_unique_slab(runtime, abi2, tmp_path, rate, q, roles):
    experts = [(rate,) * roles, (0.5,) * roles, (1.5,) * roles]
    layer = _bind_v11_experts(runtime, tmp_path, [1, 0, -1], experts)
    plan = layer.quant_method._urtq_handle.plan
    assert type(plan) is MoeV2 and plan.g2l.tolist() == [1, 0, -1]
    addresses, fields, order = plan.tables
    assert fields.tolist() == [[[code, 1, 0, 16, 16, int(r == roles - 1)] for r in range(roles)] for code in (2, q)]
    assert (fields.dtype, addresses.dtype, order.dtype) == (torch.int32, torch.int64, torch.int32)
    base = layer._pqx_moe_slab_0.data_ptr()
    assert (addresses.flatten() - base).tolist() == [i * 256 for i in range(2 * roles * 3)]
    # Every plane, even a 16 x 16 tile at 8 bpw, takes exactly one 256-byte slot.
    sizes = sorted(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    assert sizes == [8, 24, 48 * roles, 48 * roles, 1536 * roles]
    assert sum(sizes) - (2 * roles * (768 + 48) + 8 + 24) == 0


@pytest.mark.parametrize("mapping", [[-1, -1], [-1, 0], [0, 1]])
def test_v11_empty_remote_and_split_roles(runtime, abi2, tmp_path, mapping):
    layer = _bind_v11_experts(runtime, tmp_path, mapping, [(0.5, 0.75, 1.25), (1.5, 1.5, 1.5)], hidden=32)
    actual = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    local = sum(e >= 0 for e in mapping)
    if not local:
        assert actual == 0 and layer._pqx_urtq1_plans == ()
        return
    plan = layer.quant_method._urtq_handle.plan
    rows = plan.tables[1].reshape(-1, 6).tolist()
    assert rows == [[q, 1, 0, 32, 16, 0] if r < 2 else [q, 1, 0, 16, 32, 1]
                    for rates in [(2, 3, 5), (6, 6, 6)][-local:] for r, q in enumerate(rates)]
    assert actual - (local * (3 * 768 + 144 + 4) + 16) == 0


def test_v11_mixed_codec_experts_keep_one_rate_unit(runtime, abi2, tmp_path):
    layer = _bind_v11_experts(runtime, tmp_path, [0, 1], [(1.5, 1.5, 1.5), (1.75, None, None)])
    moe, linear = (handle.plan for handle in layer._pqx_urtq1_plans)
    assert type(moe) is MoeV2 and moe.tables[1][0, :, 0].tolist() == [6, 6, 6]
    assert type(linear) is LinearV2 and linear.k4 == [7]
    actual = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    assert actual - (4 * 768 + 144 + 4 + 16 + 2 * 512) == 0
