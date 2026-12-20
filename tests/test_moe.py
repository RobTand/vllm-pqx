import inspect
import json
import math
import os
import re
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_pqx import spec
from vllm_pqx._runtime import recommend_moe_backend

from _checkpoint import configured, dense, write


def test_optional_checkpoint_header():
    path = os.getenv("VLLM_PQX_VALIDATE_HEADER")
    if not path:
        pytest.skip("VLLM_PQX_VALIDATE_HEADER not set")
    with open(path, "rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        assert 0 < length <= 100_000_000
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    body = {}
    fixed = {"model.embed_tokens.weight": [128000, 2048], "model.embedding_norm.weight": [2048]}
    for i in range(24):
        base = f"model.layers.{i}."
        for norm in ("operator_norm", "ffn_norm"):
            fixed[base + norm + ".weight"] = [2048]
        if i in (2, 6, 10, 14, 18, 21):
            for p, width in zip(("q", "k", "v", "out"), (2048, 512, 512, 2048)):
                body[base + f"self_attn.{p}_proj.weight"] = [width, 2048]
            for p in ("q", "k"):
                fixed[base + f"self_attn.{p}_layernorm.weight"] = [64]
        else:
            fixed[base + "conv.conv.weight"] = [2048, 1, 3]
            body[base + "conv.in_proj.weight"] = [6144, 2048]
            body[base + "conv.out_proj.weight"] = [2048, 2048]
        ff = base + "feed_forward."
        if i >= 2:
            fixed[ff + "gate.weight"] = [32, 2048]
            fixed[ff + "expert_bias"] = [32]
        width = 7168 if i < 2 else 1792
        for name in ([ff] if i < 2 else [ff + f"experts.{e}." for e in range(32)]):
            body[name + "w1.weight"] = body[name + "w3.weight"] = [width, 2048]
            body[name + "w2.weight"] = [2048, width]
    assert (len(header), len(body), len(fixed)) == (2302, 2178, 124)
    assert set(header) == body.keys() | fixed.keys()
    for key, shape in (body | fixed).items():
        assert header[key]["shape"] == shape, key
        assert header[key]["dtype"] == ("F32" if key.endswith(".expert_bias") else "BF16"), key


PARENTS = {"model.layers.0.conv.conv.weight": ("BF16", [128, 1, 3], bytes(768)),
           "model.layers.2.feed_forward.expert_bias": ("F32", [2], bytes(8))}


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


def test_legacy_parent_keys(tmp_path):
    ck = spec.load_and_validate_checkpoint(write(tmp_path, legacy=True, extra=PARENTS))
    for key in PARENTS:
        assert key in ck.leaves[key.rpartition(".")[0]].stored_tensors
    with pytest.raises(ValueError, match="tensor_storage"):
        spec.load_and_validate_checkpoint(write(tmp_path, extra=PARENTS))
    for extra in ({"stray.weight": ("F16", [1], bytes(2))},
                  {"x.expert_bias": ("I32", [1], bytes(4))},
                  {"x.expert_bias": ("F32", [], bytes(4))},
                  {"x.expert_bias": ("F32", [1, 1], bytes(4))}):
        with pytest.raises(ValueError):
            spec.load_and_validate_checkpoint(write(tmp_path, legacy=True, extra=PARENTS | extra))
    with pytest.raises(ValueError, match="collision"):
        spec.load_and_validate_checkpoint(write(tmp_path, dense("model.layers.2.feed_forward"),
                                                legacy=True, extra=PARENTS))


def test_lfm25_consumption(runtime, tmp_path):
    dense_ff, routed_ff = (f"model.layers.{i}.feed_forward" for i in (0, 2))
    data = dense(dense_ff + ".w1") | dense(dense_ff + ".w3")
    data[routed_ff + ".gate.weight"] = ("BF16", [2, 128], bytes(512))
    data.update(expert_data(prefix=routed_ff + ".experts", names=LFM))
    cfg = configured(runtime, write(tmp_path, data, legacy=True, extra=PARENTS))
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


PREFIX = "mlp.experts"
DEFAULT = ("gate_proj", "up_proj", "down_proj")
LFM = ("w1", "w3", "w2")
UNIFORM = [(3, 3), (3, 3)]
MIXED = [(4, 3), (2.5, 4)]


def expert_data(rates=UNIFORM, names=DEFAULT, prefix=PREFIX):
    return {key: value for e, (gu, down) in enumerate(rates)
            for proj, k in zip(names, (gu, gu, down)) if proj
            for key, value in dense(f"{prefix}.{e}.{proj}", k).items()}


def make_method(layer, rates=UNIFORM, names=DEFAULT, legacy=False, **kwargs):
    from vllm_pqx.moe import PqxMoEMethod

    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = names
    moe = layer.moe_config
    width = moe.intermediate_size_per_partition * moe.tp_size
    leaves = {}
    for e, (gu, down) in enumerate(rates):
        for proj, k in zip(names, (gu, gu, down)):
            if proj:
                name = f"{PREFIX}.{e}.{proj}"
                shape = (width, 128) if proj == names[2] else (128, width)
                leaf = spec.LeafSpec(name, "exl3", k, *shape, has_mul1=True)
                if legacy:
                    leaf.su_suffix, leaf.sv_suffix = "su", "sv"
                leaves[name] = leaf
    return PqxMoEMethod(moe, leaves, prefix=PREFIX, **kwargs)


def create(layer, method):
    c = layer.moe_config
    method.create_weights(layer, c.num_local_experts, c.hidden_dim,
                          c.intermediate_size_per_partition, torch.bfloat16)


def send(layer, e, sid, kind, value):
    name = ("w2_" if sid == "w2" else "w13_") + kind
    p = getattr(layer, name)
    return p.weight_loader(param=p, loaded_weight=value, weight_name=name,
                           shard_id=sid, expert_id=e, return_success=True)


def load(layer, method, rates=UNIFORM, legacy=False):
    create(layer, method)
    c = layer.moe_config
    width = c.tp_size * c.intermediate_size_per_partition
    for e, (gu, down) in enumerate(rates):
        local = layer._map_global_expert_id_to_local_expert_id(e) != -1
        for sid, k in zip(("w1", "w3", "w2"), (gu, gu, down)):
            if sid == "w3" and not c.is_act_and_mul:
                continue
            d, n = (width, 128) if sid == "w2" else (128, width)
            shape = (d // 16, n // 16, int(16 * k))
            t = torch.arange(d * n // 256 * shape[-1], dtype=torch.int32).short().view(shape)
            assert send(layer, e, sid, "trellis", t) is local
            for suffix, length in (("su", d), ("sv", n)):
                if legacy:
                    scale = torch.full((length // 16,), -32767, dtype=torch.short)
                else:
                    suffix += "h"
                    scale = torch.arange(length + 1, dtype=torch.half)[1:]
                assert send(layer, e, sid, suffix, scale) is local
            assert send(layer, e, sid, "mul1", torch.tensor(-2082680531, dtype=torch.int32)) is local
    method.process_weights_after_loading(layer)


@pytest.fixture
def kernels(monkeypatch):
    calls = SimpleNamespace(coop=[], fused=[], gather=[], plans=[], runs=[], allocations=[], act_limit=0.0)

    def concurrency(device):
        calls.allocations.append(device)
        return 2

    def coop(x, sel, rw, lo, hi, padded, gt, gs, gv, ut, us, uv, dt, ds, dv, gb, ub, db,
             kg, ku, kd, mcg, mul1, act, limit, limit2, gated, hg, hu, gg, gu, a, d, ctr, out, sh, sw):
        assert x.dtype == rw.dtype == torch.half and sel.dtype == torch.long
        assert (lo, hi) == (0, len(ut)) and kg == ku
        assert (gb, ub, db, mcg, mul1, sh, sw) == (None, None, None, False, True, None, None)
        assert (limit, limit2) == (calls.act_limit, 0.0)
        for t in (gt, gs, gv, ut, us, uv, dt, ds, dv):
            assert t.is_contiguous() and t.shape == (hi,) and t.dtype == torch.long
            assert all(p and p % 16 == 0 for p in t.tolist())
        if not gated:
            assert gt is ut and gs is us and gv is uv
        b = min(32, 256 // sel.shape[1])
        slots = b * sel.shape[1]
        assert hg.shape == hu.shape == d.shape == (slots, padded)
        assert gg.shape == gu.shape == a.shape and len(a) == slots
        assert all(t.dtype == torch.half for t in (hg, hu, gg, gu, a))
        assert out.shape == (b, padded) and out.dtype == d.dtype == torch.float32
        assert ctr.dtype == torch.int32 and not ctr.any()
        assert len(ctr) == slots * (a.shape[1] // 128) + b * (padded // 128) + 2 * slots + 3
        calls.coop.append((x, sel, gt, kg, kd, act, out))
        out.fill_(len(calls.coop))

    def fused(x, out, counts, tokens, rw, hg, hu, ig, iu, act, kg, ku, kd, gt, gs, gv, ut, us, uv,
              dt, ds, dv, gm, g1, um, u1, dm, d1, limit, limit2, active, scratch, base, lo, hi, tile, order):
        assert x.shape == out.shape and out.dtype == torch.float32 and not out.any()
        assert hg.shape == hu.shape == (2, 256, x.shape[1])
        assert ig.shape == iu.shape and ig.shape[:2] == (2, 256)
        assert kg == ku and (gm, g1, um, u1, dm, d1) == (False, True) * 3
        assert (limit, limit2) == (calls.act_limit, 0.0)
        assert counts.dtype == tokens.dtype == base.dtype == torch.long
        assert counts.shape == (len(gt) + 1,) and counts[-1] == 0
        assert rw.dtype == torch.half and rw.is_contiguous() and len(rw) == len(tokens) == counts.sum()
        assert scratch.dtype == torch.float32 and len(scratch) >= len(tokens)
        selected = [i for i, n in enumerate(counts.tolist()) if lo <= n <= hi]
        assert len(selected) == active
        if tile == 64:
            assert order.dtype == torch.int32 and order.is_contiguous()
            assert order.tolist() == sorted(selected, key=lambda i: -int(counts[i]))
        else:
            assert order is None
        calls.fused.append((kg, kd, tile, counts.tolist(), gt.tolist()))
        for i in selected:
            start, n = int(counts[:i].sum()), int(counts[i])
            rows = slice(start, start + n)
            dst = int(base[i])
            scratch[dst:dst + n] = x[tokens[rows]].float() * rw[rows, None] * (kg + kd)

    def gather(out, scratch, flat, inv, start, base, kind, rw):
        assert rw.dtype == torch.half and rw.is_contiguous() and len(scratch) == len(flat)
        assert torch.equal(start, base) and torch.equal(inv.argsort(), flat.argsort(stable=True))
        calls.gather.append((len(out), flat.tolist()))
        active = flat < len(kind)
        assert (kind[flat[active]] == 1).all()
        slots = torch.zeros_like(scratch)
        slots[active] = scratch[inv[active]]
        out.add_(slots.view(len(out), -1, out.shape[1]).sum(1))

    class Plan:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            calls.plans.append(kwargs)

        def run(self, x, sel, rw, out, mode):
            assert x.dtype == rw.dtype == torch.half and sel.dtype == torch.long
            assert out.dtype == torch.float32 and out.shape == x.shape
            calls.runs.append((sel, mode, out))
            out.copy_(x)

    monkeypatch.setitem(sys.modules, "pqx_ext", SimpleNamespace(
        exl3_moe_coop=coop, exl3_moe=fused, exl3_moe_gather=gather, exl3_moe_max_concurrency=concurrency,
        OptionBMoePlan=Plan))
    monkeypatch.setitem(sys.modules, "pqx_moe_ext", None)
    return calls


def test_backend_recommendations():
    assert recommend_moe_backend(False) == "stock_coop"
    assert recommend_moe_backend(True) == "optionb"
    ext = SimpleNamespace(recommend_moe_backend=lambda mixed: "optionb" if mixed else "rdna_moe")
    assert recommend_moe_backend(False, ext=ext) == "stock_coop"
    ext.rdna_moe = object
    assert recommend_moe_backend(False, ext=ext) == "stock_coop"
    ext.rdna_moe_fits = ext.rdna_moe_prewarm = object
    assert recommend_moe_backend(False, ext=ext) == "rdna_moe"
    ext.rdna_moe_prewarm = True
    assert recommend_moe_backend(False, ext=ext) == "stock_coop"
    assert recommend_moe_backend(True, ext=ext) == "optionb"
    ext.recommend_moe_backend = lambda mixed: "optionb"
    assert recommend_moe_backend(False, ext=ext) == "stock_coop"
    for rec in ("stock_coop", "rdna_moe", "unknown"):
        ext.recommend_moe_backend = lambda mixed: rec
        with pytest.raises(ValueError, match=rec):
            recommend_moe_backend(True, ext=ext)
    with pytest.raises(ValueError, match="unknown"):
        recommend_moe_backend(False, ext=ext)
    with pytest.raises(TypeError, match="is_mixed_k"):
        recommend_moe_backend(1, ext=ext)


@pytest.mark.parametrize("backend,mixed", [("stock_coop", False), ("rdna_moe", False), ("optionb", True)])
def test_backend_override(monkeypatch, backend, mixed):
    monkeypatch.setenv("PQX_MOE_BACKEND", backend)
    ext = SimpleNamespace(rdna_moe=object, rdna_moe_fits=object, rdna_moe_prewarm=object,
                          recommend_moe_backend=lambda mixed: pytest.fail("override ignored"))
    assert recommend_moe_backend(mixed, ext=ext) == backend
    with pytest.raises(NotImplementedError if mixed else ValueError, match=backend):
        recommend_moe_backend(not mixed, ext=ext)


def test_backend_refusals(runtime, kernels, monkeypatch):
    monkeypatch.setenv("PQX_MOE_BACKEND", "bad")
    with pytest.raises(ValueError, match="PQX_MOE_BACKEND"):
        recommend_moe_backend(False)
    monkeypatch.setenv("PQX_MOE_BACKEND", "rdna_moe")
    with pytest.raises(NotImplementedError, match="callable rdna_moe, rdna_moe_fits, rdna_moe_prewarm"):
        recommend_moe_backend(False, ext=SimpleNamespace(rdna_moe=True))
    ext = sys.modules["pqx_ext"]
    ext.rdna_moe = object
    ext.recommend_moe_backend = lambda mixed: "optionb" if mixed else "rdna_moe"
    # A CUDA build exports no rdna_moe_fits or rdna_moe_prewarm, so the explicit request fails closed.
    layer = runtime.experts()
    with pytest.raises(NotImplementedError, match="callable rdna_moe_fits, rdna_moe_prewarm"):
        load(layer, make_method(layer))
    assert not layer._pqx_ready and not kernels.coop
    ext.rdna_moe_fits, ext.rdna_moe_prewarm = (lambda *args: False), (lambda device: None)
    layer = runtime.experts()
    with pytest.raises(ValueError, match="cannot serve this layer: rdna_moe_fits rejects every batch"):
        load(layer, make_method(layer))
    assert not layer._pqx_ready and not kernels.coop
    monkeypatch.delenv("PQX_MOE_BACKEND")
    auto_layer = runtime.experts()
    auto_method = make_method(auto_layer)
    load(auto_layer, auto_method)
    assert auto_layer._pqx_ready and auto_method.moe_backend == "stock_coop" and not auto_method.rdna_bsz_max


@pytest.mark.parametrize("fmt", ["rtq1", "mul1"])
def test_extended_expert_rate(runtime, fmt):
    layer = runtime.experts()
    method = make_method(layer, [(4.5, 3)] * 2)
    for leaf in method.leaves.values():
        if leaf.bits_per_weight == 4.5:
            leaf.quant_format, leaf.trellis_suffix = fmt, "ext.trellis"
    with pytest.raises(ValueError, match="gate_proj"):
        create(layer, method)


@pytest.mark.parametrize("names", [DEFAULT, LFM])
@pytest.mark.parametrize("pair", [(3, 3), (2.5, 4)])
def test_uniform(runtime, kernels, names, pair, monkeypatch):
    monkeypatch.setitem(sys.modules, "optionb_moe_ext", None)
    recommend = sys.modules["pqx_ext"].recommend_moe_backend = Mock(return_value="rdna_moe")
    layer = runtime.experts()
    rates = [pair] * 2
    method = make_method(layer, rates, names)
    load(layer, method, rates)
    recommend.assert_called_once_with(False)
    assert method.moe_backend == "stock_coop"
    assert not method.is_mixed and method.bsz_max == 32
    assert all(not p.numel() and not p.requires_grad for p in layer.parameters())
    assert all(not key.startswith("_pqx") for key in layer.state_dict())
    x = torch.full((32, 128), 65536.0, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0]], dtype=torch.int32).expand(32, -1)
    rw = torch.ones(32, 2)
    assert method.apply(layer, x[:0], rw[:0], ids[:0]).shape == (0, 128)
    assert not kernels.coop and not kernels.allocations
    first = method.apply(layer, x[:1], rw[:1], ids[:1])
    second = method.apply(layer, x, rw, ids)
    assert first.dtype == second.dtype == x.dtype and (first == 1).all() and (second == 2).all()
    assert kernels.coop[0][0][0, 0] == 65504 and kernels.coop[0][3:5] == pair
    assert kernels.coop[0][-1] is kernels.coop[1][-1] and not kernels.allocations


@pytest.mark.parametrize("duplicate, chunks", [(False, [256, 44]), (True, [128, 128, 44])])
def test_chunked_prefill(runtime, kernels, duplicate, chunks):
    layer = runtime.experts()
    layer.moe_config.hidden_dim = 124
    method = make_method(layer)
    load(layer, method)
    x = torch.arange(300, dtype=torch.half)[:, None].expand(-1, 124)
    ids = torch.tensor([[0, 0 if duplicate else 1]]).expand(300, -1)
    out = method.apply(layer, x, torch.full((300, 2), 0.5), ids)
    assert torch.equal(out, x * 6) and out.dtype == x.dtype
    assert [n for n, _ in kernels.gather] == chunks
    assert len(kernels.allocations) == 1 and not kernels.coop
    assert all(tile == 64 and max(counts) <= 256 for _, _, tile, counts, _ in kernels.fused)


def test_mixed(runtime, kernels, tmp_path, monkeypatch):
    data = {k.replace(".trellis", ".ext.trellis"): v for k, v in expert_data(MIXED).items()}
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        configured(runtime, write(tmp_path, data, extended=True))
    cfg = configured(runtime, write(tmp_path, data, extended=True,
                                    changes={"must_understand": ["per_expert_mixed_k"]}))
    layer = runtime.experts()
    with monkeypatch.context() as context:
        context.delattr(sys.modules["pqx_ext"], "OptionBMoePlan")
        context.setitem(sys.modules, "optionb_moe_ext", None)
        with pytest.raises(ImportError, match="optionb_moe_ext"):
            cfg.get_quant_method(layer, PREFIX)
        assert not cfg._claimed_leaves and not cfg._claimed_modules
    method = cfg.get_quant_method(layer, PREFIX)
    recommend = method.mixed_moe_ext.recommend_moe_backend = Mock(return_value="optionb")
    load(layer, method, MIXED)
    recommend.assert_called_once_with(True)
    assert method.moe_backend == "optionb"
    assert method.is_mixed and method.decode_max_b == 8
    plan, = kernels.plans
    assert (plan["Hi"], plan["H"], plan["I"], plan["Ho"], plan["H_out"]) == (128,) * 5
    assert (plan["topk_max"], plan["max_bsz"], plan["E"], plan["act"], plan["gated"]) == (2, 8, 2, "silu", True)
    for name, values in (("k2_gate", [8, 5]), ("k2_up", [8, 5]), ("k2_down", [6, 8])):
        assert plan[name].dtype == torch.uint8 and plan[name].tolist() == values
    x = torch.arange(1, 10, dtype=torch.half)[:, None].expand(-1, 128)
    ids = torch.tensor([[0, 1]] * 8 + [[-1, 2]], dtype=torch.int32)
    rw = torch.tensor([[0.5, 0.25]] * 9)
    rw[0, 0] = 0
    assert torch.equal(method.apply(layer, x[:8], rw[:8], ids[:8]), x[:8])
    assert len(kernels.runs) == 1 and kernels.runs[0][1] == "auto"
    out = method.apply(layer, x, rw, ids)
    expected = x * (rw[:, :1] * 7 + rw[:, 1:] * 6.5)
    expected[-1] = 0
    assert torch.equal(out, expected.half())
    assert [f[:3] for f in kernels.fused] == [(2.5, 4, 16), (4, 3, 16)]
    assert [f[-1] for f in kernels.fused] == [[plan["g_trellis"][i].item()] for i in (1, 0)]
    assert kernels.gather == [(9, [2, 0] + [1, 0] * 7 + [2, 2])]
    assert not kernels.coop


def test_ep(runtime, kernels):
    layer = runtime.experts(4, expert_map=[1, -1, 0, -1])
    rates = UNIFORM * 2
    method = make_method(layer, rates)
    load(layer, method, rates)
    assert layer._pqx_moe_g2l.tolist() == [1, -1, 0, -1]
    x = torch.ones(3, 128, dtype=torch.half)
    method.apply(layer, x, torch.ones(3, 2), torch.tensor([[0, 1], [2, 3], [-1, 4]]))
    assert kernels.coop[0][1].tolist() == [[1, -1], [0, -1], [-1, -1]]
    assert len(kernels.coop[0][2]) == 2
    assert send(layer, 1, "w1", "mul1", None) is False


@pytest.mark.parametrize("legacy", [False, True])
def test_mixed_global_uniform_local(runtime, kernels, monkeypatch, legacy):
    from contextlib import nullcontext
    from vllm_pqx import _runtime
    _runtime.reset_warnings()
    prefix = "EXL3_MOE_OPTIONB_" if legacy else "PQX_MOE_"
    monkeypatch.setenv(prefix + "MAX_B", "2")
    monkeypatch.setenv(prefix + "MODE", "mma")
    ext = sys.modules["pqx_ext"]
    monkeypatch.setattr(ext, "MixedRateMoEPlan", ext.OptionBMoePlan, raising=False)
    monkeypatch.delattr(ext, "OptionBMoePlan")
    layer = runtime.experts(4, expert_map=[-1, 1, -1, 0])
    method = make_method(layer, MIXED * 2)
    with pytest.warns(DeprecationWarning) if legacy else nullcontext() as log:
        load(layer, method, MIXED * 2)
    if legacy:
        assert len(log) == 2
    assert kernels.plans[0]["k2_up"].tolist() == [5, 5]
    x = torch.ones(3, 128, dtype=torch.half)
    ids = torch.tensor([[1, 2], [3, 0], [-1, -1]])
    rw = torch.ones(3, 2)
    method.apply(layer, x[:2], rw[:2], ids[:2])
    assert kernels.runs[0][0].tolist() == [[1, -1], [0, -1]] and kernels.runs[0][1] == "mma"
    assert method.apply(layer, x, rw, ids)[:, 0].tolist() == [6.5, 6.5, 0.0]


def test_tp(runtime, kernels):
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
            assert scale.shape == (128,) and scale.data_ptr() % 16 == 0
            assert scale[0] == (129 if (side == "suh") == (role == "w2") else 1)
    layer.moe_config.intermediate_size_per_partition = 64
    with pytest.raises(ValueError, match="128"):
        create(layer, make_method(layer))


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("ep", [False, True])
def test_mixed_tp(runtime, kernels, size, ep):
    rates = MIXED * (2 if ep else 1)
    mapping = [1, -1, -1, 0] if ep else [0, 1]
    width = 256
    for rank in range(size):
        layer = runtime.experts(len(rates), expert_map=mapping if ep else None)
        c = layer.moe_config
        c.tp_size, c.tp_rank, c.ep_size = size, rank, 2 if ep else 1
        c.intermediate_size_per_partition = width
        method = make_method(layer, rates)
        for leaf in method.leaves.values():
            leaf.trellis_suffix = "ext.trellis"
        load(layer, method, rates)
        assert layer._pqx_ready and layer._pqx_moe_g2l.tolist() == mapping
        plan = kernels.plans[-1]
        assert plan["I"] == method.inter == width and plan["E"] == 2
        start = rank * width
        for local in range(2):
            gu, down = rates[mapping.index(local)]
            for sid, prefix, role, k in (("w1", "g", "gate", gu), ("w3", "u", "up", gu), ("w2", "d", "down", down)):
                assert plan["k2_" + role][local].item() == 2 * k
                row = sid == "w2"
                words = int(16 * k)
                d, n = (size * width, 128) if row else (128, size * width)
                b = torch.arange(d * n // 256 * words, dtype=torch.int32).short().view(d // 16, n // 16, words)
                tiles = slice(start // 16, (start + width) // 16)
                expected = {"trellis": b[tiles] if row else b[:, tiles]}
                for suffix, split in (("suh", row), ("svh", not row)):
                    first, count = (start, width) if split else (0, 128)
                    expected[suffix] = torch.arange(first + 1, first + count + 1, dtype=torch.half)
                for suffix, value in expected.items():
                    t = getattr(layer, f"_pqx_moe_{sid}_{suffix}_{local}")
                    assert torch.equal(t, value)
                    assert t.is_contiguous() and t.data_ptr() % 16 == 0
                    assert plan[f"{prefix}_{suffix}"][local].item() == t.data_ptr()


@pytest.mark.parametrize("size,rank", [(True, 0), (1, False), (0, 0), (-1, 0), (2, -1), (2, 2)])
def test_invalid_tp(runtime, size, rank):
    layer = runtime.experts()
    layer.moe_config.tp_size, layer.moe_config.tp_rank = size, rank
    with pytest.raises(ValueError, match="tp_rank=.*tp_size="):
        create(layer, make_method(layer))


def test_unaligned_tp(runtime):
    layer = runtime.experts()
    layer.moe_config.tp_size, layer.moe_config.intermediate_size_per_partition = 8, 64
    with pytest.raises(ValueError, match="block_size=128.*dim=512.*tp_size=8"):
        create(layer, make_method(layer))


def test_gateless_legacy(runtime, kernels):
    layer = runtime.experts()
    layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
    layer.moe_config.is_act_and_mul = False
    method = make_method(layer, names=("up_proj", None, "down_proj"), legacy=True)
    load(layer, method, legacy=True)
    assert not method.gated and method.act_id == 2
    assert layer._pqx_moe_w1_suh_0.tolist() == layer._pqx_moe_w2_svh_1.tolist() == ([-1] + [1] * 14 + [-1]) * 8
    x = torch.ones(1, 128, dtype=torch.half)
    method.apply(layer, x, torch.ones(1, 2), torch.tensor([[0, 1]]))
    assert kernels.coop[0][5] == 2


@pytest.mark.parametrize("names", [DEFAULT, LFM])
def test_split_gate_up(runtime, tmp_path, names):
    data = expert_data(names=names)
    bad = f"{PREFIX}.0.{names[1]}"
    with pytest.raises(ValueError, match="split_gate_up_k"):
        spec.load_and_validate_checkpoint(write(tmp_path, data | dense(bad, 4)))
    with pytest.raises(ValueError, match="unsupported.*split_gate_up_k"):
        spec.load_and_validate_checkpoint(write(tmp_path, data, extended=True,
                                                changes={"must_understand": ["split_gate_up_k"]}))
    cfg = configured(runtime, write(tmp_path, data))
    cfg.checkpoint.leaves[bad].bits_per_weight = 4
    layer = runtime.experts()
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = names
    with pytest.raises(ValueError, match="K_gate"):
        cfg.get_quant_method(layer, PREFIX)
    assert not cfg._claimed_leaves


@pytest.mark.parametrize("field,value", [
    ("activation", "gelu"), ("activation", "swigluoai"), ("activation", "relu2"),
    ("apply_router_weight_on_input", True), ("has_bias", True), ("enable_eplb", True),
    ("swiglu_alpha", 1), ("swiglu_beta", 0)])
def test_unsupported(runtime, field, value):
    layer = runtime.experts()
    setattr(layer if hasattr(layer, field) else layer.moe_config, field, value)
    with pytest.raises(NotImplementedError, match=field):
        create(layer, make_method(layer))


@pytest.mark.parametrize("case", ["bias", "mixed", "missing"])
def test_invalid_expert_group(runtime, tmp_path, case):
    data = expert_data()
    name = PREFIX + ".0.gate_proj"
    if case == "bias":
        data[name + ".bias"] = ("F16", [128], bytes(256))
    else:
        for key in dense(name):
            del data[key]
        if case == "mixed":
            data[name + ".weight"] = ("BF16", [128, 128], bytes(32768))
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
        layer.w13_suh.weight_loader(layer.w13_suh, None, shard_id="w2", expert_id=0)
    for kind, t in (("mul1", torch.tensor(0, dtype=torch.int32)),
                    ("mul1", torch.tensor([-2082680531], dtype=torch.int32)),
                    ("suh", torch.ones(128)), ("suh", torch.ones(127, dtype=torch.half)),
                    ("suh", torch._neg_view(torch.ones(128, dtype=torch.half))),
                    ("trellis", torch.ones(8, 8, 64, dtype=torch.int16))):
        with pytest.raises(ValueError, match=kind):
            send(layer, 0, "w1", kind, t)
    assert send(layer, 0, "w1", "svh", torch.ones(128, dtype=torch.half))
    with pytest.raises(ValueError, match="duplicate"):
        send(layer, 0, "w1", "svh", torch.ones(128, dtype=torch.half))


def test_inputs(runtime, kernels):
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
    assert not kernels.coop
    method.apply(layer, x, rw, ids)
    assert kernels.coop[0][5] == 1


@pytest.mark.parametrize("value", ["0", "33"])
def test_invalid_mixed_batch(runtime, kernels, monkeypatch, value):
    monkeypatch.setenv("PQX_MOE_MAX_B", value)
    layer = runtime.experts()
    with pytest.raises(ValueError, match="PQX_MOE_MAX_B"):
        load(layer, make_method(layer, MIXED), MIXED)
    assert not kernels.plans


def test_capture_limit_guard(runtime, kernels, monkeypatch):
    from types import SimpleNamespace

    mode_pw = SimpleNamespace(name="PIECEWISE", value=1)
    mode_none = SimpleNamespace(name="NONE", value=0)
    state = {"cfg": None}
    runtime.module("vllm.config", get_current_vllm_config_or_none=lambda: state["cfg"])

    # Uniform (topk=2 -> bsz_max=32): >32 rejected, <=32, empty, NONE, and enforce_eager allowed.
    state["cfg"] = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=[1, 8, 64],
                                           max_cudagraph_capture_size=64))
    with pytest.raises(ValueError, match="max-cudagraph-capture-size 32"):
        create(runtime.experts(), make_method(runtime.experts()))
    state["cfg"].compilation_config.cudagraph_capture_sizes = [1, 8, 32]
    create(runtime.experts(), make_method(runtime.experts()))
    state["cfg"].compilation_config.cudagraph_capture_sizes = []
    create(runtime.experts(), make_method(runtime.experts()))
    state["cfg"].compilation_config.cudagraph_capture_sizes = None
    state["cfg"].compilation_config.cudagraph_mode = mode_none
    create(runtime.experts(), make_method(runtime.experts()))
    state["cfg"].compilation_config.cudagraph_mode = mode_pw
    state["cfg"].model_config.enforce_eager = True
    create(runtime.experts(), make_method(runtime.experts()))

    # Mixed (default PQX_MOE_MAX_B=8): >8 rejected and names PQX_MOE_MAX_B.
    state["cfg"] = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=None,
                                           max_cudagraph_capture_size=16))
    with pytest.raises(ValueError, match="PQX_MOE_MAX_B"):
        create(runtime.experts(), make_method(runtime.experts(), MIXED))
    monkeypatch.setenv("PQX_MOE_MAX_B", "16")
    create(runtime.experts(), make_method(runtime.experts(), MIXED))


def test_prefill_row_tiers(runtime, kernels):
    layer = runtime.experts(4, topk=1)
    method = make_method(layer, UNIFORM * 2)
    load(layer, method, UNIFORM * 2)
    ids = torch.tensor([0] * 33 + [1] * 32 + [2] * 16 + [3] * 40)[:, None]
    x = torch.ones(len(ids), 128, dtype=torch.half)
    out = method.apply(layer, x, torch.ones_like(ids, dtype=torch.float32), ids)
    assert (out == 6).all() and [f[2] for f in kernels.fused] == [64, 32, 16]
    assert len(kernels.gather) == 1


def test_capacity(runtime, kernels):
    layer = runtime.experts(16, topk=16)
    rates = UNIFORM * 8
    method = make_method(layer, rates)
    load(layer, method, rates)
    x = torch.ones(17, 128, dtype=torch.half)
    ids = torch.arange(16).expand(17, -1)
    rw = torch.ones(17, 16)
    method.apply(layer, x[:16], rw[:16], ids[:16])
    method.apply(layer, x, rw, ids)
    assert len(kernels.coop) == len(kernels.gather) == 1


def test_invalid_shapes(runtime):
    layer = runtime.experts()
    layer.moe_config.hidden_dim = 126
    with pytest.raises(ValueError, match="hidden_size"):
        create(layer, make_method(layer))
    layer.moe_config.hidden_dim = 256
    with pytest.raises(ValueError, match="shape"):
        create(layer, make_method(layer))
    layer = runtime.experts(expert_map=[0, 0])
    with pytest.raises(ValueError, match="expert map"):
        load(layer, make_method(layer))


def test_expert_markers(runtime, tmp_path, monkeypatch):
    from vllm_pqx import ops

    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    method = cfg.get_quant_method(layer, PREFIX)
    create(layer, method)
    marker = torch.tensor(-2082680531, dtype=torch.int32)
    for bad in (marker.long(), marker + 1, marker.reshape(1), torch._neg_view(marker)):
        with pytest.raises(ValueError, match=r"\.mul1 invalid"):
            send(layer, 0, "w1", "mul1", bad)
    assert not cfg.written_keys and not method.loaded
    monkeypatch.setattr(ops, "load_shard", lambda *args: pytest.fail("unexpected marker copy"))
    for expert in range(2):
        for role, proj in zip(("w1", "w3", "w2"), DEFAULT):
            assert send(layer, expert, role, "mul1", marker)
            assert (role, "mul1", expert) in method.loaded
            group = "w2" if role == "w2" else "w13"
            assert cfg.written_keys[f"{PREFIX}.{expert}.{proj}.mul1"] == (f"{PREFIX}.{group}_mul1", role)
    assert not any("_mul1_" in name for name, _ in layer.named_buffers(remove_duplicate=False))


def test_expert_writes(runtime, tmp_path, kernels):
    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    method = cfg.get_quant_method(layer, PREFIX)
    load(layer, method)
    assert cfg.written_keys.keys() == expert_data().keys()
    cfg.verify_complete_consumption(layer, require_writes=True)


SLAB = "_pqx_moe_slab_"
PLANES = ("trellis", "suh", "svh")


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
        assert len(hits) == 1 and start % 256 == 0 and view.is_contiguous(), key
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


def check_tables(method):
    order = ("w1", "w3" if method.gated else "w1", "w2")
    for prefix, role in zip("gud", order):
        for plane in PLANES:
            views = [method._plane_views[role, plane, i] for i in range(method.local_num_experts)]
            assert method.ptrs[f"{prefix}_{plane}"].tolist() == [v.data_ptr() for v in views]


@pytest.mark.parametrize("case", ["uniform", "mixed", "tp", "ep", "gateless"])
def test_slab_arena(runtime, kernels, case):
    layer = runtime.experts(4, expert_map=[1, -1, 0, -1]) if case == "ep" else runtime.experts()
    rates = MIXED if case == "mixed" else UNIFORM * (2 if case == "ep" else 1)
    names, legacy = DEFAULT, case == "gateless"
    if case == "tp":
        layer.moe_config.tp_size, layer.moe_config.tp_rank = 2, 1
    if legacy:
        layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
        layer.moe_config.is_act_and_mul = False
        names = ("up_proj", None, "down_proj")
    method = make_method(layer, rates, names, legacy=legacy)
    load(layer, method, rates, legacy=legacy)
    roles = ("w1", "w2") if legacy else ("w1", "w3", "w2")
    assert method._plane_views.keys() == {(r, p, i) for r in roles for p in PLANES for i in range(2)}
    slabs, owners = slab_owners(layer, method)
    # One slab sized to the planned bytes, with no tail beyond the alignment pad.
    assert len(slabs) == 1 and slabs[0].numel() == 256 + sum(aligned(e - s) for s, e, _ in owners[0])
    check_tables(method)


def test_slab_buffer_count(runtime, kernels):
    layer = runtime.experts(32)
    rates = UNIFORM * 16
    method = make_method(layer, rates)
    load(layer, method, rates)
    slabs, owners = slab_owners(layer, method)
    assert len(slabs) == 1 and len(owners[0]) == len(method._plane_views) == 32 * 3 * len(PLANES)
    check_tables(method)
    small = runtime.experts()
    load(small, make_method(small))
    # The buffer count does not grow with the expert count.
    assert len(dict(layer.named_buffers())) == len(dict(small.named_buffers()))


@pytest.mark.parametrize("limit", [4096, 1024])
def test_slab_chunks(runtime, kernels, monkeypatch, limit):
    from vllm_pqx import moe

    monkeypatch.setattr(moe, "_MOE_SLAB_BYTES", limit)
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    slabs, owners = slab_owners(layer, method)
    assert len(slabs) > 1 and sorted(owners) == list(range(len(slabs)))
    trellis = torch.arange(3072, dtype=torch.int32).short().view(8, 8, 48)
    scale = torch.arange(129, dtype=torch.half)[1:]
    shared = []
    for i, spans in owners.items():
        cap, used = slabs[i].numel() - 256, sum(aligned(e - s) for s, e, _ in spans)
        # No slab has unused bytes beyond the alignment pad.
        assert cap == used
        if any(key[1] == "trellis" for _, _, key in spans):
            # A 6144 B plane exceeds the slab size and gets a dedicated slab of its exact size.
            assert len(spans) == 1 and used == 6144
        else:
            shared.append(used)
        for _, _, key in spans:
            assert torch.equal(method._plane_views[key], trellis if key[1] == "trellis" else scale)
    # The twelve 256 B scale planes arrive between the large planes and still fill the fewest shared slabs.
    assert sum(shared) == 12 * 256 and len(shared) == -(-12 * 256 // limit)
    assert all(used <= limit for used in shared)
    check_tables(method)


def test_bf16_input_clamp(runtime, kernels):
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    # Every BF16 bit pattern, in decode batches of 32 rows.
    bits = (torch.arange(65536, dtype=torch.int32) - 32768).short().view(torch.bfloat16).view(-1, 32, 128)
    before = bits.view(torch.int16).clone()
    ids, rw = torch.tensor([[0, 1]]).expand(32, -1), torch.ones(32, 2)
    for x in bits:
        method.apply(layer, x, rw, ids)
    got = torch.cat([call[0] for call in kernels.coop]).flatten()
    source = bits.flatten()
    want = source.float().clamp(-65504.0, 65504.0).half()
    nan = source.isnan()
    # No NaN becomes finite and no value becomes NaN. Every other BF16 value gets the exact bits of a
    # clamp in FP32 followed by the cast.
    assert got.dtype == torch.half and int(nan.sum()) == 254
    assert torch.equal(got.isnan(), nan) and torch.equal(want.isnan(), nan)
    assert torch.equal(got[~nan].view(torch.int16), want[~nan].view(torch.int16))
    # The cast and the clamp can change a NaN payload, but each NaN stays a quiet FP16 NaN.
    assert bool(((got[nan].view(torch.int16) & 0x7E00) == 0x7E00).all())
    assert torch.equal(bits.view(torch.int16), before)
    x = torch.ones(32, 128, dtype=torch.half)
    method.apply(layer, x, rw, ids)
    assert kernels.coop[-1][0] is x
    method.apply(layer, torch._neg_view(x), rw, ids)
    assert not kernels.coop[-1][0].is_neg() and (kernels.coop[-1][0] == -1).all()


def test_identity_routing(runtime, kernels):
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    assert method._is_identity_g2l
    ids = torch.tensor([[0, 2], [-1, 1], [-5, 7]], dtype=torch.int32)
    method.apply(layer, torch.ones(3, 128, dtype=torch.half), torch.ones(3, 2), ids)
    assert kernels.coop[0][1].tolist() == [[0, -1], [-1, 1], [-1, -1]]


@pytest.mark.parametrize("rates", [UNIFORM, MIXED])
def test_decode_capture_safe(runtime, kernels, monkeypatch, rates):
    from vllm_pqx import ops

    layer = runtime.experts()
    method = make_method(layer, rates)
    load(layer, method, rates)
    limit = method.decode_max_b if method.is_mixed else method.bsz_max
    x = torch.ones(limit + 1, 128, dtype=torch.bfloat16)
    ids, rw = torch.tensor([[0, 1]]).expand(limit + 1, -1), torch.ones(limit + 1, 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(ops, "get_ext", lambda: pytest.fail("extension lookup per step"))
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("tensor built per step"))
    for bsz in (1, limit):
        assert method.apply(layer, x[:bsz], rw[:bsz], ids[:bsz]).shape == (bsz, 128)
    with pytest.raises(RuntimeError, match="graph capture"):
        method.apply(layer, x, rw, ids)
    if method.is_mixed:
        assert [run[2].data_ptr() for run in kernels.runs] == [method._mixed_out.data_ptr()] * 2
    else:
        assert len(kernels.coop) == 2


@pytest.fixture
def rdna(kernels):
    """Add the three-symbol rdna_moe ABI to the fake extension. fits() accepts S <= calls.limit."""
    calls = SimpleNamespace(runs=[], fits=[], prewarm=[], limit=64)

    def fits(S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d, gated):
        calls.fits.append((S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d, gated))
        return S <= calls.limit

    def rdna_moe(y, sel, weights, gu_trellis, gu_suh, gu_svh, d_trellis, d_suh, d_svh, g_bias, u_bias, d_bias,
                 yh, gu, a_had, out, out_dst, K_gu, cb_gu, K_d, cb_d, act, gated, act_limit, act_limit2,
                 min_expert, max_expert):
        n_proj, slots, experts = 2 if gated else 1, sel.numel(), len(d_trellis)
        assert y.dtype == weights.dtype == yh.dtype == gu.dtype == a_had.dtype == torch.half
        assert sel.dtype == torch.long and out.dtype == out_dst.dtype == torch.float32
        assert (g_bias, u_bias, d_bias, cb_gu, cb_d) == (None, None, None, 2, 2)
        assert (act_limit, act_limit2) == (kernels.act_limit, 0.0)
        assert (min_expert, max_expert) == (0, experts) and sel.shape == weights.shape == (len(y), sel.shape[1])
        for tables, count in (((gu_trellis, gu_suh, gu_svh), n_proj * experts), ((d_trellis, d_suh, d_svh), experts)):
            for t in tables:
                assert t.dtype == torch.long and t.is_contiguous() and len(t) == count
                assert all(p and p % 256 == 0 for p in t.tolist())
        assert len(yh) >= n_proj * slots and len(gu) >= n_proj * slots and min(len(a_had), len(out)) >= slots
        assert yh.shape[1] == out.shape[1] and gu.shape[1] == a_had.shape[1] and y.shape[1] <= yh.shape[1]
        assert out_dst.shape == y.shape and out_dst.data_ptr() % 16 == 0
        assert all(t.is_contiguous() for t in (y, sel, weights, yh, gu, a_had, out, out_dst))
        spans = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in (y, yh, gu, a_had, out, out_dst)]
        assert all(a[1] <= b[0] or b[1] <= a[0] for i, a in enumerate(spans) for b in spans[i + 1:])
        calls.runs.append(SimpleNamespace(y=y, sel=sel, gate_up=(gu_trellis, gu_suh, gu_svh),
                                          down=(d_trellis, d_suh, d_svh), yh=yh, gu=gu, out_dst=out_dst,
                                          codes=(K_gu, K_d), act=act, gated=gated))
        out_dst.fill_(-len(calls.runs))

    ext = sys.modules["pqx_ext"]
    ext.rdna_moe, ext.rdna_moe_fits, ext.rdna_moe_prewarm = rdna_moe, fits, calls.prewarm.append
    ext.recommend_moe_backend = lambda mixed: "optionb" if mixed else "rdna_moe"
    return calls


def test_rdna_rate_codes(runtime):
    from vllm_pqx.moe import _encode_rdna_rate

    rates = (*range(1, 9), 1.5, 2.5, 3.5, 0.5, 4.5, 9)
    assert [_encode_rdna_rate(k) for k in rates] == [*range(1, 9), 17, 18, 19, None, None, None]


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("pair,codes", [((3, 3), (3, 3)), ((1.5, 2.5), (17, 18)), ((3.5, 8), (19, 8))])
def test_rdna_moe(runtime, kernels, rdna, gated, pair, codes):
    layer = runtime.experts()
    names = DEFAULT
    if not gated:
        layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
        layer.moe_config.is_act_and_mul = False
        names = ("up_proj", None, "down_proj")
    rates = [pair] * 2
    method = make_method(layer, rates, names, legacy=not gated)
    load(layer, method, rates, legacy=not gated)
    assert method.moe_backend == "rdna_moe" and method.rdna_bsz_max == method.bsz_max == 32
    assert rdna.fits == [(64, 128, 128, 128, codes[0], 2, codes[1], 2, gated)] and rdna.prewarm == [0]
    x = torch.ones(3, 128, dtype=torch.half)
    out = method.apply(layer, x, torch.ones(3, 2), torch.tensor([[0, 1], [1, -1], [5, 0]]))
    run, = rdna.runs
    assert out.dtype == x.dtype and (out == -1).all() and not kernels.coop
    assert run.codes == codes and run.act == method.act_id and run.gated is gated
    assert run.sel.tolist() == [[0, 1], [1, -1], [-1, 0]]
    gate_up = ("w1", "w3") if gated else ("w1",)
    for table, plane in zip(run.gate_up, PLANES):
        assert table.tolist() == [method._plane_views[r, plane, i].data_ptr() for r in gate_up for i in range(2)]
        assert gated or table is method.ptrs["u_" + plane]
    for table, plane in zip(run.down, PLANES):
        assert table is method.ptrs["d_" + plane]
    # yh and gu reuse the coop gate and up scratch, so rdna_moe adds no scratch bytes.
    had_g, had_u, gu_g, gu_u = method.work[:4]
    assert (run.yh.data_ptr(), run.gu.data_ptr()) == (had_g.data_ptr(), gu_g.data_ptr())
    assert (len(run.yh), len(run.gu)) == ((2 if gated else 1) * len(had_g), (2 if gated else 1) * len(gu_g))
    assert had_u.data_ptr() == had_g.data_ptr() + had_g.nbytes and gu_u.data_ptr() == gu_g.data_ptr() + gu_g.nbytes
    assert run.out_dst.data_ptr() == method.work[-1].data_ptr()


def test_rdna_tiers(runtime, kernels, rdna):
    rdna.limit = 16
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    assert (method.rdna_bsz_max, method.bsz_max) == (8, 32)
    x = torch.ones(40, 128, dtype=torch.half)
    ids, rw = torch.tensor([[0, 1]]).expand(40, -1), torch.ones(40, 2)
    for bsz in (1, 8, 9, 32, 33):
        assert method.apply(layer, x[:bsz], rw[:bsz], ids[:bsz]).shape == (bsz, 128)
    assert [len(run.y) for run in rdna.runs] == [1, 8]
    assert [len(call[0]) for call in kernels.coop] == [9, 32] and len(kernels.gather) == 1
    # CUDA warm-up runs the tier that serves each capture size.
    from vllm_pqx import ops
    method._warm(torch.device("cpu"))
    sizes = [m for m in ops.CAPTURE_SIZES if m <= method.bsz_max]
    assert [len(run.y) for run in rdna.runs[2:]] == [m for m in sizes if m <= 8]
    assert [len(call[0]) for call in kernels.coop[2:]] == [m for m in sizes if m > 8]


def test_rdna_narrow_hidden(runtime, kernels, rdna):
    layer = runtime.experts()
    layer.moe_config.hidden_dim = 124
    method = make_method(layer)
    load(layer, method)
    x = torch.ones(5, 124, dtype=torch.half)
    out = method.apply(layer, x, torch.ones(5, 2), torch.tensor([[0, 1]] * 5))
    run, = rdna.runs
    assert out.shape == run.out_dst.shape == (5, 124) and run.out_dst.is_contiguous() and run.yh.shape[1] == 128
    assert run.out_dst.data_ptr() == method.work[-1].data_ptr()


@pytest.mark.parametrize("explicit", [False, True])
def test_rdna_half_gemv_off(runtime, kernels, rdna, monkeypatch, explicit):
    monkeypatch.setenv("EXL3_ROCM_HALF_GEMV", " Off ")
    if explicit:
        monkeypatch.setenv("PQX_MOE_BACKEND", "rdna_moe")
    rates = [(2.5, 3)] * 2
    layer = runtime.experts()
    if explicit:
        with pytest.raises(ValueError, match="EXL3_ROCM_HALF_GEMV"):
            load(layer, make_method(layer, rates), rates)
        assert not layer._pqx_ready
    else:
        method = make_method(layer, rates)
        load(layer, method, rates)
        assert (method.moe_backend, method.rdna_bsz_max) == ("stock_coop", 0)
        method.apply(layer, torch.ones(1, 128, dtype=torch.half), torch.ones(1, 2), torch.tensor([[0, 1]]))
        assert len(kernels.coop) == 1 and not rdna.runs
    assert not rdna.fits and not rdna.prewarm
    # Integer rates do not use the half-rate GEMV.
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    assert method.moe_backend == "rdna_moe" and rdna.prewarm == [0]


def test_rdna_prewarm(runtime, kernels, rdna, monkeypatch):
    config = SimpleNamespace(_warm_rdna_devices=set(), _record_shard=lambda *args: None,
                             verify_complete_consumption=lambda: None)
    for _ in range(2):
        layer = runtime.experts()
        load(layer, make_method(layer, config=config))
    assert rdna.prewarm == [0] and config._warm_rdna_devices == {0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer = runtime.experts()
    with pytest.raises(RuntimeError, match="rdna_moe prewarm requires execution outside CUDA graph capture"):
        load(layer, make_method(layer))
    assert rdna.prewarm == [0] and not layer._pqx_ready


def test_expert_map_mutation_rejected(runtime, kernels):
    # Post-load permutation: experts loaded under [0, 1], then map swapped to [1, 0] before finalization.
    layer = runtime.experts(2, expert_map=[0, 1])
    method = make_method(layer, MIXED)
    create(layer, method)
    for e, (gu, down) in enumerate(MIXED):
        for role, k in (("w1", gu), ("w3", gu), ("w2", down)):
            send(layer, e, role, "trellis", torch.zeros(8, 8, int(16 * k), dtype=torch.int16))
            send(layer, e, role, "suh", torch.ones(128, dtype=torch.half))
            send(layer, e, role, "svh", torch.ones(128, dtype=torch.half))
            send(layer, e, role, "mul1", torch.tensor(-2082680531, dtype=torch.int32))
    layer.expert_map = [1, 0]
    with pytest.raises(ValueError, match="expert map"):
        method.process_weights_after_loading(layer)
    assert not layer._pqx_ready and not method._ready
    # Mid-load mutation must also fail closed.
    layer2 = runtime.experts(2, expert_map=[0, 1])
    method2 = make_method(layer2, MIXED)
    create(layer2, method2)
    layer2.expert_map = [1, 0]
    with pytest.raises(ValueError, match="expert map"):
        send(layer2, 0, "w1", "mul1", torch.tensor(-2082680531, dtype=torch.int32))


def test_rdna_reprepare_resets_backend(runtime, kernels, rdna, monkeypatch):
    # Prepare eligible layer with rdna_moe, then re-prepare with stock_coop.
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    assert method.moe_backend == "rdna_moe" and method.rdna_bsz_max == 32
    monkeypatch.setenv("PQX_MOE_BACKEND", "stock_coop")
    method.process_weights_after_loading(layer)
    assert method.moe_backend == "stock_coop" and method.rdna_bsz_max == 0
    x = torch.ones(1, 128, dtype=torch.half)
    ids, rw = torch.tensor([[0, 1]]), torch.ones(1, 2)
    method.apply(layer, x, rw, ids)
    assert len(kernels.coop) == 1 and not rdna.runs
    # Re-prepare a 2.5-bit layer after disabling EXL3_ROCM_HALF_GEMV.
    monkeypatch.delenv("PQX_MOE_BACKEND")
    rates = [(2.5, 3)] * 2
    layer2 = runtime.experts()
    method2 = make_method(layer2, rates)
    load(layer2, method2, rates)
    assert method2.moe_backend == "rdna_moe" and method2.rdna_bsz_max == 32
    monkeypatch.setenv("EXL3_ROCM_HALF_GEMV", "0")
    method2.process_weights_after_loading(layer2)
    assert method2.moe_backend == "stock_coop" and method2.rdna_bsz_max == 0
    method2.apply(layer2, x, rw, ids)
    assert len(kernels.coop) == 2 and not rdna.runs
    # Explicit rdna_moe failure leaves layer unready and rdna_bsz_max == 0.
    monkeypatch.setenv("PQX_MOE_BACKEND", "rdna_moe")
    with pytest.raises(ValueError, match="EXL3_ROCM_HALF_GEMV"):
        method2.process_weights_after_loading(layer2)
    assert method2.rdna_bsz_max == 0 and not method2._ready and not layer2._pqx_ready


@pytest.mark.parametrize("value", [0, -1.0, True, False, math.nan, math.inf, 1e-45, 1e-10, 1e-5, 65520.0, 1e5, 1e40,
                                   "10.0", [10.0], "conflict"])
def test_invalid_swiglu_limit(runtime, tmp_path, value):
    cfg = configured(runtime, write(tmp_path, expert_data()))
    layer = runtime.experts()
    layer.swiglu_limit = 10.0 if value == "conflict" else value
    if value == "conflict":
        layer.moe_config.swiglu_limit = 7.0
    with pytest.raises(ValueError, match=("conflicting" if value == "conflict" else "invalid") + " swiglu_limit"):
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


def swiglu(x, limit):
    """The ACT_SILU gate of the native kernels for an expert whose gate input is x and whose up input is x with its
    columns reversed: min(silu(g), limit) * clamp(u, -limit, limit) when limit != 0."""
    g, u = x.float(), x.float().flip(-1)
    h = nn.functional.silu(g)
    return h.clamp(max=limit) * u.clamp(-limit, limit) if limit else h * u


@pytest.fixture
def gated(kernels, rdna, monkeypatch):
    """Make each fake MoE kernel, after its own checks, return the sum over valid routes of weight * swiglu."""
    ext = sys.modules["pqx_ext"]

    def routed(x, sel, rw, limit):
        return swiglu(x, limit) * (rw.float() * (sel >= 0)).sum(1, keepdim=True)

    def prefill(x, counts, tokens, rw, limit, scratch, base, lo, hi, **_):
        for i, n in enumerate(counts.tolist()):
            if lo <= n <= hi:
                rows, dst = slice(int(counts[:i].sum()), int(counts[:i + 1].sum())), int(base[i])
                scratch[dst:dst + n] = swiglu(x[tokens[rows]], limit) * rw[rows, None].float()

    for name, write in (
            ("exl3_moe_coop", lambda x, sel, rw, limit, out, **_: out[:len(x)].copy_(routed(x, sel, rw, limit))),
            ("rdna_moe", lambda y, sel, weights, act_limit, out_dst, **_: out_dst.copy_(
                routed(y, sel, weights, act_limit))),
            ("exl3_moe", prefill)):
        def run(*args, fake=getattr(ext, name), write=write):
            fake(*args)
            write(**inspect.signature(fake).bind(*args).arguments)
        monkeypatch.setattr(ext, name, run)
    plan_run = ext.OptionBMoePlan.run

    def run_plan(self, x, sel, rw, out, mode):
        plan_run(self, x, sel, rw, out, mode)
        out.copy_(routed(x, sel, rw, self.kwargs["act_limit"]))
    monkeypatch.setattr(ext.OptionBMoePlan, "run", run_plan)


@pytest.mark.parametrize("owner", ["layer", "moe_config", "moe_parallel_config"])
@pytest.mark.parametrize("path", ["stock_coop", "rdna_moe", "optionb", "prefill"])
def test_swiglu_limit(runtime, kernels, rdna, gated, monkeypatch, owner, path):
    if path == "stock_coop":
        monkeypatch.setenv("PQX_MOE_BACKEND", "stock_coop")
    rates = MIXED if path == "optionb" else UNIFORM
    bsz = 40 if path == "prefill" else 4
    # (gate, up) inputs: both above the limit, gate above and up below -limit, up alone above it, and interior.
    pairs = torch.tensor([(20, 15), (10.5, -12), (0.5, 25), (-14, 30), (12, 3), (-2, -11), (1.5, -0.75)])
    row = torch.zeros(128)
    row[:len(pairs)], row[-len(pairs):] = pairs[:, 0], pairs[:, 1].flip(0)
    x = (row + torch.arange(bsz)[:, None] / 8).half()
    ids, rw = torch.tensor([[0, 1]]).expand(bsz, -1), torch.ones(bsz, 2)
    outs = {}
    for limit in (10.0, None):
        layer = runtime.experts()
        layer.moe_config.moe_parallel_config = SimpleNamespace()
        target = {"layer": layer, "moe_config": layer.moe_config}.get(owner, layer.moe_config.moe_parallel_config)
        target.swiglu_limit, kernels.act_limit = limit, limit or 0.0
        method = make_method(layer, rates)
        load(layer, method, rates)
        assert method.supports_swiglu_limit and (method.swiglu_limit, method.act_limit) == (limit, limit or 0.0)
        outs[limit] = method.apply(layer, x, rw, ids)
    served = {"stock_coop": kernels.coop, "rdna_moe": rdna.runs, "optionb": kernels.runs, "prefill": kernels.gather}
    assert all(bool(calls) == (name == path) for name, calls in served.items())
    if path == "optionb":
        assert [(p["act_limit"], p["act_limit2"]) for p in kernels.plans] == [(10.0, 0.0), (0.0, 0.0)]
    g, u = x.float(), x.float().flip(-1)
    reference = torch.minimum(nn.functional.silu(g), torch.tensor(10.0)) * torch.clamp(u, -10.0, 10.0) * 2
    assert torch.equal(outs[10.0], reference.half())
    assert (outs[10.0][0, [0, -1]] == 200).all() and outs[10.0][0, 1] == -200
    # Columns 121 to 127 hold the pairs swapped, so (-11, -2) and (-0.75, 1.5) stay inside the limit there.
    assert (outs[10.0] != outs[None]).any(0).nonzero().flatten().tolist() == [*range(6), *range(123, 128)]
    # Clamping the gate after the SiLU, as the kernels do, or before it moves a gate value by at most 4.5e-4.
    gate = torch.linspace(-30, 30, 60001, dtype=torch.float64)
    gap = (nn.functional.silu(gate).clamp(max=10) - nn.functional.silu(gate.clamp(max=10))).abs().max()
    assert gap <= 10.0 / (1.0 + math.exp(10.0)) + 1e-6


def test_swiglu_limit_fp16_range_and_pre_silu_contract(runtime):
    # Exact FP16 normal boundaries are accepted; non-exact FP32 values round to the FP16 kernel threshold.
    for raw, expected in ((2.0**-14, 2.0**-14), (10.0001, 10.0), (65504.0, 65504.0)):
        layer = runtime.experts()
        layer.swiglu_limit = raw
        method = make_method(layer)
        method.bind(layer)
        assert method.swiglu_limit == expected and method.act_limit == expected
    # Values that underflow to 0 or overflow to inf in FP16 (rdna_moe / prefill) are refused.
    for bad in (1e-10, 1e-5, 65520.0, 1e5):
        layer = runtime.experts()
        layer.swiglu_limit = bad
        with pytest.raises(ValueError, match="invalid swiglu_limit"):
            make_method(layer).bind(layer)
    # Explicitly pin the documented post-SiLU vs pre-SiLU contract (exact for g <= L; 1 BF16 ULP at L=10; large at L=1).
    g10 = torch.linspace(-30, 30, 60001, dtype=torch.float64)
    post10 = nn.functional.silu(g10).clamp(max=10.0)
    pre10 = nn.functional.silu(g10.clamp(max=10.0))
    assert torch.equal(post10[g10 <= 10.0], pre10[g10 <= 10.0])
    assert (post10 - pre10).min().item() >= 0.0
    assert (post10 - pre10).max().item() <= 10.0 / (1.0 + math.exp(10.0)) + 1e-12
    g_edge, u_edge = torch.tensor(20.0), torch.tensor(9.875)
    post_bf16 = (nn.functional.silu(g_edge).clamp(max=10.0) * u_edge.clamp(-10.0, 10.0)).bfloat16().item()
    pre_bf16 = (nn.functional.silu(g_edge.clamp(max=10.0)) * u_edge.clamp(-10.0, 10.0)).bfloat16().item()
    assert post_bf16 == 99.0 and pre_bf16 == 98.5
    gap1 = (nn.functional.silu(torch.tensor(20.0)).clamp(max=1.0) - nn.functional.silu(torch.tensor(1.0))).item()
    assert gap1 > 0.26


def test_fused_moe_prep_decode_prefill_and_mode(runtime, kernels, monkeypatch):
    from vllm_pqx import ops

    seen = []

    def prep(x, ids, w, g2l, local_e, hi, out_x16, out_sel, out_rw):
        for t in (x, ids, w):
            assert (t.shape[1] <= 1 or t.stride(1) == 1) and (t.shape[0] <= 1 or t.stride(0) >= t.shape[1])
        seen.append((len(x), hi, out_x16.data_ptr()))
        ops.moe_bf16_prep(None, x, ids, w, g2l, local_e, hi, out_x16=out_x16, out_sel=out_sel, out_rw=out_rw)

    monkeypatch.setattr(sys.modules["pqx_ext"], "pqx_moe_bf16_prep", prep, raising=False)
    for hidden, bsz in ((128, 3), (124, 300)):
        layer = runtime.experts()
        layer.moe_config.hidden_dim = hidden
        method = make_method(layer)
        load(layer, method)
        x = (torch.arange(bsz * hidden) % 7 - 3).view(bsz, hidden).bfloat16()
        ids, rw = torch.tensor([[0, 1]]).expand(bsz, -1), torch.full((bsz, 2), 0.5)
        monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "off")
        want = method.apply(layer, x, rw, ids)
        ref = [t.clone() for t in kernels.coop[-1][:2]] if kernels.coop else None
        assert not seen
        monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "auto")
        got = method.apply(layer, x, rw, ids)
        assert [s[:2] for s in seen] == [(bsz, 128)] and got.shape == want.shape == (bsz, hidden)
        if hidden == 128:
            # The fake coop kernel writes its call count, so compare the inputs it received.
            assert all(torch.equal(a, b) for a, b in zip(kernels.coop[-1][:2], ref))
            assert seen == [(bsz, 128, method._prep_bufs[0].data_ptr())]
            assert kernels.coop[-1][0].data_ptr() == method._prep_bufs[0].data_ptr()
        else:
            assert torch.equal(got, want) and method._prep_bufs is None
        seen.clear()
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "on")
    with pytest.raises(ValueError, match="Invalid VLLM_PQX_MOE_FUSED=on"):
        method.apply(layer, x[:0], rw[:0], ids[:0])
    with pytest.raises(ValueError, match="Invalid VLLM_PQX_MOE_FUSED=on"):
        method.process_weights_after_loading(layer)
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "force")
    monkeypatch.delattr(sys.modules["pqx_ext"], "pqx_moe_bf16_prep")
    with pytest.raises(ValueError, match="force but pqx_ext lacks pqx_moe_bf16_prep"):
        method.process_weights_after_loading(layer)


def test_fused_moe_prep_capture_routing_layout(runtime, kernels, monkeypatch):
    from vllm_pqx import ops

    seen = []

    def prep(x, ids, w, g2l, local_e, hi, out_x16, out_sel, out_rw):
        for t in (x, ids, w):
            assert (t.shape[1] <= 1 or t.stride(1) == 1) and (t.shape[0] <= 1 or t.stride(0) >= t.shape[1])
        seen.append((len(x), out_x16.data_ptr()))
        ops.moe_bf16_prep(None, x, ids, w, g2l, local_e, hi, out_x16=out_x16, out_sel=out_sel, out_rw=out_rw)

    monkeypatch.setattr(sys.modules["pqx_ext"], "pqx_moe_bf16_prep", prep, raising=False)
    layer = runtime.experts()
    method = make_method(layer)
    load(layer, method)
    x = (torch.arange(3 * 128) % 7 - 3).view(3, 128).bfloat16()
    rw = torch.full((3, 2), 0.5)
    ids_expanded = torch.tensor([[0, 1]]).expand(3, -1)
    ids_native = ids_expanded.contiguous()
    monkeypatch.setattr(ops, "_capturing", lambda t: True)
    # Inside capture, expanded zero-stride routing IDs bypass native prep via _torch_prep without allocating buffers.
    got_fb = method.apply(layer, x, rw, ids_expanded)
    assert not seen
    # Native-stride routing IDs inside capture still run native prep into persistent _prep_bufs.
    got_native = method.apply(layer, x, rw, ids_native)
    assert seen == [(3, method._prep_bufs[0].data_ptr())]
    assert torch.equal(kernels.coop[-1][0], kernels.coop[-2][0]) and torch.equal(kernels.coop[-1][1], kernels.coop[-2][1])
    assert got_fb.shape == got_native.shape == (3, 128)


def _install_fused_moe_ops(monkeypatch, *, gemm_fn=None):
    """Install fake pqx_moe_bf16_prep, pqx_moe_swiglu_clamp, pqx_moe_weighted_reduce_bf16 (and optional exl3_gemm)
    on pqx_ext, delegating math to the ops.py FP32 references and recording every invocation."""
    from vllm_pqx import ops

    ext = sys.modules["pqx_ext"]
    log = SimpleNamespace(prep=[], swiglu=[], reduce=[], gemm=[])

    def prep(x, ids, w, g2l, local_e, hi, out_x16, out_sel, out_rw):
        log.prep.append((len(x), hi))
        ops.moe_bf16_prep(None, x, ids, w, g2l, local_e, hi, out_x16=out_x16, out_sel=out_sel, out_rw=out_rw)

    def swiglu_clamp(gate, up, layout, limit, slot_w, sel, down_suh, i_pad, out_dtype, out):
        assert layout == "separate" and up is not None and sel is None and down_suh is None and slot_w is None
        assert gate.dtype == up.dtype == torch.float32 and out.dtype == torch.half
        assert out.shape == (gate.shape[0], i_pad) and out.data_ptr() % 8 == 0
        log.swiglu.append((tuple(gate.shape), limit, i_pad, out_dtype))
        ops.moe_swiglu_clamp(None, gate, up, layout=layout, limit=limit, slot_w=slot_w, sel=sel,
                             down_suh=down_suh, i_pad=i_pad, out_dtype=out_dtype, out=out)

    def reduce_bf16(expert_out, sel, rw, slot_map, pre_weighted, scale, shared, h, out):
        assert expert_out.dtype == torch.float32 and sel.dtype == torch.int64 and out.dtype == torch.bfloat16
        assert slot_map is not None and slot_map.dtype == torch.int64 and slot_map.shape == sel.shape
        assert out.shape == (sel.shape[0], h) and scale is None and shared is None
        log.reduce.append((tuple(sel.shape), pre_weighted, rw is not None, h))
        ops.moe_weighted_reduce_bf16(None, expert_out, sel, rw, slot_map=slot_map, pre_weighted=pre_weighted,
                                     scale=scale, shared=shared, hidden_size=h, out=out)

    monkeypatch.setattr(ext, "pqx_moe_bf16_prep", prep, raising=False)
    monkeypatch.setattr(ext, "pqx_moe_swiglu_clamp", swiglu_clamp, raising=False)
    monkeypatch.setattr(ext, "pqx_moe_weighted_reduce_bf16", reduce_bf16, raising=False)
    if gemm_fn is not None:
        def checked_gemm(x, trellis, c, suh, a_had, svh, shape_idx, mcg, mul1, num_sms):
            assert x.dtype == torch.half and x.is_contiguous() and x.data_ptr() % 16 == 0
            assert c.dtype == torch.float32 and c.is_contiguous() and c.data_ptr() % 16 == 0
            assert suh is not None and a_had is not None and svh is not None
            assert a_had.dtype == torch.half and a_had.shape == x.shape and a_had.is_contiguous()
            assert (shape_idx, mcg, mul1, num_sms) == (-1, False, True, 0)
            log.gemm.append((tuple(x.shape), tuple(c.shape), trellis.data_ptr()))
            gemm_fn(x, trellis, c, suh, svh)

        monkeypatch.setattr(ext, "exl3_gemm", checked_gemm, raising=False)
    return log


@pytest.mark.parametrize("case", ["uniform_dup_narrow", "mixed_perm", "all_inactive"])
def test_prefill_bf16_weighted_reduce_wiring(runtime, kernels, monkeypatch, case):
    log = _install_fused_moe_ops(monkeypatch)
    layer = runtime.experts()
    if case == "uniform_dup_narrow":
        layer.moe_config.hidden_dim = 124
        rates, bsz = UNIFORM, 300
        # Duplicate expert 0 hits recursive chunk split (128, 128, 44); mix foreign, OOB, zero-weight and all-inactive.
        ids = torch.tensor([[0, 0]] * bsz, dtype=torch.int64)
        rw = torch.full((bsz, 2), 0.5)
        ids[5] = torch.tensor([-1, 0])
        ids[13] = torch.tensor([-1, 7])
        rw[21, 1] = 0.0
        rw[22] = 0.0
    elif case == "mixed_perm":
        rates, bsz = MIXED, 20
        ids = torch.tensor([[0, 1], [1, -1], [-1, 5], [0, 0]] * 5, dtype=torch.int64)
        rw = torch.tensor([[0.5, 0.25], [0.75, 0.5], [0.5, 0.5], [0.0, 0.375]] * 5)
    else:
        rates, bsz = UNIFORM, 40
        ids = torch.full((bsz, 2), -1, dtype=torch.int64)
        rw = torch.full((bsz, 2), 0.5)
    method = make_method(layer, rates)
    load(layer, method, rates)
    hidden = layer.moe_config.hidden_dim
    x = ((torch.arange(bsz * hidden) % 19 - 9) / 4).view(bsz, hidden).bfloat16()
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "off")
    want = method.apply(layer, x, rw, ids)
    gather_off = len(kernels.gather)
    assert gather_off > 0 and not log.reduce
    kernels.gather.clear()

    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "auto")
    got = method.apply(layer, x, rw, ids)
    assert got.dtype == torch.bfloat16 and got.shape == want.shape == (bsz, hidden)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert not kernels.gather
    if case == "uniform_dup_narrow":
        assert [shape[0] for shape, _, _, _ in log.reduce] == [128, 128, 44]
    elif case == "mixed_perm":
        assert [shape[0] for shape, _, _, _ in log.reduce] == [20]
    else:
        assert [shape[0] for shape, _, _, _ in log.reduce] == [40] and not got.any()
    assert all(pre_w is True and has_rw is False and h == hidden for _, pre_w, has_rw, h in log.reduce)

    # FP16 prefill stays on exl3_moe_gather and does not invoke pqx_moe_weighted_reduce_bf16.
    log.reduce.clear()
    out_f16 = method.apply(layer, x.half(), rw, ids)
    assert out_f16.dtype == torch.half and not log.reduce and len(kernels.gather) == gather_off


@pytest.mark.parametrize("limit,rates,hidden,inter,bsz,dtype", [
    (10.0, UNIFORM, 128, 128, 4, torch.bfloat16),
    (1.0, UNIFORM, 128, 128, 4, torch.bfloat16),
    (10.0, MIXED, 124, 100, 6, torch.bfloat16),
    (10.0, UNIFORM, 124, 200, 6, torch.bfloat16),
    (10.0, UNIFORM, 124, 100, 160, torch.bfloat16),
    (10.0, MIXED, 124, 100, 6, torch.half),
])
def test_split_pre_silu_swiglu_exact_and_shapes(runtime, kernels, rdna, monkeypatch,
                                                limit, rates, hidden, inter, bsz, dtype):
    from vllm_pqx import ops

    # Deterministic per-(role, expert) projection table keyed by trellis pointer.
    role_of = {}

    def fake_gemm(x, trellis, c, suh, svh):
        role, expert = role_of[trellis.data_ptr()]
        xf = x.float()
        if role == "w1":
            # Gate: tile active x[:, :hidden] across [0:inter]; poison padded columns [inter:] with NaN.
            c.fill_(math.nan)
            for s in range(0, inter, hidden):
                w = min(hidden, inter - s)
                c[:, s:s + w] = xf[:, :w] * (1.0 + 0.125 * expert)
        elif role == "w3":
            # Up: tile flipped active x[:, :hidden] across [0:inter]; poison padded columns [inter:] with NaN.
            c.fill_(math.nan)
            x_flip = xf[:, :hidden].flip(-1)
            for s in range(0, inter, hidden):
                w = min(hidden, inter - s)
                c[:, s:s + w] = x_flip[:, :w] * (1.0 - 0.125 * expert)
        else:
            # Down: verify padded columns [inter:] were zeroed by pqx_moe_swiglu_clamp, then fold [0:inter] into hidden.
            assert not x[:, inter:].any() and not x.isnan().any()
            c.zero_()
            for s in range(0, inter, hidden):
                w = min(hidden, inter - s)
                c[:, :w] += xf[:, s:s + w] * (1.0 + 0.25 * expert)

    log = _install_fused_moe_ops(monkeypatch, gemm_fn=fake_gemm)
    ep = len(rates) == 2 and bsz == 6
    layer = runtime.experts(4 if ep else 2, expert_map=[1, -1, 0, -1] if ep else None)
    layer.moe_config.hidden_dim = hidden
    layer.moe_config.intermediate_size_per_partition = inter
    layer.swiglu_limit = limit
    full_rates = rates * (2 if ep else 1)
    method = make_method(layer, full_rates)
    # Fix leaf shapes for non-128 hidden / intermediate before create_weights binds and validates them.
    for name, leaf in method.leaves.items():
        shape = (inter, hidden) if name.endswith(".down_proj") else (hidden, inter)
        leaf.in_pad, leaf.out_pad = ops.pad_128(shape[0]), ops.pad_128(shape[1])
        leaf.logical_shape = list(shape)
    create(layer, method)
    for e, (gu, down) in enumerate(full_rates):
        local = layer._map_global_expert_id_to_local_expert_id(e) != -1
        for sid, k in (("w1", gu), ("w3", gu), ("w2", down)):
            d, n = (method.inter, method.hi) if sid == "w2" else (method.hi, method.inter)
            t = torch.zeros((d // 16, n // 16, int(16 * k)), dtype=torch.int16)
            assert send(layer, e, sid, "trellis", t) is local
            assert send(layer, e, sid, "suh", torch.ones(d, dtype=torch.half)) is local
            assert send(layer, e, sid, "svh", torch.ones(n, dtype=torch.half)) is local
            assert send(layer, e, sid, "mul1", torch.tensor(-2082680531, dtype=torch.int32)) is local
    method.process_weights_after_loading(layer)
    assert method._split_swiglu_ok
    for (role, plane, e), view in method._plane_views.items():
        if plane == "trellis":
            role_of[view.data_ptr()] = (role, e)

    # Row 0 plants the pre-SiLU witness: g = 20.0 (col 0), u = 9.875 (flipped col 0 -> col hidden-1).
    # At L=1: pre-SiLU silu(1)*1 = 0.7310586 (post-SiLU min(silu(20),1)*1 = 1.0).
    x = torch.zeros((bsz, hidden), dtype=dtype)
    for r in range(bsz):
        x[r, 0] = 20.0 if r == 0 else float((r % 9) - 4) * 3.0
        x[r, hidden - 1] = 9.875 if r == 0 else float(((r + 3) % 7) - 3) * 2.5
        x[r, 1] = -12.0 + (r % 5)
        x[r, hidden - 2] = 15.0 - (r % 4) * 5.0
    if ep:
        ids = torch.tensor([[2, 0], [1, 2], [0, 0], [-1, 3], [2, 2], [1, 3]], dtype=torch.int64)
        rw = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.25, 0.75], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    else:
        ids = torch.tensor([[0, 1]] * bsz, dtype=torch.int64)
        ids[0] = torch.tensor([0, -1])
        ids[1] = torch.tensor([0, 0])
        ids[2] = torch.tensor([-1, 5])
        rw = torch.full((bsz, 2), 0.5)
        rw[0, 0] = 1.0
        rw[3, 1] = 0.0

    # Snapshot _GEMM_SCRATCH size before large prefill (> MAX_DECODE_ROWS) to verify bounded scratch reuse.
    pool_before = {k: v.numel() for k, v in ops._GEMM_SCRATCH.items()}
    got = method.apply(layer, x, rw, ids)
    assert got.dtype == dtype and got.shape == (bsz, hidden)
    assert not kernels.coop and not rdna.runs and not kernels.runs and not kernels.fused and not kernels.gather
    assert len(log.swiglu) == 1 and log.swiglu[0][1:] == (limit, method.inter, "float16")
    assert log.swiglu[0][0][1] == inter
    assert len(log.gemm) > 0 and all(shape[0] <= ops.MAX_DECODE_ROWS for shape, _, _ in log.gemm)
    if dtype == torch.bfloat16:
        assert len(log.reduce) == 1 and log.reduce[0] == ((bsz, 2), False, True, hidden)
    else:
        assert not log.reduce
    if bsz > ops.MAX_DECODE_ROWS:
        max_pool = ops.MAX_DECODE_ROWS * max(method.hi, method.inter)
        assert all(v.numel() <= max(pool_before.get(k, 0), max_pool) for k, v in ops._GEMM_SCRATCH.items())

    # Witness check on row 0 (single active slot -> local expert 0 with weight 1.0, scale 1.0).
    if limit == 1.0 and dtype == torch.bfloat16:
        assert abs(got[0, 0].item() - torch.tensor(1.0).sigmoid().item()) < 0.01 and got[0, 0].item() < 0.75

    # Independent FP32 reference across every row, slot, rate, EP map, and padding boundary.
    x16_ref = x.float().clamp(-65504.0, 65504.0).half() if dtype == torch.bfloat16 else x
    g2l = method._expert_map
    ref = torch.zeros((bsz, hidden), dtype=torch.float32)
    for r in range(bsz):
        xr = x16_ref[r].float()
        xr_flip = xr.flip(-1)
        for k_slot in range(2):
            gid = int(ids[r, k_slot].item())
            e = g2l[gid] if 0 <= gid < len(g2l) else -1
            wt = float(rw[r, k_slot].half().item())
            if e < 0 or wt == 0.0:
                continue
            g = torch.empty(inter, dtype=torch.float32)
            u = torch.empty(inter, dtype=torch.float32)
            for s in range(0, inter, hidden):
                w = min(hidden, inter - s)
                g[s:s + w] = xr[:w] * (1.0 + 0.125 * e)
                u[s:s + w] = xr_flip[:w] * (1.0 - 0.125 * e)
            act = (nn.functional.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)).half().float()
            out_e = torch.zeros(hidden, dtype=torch.float32)
            for s in range(0, inter, hidden):
                w = min(hidden, inter - s)
                out_e[:w] += act[s:s + w] * (1.0 + 0.25 * e)
            ref[r] += wt * out_e
    want = ref.to(dtype)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))

    # All-inactive batch returns zeros without launching GEMM, SwiGLU, or reduce.
    log.gemm.clear()
    log.swiglu.clear()
    log.reduce.clear()
    zero_out = method.apply(layer, x[:2], torch.zeros(2, 2), torch.full((2, 2), -1, dtype=torch.int64))
    assert zero_out.dtype == dtype and zero_out.shape == (2, hidden) and not zero_out.any()
    assert not log.gemm and not log.swiglu and not log.reduce


def test_split_pre_silu_guardrails_and_unclamped_decode(runtime, kernels, rdna, gated, monkeypatch):
    from vllm_pqx import ops

    def fake_gemm(x, trellis, c, suh, svh):
        c.fill_(1.0)

    log = _install_fused_moe_ops(monkeypatch, gemm_fn=fake_gemm)
    x = torch.ones((4, 128), dtype=torch.bfloat16)
    ids, rw = torch.tensor([[0, 1]] * 4, dtype=torch.int64), torch.ones((4, 2))

    # 1. Unclamped decode stays on monolithic fast paths (rdna_moe, stock_coop, optionb) even with all ops exported.
    for backend, rates in (("rdna_moe", UNIFORM), ("stock_coop", UNIFORM), ("optionb", MIXED)):
        if backend == "stock_coop":
            monkeypatch.setenv("PQX_MOE_BACKEND", "stock_coop")
        else:
            monkeypatch.delenv("PQX_MOE_BACKEND", raising=False)
        layer = runtime.experts()
        method = make_method(layer, rates)
        load(layer, method, rates)
        assert not method._split_swiglu_ok
        method.apply(layer, x, rw, ids)
    assert len(rdna.runs) == 1 and len(kernels.coop) == 1 and len(kernels.runs) == 1
    assert not log.gemm and not log.swiglu and not log.reduce

    # 2. Clamped layer guardrails: off / capture(auto) / missing op preserve monolithic clamping; force fails closed.
    monkeypatch.delenv("PQX_MOE_BACKEND", raising=False)
    rdna.runs.clear()
    kernels.coop.clear()
    kernels.act_limit = 10.0
    layer = runtime.experts()
    layer.swiglu_limit = 10.0
    method = make_method(layer, UNIFORM)
    load(layer, method, UNIFORM)
    assert method._split_swiglu_ok

    # VLLM_PQX_MOE_FUSED=off keeps monolithic clamped rdna_moe (never drops clamping).
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "off")
    out_off = method.apply(layer, x, rw, ids)
    assert len(rdna.runs) == 1 and not log.gemm and not log.swiglu and out_off.dtype == torch.bfloat16

    # VLLM_PQX_MOE_FUSED=auto inside capture (both ops._capturing and torch.cuda capture) falls back to monolithic.
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "auto")
    with monkeypatch.context() as ctx:
        ctx.setattr(ops, "_capturing", lambda t: True)
        method.apply(layer, x, rw, ids)
        assert len(rdna.runs) == 2 and not log.gemm and not log.swiglu
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_available", lambda: True)
        ctx.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        method.apply(layer, x, rw, ids)
        assert len(rdna.runs) == 3 and not log.gemm and not log.swiglu

    # VLLM_PQX_MOE_FUSED=force refuses capture on clamped layer (never degrades to post-SiLU).
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "force")
    with monkeypatch.context() as ctx:
        ctx.setattr(ops, "_capturing", lambda t: True)
        with pytest.raises(RuntimeError, match="graph capture"):
            method.apply(layer, x, rw, ids)
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.cuda, "is_available", lambda: True)
        ctx.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="graph capture"):
            method.apply(layer, x, rw, ids)

    # Missing ops: auto falls back to monolithic clamped; force fails closed at load AND runtime.
    ext = sys.modules["pqx_ext"]
    for missing, pattern in (("pqx_moe_swiglu_clamp", "pqx_moe_swiglu_clamp"),
                             ("exl3_gemm", "exl3_gemm"),
                             ("pqx_moe_weighted_reduce_bf16", "pqx_moe_weighted_reduce_bf16")):
        with monkeypatch.context() as ctx:
            ctx.delattr(ext, missing)
            ctx.setenv("VLLM_PQX_MOE_FUSED", "force")
            with pytest.raises(ValueError, match=pattern):
                method.process_weights_after_loading(layer)
            assert not layer._pqx_ready
            ctx.setenv("VLLM_PQX_MOE_FUSED", "auto")
            method.process_weights_after_loading(layer)
            if missing in ("pqx_moe_swiglu_clamp", "exl3_gemm"):
                assert not method._split_swiglu_ok
                before = len(rdna.runs)
                method.apply(layer, x, rw, ids)
                assert len(rdna.runs) == before + 1 and not log.gemm and not log.swiglu
            ctx.setenv("VLLM_PQX_MOE_FUSED", "force")
            with pytest.raises(ValueError, match=pattern):
                method.apply(layer, x, rw, ids)

    # Unclamped layer under force requires pqx_moe_weighted_reduce_bf16, not pqx_moe_swiglu_clamp or exl3_gemm.
    unclamped = runtime.experts()
    unclamped_m = make_method(unclamped, UNIFORM)
    kernels.act_limit = 0.0
    with monkeypatch.context() as ctx:
        ctx.delattr(ext, "pqx_moe_swiglu_clamp")
        ctx.delattr(ext, "exl3_gemm")
        ctx.setenv("VLLM_PQX_MOE_FUSED", "force")
        load(unclamped, unclamped_m, UNIFORM)
        assert unclamped._pqx_ready
        ctx.delattr(ext, "pqx_moe_weighted_reduce_bf16")
        with pytest.raises(ValueError, match="pqx_moe_weighted_reduce_bf16"):
            unclamped_m.process_weights_after_loading(unclamped)


def test_split_pre_silu_chunks_tokens_and_gemm_rows(runtime, kernels, rdna, monkeypatch):
    from vllm_pqx import ops

    role_of = {}

    def fake_gemm(x, trellis, c, suh, svh):
        role, expert = role_of[trellis.data_ptr()]
        xf = x.float()
        if role == "w1":
            c.copy_(xf * (1.0 + 0.125 * expert))
        elif role == "w3":
            c.copy_(xf.flip(-1) * (1.0 - 0.125 * expert))
        else:
            c.copy_(xf * (1.0 + 0.25 * expert))

    log = _install_fused_moe_ops(monkeypatch, gemm_fn=fake_gemm)
    layer = runtime.experts()
    layer.swiglu_limit = 10.0
    method = make_method(layer, UNIFORM)
    load(layer, method, UNIFORM)
    assert method._split_swiglu_ok
    for (role, plane, e), view in method._plane_views.items():
        if plane == "trellis":
            role_of[view.data_ptr()] = (role, e)

    def ref_out(x_in, ids_in, rw_in):
        x16 = x_in.float().clamp(-65504.0, 65504.0).half() if x_in.dtype == torch.bfloat16 else x_in
        ref = torch.zeros((x_in.shape[0], 128), dtype=torch.float32)
        for r in range(x_in.shape[0]):
            xr = x16[r].float()
            for k_slot in range(2):
                e = int(ids_in[r, k_slot].item())
                wt = float(rw_in[r, k_slot].half().item())
                if not 0 <= e < 2 or wt == 0.0:
                    continue
                g = xr * (1.0 + 0.125 * e)
                u = xr.flip(-1) * (1.0 - 0.125 * e)
                act = (nn.functional.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0)).half().float()
                ref[r] += wt * act * (1.0 + 0.25 * e)
        return ref.to(x_in.dtype)

    # 1. Large prefill (> FUSED_ROWS = 256) with duplicate routing splits tokens into [256, 44] and bounds GEMM rows.
    bsz = 300
    for dtype in (torch.bfloat16, torch.half):
        x = torch.zeros((bsz, 128), dtype=dtype)
        for r in range(bsz):
            x[r, 0] = float((r % 11) - 5) * 2.0
            x[r, 127] = float(((r + 3) % 9) - 4) * 1.5
        ids = torch.tensor([[0, 0]] * bsz, dtype=torch.int64)
        ids[10] = torch.tensor([0, 1])
        ids[270] = torch.tensor([1, 1])
        rw = torch.full((bsz, 2), 0.5)
        log.gemm.clear()
        log.swiglu.clear()
        log.reduce.clear()
        pool_before = {k: v.numel() for k, v in ops._GEMM_SCRATCH.items()}
        got = method.apply(layer, x, rw, ids)
        want = ref_out(x, ids, rw)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        assert [shape[0] for shape, _, _, _ in log.swiglu] == [512, 88]
        assert all(xs[0] <= ops.MAX_DECODE_ROWS for xs, _, _ in log.gemm)
        max_pool = ops.MAX_DECODE_ROWS * max(method.hi, method.inter)
        assert all(v.numel() <= max(pool_before.get(k, 0), max_pool) for k, v in ops._GEMM_SCRATCH.items())
        if dtype == torch.bfloat16:
            assert [shape for shape, _, _, _ in log.reduce] == [(256, 2), (44, 2)]
        else:
            assert not log.reduce

        # Second chunk all-inactive: chunk 1 is zeroed without launching GEMM, SwiGLU, or reduce for it.
        ids_tail_off = ids.clone()
        ids_tail_off[256:] = -1
        log.gemm.clear()
        log.swiglu.clear()
        log.reduce.clear()
        got_tail = method.apply(layer, x, rw, ids_tail_off)
        want_tail = ref_out(x, ids_tail_off, rw)
        assert torch.equal(got_tail.view(torch.int16), want_tail.view(torch.int16))
        assert not got_tail[256:].any() and len(log.swiglu) == 1

    # 2. Signed 32-bit M * max(K, N) guard chunks exl3_gemm launches below _INT32_MAX // max(K, N).
    x_small = torch.zeros((6, 128), dtype=torch.bfloat16)
    x_small[:, 0] = torch.tensor([12.0, -4.0, 8.0, 2.0, 15.0, -9.0], dtype=torch.bfloat16)
    x_small[:, 127] = torch.tensor([6.0, 11.0, -3.0, 5.0, -14.0, 7.0], dtype=torch.bfloat16)
    ids_small = torch.zeros((6, 2), dtype=torch.int64)
    rw_small = torch.full((6, 2), 0.5)
    log.gemm.clear()
    log.swiglu.clear()
    with monkeypatch.context() as ctx:
        ctx.setattr(ops, "_INT32_MAX", 256)
        got_tight = method.apply(layer, x_small, rw_small, ids_small)
    want_tight = ref_out(x_small, ids_small, rw_small)
    assert torch.equal(got_tight.view(torch.int16), want_tight.view(torch.int16))
    assert len(log.gemm) == 18
    assert all(xs[0] <= 2 and xs[0] * max(xs[1], cs[1]) <= 256 for xs, cs, _ in log.gemm)


def test_split_pre_silu_int8_gemv_guard_and_nan(runtime, kernels, rdna, monkeypatch):
    def fake_gemm(x, trellis, c, suh, svh):
        c.copy_(x.float())

    log = _install_fused_moe_ops(monkeypatch, gemm_fn=fake_gemm)
    kernels.act_limit = 10.0
    layer = runtime.experts()
    layer.swiglu_limit = 10.0
    method = make_method(layer, UNIFORM)
    load(layer, method, UNIFORM)
    x = torch.ones((4, 128), dtype=torch.bfloat16)
    ids, rw = torch.tensor([[0, 1]] * 4, dtype=torch.int64), torch.full((4, 2), 0.5)

    # 1. Both PQX_INT8_GEMV and EXL3_INT8_GEMV (with C atoi semantics) exclude the split route at load and runtime.
    for env_var, val in (("PQX_INT8_GEMV", "2"), ("EXL3_INT8_GEMV", "1"), ("EXL3_INT8_GEMV", "  +2abc")):
        with monkeypatch.context() as ctx:
            ctx.setenv(env_var, val)
            ctx.setenv("VLLM_PQX_MOE_FUSED", "force")
            with pytest.raises(ValueError, match="PQX_INT8_GEMV=0 and EXL3_INT8_GEMV=0"):
                method.process_weights_after_loading(layer)
            assert not layer._pqx_ready
            ctx.setenv("VLLM_PQX_MOE_FUSED", "auto")
            method.process_weights_after_loading(layer)
            assert not method._split_swiglu_ok
            before = len(rdna.runs)
            method.apply(layer, x, rw, ids)
            assert len(rdna.runs) == before + 1 and not log.gemm and not log.swiglu

    # Clean reload with INT8 GEMV disabled restores _split_swiglu_ok; runtime env toggle still fails closed.
    monkeypatch.setenv("PQX_INT8_GEMV", "0")
    monkeypatch.setenv("EXL3_INT8_GEMV", "0")
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "auto")
    method.process_weights_after_loading(layer)
    assert method._split_swiglu_ok

    for env_var, val in (("PQX_INT8_GEMV", "1"), ("EXL3_INT8_GEMV", "2")):
        with monkeypatch.context() as ctx:
            ctx.setenv(env_var, val)
            before = len(rdna.runs)
            method.apply(layer, x, rw, ids)
            assert len(rdna.runs) == before + 1 and not log.gemm and not log.swiglu
            ctx.setenv("VLLM_PQX_MOE_FUSED", "force")
            with pytest.raises(ValueError, match="PQX_INT8_GEMV=0 and EXL3_INT8_GEMV=0"):
                method.apply(layer, x, rw, ids)

    # 2. With INT8 GEMV disabled, NaN input propagates cleanly through the split pre-SiLU route without corrupting peers.
    x_nan = x.clone()
    x_nan[0, 0] = math.nan
    got = method.apply(layer, x_nan, rw, ids)
    assert log.gemm and log.swiglu and log.reduce
    assert torch.isnan(got[0, 0]) and torch.isfinite(got[1:]).all()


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


def _expert_stream_items(rates, names, width, *, gated=True, legacy=False, extended=False, lora=False):
    items = []
    marker = torch.tensor(-2082680531, dtype=torch.int32)
    mid = ".base_layer." if lora else "."
    trellis_suffix = "ext.trellis" if extended else "trellis"
    for e, (gu, down) in enumerate(rates):
        for sid, proj, k in zip(("w1", "w3", "w2"), names, (gu, gu, down)):
            if sid == "w3" and not gated:
                continue
            d, n = (width, 128) if sid == "w2" else (128, width)
            words = int(16 * k)
            trellis = torch.arange(d * n // 256 * words, dtype=torch.int32).short().view(d // 16, n // 16, words)
            items.append((f"{e}.{proj}{mid}{trellis_suffix}", trellis))
            for suffix, length in (("su", d), ("sv", n)):
                if legacy:
                    scale = torch.full((length // 16,), -32767, dtype=torch.short)
                else:
                    suffix += "h"
                    scale = torch.arange(length + 1, dtype=torch.half)[1:]
                items.append((f"{e}.{proj}{mid}{suffix}", scale))
            items.append((f"{e}.{proj}{mid}mul1", marker))
    return items


@pytest.mark.parametrize("case", ["lfm_uniform", "mixed_ext_mapped", "mixed_ext_direct", "tp_lora", "gateless_legacy"])
def test_routed_experts_v030_3d_trellis_load_weights(runtime, kernels, tmp_path, case):
    lfm_prefix = "model.layers.10.feed_forward.experts"
    if case == "lfm_uniform":
        prefix, names, rates, gated, legacy, extended, use_mapper, tp, lora = (
            lfm_prefix, LFM, UNIFORM, True, False, False, False, (1, 0), False)
    elif case == "mixed_ext_mapped":
        prefix, names, rates, gated, legacy, extended, use_mapper, tp, lora = (
            PREFIX, DEFAULT, MIXED, True, False, True, True, (1, 0), False)
    elif case == "mixed_ext_direct":
        prefix, names, rates, gated, legacy, extended, use_mapper, tp, lora = (
            PREFIX, DEFAULT, MIXED, True, False, True, False, (1, 0), False)
    elif case == "tp_lora":
        prefix, names, rates, gated, legacy, extended, use_mapper, tp, lora = (
            PREFIX, ("proj.gate", "proj.up", "proj.down"), UNIFORM, True, False, False, False, (2, 1), True)
    else:
        prefix, names, rates, gated, legacy, extended, use_mapper, tp, lora = (
            PREFIX, ("up_proj", None, "down_proj"), UNIFORM, False, True, False, False, (1, 0), False)

    layer = _make_routed_experts_v030(runtime, len(rates), layer_name=prefix, names=names)
    layer.moe_config.tp_size, layer.moe_config.tp_rank = tp
    if not gated:
        layer.moe_config.activation = SimpleNamespace(value="relu2_no_mul")
        layer.moe_config.is_act_and_mul = False

    cfg = None
    if case in ("lfm_uniform", "mixed_ext_mapped", "mixed_ext_direct"):
        data = expert_data(rates, names=names, prefix=prefix)
        if extended:
            data = {k.replace(".trellis", ".ext.trellis"): v for k, v in data.items()}
        changes = {"must_understand": ["per_expert_mixed_k"]} if rates is MIXED else None
        cfg = configured(runtime, write(tmp_path, data, extended=extended, changes=changes))
        method = cfg.get_quant_method(layer, prefix)
    else:
        method = make_method(layer, rates, names=names, legacy=legacy)
    create(layer, method)

    width = layer.moe_config.tp_size * layer.moe_config.intermediate_size_per_partition
    items = _expert_stream_items(rates, names, width, gated=gated, legacy=legacy, extended=extended, lora=lora)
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
                       for kind in ("trellis", "su" if legacy else "suh", "sv" if legacy else "svh", "mul1")}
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
        # Prove the unwrapped vLLM 0.30.0.dev0 RoutedExperts.load_weights fails on the exact 3D trellis tensor.
        probe = _make_routed_experts_v030(runtime, len(rates), layer_name=prefix, names=names)
        probe_method = make_method(probe, rates, names=names)
        create(probe, probe_method)
        with pytest.raises(ValueError, match="invalid shape"):
            list(probe._pqx_orig_load_weights([items[0]]))
        assert not probe_method.loaded


def test_routed_experts_v030_ep_non_pqx_and_fail_closed(runtime, kernels, tmp_path):
    # 1. EP: local experts load and yield, foreign experts return False and yield nothing; mid-load map change fails.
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

    # 2. Non-PQX delegation (missing bias skip, custom non-PQX handler, unknown non-PQX AttributeError) + redirect.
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
    layer.register_parameter("redir_w13_trellis", redir_param)
    layer.shared_expert_online_loader = SimpleNamespace(
        redirect_param_name=lambda name, sid, eid: f"redir_{name}" if eid == 0 and sid == "w1" else "missing_param"
    )
    t3d = torch.zeros((8, 8, 48), dtype=torch.int16)
    assert list(layer.load_weights([("0.w1.trellis", t3d)])) == ["redir_w13_trellis"]
    assert len(redir_calls) == 1 and redir_calls[0]["shard_id"] == "w1" and redir_calls[0]["expert_id"] == 0
    with pytest.raises(AttributeError, match="missing_param"):
        list(layer.load_weights([("1.w1.trellis", t3d)]))
    layer.shared_expert_online_loader = None

    # 3. Fail-closed PQX matrix: malformed/fused/wrong-suffix/wrong-rank/duplicate/missing never reach orig_load_weights.
    fc = _make_routed_experts_v030(runtime, 2, names=LFM)
    fc_method = make_method(fc, UNIFORM, names=LFM)
    create(fc, fc_method)
    for bad_name, bad_tensor in (
        ("w13.trellis", t3d), ("gate_up_proj.trellis", t3d), ("w2.trellis", t3d),
        ("0.w13.trellis", t3d), ("0.gate_up_proj.trellis", t3d), ("0.w1.foo.trellis", t3d),
        ("trellis", t3d), ("00.w1.trellis", t3d), ("-1.w1.trellis", t3d),
        ("0.w4.trellis", t3d), ("0.w1.ext.suh", torch.ones(128, dtype=torch.half)),
        ("99.w1.trellis", t3d), ("0.w1.ext.trellis", t3d),
        ("0.w1.su", torch.ones(8, dtype=torch.int16)),
        ("0.w1.trellis", torch.zeros((8, 384), dtype=torch.int16)),
        ("0.w1.trellis", torch.zeros((1, 8, 8, 48), dtype=torch.int16)),
    ):
        with pytest.raises(ValueError):
            list(fc.load_weights([(bad_name, bad_tensor)]))
    assert not fc.delegated and not fc_method.loaded

    # Duplicate shard (including .trellis followed by .ext.trellis on an extended leaf) and missing shard.
    ext_fc = _make_routed_experts_v030(runtime, 2, names=DEFAULT)
    ext_method = make_method(ext_fc, UNIFORM, names=DEFAULT)
    for leaf in ext_method.leaves.values():
        leaf.trellis_suffix = "ext.trellis"
    create(ext_fc, ext_method)
    assert list(ext_fc.load_weights([("0.gate_proj.trellis", t3d)])) == ["w13_trellis"]
    with pytest.raises(ValueError, match="duplicate"):
        list(ext_fc.load_weights([("0.gate_proj.ext.trellis", t3d)]))
    with pytest.raises(ValueError, match="missing"):
        ext_method.process_weights_after_loading(ext_fc)

    # 4. Backward compatibility (older layer without load_weights) and create_weights idempotency (no double-wrap).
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
