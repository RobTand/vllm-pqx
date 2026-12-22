import gc
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from _utq1 import checkpoint, decode, descriptor, payload, tensors, weight
from _checkpoint import configured, dense
from test_linear_and_ops import vllm_ops
from vllm_pqx import _runtime, ops
from vllm_pqx.runtime_contract import (
    UTQ1_RUNTIME_CONTRACT,
    utq1_leaf_bytes,
    utq1_moe_slab_bytes,
    utq1_moe_table_bytes,
    legacy_stack_rescale_buffer_bytes,
    stacked_codec_set_admitted,
    stacked_launch_structure,
)
from vllm_pqx.stacked_linear import utq1_stack_leaves


class ReferenceLinear:
    """CPU ABI test double that interprets whichever views the loader binds."""

    native_formats = ("bf16", "fp8_e4m3", "int8", "nvfp4")          # prefill activation formats of the emulated GPU

    def __init__(self, trellises, su, sv, k2, act):
        self.views = list(zip(trellises, su, sv))
        self.act = list(act)
        self.codes = [decode(b, rate).float() for b, rate in zip(trellises, k2)]
        self.calls = []
        self.fused_biases = []
        self.workspace_queries = 0

    def info(self):
        return {"m_gemv": 4}

    def activation_formats(self, rows=-1):
        return [a if a in self.native_formats and not 0 <= rows <= 256 else "bf16" for a in self.act]

    def resident_tensors(self):
        return [t for triple in self.views for t in triple]

    def workspace_bytes(self, rows, selected):
        self.workspace_queries += 1
        return 0

    def result(self, x):
        return torch.cat([((x.float() * u.float()) @ code) * v.float()
                          for (_, u, v), code in zip(self.views, self.codes)], dim=1)

    def run_into(self, x, out, work, bias):
        self.calls.append(("full", x.shape[0]))
        self.fused_biases.append(bias is not None)
        out.copy_(self.result(x))
        if bias is not None:
            out.add_(bias)

    def columns_into(self, x, ids, out, work, bias):
        self.calls.append(("columns", tuple(ids.shape)))
        full = self.result(x).to(out.dtype)
        if bias is not None:
            full = full + bias
        valid = (ids >= 0) & (ids < full.shape[1])
        ids = ids.clamp(0, full.shape[1] - 1).long()
        out.copy_(full.gather(1, ids.expand_as(out)).masked_fill(~valid, float("-inf")))

    def decode_tiles_into(self, ids, out):
        self.calls.append(("tiles", ids.numel()))
        code, = self.codes
        for i, col in enumerate(ids.tolist()):
            out[i].copy_(code[:, 16 * col:16 * (col + 1)]) if 0 <= col < code.shape[1] // 16 else out[i].zero_()


class ReferenceMoe:
    def __init__(self, trellises, su, sv, codec, k2, rotation, g2l, h, i, topk, activation, limit):
        self.experts = sum(e != -1 for e in g2l.tolist())
        self.roles = 2 if activation == "relu2_no_mul" else 3
        self.g2l, self.limit = g2l, limit
        self.h, self.i, self.topk = h, i, topk
        self.activation, self.codec, self.k2, self.rotation = activation, codec, k2, rotation
        self.views = [*trellises, *su, *sv, g2l]
        self.tables = [torch.empty((self.experts, self.roles, 3), dtype=torch.int64),
                       torch.empty((self.experts, self.roles, 6), dtype=torch.int32),
                       torch.empty((self.experts,), dtype=torch.int32)]
        self.weights = [weight(b, u, v, rate) if c else torch.eye(u.numel(), v.numel())
                        for b, u, v, rate, c in zip(trellises, su, sv, k2, codec)]

    def workspace_bytes(self, rows):
        return 0

    def resident_tensors(self):
        return self.views + self.tables

    def run_into(self, x, ids, weights, out, work):
        result = torch.zeros_like(out, dtype=torch.float32)
        for row, routes in enumerate(ids.tolist()):
            for j, e in enumerate(routes):
                if not 0 <= e < self.g2l.numel() or (local := self.g2l[e].item()) < 0 or not weights[row, j]:
                    continue
                gate, *up, down = self.weights[local * self.roles:(local + 1) * self.roles]
                g = x[row].float() @ gate[:self.h, :self.i]
                if up:
                    u = x[row].float() @ up[0][:self.h, :self.i]
                    if self.limit:
                        g, u = g.clamp(max=self.limit), u.clamp(-self.limit, self.limit)
                    a = (F.silu(g) if self.activation == "silu" else F.gelu(g, approximate="tanh")) * u
                else:
                    a = torch.relu(g).square()
                result[row].add_((a @ down[:self.i, :self.h]) * weights[row, j])
        out.copy_(result)


@pytest.fixture
def utq_native(monkeypatch):
    ext = SimpleNamespace(UTQ1_ABI_VERSION=1, utq1_target=lambda index: "sm_121a",
                          Utq1LinearPlan=ReferenceLinear, Utq1MoePlan=ReferenceMoe)
    monkeypatch.setitem(sys.modules, "pqx_ext", ext)
    monkeypatch.setattr(ops, "get_utq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "utq1_capture_bounds", lambda: ((1, 2), 8))
    return ext


def load_linear(runtime, root, layer, name, data, *, k, widths, ids, dtype=torch.float16, column_size=None):
    cfg = configured(runtime, root)
    method = layer.quant_method = cfg.get_quant_method(layer, name)
    method.create_weights(layer, k, widths, k, column_size or sum(widths), dtype)
    mapper = cfg.get_checkpoint_weight_mapper()
    for name, val in mapper.apply(tensors(data).items()):
        prefix, _, kind = name.rpartition(".")
        if kind == "bias":
            continue
        p = getattr(layer, kind)
        p.weight_loader(p, val, ids[prefix])
    method.process_weights_after_loading(layer)
    return method


@pytest.mark.parametrize("tp,rank", [(1, 0), (3, 0), (3, 1), (3, 2)])
def test_column_rank_shards_exact_and_resident(runtime, utq_native, tmp_path, tp, rank):
    data = payload("proj", k=32, n=48)
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = tp, rank
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=32, widths=[48 // tp], ids={"proj": None})
    raw = tensors(data)
    w = weight(raw["proj.ext.trellis"], raw["proj.su"], raw["proj.sv"], 13)
    x = torch.arange(64).reshape(2, 32).half() / 16
    n = 48 // tp
    expected = (x.float() @ w[:, rank * n:(rank + 1) * n]).half()
    assert torch.equal(method.apply(layer, x), expected)
    measured = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    assert measured == 32 * n * 13 // 16 + 2 * (32 + n)
    assert method.config.written_keys["proj.ext.trellis"] == ("proj.utq1_trellis", None)
    assert method.config.written_keys["proj.utq1"] == ("proj.utq1", None)
    assert ops.utq1_dispatch_counts(layer)["utq1"]["fallback"] == 0
    assert not any(t.dtype == torch.int32 for t in ops.resident_tensors(layer))


def test_row_partition_reduces_partials(runtime, utq_native, tmp_path):
    data = payload("proj", k=48, n=16, gain=0.25)
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    x = torch.arange(48).reshape(1, 48).half() / 32
    results = []
    for rank in range(3):
        layer = runtime.linear.RowParallelLinear()
        layer.tp_size, layer.tp_rank = 3, rank
        method = load_linear(runtime, tmp_path, layer, "proj", data, k=16, widths=[16], ids={"proj": None})
        results.append(method.apply(layer, x[:, 16 * rank:16 * (rank + 1)]).float())
    raw = tensors(data)
    w = weight(raw["proj.ext.trellis"], raw["proj.su"], raw["proj.sv"], 13)
    torch.testing.assert_close(sum(results), x.float() @ w, atol=0.002, rtol=0.002)


@pytest.mark.parametrize("mixed", [False, True])
def test_qkv_groups_keep_per_leaf_scales_and_kv_replication(runtime, utq_native, tmp_path, mixed):
    names = "q_proj", "k_proj", "v_proj"
    layer = runtime.linear.QKVParallelLinear()
    if mixed:
        k = n = 128
        data = payload("q_proj", k, n, rate=3)
        data |= dense("k_proj", k=4, ext=True)
        bf16 = torch.tensor(1 / 128, dtype=torch.bfloat16).expand(n, k).contiguous()
        data["v_proj.weight"] = ("BF16", [n, k], bf16.view(torch.int16).numpy().tobytes())
        leaves = {"q_proj": descriptor(3), "k_proj": dict(quant_format="rtq1", bits_per_weight=4,
                                                         mul1_multiplier=2212286765),
                  "v_proj": dict(quant_format="bf16")}

        def legacy_gemm(x, b, out, u, work, v, *args):
            out.fill_(4)

        utq_native.exl3_gemm = legacy_gemm
        kwargs = dict(legacy=True, tokens=["rtq1"])
        local = [n] * 3
    else:
        k, n = 32, 32
        local = [16, 16, 16]
        layer.tp_size, layer.tp_rank, layer.num_kv_head_replicas = 2, 1, 2
        data = (payload("q_proj", k, n, 2) | payload("k_proj", k, n // 2, 6.5, "bf16", seed=16)
                | payload("v_proj", k, n // 2, 8, seed=17))
        leaves = {name: descriptor(rate, dtype) for name, rate, dtype
                  in zip(names, (2, 6.5, 8), ("fp16", "bf16", "fp16"))}
        kwargs = {}
    checkpoint(tmp_path, data, leaves, defaults=descriptor(3), **kwargs)
    method = load_linear(runtime, tmp_path, layer, "qkv_proj", data, k=k, widths=local,
                         ids=dict(zip(names, ("q", "k", "v"))),
                         dtype=torch.bfloat16 if mixed else torch.float16)
    x = torch.ones((1, k), dtype=method.params_dtype)
    if mixed:
        # An exact single input contribution tests slot placement without a rounding tie.
        x.zero_()
        x[0, 1] = 128
    handle = method._utq_handle
    handle.plan.calls.clear()
    result = method.apply(layer, x)
    assert handle.plan.calls == [("full", 1)]
    raw = tensors(data)
    outputs = []
    for name in names[:1 if mixed else 3]:
        p = leaves[name]
        w = weight(raw[name + ".ext.trellis"], raw[name + ".su"], raw[name + ".sv"], int(2 * p["bits_per_weight"]))
        if not mixed and name == "q_proj":
            w = w[:, 16:]
        outputs.append((x.float() @ w).to(x.dtype))
    if mixed:
        outputs.extend((x.new_full((1, n), 4), x.new_ones((1, n))))
    for index, (actual, expected) in enumerate(zip(result.split(local, dim=-1), outputs)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0,
                                   msg=lambda detail: f"slot {index}: {detail}; first={actual[0, 0]}, expected={expected[0, 0]}")


@pytest.mark.parametrize("start,end", [(16, 48), (48, 48)])
def test_head_virtual_lanes_and_sparse_ids(runtime, utq_native, tmp_path, start, end):
    data = payload("lm_head", k=16, n=48, rate=5)
    checkpoint(tmp_path, data, {"lm_head": descriptor(5)}, config={"tie_word_embeddings": False})
    layer = runtime.head()
    layer.org_vocab_size = layer.num_embeddings = 48
    layer.num_embeddings_padded = 128
    layer.tp_size, layer.tp_rank = 2, 1
    layer.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=end)
    method = load_linear(runtime, tmp_path, layer, "lm_head", data, k=16, widths=[64],
                         ids={"lm_head": None}, column_size=128)
    raw = tensors(data)
    x = torch.ones(2, 16, dtype=torch.half)
    ids = torch.tensor([[0, 15, 0, 31, 32], [31, -1, 14, 14, 16]], dtype=torch.int32)
    w = weight(raw["lm_head.ext.trellis"], raw["lm_head.su"], raw["lm_head.sv"], 10)
    full = (x.float() @ w[:, start:end]).half()
    got = method.apply(layer, x)
    assert torch.equal(got[:, :end - start], full) and not got[:, end - start:].any()
    expected = torch.full_like(ids, float("-inf"), dtype=x.dtype)
    for r, row in enumerate(ids.tolist()):
        for j, col in enumerate(row):
            if 0 <= col < end - start:
                expected[r, j] = full[r, col]
    assert torch.equal(method.apply_selected(layer, x, ids), expected)
    tile_ids = torch.tensor([1, -1, 0, 2], dtype=torch.int32)
    tiles = method.decode_tiles(layer, tile_ids)
    want = torch.zeros(4, 16, 16, dtype=torch.half)
    if start < end:
        code = decode(raw["lm_head.ext.trellis"], 10)
        want[0], want[2] = code[:, 32:48], code[:, 16:32]
    assert torch.equal(tiles, want)


@pytest.mark.parametrize("abi", [None, False, 2])
def test_wrong_utq_abi_fails_closed(monkeypatch, abi):
    monkeypatch.setitem(sys.modules, "pqx_ext", SimpleNamespace(UTQ1_ABI_VERSION=abi))
    with pytest.raises(ImportError, match="requires pqx_ext ABI"):
        _runtime.get_utq_ext(torch.device("cuda:0"))


def test_utq_requires_symbols_target_and_cuda(monkeypatch, utq_native):
    dev = torch.device("cuda:0")
    utq_native.utq1_target = lambda index: ""
    with pytest.raises(ValueError, match="target"):
        _runtime.get_utq_ext(dev)
    with pytest.raises(ValueError, match="cannot serve"):
        _runtime.get_utq_ext(torch.device("cpu"))
    methods = ReferenceLinear.activation_formats
    del ReferenceLinear.activation_formats                       # a pqx_ext from before the activation formats
    try:
        with pytest.raises(ImportError, match="newer pqx_ext.*activation_formats"):
            _runtime.get_utq_ext(dev)
    finally:
        ReferenceLinear.activation_formats = methods
    del utq_native.Utq1MoePlan
    with pytest.raises(ImportError, match="Utq1MoePlan"):
        _runtime.get_utq_ext(dev)


@pytest.mark.parametrize("hip,target_name,ok", [
    *((None, t, True) for t in ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121a")),
    *(("7.2.4", t, True) for t in ("gfx1201", "gfx1151", "gfx1100")),
    *((None, t, False) for t in ("", None, "sm_75", "sm_87", "sm_121", "gfx1151", "gfx1201")),
    *(("7.2.4", t, False) for t in ("", None, "gfx1030", "gfx90a", "sm_86", "sm_121a")),
])
def test_utq_target_guard(monkeypatch, utq_native, hip, target_name, ok):
    monkeypatch.setattr(torch.version, "hip", hip)
    utq_native.utq1_target = lambda index: target_name
    dev = torch.device("cuda:0")
    if ok:
        assert _runtime.get_utq_ext(dev) is utq_native
    else:
        with pytest.raises(ValueError, match="UTQ1 target"):
            _runtime.get_utq_ext(dev)


def test_stale_handle_and_fake_meta(runtime, utq_native, tmp_path):
    data = payload("proj")
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    layer = runtime.linear.ReplicatedLinear()
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=16, widths=[32], ids={"proj": None})
    handle = method._utq_handle.plan_id
    x = torch.empty((2, 16), device="meta", dtype=torch.bfloat16)
    ids = torch.empty((2, 3), device="meta", dtype=torch.int32)
    fake = lambda name: runtime.custom[f"pqx_utq1_{name}_fwd"][1]
    assert fake("linear")(x, handle, 32, True, None).shape == (2, 32)
    assert fake("linear")(x, handle, 32, True, None).dtype == torch.float32
    assert fake("linear")(x, handle, 32, False, None).dtype == torch.bfloat16
    cols = fake("columns")(x, ids, handle, False, None)
    assert cols.shape == (2, 3) and cols.dtype == torch.bfloat16
    assert fake("tiles")(ids[0], handle, 16).shape == (3, 16, 16)
    assert fake("moe")(x, ids, ids.float(), handle).dtype == x.dtype
    with pytest.raises(ValueError, match="plan device"):
        ops.pqx_utq1_linear_fwd(x, handle, 32, False, None)
    with pytest.raises(ValueError, match="width"):
        ops.pqx_utq1_linear_fwd(torch.ones(1, 16).half(), handle, 31, False, None)
    del method, layer
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_linear_fwd(torch.ones(1, 16).half(), handle, 32, False, None)


@pytest.mark.parametrize("case", ["uniform", "split_ep", "hybrid", "tp1", "tp2", "empty"])
def test_moe_native_binding_routes_and_resident_inventory(runtime, utq_native, tmp_path, case):
    prefix = "model.layers.0.mlp.experts"
    h = 128 if case == "hybrid" else 16
    i = 128 if case == "hybrid" else 32
    tp = 2 if case == "tp2" else 1
    rank = tp - 1
    local_map = {"split_ep": [-1, 0], "empty": [-1, -1]}.get(case, [0, 1])
    roles = "gate_proj", "up_proj", "down_proj"
    data, leaves, full = {}, {}, {}
    for e in range(2):
        for r, part in enumerate(roles):
            name = f"{prefix}.{e}.{part if e == 0 else ('w1', 'w3', 'w2')[r]}"
            dims = (h, i) if r != 2 else (i, h)
            rtq1 = case == "hybrid" and e == 1 and r == 1
            rate = (3, 3, 6.5)[r]
            if case == "split_ep" and e == 1 and r == 1:
                rate = 4
            if rtq1:
                data.update(dense(name, k=3, ext=True))
                leaves[name] = dict(quant_format="rtq1", bits_per_weight=3, mul1_multiplier=2212286765)
                full[e, r] = torch.eye(*dims)
            else:
                d = payload(name, *dims, rate, seed=2 + 3 * e + r)
                planes = tensors(d)
                full[e, r] = weight(planes[name + ".ext.trellis"], planes[name + ".su"], planes[name + ".sv"], int(2 * rate))
                data.update(d)
                leaves[name] = descriptor(rate)
    tokens = {"split_ep": ("split_gate_up_k", "per_expert_mixed_k"), "hybrid": ("rtq1",)}.get(case, ())
    checkpoint(tmp_path, data, leaves, legacy=case == "hybrid", tokens=tokens)
    layer = runtime.experts(expert_map=local_map)
    layer.moe_config.hidden_dim = h
    layer.moe_config.intermediate_size_per_partition = i // tp
    layer.moe_config.tp_size, layer.moe_config.tp_rank = tp, rank
    layer.swiglu_limit = 0.501
    layer.load_weights = lambda weights: iter(())
    cfg = configured(runtime, tmp_path)
    method = layer.quant_method = cfg.get_quant_method(layer, prefix)
    e_local = sum(e >= 0 for e in local_map)
    method.create_weights(layer, e_local, h, i // tp, torch.float16)
    mapper = cfg.get_checkpoint_weight_mapper()
    stream = [(name.removeprefix(prefix + "."), value) for name, value in mapper.apply(tensors(data).items())]
    list(layer.load_weights(reversed(stream)))
    method.process_weights_after_loading(layer)
    assert ops.utq1_dispatch_counts(layer) == {}
    assert len(cfg.written_keys) == e_local * 3 * 4
    ids = torch.tensor([[1, 1], [0, -1], [1, 7]], dtype=torch.int64)
    rw = torch.tensor([[0.625, 0.25], [0.5, float("nan")], [0.75, float("nan")]])
    x = (torch.arange(3 * h, dtype=torch.float32).reshape(3, h) % 11 - 5).half() / 2
    start, stop = i * rank // tp, i * (rank + 1) // tp
    pred = torch.zeros_like(x, dtype=torch.float32)
    limit = torch.tensor(0.501, dtype=torch.float32)
    for e in range(2):
        if local_map[e] == -1:
            continue
        g = x.float() @ full[e, 0][:, start:stop]
        u = x.float() @ full[e, 1][:, start:stop]
        a = g.minimum(limit)
        z = (a / (1 + torch.exp(-a)) * u.clamp(-limit, limit)) @ full[e, 2][start:stop]
        active = torch.where(ids == e, rw, 0)
        pred += z * active.sum(dim=1, keepdim=True)
    got = method.apply(layer, x, rw, ids)
    torch.testing.assert_close(got, pred.half(), atol=0.0005, rtol=0.001)
    if e_local:
        assert not torch.equal(got, torch.zeros_like(got))
        plan = method._utq_handle.plan
        if case == "hybrid":
            assert plan.codec == [1, 1, 1, 1, 0, 1] and plan.rotation == [0, 0, 0, 0, 3, 0]
        if case == "split_ep":
            assert plan.k2 == [6, 8, 13] and plan.g2l.tolist() == [-1, 0]
        plane_sizes = []
        for e in range(2):
            if local_map[e] == -1:
                continue
            for r in range(3):
                k2 = 13 if r == 2 else (8 if case == "split_ep" and e == 1 and r == 1 else 6)
                k, n = (i // tp, h) if r == 2 else (h, i // tp)
                plane_sizes.extend((k * n * k2 // 16, 2 * k, 2 * n))
        # Check independently from the resident tensors and the native table implementation.
        expected = sum(((size + 255) // 256) * 256 for size in plane_sizes)
        assert utq1_moe_slab_bytes(plane_sizes) == expected
        expected += 48 * e_local * 3 + 4 * e_local + 16
        assert utq1_moe_table_bytes(e_local, 3, 2) == 48 * e_local * 3 + 4 * e_local + 16
    else:
        expected = 0
    actual = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    assert actual - expected == 0
    census = ops.utq1_route_census(layer)
    if not e_local:
        assert census == {}
    elif case == "hybrid":
        assert census == {"utq1": {"native": 5, "fallback": 0, "plain": 0},
                          "rtq1": {"native": 1, "fallback": 0, "plain": 0}}
    else:
        assert census == {"utq1": {"native": e_local * 3, "fallback": 0, "plain": 0}}


def test_utq_import_sentinel(runtime, utq_native, tmp_path, monkeypatch):
    class BlockLegacy:
        def find_spec(self, name, *args):
            assert name.split(".")[0] not in ("exllamav3", "exllamav3_ext", "pqx_moe_ext", "optionb_moe_ext")
            assert name != "pqx_ext._utq_encode"

    monkeypatch.setattr(sys, "meta_path", [BlockLegacy(), *sys.meta_path])
    data = payload("proj")
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    layer = runtime.linear.ReplicatedLinear()
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=16, widths=[32], ids={"proj": None})
    assert method.apply(layer, torch.ones((1, 16), dtype=torch.half)).isfinite().all()
    for package in ("exllamav3", "exllamav3_ext", "pqx_ext._utq_encode"):
        assert package not in sys.modules


@pytest.mark.parametrize("sibling", ["bf16", "rtq1"])
def test_gate_up_stacks_compile_with_one_utq_node(runtime, utq_native, vllm_ops, tmp_path, sibling):
    gate, up = "gate_proj", "up_proj"
    k = n = 128 if sibling == "rtq1" else 16
    data = payload(gate, k, n, 6.5)
    leaves = {gate: descriptor(6.5)}
    if sibling == "bf16":
        value = torch.eye(n, dtype=torch.bfloat16)
        data[up + ".weight"] = ("BF16", [n, k], value.view(torch.int16).numpy().tobytes())
        leaves[up] = {"quant_format": "bf16"}
    else:
        data.update(dense(up, k=3, ext=True))

        def reconstruct(out, b, su, sv, rate, *args):
            out.fill_(rate)

        def matmul(x, w, out):
            out.fill_(w[0, 0])

        def gemm(x, b, out, *args):
            out.fill_(b.shape[-1] / 16)

        utq_native.reconstruct_had_slice = reconstruct
        utq_native.hgemm_recon = matmul
        utq_native.exl3_gemm = gemm
        leaves[up] = dict(quant_format="rtq1", bits_per_weight=3, mul1_multiplier=2212286765)
    legacy = sibling == "rtq1"
    checkpoint(tmp_path, data, leaves, legacy=legacy, tokens=("rtq1",) if legacy else ())
    layer = runtime.linear.MergedColumnParallelLinear()
    method = load_linear(runtime, tmp_path, layer, "gate_up_proj", data, k=k, widths=[n, n], ids={gate: 0, up: 1},
                         dtype=torch.half if legacy else torch.bfloat16)
    method._is_cuda = True  # The CPU custom-op doubles exercise the production dispatch path.
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm.graph)
        return gm.forward

    fn = torch.compile(lambda x, bias: method.apply(layer, x, bias), backend=backend, fullgraph=True)
    x = torch.arange(2 * k, dtype=method.params_dtype).view(2, k) / 16
    bias = torch.arange(2 * n, dtype=method.params_dtype) / 8
    w = tensors(data)
    cg = weight(w[gate + ".ext.trellis"], w[gate + ".su"], w[gate + ".sv"], 13)
    expected = (x.float() @ cg).to(x.dtype)
    tail = x.new_full((2, n), 3) if legacy else x
    out = fn(x, bias)
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, torch.cat((expected, tail), dim=-1) + bias, rtol=0, atol=0)
    calls = [str(node.target) for graph in graphs for node in graph.nodes if node.op == "call_function"]
    assert sum("pqx_utq1_linear_fwd" in call for call in calls) == 1


def test_utq_workspace_isolated_by_stream_and_graph(monkeypatch):
    pool = ops.Utq1WorkspacePool()
    x = torch.empty(1, 16, dtype=torch.half)
    state = SimpleNamespace(stream=1, capture=False)
    monkeypatch.setattr(ops, "stream_id", lambda device: state.stream)
    monkeypatch.setattr(ops, "_capturing", lambda tensor: state.capture)
    pool.reserve(x.device, 128)
    one = pool.workspace(x, 64)
    assert one.numel() == 128  # Full reserved eager buffer is returned (not truncated to 64).
    one.fill_(13)
    state.stream = 2
    two = pool.workspace(x, 64)
    assert two.numel() == 128
    two.fill_(29)
    assert one.untyped_storage().data_ptr() != two.untyped_storage().data_ptr()
    state.stream = 1
    assert torch.equal(pool.workspace(x, 64), torch.full_like(one, 13))
    state.capture = True
    graph = pool.workspace(x, 64)
    assert graph.numel() == 64  # Graph capture still leases exact need.
    graph.fill_(41)
    assert torch.equal(one, torch.full_like(one, 13)) and torch.equal(two, torch.full_like(two, 29))
    assert pool.workspace_bytes() == 256
    with pytest.raises(ValueError, match="reserved bound"):
        pool.workspace(x, 129)


def test_utq_loader_refuses_invalid_bound_data(runtime, utq_native, tmp_path):
    data = payload("proj")
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    cfg = configured(runtime, tmp_path)
    layer = runtime.linear.ReplicatedLinear()
    method = cfg.get_quant_method(layer, "proj")
    method.create_weights(layer, 16, [32], 16, 32, torch.bfloat16)
    raw = tensors(data)
    b = layer.utq1_trellis
    u = layer.su
    with pytest.raises(ValueError, match="unexpected .* shard"):
        b.weight_loader(b, raw["proj.ext.trellis"], "v")
    with pytest.raises(ValueError, match="invalid dtype"):
        u.weight_loader(u, raw["proj.su"].view(torch.int16))
    with pytest.raises(ValueError, match="nonfinite scale"):
        u.weight_loader(u, torch.full((16,), float("inf"), dtype=torch.half))
    b.weight_loader(b, raw["proj.ext.trellis"])
    with pytest.raises(ValueError, match="duplicate"):
        b.weight_loader(b, raw["proj.ext.trellis"])
    with pytest.raises(ValueError, match="missing shards"):
        method.process_weights_after_loading(layer)
    assert not layer._pqx_ready


def test_utq_warmup_excluded_from_dispatch_counts(runtime, utq_native, tmp_path):
    data = payload("proj", k=32, n=48)
    checkpoint(tmp_path, data, {"proj": descriptor(6.5)})
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = 1, 0
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=32, widths=[48], ids={"proj": None})
    # Bind-time warmup must not satisfy a served dispatch check.
    assert ops.utq1_dispatch_counts(layer) == {}
    assert ops.utq1_route_census(layer) == {"utq1": {"native": 1, "fallback": 0, "plain": 0}}
    x = torch.ones((1, 32), dtype=torch.float16)
    method.apply(layer, x)
    assert ops.utq1_dispatch_counts(layer) == {"utq1": {"native": 1, "fallback": 0, "plain": 0}}


def test_route_census_reports_compiled_fallback_and_pure_legacy(runtime, utq_native, tmp_path, monkeypatch):
    def bf16_fallback_leaf(prefix, k=128):
        leaf_data = dense(prefix, k=3, ext=True)
        # Wide dynamic range forces factor_bf16_scales into fp32_fallback.
        wide = torch.ones((k,), dtype=torch.bfloat16)
        wide[0] = torch.tensor(1e-20, dtype=torch.bfloat16)
        wide[1] = torch.tensor(1e20, dtype=torch.bfloat16)
        raw = wide.view(torch.int16).numpy().tobytes()
        leaf_data[f"{prefix}.suh"] = ("BF16", [k], raw)
        leaf_data[f"{prefix}.svh"] = ("BF16", [k], raw)
        desc = dict(quant_format="rtq1", bits_per_weight=3, mul1_multiplier=2212286765,
                    rotation=dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="bf16"))
        return leaf_data, desc

    gate, up, pure = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj", "model.layers.0.self_attn.o_proj"
    k = n = 128
    up_data, up_desc = bf16_fallback_leaf(up, k)
    pure_data, pure_desc = bf16_fallback_leaf(pure, k)
    data = payload(gate, k, n, 6.5, "bf16") | up_data | pure_data
    leaves = {gate: descriptor(6.5, "bf16"), up: up_desc, pure: pure_desc}
    checkpoint(tmp_path, data, leaves, legacy=True, tokens=("rtq1", "bf16_scales"))

    cfg = configured(runtime, tmp_path)
    mixed = runtime.linear.MergedColumnParallelLinear()
    mixed_method = mixed.quant_method = cfg.get_quant_method(mixed, "model.layers.0.mlp.gate_up_proj")
    mixed_method.create_weights(mixed, k, [n, n], k, 2 * n, torch.bfloat16)
    legacy = runtime.linear.ReplicatedLinear()
    legacy_method = legacy.quant_method = cfg.get_quant_method(legacy, pure)
    legacy_method.create_weights(legacy, k, [n], k, n, torch.bfloat16)
    mapper = cfg.get_checkpoint_weight_mapper()
    targets = {gate: (mixed, 0), up: (mixed, 1), pure: (legacy, None)}
    for name, val in mapper.apply(tensors(data).items()):
        prefix, _, kind = name.rpartition(".")
        if kind == "bias":
            continue
        target_layer, shard_id = targets[prefix]
        p = getattr(target_layer, kind)
        p.weight_loader(p, val, shard_id)
    mixed_method.process_weights_after_loading(mixed)
    legacy_method.process_weights_after_loading(legacy)

    model = torch.nn.Module()
    model.mixed = mixed
    model.legacy = legacy

    assert ops.utq1_dispatch_counts(mixed) == {}
    assert UTQ1_RUNTIME_CONTRACT["dispatch"]["route_census_api"] == "vllm_pqx.ops.utq1_route_census"
    assert mixed_method.plan[0].path == "fp32_fallback"

    # Under torch.compile / graph replay, static route census still catches fallback routes
    # across both mixed stacks and pure-legacy layers.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    mixed_census = ops.utq1_route_census(mixed)
    assert mixed_census["utq1"]["native"] == 1
    assert mixed_census["rtq1"]["fallback"] == 1
    model_census = ops.utq1_route_census(model)
    assert model_census == {
        "utq1": {"native": 1, "fallback": 0, "plain": 0},
        "rtq1": {"native": 0, "fallback": 2, "plain": 0},
    }


def test_utq_stack_accepts_torch_bfloat16_plain_slot():
    from dataclasses import dataclass

    utq = SimpleNamespace(name="q_proj", raw_name="q_proj", quant_format="utq1")

    @dataclass(frozen=True)
    class _Slot:
        name: str
        raw_name: str
        quant_format: object
        stored_tensors: dict
        in_pad: object = None
        out_pad: object = None
        logical_shape: object = None

    slot = _Slot("v_proj", "v_proj", None, {"v_proj.weight": {"dtype": "torch.bfloat16", "shape": [64, 128]}})
    out = utq1_stack_leaves([utq, slot])
    assert out[1].quant_format == "bf16" and out[1].logical_shape == (128, 64)


def test_resident_tensors_recurses_and_deduplicates_shared_storage(runtime, utq_native, tmp_path):
    gate, up = "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"
    k = n = 128
    up_data = dense(up, k=3, ext=True)
    up_desc = dict(quant_format="rtq1", bits_per_weight=3, mul1_multiplier=2212286765,
                   rotation=dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16"))
    data = payload(gate, k, n, 4.0) | up_data
    utq_native.exl3_gemm = lambda *args, **kwargs: None
    checkpoint(tmp_path, data, {gate: descriptor(4.0), up: up_desc}, legacy=True, tokens=("rtq1",))

    mixed = runtime.linear.MergedColumnParallelLinear()
    load_linear(runtime, tmp_path, mixed, "model.layers.0.mlp.gate_up_proj", data, k=k, widths=[n, n],
                ids={gate: 0, up: 1}, dtype=torch.bfloat16)

    # Alias one live tensor onto a sibling module to prove cross-module storage deduplication.
    alias = torch.nn.Module()
    alias.register_buffer("tied_su", mixed._pqx_suh_0, persistent=False)
    extra = torch.nn.Module()
    extra.register_parameter("norm_w", torch.nn.Parameter(torch.ones((k,), dtype=torch.bfloat16)))

    root = torch.nn.Module()
    root.mixed = mixed
    root.alias = alias
    root.extra = extra

    assert ops.resident_tensors(root, recurse=False) == ()
    mixed_bytes = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(mixed))
    expected_utq = utq1_leaf_bytes(k, n, 8, wire=False)
    legacy_marker = UTQ1_RUNTIME_CONTRACT["stacked_linear"]["legacy_leaf_resident_marker_bytes"]
    expected_legacy = (k * n * 3) // 8 + 2 * (k + n) + legacy_marker
    expected_rescale = legacy_stack_rescale_buffer_bytes(k, has_legacy_peak=True)
    assert legacy_marker == 4
    assert expected_rescale == 8 * k + 4
    assert mixed_bytes == expected_utq + expected_legacy + expected_rescale

    root_bytes = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(root))
    assert root_bytes == mixed_bytes + extra.norm_w.untyped_storage().nbytes()


def test_runtime_contract_numeric_tables_and_stack_eligibility():
    c = UTQ1_RUNTIME_CONTRACT
    assert c["leaf"]["trellis_bytes_per_elem_per_k2"] == (1, 16)
    assert c["leaf"]["scale_bytes_per_dim"] == 2
    assert c["leaf"]["bias_itemsize_by_dtype"] == {"FP16": 2, "BF16": 2, "FP32": 4}
    assert c["moe"]["device_tables"]["coefficients"] == {
        "bytes_per_local_expert_role": 48,
        "bytes_per_local_expert": 4,
        "bytes_per_global_expert": 8,
    }
    assert c["stacked_linear"]["legacy_sibling_buffers"]["bytes_per_k_pad"] == 8
    assert c["stacked_linear"]["legacy_sibling_buffers"]["fixed_scalar_bytes"] == 4
    assert c["resident_census"] == {
        "api": "vllm_pqx.ops.resident_tensors",
        "default_recurse": True,
        "deduplicates_storage": True,
    }
    assert "reconstruct" in c["dispatch"]["route_taxonomy"]["fallback"]
    assert "fp32_fallback" in c["dispatch"]["route_taxonomy"]["fallback"]
    assert c["dispatch"]["ring_embedding_scope"] == "excluded_from_route_census"

    assert stacked_launch_structure(("utq1", "utq1", "bf16")) == {
        "admitted": True, "reason": None, "utq_plans": 1, "legacy_leaves": 0, "plain_slots": 1, "native_leaves": 0,
    }
    assert stacked_launch_structure(("utq1", "rtq1", "bf16")) == {
        "admitted": True, "reason": None, "utq_plans": 1, "legacy_leaves": 1, "plain_slots": 1, "native_leaves": 0,
    }
    assert stacked_codec_set_admitted(("rtq1", "rtq1")) is True
    assert stacked_codec_set_admitted(("fp8_e4m3",)) is True
    assert not any(stacked_codec_set_admitted(("utq1", c)) for c in ("nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2"))
    # WS-17: stacked & mixed native projections are admitted alongside UTQ1 and BF16.
    assert stacked_codec_set_admitted(("fp8_e4m3", "fp8_e4m3")) is True
    assert stacked_codec_set_admitted(("utq1", "fp8_e4m3")) is True
    assert stacked_codec_set_admitted(("utq1", "fp8_e4m3", "bf16")) is True
    assert stacked_codec_set_admitted(("fp8_e4m3", "fp8_e4m3_block", "bf16")) is True
    assert stacked_launch_structure(("utq1", "fp8_e4m3", "bf16")) == {
        "admitted": True, "reason": None, "utq_plans": 1, "legacy_leaves": 0, "plain_slots": 1, "native_leaves": 1,
    }
    # Still refused: legacy+plain without UTQ1/native, and >4 UTQ1 leaves.
    assert stacked_codec_set_admitted(("rtq1", "bf16")) is False
    assert stacked_codec_set_admitted(("mul1", "bf16")) is False
    assert stacked_codec_set_admitted(("utq1",) * 5) is False
    assert c["stacked_linear"]["packed_native_admitted"] is True
    assert c["moe"]["native_experts_admitted"] is True
    assert c["moe"]["mixed_codecs_admitted"] is True
    assert set(c["silicon_profiles"]) >= {
        "sm_121a", "sm_120", "sm_89", "sm_86", "sm_80", "gfx1201", "gfx1151", "apple_metal",
    }
    assert legacy_stack_rescale_buffer_bytes(128, has_legacy_peak=False) == 0
    assert legacy_stack_rescale_buffer_bytes(128, has_legacy_peak=True) == 1028


@pytest.mark.parametrize("rate", [1, 1.5])
def test_sub_2_bit_leaf_binds_natively_with_zero_resident_delta(runtime, utq_native, tmp_path, rate):
    k, n, k2 = 64, 48, int(2 * rate)
    data = payload("proj", k=k, n=n, rate=rate)
    checkpoint(tmp_path, data, {"proj": descriptor(rate)})
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = 1, 0
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=k, widths=[n], ids={"proj": None})
    raw = tensors(data)
    x = torch.arange(2 * k, dtype=torch.float16).view(2, k) / 16
    want = (x.float() @ weight(raw["proj.ext.trellis"], raw["proj.su"], raw["proj.sv"], k2)).half()
    assert torch.equal(method.apply(layer, x), want)
    resident = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
    assert resident - utq1_leaf_bytes(k, n, k2) == 0 and resident == k * n * k2 // 16 + 2 * (k + n)
    assert ops.utq1_route_census(layer) == {"utq1": {"native": 1, "fallback": 0, "plain": 0}}


def test_pure_utq1_fuses_bias_eager_and_compiled(runtime, utq_native, vllm_ops, tmp_path):
    k, n = 32, 48
    data = payload("proj", k=k, n=n, rate=4.0)
    checkpoint(tmp_path, data, {"proj": descriptor(4.0)})
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = 1, 0
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=k, widths=[n], ids={"proj": None},
                         dtype=torch.bfloat16)
    raw = tensors(data)
    w = weight(raw["proj.ext.trellis"], raw["proj.su"], raw["proj.sv"], 8)
    x = torch.arange(2 * k, dtype=torch.bfloat16).view(2, k) / 16
    bias = torch.arange(n, dtype=torch.bfloat16) / 8
    want = (x.float() @ w).bfloat16() + bias

    plan = method._utq_handle.plan
    plan.fused_biases.clear()
    out = method.apply(layer, x, bias)
    assert torch.equal(out, want)
    assert plan.fused_biases == [True]

    # Mismatched dtype or negated view falls back cleanly to unfused tail add.
    plan.fused_biases.clear()
    out_f32 = method.apply(layer, x, bias.float())
    assert torch.equal(out_f32, (x.float() @ w).bfloat16() + bias.float())
    assert plan.fused_biases == [False]

    # Under torch.compile, pure-UTQ1 matching bias fuses into the single custom-op node with no separate add.
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm.graph)
        return gm.forward

    fn = torch.compile(lambda inp, b: method.apply(layer, inp, b), backend=backend, fullgraph=True)
    plan.fused_biases.clear()
    compiled = fn(x, bias)
    assert torch.equal(compiled, want)
    assert plan.fused_biases == [True]
    targets = [str(node.target) for graph in graphs for node in graph.nodes if node.op == "call_function"]
    assert sum("pqx_utq1_linear_fwd" in t for t in targets) == 1
    assert not any("add" in t for t in targets)


def test_utq_handle_caches_workspace_bytes_and_single_capture_check(runtime, utq_native, tmp_path, monkeypatch):
    data = payload("proj", k=32, n=48, rate=4.0)
    checkpoint(tmp_path, data, {"proj": descriptor(4.0)})
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = 1, 0
    method = load_linear(runtime, tmp_path, layer, "proj", data, k=32, widths=[48], ids={"proj": None})
    handle = method._utq_handle
    plan = handle.plan
    # Eager calls at M <= self.rows bypass _need_cache / workspace_bytes completely (0 extra queries).
    base_queries = plan.workspace_queries
    capture_checks = 0
    real_capturing = ops._capturing

    def count_capturing(t):
        nonlocal capture_checks
        capture_checks += 1
        return real_capturing(t)

    monkeypatch.setattr(ops, "_capturing", count_capturing)
    for m in (2, 3, 4, 5, 6):
        method.apply(layer, torch.ones((m, 32), dtype=torch.float16))
    assert plan.workspace_queries == base_queries
    assert capture_checks == 5
    # High-water eager growth beyond 256 distinct row counts never hits a 256-entry cache cliff.
    method.apply(layer, torch.ones((300, 32), dtype=torch.float16))
    assert plan.workspace_queries == base_queries + 1
    for m in range(1, 301):
        method.apply(layer, torch.ones((m, 32), dtype=torch.float16))
    assert plan.workspace_queries == base_queries + 1


def test_nested_auto_weights_loader_utq1_mapper_idempotent_and_fail_closed(runtime, tmp_path):
    """Nested vLLM AutoWeightsLoader (e.g. Qwen3ForCausalLM -> Qwen3Model or VLM 3-level) applies
    get_checkpoint_weight_mapper() again after stripping module prefixes. Validated ext.trellis tensors
    must pass through inner loaders without leaking references, while forged or replayed keys fail closed."""
    import gc

    down = "model.language_model.layers.0.mlp.down_proj"
    up = "model.language_model.layers.0.mlp.up_proj"
    data = payload(down, k=32, n=48, rate=4.0) | payload(up, k=32, n=48, rate=4.0)
    checkpoint(tmp_path, data, {down: descriptor(4.0), up: descriptor(4.0)})

    cfg = configured(runtime, tmp_path)
    # Simulate VLM outer mapper: model.language_model. -> language_model.model.
    outer_rename = runtime.mapper(orig_to_new_prefix={"model.language_model.": "language_model.model."})
    cfg.apply_vllm_mapper(outer_rename)
    for raw_name in (down, up):
        mapped = raw_name.replace("model.language_model.", "language_model.model.", 1)
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), mapped)

    raw_tensors = tensors(data)
    down_t = raw_tensors[f"{down}.ext.trellis"]
    up_t = raw_tensors[f"{up}.ext.trellis"]

    # 3-level lazy streaming chain matching vLLM AutoWeightsLoader:
    # Level 1 (ForConditionalGeneration): ext.trellis -> utq1_trellis, prefix rewrite, strip "language_model."
    m1 = outer_rename | cfg.get_checkpoint_weight_mapper()
    l1 = m1.apply(raw_tensors.items())
    l2_in = ((k.removeprefix("language_model."), v) for k, v in l1)
    # Level 2 (ForCausalLM): re-applies mapper, strips "model."
    l2 = cfg.get_checkpoint_weight_mapper().apply(l2_in)
    l3_in = ((k.removeprefix("model."), v) for k, v in l2)
    # Level 3 (Model): re-applies mapper on stripped "layers.0.mlp.<proj>.utq1_trellis"
    out = dict(cfg.get_checkpoint_weight_mapper().apply(l3_in))

    assert out["layers.0.mlp.down_proj.utq1_trellis"] is down_t
    assert out["layers.0.mlp.up_proj.utq1_trellis"] is up_t

    # Negative 1: forged utq1_trellis with an unvalidated tensor fails closed even after valid leaves streamed.
    forged_t = down_t.clone()
    with pytest.raises(ValueError, match="unvalidated extension key layers.0.mlp.down_proj.utq1_trellis"):
        list(cfg.get_checkpoint_weight_mapper().apply([("layers.0.mlp.down_proj.utq1_trellis", forged_t)]))

    # Negative 2: valid tensor re-labeled to a different leaf fails closed.
    with pytest.raises(ValueError, match="unvalidated extension key layers.0.mlp.up_proj.utq1_trellis"):
        list(cfg.get_checkpoint_weight_mapper().apply([("layers.0.mlp.up_proj.utq1_trellis", down_t)]))

    # Negative 3: duplicate replay of the same validated tensor within a single pass fails closed.
    with pytest.raises(ValueError, match="unvalidated extension key"):
        list(cfg.get_checkpoint_weight_mapper().apply([
            (f"{down}.ext.trellis", down_t),
            (f"{down}.utq1_trellis", down_t),
        ]))

    # Negative 4: fresh config rejects forged utq1_trellis on first pass (never remapped from ext.trellis).
    cfg2 = configured(runtime, tmp_path)
    for raw_name in (down, up):
        cfg2.get_quant_method(runtime.linear.ColumnParallelLinear(), raw_name)
    with pytest.raises(ValueError, match=f"unvalidated extension key {down}.utq1_trellis"):
        list(cfg2.get_checkpoint_weight_mapper().apply([(f"{down}.utq1_trellis", down_t)]))

    # Zero-leak weakref cleanup: once tensor references drop, tracking table clears automatically.
    del out, raw_tensors, down_t, up_t, forged_t
    gc.collect()
    assert cfg._remapped_utq1 == {}


def test_utq1_linear_content_key_plan_ids_isolate_two_models_and_survive_reload(
    runtime, utq_native, vllm_ops, tmp_path
):
    """Opus 5.6 Audit A §1.2: UTQ1 linear plan IDs are deterministic content-key strings, never
    process-local ordinals, preventing cross-model weight resolution through cached compiled graphs."""
    k, n = 32, 48
    dir_x, dir_y = tmp_path / "model_x", tmp_path / "model_y"
    dir_x.mkdir()
    dir_y.mkdir()
    data_x = payload("proj", k=k, n=n, rate=4.0, seed=11)
    data_y = payload("proj", k=k, n=n, rate=4.0, seed=22)
    checkpoint(dir_x, data_x, {"proj": descriptor(4.0)})
    checkpoint(dir_y, data_y, {"proj": descriptor(4.0)})

    layer_x = runtime.linear.ColumnParallelLinear()
    layer_y = runtime.linear.ColumnParallelLinear()
    layer_x.tp_size, layer_x.tp_rank = 1, 0
    layer_y.tp_size, layer_y.tp_rank = 1, 0
    method_x = load_linear(runtime, dir_x, layer_x, "proj", data_x, k=k, widths=[n], ids={"proj": None})
    method_y = load_linear(runtime, dir_y, layer_y, "proj", data_y, k=k, widths=[n], ids={"proj": None})

    # Both checkpoints have identical sidecar JSON (same sidecar_sha256) and identical shape/prefix,
    # yet their weight content differs so they MUST receive distinct content-key string plan IDs.
    assert len(method_x.config.checkpoint.sidecar_sha256) == 64
    assert method_x.config.checkpoint.sidecar_sha256 == method_y.config.checkpoint.sidecar_sha256
    id_x = method_x._utq_handle.plan_id
    id_y = method_y._utq_handle.plan_id
    assert type(id_x) is str and id_x.startswith("utq1:") and len(id_x) == 5 + 64
    assert type(id_y) is str and id_y.startswith("utq1:") and len(id_y) == 5 + 64
    assert id_x != id_y

    x = (torch.arange(2 * k, dtype=torch.float32).reshape(2, k) % 7 - 3).half() / 4
    out_x = method_x.apply(layer_x, x)
    out_y = method_y.apply(layer_y, x)
    assert not torch.allclose(out_x, out_y, atol=1e-2, rtol=1e-2)

    # Compiled graph embeds the content-key string constant and executes Model Y while Model X stays live.
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm.graph)
        return gm.forward

    fn_y = torch.compile(lambda inp: method_y.apply(layer_y, inp), backend=backend, fullgraph=True)
    assert torch.equal(fn_y(x), out_y)
    consts = [arg for g in graphs for node in g.nodes if "pqx_utq1_linear_fwd" in str(node.target) for arg in node.args]
    assert id_y in consts and id_x not in consts

    # Freeing Model Y while Model X remains live MUST fail closed (never resolve onto Model X).
    del fn_y, method_y, layer_y
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_linear_fwd(x, id_y, n, False, None)
    assert torch.equal(method_x.apply(layer_x, x), out_x)

    # Reloading Model X produces the exact same content-key plan_id (Inductor disk cache stability),
    # and freeing the first instance while the second is alive preserves the live registry entry.
    layer_x2 = runtime.linear.ColumnParallelLinear()
    layer_x2.tp_size, layer_x2.tp_rank = 1, 0
    method_x2 = load_linear(runtime, dir_x, layer_x2, "proj", data_x, k=k, widths=[n], ids={"proj": None})
    assert method_x2._utq_handle.plan_id == id_x
    del method_x, layer_x
    gc.collect()
    assert torch.equal(ops.pqx_utq1_linear_fwd(x, id_x, n, False, None), out_x)
    del method_x2, layer_x2
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_linear_fwd(x, id_x, n, False, None)

    # Legacy ordinal int and forged keys fail closed.
    for bogus in (1, 0, "", "utq1:0000"):
        with pytest.raises(ValueError, match="invalid plan ID"):
            ops.pqx_utq1_linear_fwd(x, bogus, n, False, None)

    # Metadata axes (sidecar_sha256, prefix, tp_rank) each perturb the content key deterministically.
    raw = tensors(data_x)
    pool = ops.Utq1WorkspacePool()
    base_h = ops.prepare_utq1_linear(
        (raw["proj.ext.trellis"],), (raw["proj.su"],), (raw["proj.sv"],), (8,), ("bf16",), pool,
        rows=4, sidecar_sha256="a" * 64, prefix="layer.0.proj", tp_rank=0, tp_size=2,
    )
    diff_sidecar = ops.prepare_utq1_linear(
        (raw["proj.ext.trellis"],), (raw["proj.su"],), (raw["proj.sv"],), (8,), ("bf16",), pool,
        rows=4, sidecar_sha256="b" * 64, prefix="layer.0.proj", tp_rank=0, tp_size=2,
    )
    diff_prefix = ops.prepare_utq1_linear(
        (raw["proj.ext.trellis"],), (raw["proj.su"],), (raw["proj.sv"],), (8,), ("bf16",), pool,
        rows=4, sidecar_sha256="a" * 64, prefix="layer.1.proj", tp_rank=0, tp_size=2,
    )
    diff_rank = ops.prepare_utq1_linear(
        (raw["proj.ext.trellis"],), (raw["proj.su"],), (raw["proj.sv"],), (8,), ("bf16",), pool,
        rows=4, sidecar_sha256="a" * 64, prefix="layer.0.proj", tp_rank=1, tp_size=2,
    )
    assert len({base_h.plan_id, diff_sidecar.plan_id, diff_prefix.plan_id, diff_rank.plan_id}) == 4


def test_utq1_moe_content_key_plan_ids_isolate_two_models_and_fail_closed(runtime, utq_native, tmp_path):
    """Two same-shape UTQ1 MoE checkpoints in one process get distinct content-key string plan IDs,
    reloading reproduces the exact ID, and cross-kind / stale / ordinal lookups fail closed."""
    prefix = "model.layers.0.mlp.experts"
    h, inter = 16, 32

    def build_moe(root, seed_base, **low):
        root.mkdir()
        data, leaves = {}, {}
        for e in range(2):
            for r, part in enumerate(("gate_proj", "up_proj", "down_proj")):
                name = f"{prefix}.{e}.{part}"
                dims = (h, inter) if r != 2 else (inter, h)
                data.update(payload(name, *dims, 3, seed=seed_base + 3 * e + r))
                leaves[name] = descriptor(3)
        leaves[name] |= low
        checkpoint(root, data, leaves, tokens=("per_leaf_activation_precision_v2",) if low else ())
        return data

    def load_moe(root, data):
        layer = runtime.experts(expert_map=[0, 1])
        layer.moe_config.hidden_dim = h
        layer.moe_config.intermediate_size_per_partition = inter
        layer.moe_config.tp_size, layer.moe_config.tp_rank = 1, 0
        layer.load_weights = lambda weights: iter(())
        cfg = configured(runtime, root)
        method = layer.quant_method = cfg.get_quant_method(layer, prefix)
        method.create_weights(layer, 2, h, inter, torch.float16)
        mapper = cfg.get_checkpoint_weight_mapper()
        stream = [(name.removeprefix(prefix + "."), value) for name, value in mapper.apply(tensors(data).items())]
        list(layer.load_weights(stream))
        method.process_weights_after_loading(layer)
        return layer, method

    data_a = build_moe(tmp_path / "moe_a", seed_base=10)
    data_b = build_moe(tmp_path / "moe_b", seed_base=50)
    layer_a, method_a = load_moe(tmp_path / "moe_a", data_a)
    layer_b, method_b = load_moe(tmp_path / "moe_b", data_b)

    id_a = method_a._utq_handle.plan_id
    id_b = method_b._utq_handle.plan_id
    assert type(id_a) is str and id_a.startswith("utq1:")
    assert type(id_b) is str and id_b.startswith("utq1:")
    assert id_a != id_b

    x = (torch.arange(2 * h, dtype=torch.float32).reshape(2, h) % 9 - 4).half() / 4
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    rw = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=torch.float32)
    out_a = method_a.apply(layer_a, x, rw, ids)
    out_b = method_b.apply(layer_b, x, rw, ids)
    assert not torch.allclose(out_a, out_b, atol=1e-2, rtol=1e-2)

    # Cross-kind lookup (MoE ID passed to linear op) fails closed.
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_linear_fwd(x, id_a, h, False, None)
    # Ordinal int fails closed on MoE op.
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_moe_fwd(x, ids, rw, 1)

    # Reloading Model A produces the identical content-key plan_id.
    layer_a2, method_a2 = load_moe(tmp_path / "moe_a", data_a)
    assert method_a2._utq_handle.plan_id == id_a

    # Freeing Model B fails closed for id_b while Model A stays unaffected.
    del method_b, layer_b
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        ops.pqx_utq1_moe_fwd(x, ids, rw, id_b)
    assert torch.equal(ops.pqx_utq1_moe_fwd(x, ids, rw, id_a), out_a)

    # Routed experts run A16: the census shows it, and one expert leaf that declares fewer bits refuses the layer.
    assert set(ops.utq1_activation_census(layer_a).values()) == {("bf16", "bf16")} and len(ops.utq1_activation_census(layer_a)) == 6
    data_c = build_moe(tmp_path / "moe_c", seed_base=10, activation_bits=8, activation_format="int8")
    with pytest.raises(ValueError, match="routed experts run A16"):
        load_moe(tmp_path / "moe_c", data_c)


def test_utq1_content_key_hashes_every_byte_of_large_trellis_without_sampling(
    runtime, utq_native, vllm_ops, tmp_path, monkeypatch
):
    """R1 P0 regression: a single byte flip at offset 5,000 inside a 16,384-byte trellis with identical
    metadata must produce distinct plan IDs so Model 1 never executes Model 2's weights in eager or
    reloaded compiled graphs."""
    k, n = 128, 256
    data_1 = payload("proj", k=k, n=n, rate=4.0, seed=71)
    dtype_1, shape_1, raw_bytes_1 = data_1["proj.ext.trellis"]
    assert len(raw_bytes_1) == 16384

    # Copy exact weights & scales, then flip one single bit at byte offset 5,000 (middle of trellis).
    flipped = bytearray(raw_bytes_1)
    flipped[5000] ^= 0x01
    data_2 = dict(data_1)
    data_2["proj.ext.trellis"] = (dtype_1, shape_1, bytes(flipped))
    assert data_1["proj.su"] == data_2["proj.su"]
    assert data_1["proj.sv"] == data_2["proj.sv"]

    dir_1, dir_2 = tmp_path / "large_1", tmp_path / "large_2"
    dir_1.mkdir()
    dir_2.mkdir()
    checkpoint(dir_1, data_1, {"proj": descriptor(4.0)})
    checkpoint(dir_2, data_2, {"proj": descriptor(4.0)})

    # Process A: load Model 2 alone, capture a graph holding its baked plan_id constant, then unload it.
    layer_2a = runtime.linear.ColumnParallelLinear()
    layer_2a.tp_size, layer_2a.tp_rank = 1, 0
    method_2a = load_linear(runtime, dir_2, layer_2a, "proj", data_2, k=k, widths=[n], ids={"proj": None})
    id_2 = method_2a._utq_handle.plan_id
    x = (torch.arange(2 * k, dtype=torch.float32).reshape(2, k) % 11 - 5).half() / 4
    expected_2 = method_2a.apply(layer_2a, x).clone()

    captured = []

    def capture_backend(gm, inputs):
        captured.append(gm)
        return gm.forward

    compiled_2 = torch.compile(lambda inp: method_2a.apply(layer_2a, inp), backend=capture_backend, fullgraph=True)
    assert torch.equal(compiled_2(x), expected_2)
    assert len(captured) == 1
    persisted_graph_2 = captured[0]
    del compiled_2, method_2a, layer_2a
    gc.collect()

    # Process B: load Model 1 first (occupying ordinal slot 1) and keep it alive, then load Model 2.
    layer_1 = runtime.linear.ColumnParallelLinear()
    layer_1.tp_size, layer_1.tp_rank = 1, 0
    method_1 = load_linear(runtime, dir_1, layer_1, "proj", data_1, k=k, widths=[n], ids={"proj": None})
    id_1 = method_1._utq_handle.plan_id
    expected_1 = method_1.apply(layer_1, x).clone()

    layer_2b = runtime.linear.ColumnParallelLinear()
    layer_2b.tp_size, layer_2b.tp_rank = 1, 0
    method_2b = load_linear(runtime, dir_2, layer_2b, "proj", data_2, k=k, widths=[n], ids={"proj": None})

    assert method_1.config.checkpoint.sidecar_sha256 == method_2b.config.checkpoint.sidecar_sha256
    assert method_2b._utq_handle.plan_id == id_2
    assert id_1 != id_2
    assert not torch.equal(expected_1, expected_2)

    # Eager mode: Model 1 still executes Model 1's weights even after Model 2 is registered.
    assert torch.equal(method_1.apply(layer_1, x), expected_1)
    assert torch.equal(method_2b.apply(layer_2b, x), expected_2)
    # Persisted graph from Process A resolves to Model 2's weights, never Model 1's.
    persisted_out = persisted_graph_2(x)
    assert isinstance(persisted_out, tuple) and len(persisted_out) == 1
    assert torch.equal(persisted_out[0], expected_2)

    # Unloading Model 2 makes the persisted graph fail closed rather than falling back to Model 1.
    del method_2b, layer_2b
    gc.collect()
    with pytest.raises(ValueError, match="invalid plan ID"):
        persisted_graph_2(x)
    assert torch.equal(method_1.apply(layer_1, x), expected_1)

    # Verify full-byte hashing against an independent SHA-256 oracle and across chunk sizes.
    import hashlib
    import struct

    raw_1, raw_2 = tensors(data_1), tensors(data_2)
    t1, t2 = raw_1["proj.ext.trellis"], raw_2["proj.ext.trellis"]
    expected_h = hashlib.sha256()
    for t in (t1, raw_1["proj.su"], raw_1["proj.sv"]):
        raw_u8 = t.detach().contiguous().reshape(-1).view(torch.uint8)
        expected_h.update(struct.pack("<QQ", raw_u8.numel(), len(t.shape)))
        for dim in t.shape:
            expected_h.update(struct.pack("<Q", dim))
        expected_h.update(str(t.dtype).encode("ascii") + b"\0")
        expected_h.update(raw_u8.numpy().tobytes())
    d1_default = ops._utq1_tensor_digest((t1, raw_1["proj.su"], raw_1["proj.sv"]))
    d2_default = ops._utq1_tensor_digest((t2, raw_2["proj.su"], raw_2["proj.sv"]))
    assert d1_default == expected_h.digest()
    assert d1_default != d2_default
    monkeypatch.setattr(ops, "_UTQ1_DIGEST_CHUNK_BYTES", 1024)
    assert ops._utq1_tensor_digest((t1, raw_1["proj.su"], raw_1["proj.sv"])) == d1_default
    assert ops._utq1_tensor_digest((t2, raw_2["proj.su"], raw_2["proj.sv"])) == d2_default


def test_utq1_activation_modes_reach_the_plan_and_the_telemetry(runtime, utq_native, monkeypatch):
    """One set of trellis bytes runs A16, A8 and A4 leaves in one stacked plan. Precision is raised, never lowered."""
    raw = tensors(payload("proj", k=32, n=16, rate=4.0, seed=11))
    leaf = [(raw["proj.ext.trellis"],) * 3, (raw["proj.su"],) * 3, (raw["proj.sv"],) * 3, (8,) * 3]

    def plan(act, native=("bf16", "fp8_e4m3", "int8", "nvfp4"), **kw):
        monkeypatch.setattr(ReferenceLinear, "native_formats", native)
        return ops.prepare_utq1_linear(*leaf, act, ops.Utq1WorkspacePool(), names=("q", "k", "v"), rows=16, prefix="layer.0.qkv", **kw)

    modes = "bf16", "int8", "nvfp4"
    mixed = plan(modes)
    assert mixed.act == dict(zip(("q", "k", "v"), modes)) and mixed.formats() == modes
    ids = {plan(act).plan_id for act in (modes, ("bf16",) * 3, ("fp8_e4m3",) * 3, ("int8",) * 3)}
    assert len(ids) == 4                                         # equal weights, other modes: another plan
    raised = plan(modes, native=("bf16", "int8"))
    monkeypatch.setattr(ReferenceLinear, "native_formats", ("bf16", "int8"))

    layer = torch.nn.Module()
    layer._pqx_utq1_plans = (raised,)
    assert ops.utq1_activation_census(layer) == {"q": ("bf16", "bf16"), "k": ("int8", "int8"), "v": ("nvfp4", "bf16")}     # raised, and it says so
    monkeypatch.setattr(ReferenceLinear, "native_formats", ("bf16", "fp8_e4m3", "int8", "nvfp4"))
    layer._pqx_utq1_plans, layer._pqx_utq1_workspace = (mixed,), mixed.pool
    assert ops.utq1_activation_census(layer) == {n: (m, m) for n, m in zip("qkv", modes)}
    assert ops.utq1_activation_census(layer, rows=256) == {n: (m, "bf16") for n, m in zip("qkv", modes)}

    def counts(handle, rows):
        handle.pool.dispatch.clear()
        ops.pqx_utq1_linear_fwd(torch.zeros(rows, handle.k, dtype=torch.half), handle.plan_id, handle.n, False, None)
        return {codec: c["native"] for codec, c in handle.pool.dispatch.items()}

    for rows in (1, 8, 9, 256):                                  # short calls run A16, and the counters say so
        assert counts(mixed, rows) == {"utq1": 1, "utq1_bf16": 3}
    assert counts(mixed, 257) == {"utq1": 1, "utq1_bf16": 1, "utq1_int8": 1, "utq1_nvfp4": 1}
    assert counts(plan(("bf16",) * 3), 257) == {"utq1": 1}
    raised = plan(("iu4",) * 3)                                  # a format of the other GPU runs as A16
    assert counts(raised, 257) == {"utq1": 1, "utq1_bf16": 3}

    monkeypatch.setattr(ReferenceLinear, "activation_formats", lambda self, rows=-1: ["nvfp4"] * 3)
    with pytest.raises(RuntimeError, match="refused to demote"):
        ops.prepare_utq1_linear(*leaf, modes, ops.Utq1WorkspacePool(), rows=16)
    with pytest.raises(ValueError, match="head needs A16"):
        ops.prepare_utq1_linear(*(p[:1] for p in leaf), ("int8",), ops.Utq1WorkspacePool(), rows=16, head=True)


@pytest.mark.parametrize("bits,fmt,native", [(16, None, "bf16"), (16, "fp16", "bf16"), (8, None, "fp8_e4m3"), (8, "int8", "int8"),
                                              (4, None, "nvfp4"), (4, "nvfp4", "nvfp4"), (4, "iu4", "iu4")])
def test_utq1_activation_format_names(bits, fmt, native):
    assert ops.utq1_activation_format(SimpleNamespace(activation_bits=bits, activation_format=fmt)) == native


def test_runtime_contract_declares_v2_activation_precision():
    assert UTQ1_RUNTIME_CONTRACT["activation_contract"] == "per_leaf_prefill_activation_v2"
    ap = UTQ1_RUNTIME_CONTRACT["activation_precision"]
    assert ap["capability_token"] == "per_leaf_activation_precision_v2"
    assert ap["capability_token_scope"] == "utq1_leaves"
    assert UTQ1_RUNTIME_CONTRACT["native_dispatch"]["undeclared_dense_prefill_min_activation_bits"] == {"channel": 8, "block": 16}
    assert ap["prefill_min_rows"] == 257
    assert ap["max_k"] == 262144
    assert ap["census_api"] == "vllm_pqx.ops.utq1_activation_census"
    assert ap["native_targets"]["sm_121a"] == ("bf16", "fp8_e4m3", "int8", "nvfp4")
    assert ap["native_targets"]["gfx1201"] == ("bf16", "fp8_e4m3", "int8", "iu4")
