import math
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_pqx import ops
from vllm_pqx.spec import LeafSpec
from vllm_pqx.spec_ext import URTQ1_MARKER, Urtq1LeafPlan


class _FakeUrtq1LinearPlan:
    """Minimal CPU stand-in for pqx_ext.Urtq1LinearPlan that records every call and fills each slot with its k."""

    def __init__(self, trellises, su, sv, k2, act):
        self.views = list(zip(trellises, su, sv))
        self.k2 = list(k2)
        self.act = list(act)
        self.calls = []
        self.fused_biases = []

    def info(self):
        return {"m_gemv": 4}

    def activation_formats(self, rows=-1):
        return ["bf16"] * len(self.act)

    def resident_tensors(self):
        return [t for triple in self.views for t in triple]

    def workspace_bytes(self, rows, selected):
        return 0

    def run_into(self, x, out, work, bias):
        self.calls.append(("full", x.shape[0], tuple(self.k2), out.dtype))
        self.fused_biases.append(bias is not None)
        col = 0
        for (_, _, v), rate in zip(self.views, self.k2):
            width = v.numel()
            out[:, col:col + width].fill_(rate / 2)
            col += width
        if bias is not None:
            out.add_(bias)

    def columns_into(self, x, ids, out, work, bias):
        self.calls.append(("columns", tuple(ids.shape)))
        out.fill_(self.k2[0] / 2)

    def decode_tiles_into(self, ids, out):
        self.calls.append(("tiles", ids.numel()))
        out.zero_()


@pytest.fixture
def urtq_ext(monkeypatch):
    plans = []

    def make_plan(*args, **kwargs):
        plan = _FakeUrtq1LinearPlan(*args, **kwargs)
        plans.append(plan)
        return plan

    fake = SimpleNamespace(
        URTQ1_ABI_VERSION=1,
        urtq1_target=lambda index: "sm_121a",
        Urtq1LinearPlan=make_plan,
        plans=plans,
    )
    monkeypatch.setitem(sys.modules, "pqx_ext", fake)
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: fake)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    return fake


@pytest.fixture
def vllm_ops(runtime):
    """Register the custom ops as vLLM does, with a CPU kernel, in a library that the test owns."""
    lib = torch.library.Library("vllm", "FRAGMENT")

    def op(name, fn, mutates_args, fake_impl):
        lib.define(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
        lib.impl(name, fn, "CPU")
        lib._register_fake(name, fake_impl)

    runtime.module("vllm.utils.torch_utils", direct_register_custom_op=op)
    ops.register_custom_ops()
    yield torch.ops.vllm
    torch._dynamo.reset()
    lib._destroy()


def compile_apply(method, layer):
    """Return method.apply compiled by Dynamo with a dynamic batch size, and the list of graphs that it captures."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.graph)
        return gm.forward

    fn = torch.compile(lambda x, bias: method.apply(layer, x, bias), backend=backend, fullgraph=True, dynamic=False)

    def run(x, bias):
        torch._dynamo.mark_dynamic(x, 0)
        return fn(x, bias)

    return run, graphs


def called(graph):
    """Return the name of each operation that a captured graph calls."""
    return [str(getattr(node.target, "__name__", node.target)).split(".")[0] for node in graph.nodes
            if node.op in ("call_function", "call_method")]


def leaf(k=3, n=128, d=128, *, scale_dtype="fp16", **kwargs):
    k2 = int(round(2 * k))
    rot = dict(kind="none", block_size=0, sides="none", scale_dtype=scale_dtype)
    tokens = frozenset({"urtq1", "custom_rotation"} | ({"bf16_scales"} if scale_dtype == "bf16" else set()))
    plan = Urtq1LeafPlan(d, n, k2, 8 * k2, scale_dtype, tokens)
    return LeafSpec(
        "unit", "urtq1", k, d, n,
        logical_shape=kwargs.pop("logical_shape", (d, n)),
        trellis_suffix="ext.trellis", su_suffix="su", sv_suffix="sv",
        rotation=rot, plan=plan, **kwargs,
    )


def create(runtime, layer, specs, *, widths=None, d=128, dtype=torch.half, **kwargs):
    method = runtime.method(specs, prefix="unit", **kwargs)
    layer.quant_method = method
    widths = widths or [s.out_pad for s in specs]
    size = getattr(layer, "tp_size", 1)
    row = isinstance(layer, runtime.linear.RowParallelLinear)
    method.create_weights(layer, d, widths, d * size if row else d, sum(widths) * (1 if row else size), dtype)
    return method


def load(layer, spec, sid=None, implicit=False, scales=None):
    def send(name, t):
        param = getattr(layer, name)
        if implicit:
            t.shard_id = sid
            param.weight_loader(param, t)
        else:
            param.weight_loader(param, t, sid)

    shape = (spec.in_pad // 16, spec.out_pad // 16, int(16 * spec.bits_per_weight))
    send("urtq1_trellis", torch.arange(math.prod(shape), dtype=torch.int32).short().reshape(shape))
    scale_dtype = torch.bfloat16 if spec.rotation["scale_dtype"] == "bf16" else torch.half
    for name, length in (("su", spec.in_pad), ("sv", spec.out_pad)):
        if scales is not None:
            send(name, scales[0 if name == "su" else 1])
            continue
        send(name, torch.arange(length, dtype=scale_dtype))
    send("urtq1", torch.tensor(URTQ1_MARKER, dtype=torch.int32))


def no_cat(*args, **kwargs):
    pytest.fail("eager stacked projection called torch.cat")


def test_missing_wheel(monkeypatch):
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    with pytest.raises(ImportError, match="Install the pqx_ext build"):
        ops.get_ext()


def test_validate_urtq1_marker():
    good = torch.tensor(URTQ1_MARKER, dtype=torch.int32)
    ops.validate_urtq1_marker(good, "unit")
    for bad in (good.long(), good + 1, good.reshape(1), torch._neg_view(good)):
        with pytest.raises(ValueError, match=r"unit\.urtq1 invalid marker"):
            ops.validate_urtq1_marker(bad, "unit")


def test_moe_swiglu_limit(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("tensor created in moe_swiglu_limit"))
        assert ops.moe_swiglu_limit(0.0) == 0.0
        assert ops.moe_swiglu_limit(0) == 0.0
        assert ops.moe_swiglu_limit(10.0) == 10.0
    for bad in (-1.0, math.nan, math.inf, -math.inf, 1e-50, 1e39, True, False, "10.0", [10.0]):
        with pytest.raises(ValueError, match="limit="):
            ops.moe_swiglu_limit(bad)


def test_op_registration(runtime):
    ops.register_custom_ops()
    ops.register_custom_ops()
    assert set(runtime.custom) == {
        "pqx_urtq1_linear_fwd",
        "pqx_urtq1_columns_fwd",
        "pqx_urtq1_tiles_fwd",
        "pqx_urtq1_moe_fwd",
        "pqx_mx_linear_fwd",
        "pqx_mxl1_linear_fwd",
        "pqx_mxfp4_moe_fwd",
        "pqx_native_fp_linear_fwd",
        "pqx_ring_embedding",
        "pqx_ple_decode",
        "pqx_ple_ngram_ids",
        "pqx_uva_embedding",
    }

    def meta(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="meta")

    x = meta(2, 128, dtype=torch.bfloat16)
    _, fake_native = runtime.custom["pqx_native_fp_linear_fwd"]
    y_native = fake_native(x, meta(100, 128, dtype=torch.float8_e4m3fn), meta(100, 1),
                           "fp8_e4m3_channel", "hw_fp8", 8, 32)
    assert y_native.shape == (2, 100) and y_native.dtype == torch.bfloat16 and y_native.device.type == "meta"

    _, fake_ring = runtime.custom["pqx_ring_embedding"]
    y_ring = fake_ring(meta(2, 3, dtype=torch.long), meta(8, 8, 48, dtype=torch.int16),
                       meta(1, 256, dtype=torch.half), 128, 3, torch.bfloat16)
    assert y_ring.shape == (2, 3, 128) and y_ring.dtype == torch.bfloat16 and y_ring.device.type == "meta"

    _, fake_ple = runtime.custom["pqx_ple_decode"]
    y_ple = fake_ple(meta(8, 33, dtype=torch.int16), meta(16, 128, dtype=torch.half), 4, 128, torch.bfloat16)
    assert y_ple.shape == (8, 128) and y_ple.dtype == torch.bfloat16 and y_ple.device.type == "meta"

    _, fake_ple_ids = runtime.custom["pqx_ple_ngram_ids"]
    y_ple_ids = fake_ple_ids(
        meta(5, dtype=torch.int64), meta(3, dtype=torch.int64), meta(2, 2, dtype=torch.int64),
        meta(3, dtype=torch.int64), meta(16, dtype=torch.int64), meta(16, dtype=torch.int64),
        1, 8,
    )
    assert y_ple_ids.shape == (5, 16) and y_ple_ids.dtype == torch.int64 and y_ple_ids.device.type == "meta"

    _, fake_uva = runtime.custom["pqx_uva_embedding"]
    y_uva = fake_uva(meta(2, 3, dtype=torch.long), meta(1024, 128, dtype=torch.bfloat16))
    assert y_uva.shape == (2, 3, 128) and y_uva.dtype == torch.bfloat16 and y_uva.device.type == "meta"
    y_uva_i16 = fake_uva(meta(2, 16, dtype=torch.long), meta(1024, 33, dtype=torch.int16), "",
                         torch.empty((1024, 33), dtype=torch.int16, device="cpu"))
    assert y_uva_i16.shape == (2, 16, 33) and y_uva_i16.dtype == torch.int16 and y_uva_i16.device.type == "meta"


def test_capturing_uses_input_device(monkeypatch):
    dev0, dev1 = torch.device("cuda", 0), torch.device("cuda", 1)
    current = [dev0]
    capturing = {dev0: False, dev1: True}
    entered = []

    class DeviceCtx:
        def __init__(self, dev):
            self.dev = torch.device(dev)

        def __enter__(self):
            self.prev = current[0]
            current[0] = self.dev
            entered.append(self.dev)

        def __exit__(self, *exc):
            current[0] = self.prev

    monkeypatch.setattr(torch.cuda, "device", DeviceCtx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[current[0]])
    x1 = SimpleNamespace(is_cuda=True, device=dev1)
    x0 = SimpleNamespace(is_cuda=True, device=dev0)
    assert ops._capturing(x1) is True and current[0] == dev0 and entered == [dev1]
    assert ops._capturing(x0) is False and current[0] == dev0 and entered == [dev1, dev0]
    capturing[dev0], capturing[dev1] = True, False
    assert ops._capturing(x1) is False and current[0] == dev0


@pytest.mark.parametrize("qkv", [True, False])
def test_packed(runtime, urtq_ext, monkeypatch, qkv):
    layer = runtime.linear.QKVParallelLinear() if qkv else runtime.linear.MergedColumnParallelLinear()
    rates, ids = ([3, 3.5, 4], ["q", "k", "v"]) if qkv else ([2.5, 3.5], [0, 1])
    specs = [leaf(k) for k in rates]
    method = create(runtime, layer, specs)
    assert all(p.numel() == 0 and not p.requires_grad for p in layer.parameters())
    for s, sid in zip(specs, ids):
        load(layer, s, sid, implicit=qkv)
    for norm in ("trellis", "suh", "svh", "urtq1"):
        assert layer.loaded_shard_ids[norm] == set(ids)
    method.process_weights_after_loading(layer)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", no_cat)
        out = method.apply(layer, torch.ones(1, 2, 128, dtype=torch.half))
    assert out.shape == (1, 2, 128 * len(ids))
    assert out[0, 0, ::128].tolist() == rates
    assert urtq_ext.plans[-1].k2 == [int(2 * r) for r in rates]
    assert all("_pqx" not in k for k in layer.state_dict())


def test_invalid_load(runtime, urtq_ext):
    layer = runtime.linear.ReplicatedLinear()
    method = create(runtime, layer, [leaf()])
    with pytest.raises(ValueError, match="ready"):
        method.apply(layer, torch.zeros(2, 128, dtype=torch.half))
    with pytest.raises(ValueError, match="missing"):
        method.process_weights_after_loading(layer)
    with pytest.raises(ValueError, match="urtq1"):
        layer.urtq1.weight_loader(layer.urtq1, torch.tensor(0, dtype=torch.int32))
    with pytest.raises(ValueError, match="su"):
        layer.su.weight_loader(layer.su, torch.zeros(10, dtype=torch.half))
    load(layer, leaf())
    with pytest.raises(ValueError, match="duplicate"):
        load(layer, leaf())
    layer._pqx_loaded_shards.discard(("svh", 0))
    with pytest.raises(ValueError, match="missing"):
        method.process_weights_after_loading(layer)
    assert not urtq_ext.plans


def test_padding_and_unsupported_format(runtime):
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.padding_size = 1
    with pytest.raises(ValueError, match="padding_size"):
        create(runtime, layer, [leaf()])
    bad = LeafSpec("unit", "mul1", 3, 128, 128, logical_shape=(128, 128))
    with pytest.raises(ValueError, match="unsupported trellis quant_format"):
        create(runtime, runtime.linear.ReplicatedLinear(), [bad])


def check_fused(layer, method, s, ranges, width, urtq_ext):
    assert not layer._pqx_ready
    load(layer, s)
    method.process_weights_after_loading(layer)
    assert layer._pqx_ready and method.ns == (width,)
    assert not hasattr(layer, "_pqx_trellis_1")
    if hasattr(layer, "loaded_shard_ids"):
        assert layer.loaded_shard_ids == dict.fromkeys(("trellis", "urtq1", "suh", "svh"), set(layer.shard_ids))
    b = torch.arange(8 * (s.out_pad // 16) * 48, dtype=torch.int32).short().view(8, -1, 48)
    expected = torch.cat([b[:, a // 16:(a + w) // 16] for a, w in ranges], 1)
    assert torch.equal(layer._pqx_trellis_0, expected)
    assert torch.equal(layer._pqx_suh_0, torch.arange(128, dtype=torch.half))
    sv = torch.arange(s.out_pad, dtype=torch.half)
    assert torch.equal(layer._pqx_svh_0, torch.cat([sv[a:a + w] for a, w in ranges]))
    for t in (layer._pqx_trellis_0, layer._pqx_suh_0, layer._pqx_svh_0):
        assert t.is_contiguous()
    plan = urtq_ext.plans[-1]
    before = len(plan.calls)
    result = method.apply(layer, torch.ones(2, 128, dtype=torch.half))
    assert result.shape == (2, width) and (result == 3).all()
    assert plan.calls[before:] == [("full", 2, (6,), torch.half)]


def test_short_conv_in_proj(runtime, urtq_ext):
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.shard_ids = (0, 1, 2)
    s = leaf(n=384)
    method = create(runtime, layer, [s], widths=[128] * 3)
    load(layer, s)
    method.process_weights_after_loading(layer)
    assert method.ns == (384,)
    assert all(ids == {0, 1, 2} for ids in layer.loaded_shard_ids.values())
    assert method.apply(layer, torch.ones(2, 128, dtype=torch.half)).shape == (2, 384)
    # URTQ1 shards align to 16-column tiles, so non-16 widths fail closed.
    layer.tp_size = 2
    with pytest.raises(ValueError, match="urtq1_unaligned_shard"):
        create(runtime, layer, [leaf(n=144)], widths=[24] * 3)
    for rank in (0, 1):
        layer = runtime.linear.MergedColumnParallelLinear()
        layer.tp_size, layer.tp_rank, layer.shard_ids = 2, rank, (0, 1, 2)
        s = leaf(n=768)
        method = create(runtime, layer, [s], widths=[128] * 3)
        ranges = [(base + rank * 128, 128) for base in (0, 256, 512)]
        check_fused(layer, method, s, ranges, 384, urtq_ext)


def qkv_layer(runtime, size, rank, kv, h, v):
    layer = runtime.linear.QKVParallelLinear()
    layer.tp_size, layer.tp_rank = size, rank
    layer.shard_ids = ("q", "k", "v")
    layer.head_size, layer.v_head_size = h, v
    layer.num_heads, layer.total_num_heads = 128 // h, 128 // h * size
    layer.num_kv_heads, layer.total_num_kv_heads = max(1, kv // size), kv
    layer.num_kv_head_replicas = max(1, size // kv)
    widths = (128, layer.num_kv_heads * h, layer.num_kv_heads * v)
    layer.output_sizes = [w * size for w in widths]
    return layer, widths


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
def test_fused_gate_up(runtime, urtq_ext, size):
    full = size * 128
    s = leaf(n=2 * full)
    for rank in range(size):
        layer = runtime.linear.MergedColumnParallelLinear()
        layer.tp_size, layer.tp_rank = size, rank
        layer.shard_ids, layer.output_sizes = (0, 1), [full, full]
        method = create(runtime, layer, [s], widths=[128, 128], partition_modes=("column",))
        check_fused(layer, method, s, [(rank * 128, 128), (full + rank * 128, 128)], 256, urtq_ext)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("h,v", [(128, 128), (64, 64), (64, 16)])
def test_fused_replicated_kv(runtime, urtq_ext, size, h, v):
    q = size * 128
    tail = h + v
    s = leaf(n=q + tail)
    for rank in range(size):
        layer, widths = qkv_layer(runtime, size, rank, 1, h, v)
        method = create(runtime, layer, [s], widths=widths)
        check_fused(layer, method, s, [(rank * 128, 128), (q, tail)], sum(widths), urtq_ext)
        assert len(method.slices[0][1]) == (1 if rank == size - 1 else 2)


@pytest.mark.parametrize("size,kv", [(2, 2), (3, 6), (4, 2), (8, 2)])
def test_fused_partitioned_kv(runtime, urtq_ext, size, kv):
    h = 64 if kv > size else 128
    q, k = 128 * size, h * kv
    s = leaf(n=q + 2 * k)
    for rank in range(size):
        layer, widths = qkv_layer(runtime, size, rank, kv, h, h)
        method = create(runtime, layer, [s], widths=widths, partition_modes=("column", "kv", "kv"))
        off = rank * kv // size * h
        ranges = [(128 * rank, 128), (q + off, widths[1]), (q + k + off, widths[2])]
        check_fused(layer, method, s, ranges, sum(widths), urtq_ext)


@pytest.mark.parametrize("qkv", [False, True])
def test_fused_config(runtime, urtq_ext, tmp_path, qkv):
    from _checkpoint import configured, dense, write
    from vllm_pqx.stacked_linear import StackedLinearSpec

    prefix = "block." + ("qkv_proj" if qkv else "gate_up_proj")
    if qkv:
        layer, widths = qkv_layer(runtime, 2, 0, 1, 64, 64)
    else:
        layer, widths = runtime.linear.MergedColumnParallelLinear(), (128, 128)
        layer.tp_size, layer.shard_ids = 2, (0, 1)
    n = 384 if qkv else 512
    data = dense(prefix, n=n)
    cfg = configured(runtime, write(tmp_path, data))
    method = cfg.get_quant_method(layer, prefix)
    s, = method.leaf_specs
    assert s.name == prefix
    method.create_weights(layer, 128, widths, 128, sum(widths) * 2, torch.half)
    check_fused(layer, method, s, [(0, 128), (256, 128)], 256, urtq_ext)
    part = "k_proj" if qkv else "up_proj"
    data.update(dense("block." + part))
    cfg = configured(runtime, write(tmp_path, data))
    with pytest.raises(ValueError, match="ambiguous fused and split " + ("QKV" if qkv else "merged")):
        cfg.get_quant_method(layer, prefix)
    layer.pqx_stacked_spec = StackedLinearSpec((part,), ("replicated",))
    with pytest.raises(ValueError, match="ambiguous fused and split"):
        cfg.get_quant_method(layer, prefix)
    del layer.pqx_stacked_spec
    from vllm_pqx.spec_ext import NativeLeafPlan
    cfg.checkpoint.leaves = {
        prefix: LeafSpec(prefix, "fp8_e4m3",
                         plan=NativeLeafPlan(128, n, "weight", "weight_scale", False, frozenset({"native_fp8_fp4"})))
    }
    fused_native = cfg.get_quant_method(layer, prefix)
    assert len(fused_native.leaf_specs) == 1 and fused_native.leaf_specs[0].quant_format == "fp8_e4m3"


def test_separate_replicated_kv(runtime, urtq_ext):
    for rank in (0, 1):
        layer, widths = qkv_layer(runtime, 2, rank, 1, 64, 64)
        specs = [leaf(n=256), leaf(n=64), leaf(n=64)]
        method = create(runtime, layer, specs, widths=widths, partition_modes=("column", "kv", "kv"))
        for s, sid in zip(specs, layer.shard_ids):
            load(layer, s, sid)
        method.process_weights_after_loading(layer)
        assert method.slices[1:] == [(1, ((0, 64),))] * 2
        for i in (1, 2):
            assert torch.equal(getattr(layer, f"_pqx_svh_{i}"), torch.arange(64, dtype=torch.half))
        assert method.apply(layer, torch.ones(1, 128, dtype=torch.half)).shape == (1, 256)


@pytest.mark.parametrize("field", ["num_heads", "num_kv_heads", "total_num_heads", "total_num_kv_heads",
                                   "head_size", "v_head_size", "num_kv_head_replicas"])
def test_qkv_mismatch(runtime, field):
    layer, widths = qkv_layer(runtime, 4, 0, 1, 64, 16)
    setattr(layer, field, 2 if field == "num_kv_head_replicas" else getattr(layer, field) + 1)
    with pytest.raises(ValueError, match="QKV"):
        create(runtime, layer, [leaf(n=592)], widths=widths)


def test_partial_qkv_head_attrs(runtime):
    layer = runtime.linear.QKVParallelLinear()
    layer.tp_size, layer.tp_rank, layer.num_kv_head_replicas = 2, 0, 2
    layer.head_size = 64
    with pytest.raises(ValueError, match="incomplete QKV head attributes"):
        create(runtime, layer, [leaf(n=384)], widths=[128, 64, 64])


@pytest.mark.parametrize("size,rank", [(True, 0), (2, False), (0, 0), (-1, 0), (2, -1), (2, 2), (2.0, 0)])
def test_invalid_tp(runtime, size, rank):
    layer = runtime.linear.ColumnParallelLinear()
    layer.tp_size, layer.tp_rank = size, rank
    with pytest.raises(ValueError, match="tp_rank=.*tp_size="):
        create(runtime, layer, [leaf()])


@pytest.mark.parametrize("widths,modes,sizes,error", [
    ([True, 128], None, None, "partition width"), ([128, 0], None, None, "partition width"),
    ([128, 128], ("row", "column"), None, "row"), ([128, 128], ("kv",), None, "component count"),
    ([128, 128], None, [384, 128], "output_sizes"), ([128, 128], None, [512], "output_sizes"),
    ([128, 128], ("replicated",), [128, 64], "output_sizes"), ([128, 256], None, None, "shape"),
])
def test_bad_fused_outputs(runtime, widths, modes, sizes, error):
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.tp_size, layer.output_sizes = 2, sizes
    with pytest.raises(ValueError, match=error):
        create(runtime, layer, [leaf(n=512)], widths=widths, partition_modes=modes)


def test_fused_replicated(runtime, urtq_ext):
    for layer, modes in ((runtime.linear.ReplicatedLinear(), None),
                         (runtime.linear.MergedColumnParallelLinear(), ("replicated",))):
        layer.tp_size, layer.tp_rank = 3, 2
        layer.output_sizes, layer.shard_ids = [64, 192], (0, 1)
        s = leaf()
        method = create(runtime, layer, [s], widths=[64, 64], partition_modes=modes)
        check_fused(layer, method, s, [(0, 128)], 128, urtq_ext)


def test_quantized_head_tie_weights(runtime):
    head, embed = runtime.head(), torch.nn.Embedding(128, 128)
    cfg = runtime.config.from_config(dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0"))
    method = create(runtime, head, [leaf()], is_lm_head=True, config=cfg)
    assert method.tie_weights(head, embed) is head and not hasattr(head, "weight")
    cfg._tied = True
    with pytest.raises(ValueError, match="cannot tie quantized lm_head"):
        method.tie_weights(head, embed)


def test_tp_alignment(runtime):
    layer = runtime.head()
    layer.tp_rank, layer.tp_size = 1, 2
    layer.padding_size = 64
    layer.org_vocab_size = layer.num_embeddings = layer.num_embeddings_padded = 248320
    layer.shard_indices = SimpleNamespace(org_vocab_start_index=124160, org_vocab_end_index=248320)
    create(runtime, layer, [leaf(n=248320)], widths=[124160], is_lm_head=True)
    # Misaligned 16-tile vocabulary shard fails closed.
    layer.org_vocab_size = layer.num_embeddings = layer.num_embeddings_padded = 151936
    layer.shard_indices = SimpleNamespace(org_vocab_start_index=75960, org_vocab_end_index=151936)
    with pytest.raises(ValueError, match="unaligned URTQ1 vocabulary shard"):
        create(runtime, layer, [leaf(n=151936)], widths=[75976], is_lm_head=True)


def test_aux_rank(runtime, urtq_ext):
    layer = runtime.aux()
    layer.tp_size, layer.tp_rank = 4, 3
    specs = [leaf(n=n) for n in (512, 256, 256, 640)]
    method = create(runtime, layer, specs, widths=[128, 128, 128, 640], partition_modes=("column", "kv", "kv", "replicated"))
    for i, s in enumerate(specs):
        load(layer, s, i)
    method.process_weights_after_loading(layer)
    assert [getattr(layer, f"_pqx_svh_{i}")[0].item() for i in range(4)] == [384, 128, 128, 0]
    assert layer._pqx_svh_3.numel() == 640
    assert layer._pqx_trellis_1.shape == (8, 8, 48)
    assert layer._pqx_trellis_1[0, 0, 0].item() == 384
    assert method.apply(layer, torch.zeros(1, 128, dtype=torch.half)).shape == (1, 1024)


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_row_rank(runtime, urtq_ext, size):
    spec = leaf(d=128 * size)
    whole = torch.arange(3072 * size, dtype=torch.int32).short().view(size, 8, 8, 48)
    for rank in range(size):
        layer = runtime.linear.RowParallelLinear()
        layer.tp_size, layer.tp_rank = size, rank
        method = create(runtime, layer, [spec])
        load(layer, spec)
        method.process_weights_after_loading(layer)
        assert torch.equal(layer._pqx_trellis_0, whole[rank])
        assert torch.equal(layer._pqx_suh_0, torch.arange(128, dtype=torch.half) + 128 * rank)
        assert torch.equal(layer._pqx_svh_0, torch.arange(128, dtype=torch.half))
        with pytest.raises(ValueError, match="urtq1_unaligned_shard"):
            create(runtime, layer, [leaf(d=24 * size)], d=24)


def test_grouped_columns(runtime, tmp_path, urtq_ext):
    from _checkpoint import configured, dense, write
    from vllm_pqx.stacked_linear import StackedLinearSpec

    names, groups = ("part_abc", "part_d"), ((0, 1, 2), (3,))
    widths = (512, 512, 1024, 1024)
    data = {}
    for name, n, k in zip(names, (2048, 1024), (2, 3)):
        data.update(dense("block." + name, k, n=n))
    write(tmp_path, data)

    class StackingMapper(runtime.mapper):
        def apply_dict(self, items):
            return {key.replace(old, new): value for key, value in items.items()
                    for old, (new, _) in self.orig_to_new_stacked.items() if old in key}

    for size in (1, 2, 4):
        for rank in range(size):
            cfg = configured(runtime, tmp_path)
            cfg.packed_modules_mapping["fused_abcd"] = names
            layer = runtime.linear.MergedColumnParallelLinear()
            layer.tp_rank, layer.tp_size, layer.output_sizes = rank, size, widths
            if rank == 0:
                layer.pqx_stacked_spec = StackedLinearSpec(names, ("column",) * 4, shard_groups=groups)
            mapper = StackingMapper()
            dot = "." if rank else ""
            mapper.orig_to_new_stacked = {f"{dot}{name}{dot}": (f"{dot}fused_abcd{dot}", sid)
                                          for name, sid in zip(names, (groups[0], 3))}
            cfg.apply_vllm_mapper(mapper)
            method = cfg.get_quant_method(layer, "block.fused_abcd")
            assert "block.fused_abcd" in cfg._claimed_modules
            method.create_weights(layer, 128, [n // size for n in widths], 128, sum(widths), torch.half)
            assert method.shard_groups == groups and method.ns == (2048 // size, 1024 // size)
            if (size, rank) == (4, 1):
                assert method.slices[0][1] == ((128, 256), (640, 768), (1280, 1536))
            for sid in (0, 1, True, (0, 1), (0, True, 2), (2, 1, 0)):
                with pytest.raises(ValueError, match="unexpected"):
                    load(layer, method.leaf_specs[0], sid)
            for i, s in enumerate(method.leaf_specs):
                key = s.name + ".ext.trellis"
                assert mapper.apply_dict({key: 1}) == {"block.fused_abcd.ext.trellis": 1}
                _, sid = mapper.orig_to_new_stacked[f"{dot}{names[i]}{dot}"]
                load(layer, s, sid, implicit=True)
                with pytest.raises(ValueError, match="duplicate"):
                    load(layer, s, sid)
                parts = [(0, 512), (512, 512), (1024, 1024)] if i == 0 else [(0, 1024)]
                spans = [(a + rank * (n // size), a + (rank + 1) * (n // size)) for a, n in parts]
                words = int(s.bits_per_weight * 16)
                b = torch.arange(s.out_pad * words // 2, dtype=torch.int32).short().view(8, -1, words)
                v = torch.arange(s.out_pad, dtype=torch.half)
                want = torch.cat([b[:, a // 16:z // 16] for a, z in spans], 1)
                assert torch.equal(getattr(layer, f"_pqx_trellis_{i}"), want)
                assert torch.equal(getattr(layer, f"_pqx_svh_{i}"), torch.cat([v[a:z] for a, z in spans]))
                assert torch.equal(getattr(layer, f"_pqx_suh_{i}"), torch.arange(128, dtype=torch.half))
            assert layer.loaded_shard_ids == dict.fromkeys(("trellis", "suh", "svh", "urtq1"), set(range(4)))
            method.process_weights_after_loading(layer)
            cfg.verify_complete_consumption(layer, require_writes=True)
            assert cfg.written_keys["block.part_abc.ext.trellis"] == ("block.fused_abcd.urtq1_trellis", groups[0])
            y = method.apply(layer, torch.ones(2, 128, dtype=torch.half))
            assert torch.equal(y, torch.cat([torch.full((2, n), i + 2, dtype=torch.half)
                                             for i, n in enumerate(method.ns)], 1))


def test_invalid_column_groups(runtime):
    layer = runtime.linear.MergedColumnParallelLinear()
    widths = (128, 128, 256, 256)
    specs = [leaf(n=512), leaf(n=256)]
    groups = ((0, 1, 2), (3,))
    for options in (dict(partition_modes=("column",) * 2), dict(shard_groups=((0, 1), (2, 3))),
                    dict(partition_modes=("row",) * 4), dict(shard_groups=((0,), (2, 3)))):
        with pytest.raises(ValueError):
            create(runtime, layer, specs, widths=widths, **options)
    method = create(runtime, layer, specs, widths=widths, shard_id_map={"last": 1})
    assert method.ns == (512, 256)
    load(layer, specs[1], "last")
    with pytest.raises(ValueError, match="duplicate"):
        load(layer, specs[1], 3)
    for sizes in ((128, 128, 256), (128, 128, 256, 128), (128, 256, 128, 256)):
        layer.output_sizes = sizes
        with pytest.raises(ValueError, match="output_sizes"):
            create(runtime, layer, specs, widths=widths, shard_groups=groups)
    layer.tp_size, layer.output_sizes = 4, (96, 96, 128, 128)
    with pytest.raises(ValueError, match="urtq1_unaligned_shard"):
        create(runtime, layer, [leaf(n=320), leaf(n=128)], widths=(24, 24, 32, 32))


def test_linear_enforces_params_dtype_and_device(runtime, urtq_ext):
    with pytest.raises(ValueError, match="params_dtype"):
        create(runtime, runtime.linear.ReplicatedLinear(), [leaf()], dtype=torch.float32)
    for configured_dtype, wrong_dtype in ((torch.half, torch.bfloat16), (torch.bfloat16, torch.half)):
        layer = runtime.linear.ReplicatedLinear()
        s = leaf(3)
        method = create(runtime, layer, [s], dtype=configured_dtype)
        load(layer, s)
        method.process_weights_after_loading(layer)
        with pytest.raises(ValueError, match="input width"):
            method.apply(layer, torch.ones(4, 128, dtype=wrong_dtype))
        with pytest.raises(ValueError, match="device|cpu"):
            method.apply(layer, torch.empty(4, 128, dtype=configured_dtype, device="meta"))


def test_rank_ledger_counts_split_bias_and_unpadded_embedding_rows(runtime, tmp_path):
    from _checkpoint import configured, dense, write
    from vllm_pqx.ledger import reconcile

    data = {"embed_tokens.trellis": ("I16", [3, 33], bytes(198)), "embed_tokens.signs": ("F16", [1, 256], bytes(512))}
    for name in ("gate_proj", "up_proj"):
        data.update(dense(name) | {name + ".bias": ("F16", [128], bytes(256))})
    cfg = configured(runtime, write(tmp_path, data))
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.has_bias = True
    layer.bias = torch.nn.Parameter(torch.zeros(256, dtype=torch.half), requires_grad=False)
    layer.bias.weight_loader = lambda p, t, i: p.view(2, 128)[i].copy_(t)
    method = cfg.get_quant_method(layer, "gate_up_proj")
    method.create_weights(layer, 128, [128, 128], 128, 256, torch.half)
    for i, spec in enumerate(method.leaf_specs):
        load(layer, spec, i)
        layer.bias.weight_loader(layer.bias, torch.full((128,), i + 1, dtype=torch.half), i)

    embed = runtime.embedding()
    embed.num_embeddings_per_partition = 4
    cfg.get_quant_method(embed, "embed_tokens").create_weights(embed, 128, [4], 128, 3, torch.half)
    embed.trellis.weight_loader(embed.trellis, torch.ones(3, 33, dtype=torch.int16))
    embed.signs.weight_loader(embed.signs, torch.ones(1, 256, dtype=torch.half))
    assert embed.trellis[:3].eq(1).all() and embed.trellis[3].eq(0).all()
    ledger = cfg.rank_ledger()
    assert ledger["gate_proj.bias"] == ledger["up_proj.bias"] == ("held", 128, 128)
    assert ledger["embed_tokens.trellis"] == ("held", 99, 99)
    assert ledger["embed_tokens.signs"] == ("held", 256, 256)
    assert reconcile([((0, 0, 0), ledger)]) == {(0, 0, 0): 2 * (3072 + 256 + 128) + 99 + 256}


def test_bias_and_empty_batch(runtime, urtq_ext):
    layer = runtime.linear.ReplicatedLinear()
    s = leaf(3, n=128)
    method = create(runtime, layer, [s], dtype=torch.bfloat16)
    load(layer, s)
    method.process_weights_after_loading(layer)
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    bias = torch.ones(128, dtype=torch.bfloat16)
    y = method.apply(layer, x, bias)
    assert y.dtype == torch.bfloat16 and y.shape == (2, 128) and (y == 4).all()
    assert urtq_ext.plans[-1].fused_biases[-1] is True
    # Mismatched bias dtype falls back to unfused tail add rather than fusing.
    y_fp32_bias = method.apply(layer, x, bias.float())
    assert y_fp32_bias.dtype == torch.float32 and (y_fp32_bias == 4).all()
    assert urtq_ext.plans[-1].fused_biases[-1] is False
    # Empty batch returns exact shape and dtype.
    assert method.apply(layer, x[:0], bias).shape == (0, 128)


def test_urtq1_plan_registry_gc_reentrancy_no_deadlock():
    import gc
    from vllm_pqx.ops import _Urtq1PlanRegistry

    class _Handle:
        pass

    reg = _Urtq1PlanRegistry()
    live = _Handle()
    reg.register("live-key", live)

    # Create reference cycles holding registered handles so cyclic GC fires _cleanup callbacks.
    for i in range(64):
        h = _Handle()
        h.self_ref = h
        reg.register(f"dead-{i}", h)
        del h

    # Simulate GC firing on the same thread while _lock is already held (the exact re-entrancy path).
    with reg._lock:
        gc.collect()
        assert reg.get("live-key") is live
        assert len(reg) == 1
    assert "live-key" in reg
    assert "dead-0" not in reg


def test_pqx_ple_ngram_ids_fake_empty_and_validation(monkeypatch):
    from vllm_pqx import ops

    mults = torch.tensor([3, 5, 7], dtype=torch.int64)
    vocabs = torch.tensor([11, 13, 17, 19], dtype=torch.int64)
    offsets = torch.tensor([0, 11, 24, 41], dtype=torch.int64)
    qsl = torch.tensor([0, 2, 5], dtype=torch.int64)
    ctx = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)

    fake_1d = ops._ple_ngram_ids_fake(torch.tensor([1, 2, 3, 4, 5]), qsl, ctx, mults, vocabs, offsets, 0, 2)
    assert fake_1d.shape == (5, 4) and fake_1d.dtype == torch.int64
    fake_2d = ops._ple_ngram_ids_fake(torch.zeros((2, 3), dtype=torch.int32), qsl, ctx, mults, vocabs, offsets, 0, 2)
    assert fake_2d.shape == (6, 4) and fake_2d.dtype == torch.int64

    calls = []

    def _kernel_returning_tensor(**kw):
        calls.append(kw)
        kw["output"].fill_(7)
        return kw["output"]

    def _kernel_returning_none(**kw):
        calls.append(kw)
        kw["output"].fill_(9)
        return None

    monkeypatch.setattr(ops, "_VLLM_PLE_NGRAM_IDS", _kernel_returning_tensor)
    empty_out = ops.pqx_ple_ngram_ids(
        torch.empty((0,), dtype=torch.int64), torch.tensor([0], dtype=torch.int64),
        torch.empty((0, 2), dtype=torch.int64), mults, vocabs, offsets, 0, 2,
    )
    assert empty_out.shape == (0, 4) and empty_out.dtype == torch.int64 and calls == []

    res_t = ops.pqx_ple_ngram_ids(torch.tensor([1, 2, 3, 4, 5]), qsl, ctx, mults, vocabs, offsets, 0, 2)
    assert res_t.shape == (5, 4) and res_t.dtype == torch.int64 and (res_t == 7).all()
    assert len(calls) == 1 and calls[-1]["ngram_heads_offsets"] is offsets

    monkeypatch.setattr(ops, "_VLLM_PLE_NGRAM_IDS", _kernel_returning_none)
    buf = torch.empty((5, 4), dtype=torch.int64)
    res_n = ops._run_ple_ngram_ids(
        torch.tensor([1, 2, 3, 4, 5]), qsl, ctx, mults, vocabs, offsets, 0, 2, output=buf,
    )
    assert res_n is buf and (buf == 9).all()

    with pytest.raises(ValueError, match="head count mismatch"):
        ops.pqx_ple_ngram_ids(torch.tensor([1, 2]), qsl, torch.zeros((2, 1), dtype=torch.int64),
                              mults, vocabs, offsets, 0, 2)
    with pytest.raises(ValueError, match="head count mismatch"):
        ops.pqx_ple_ngram_ids(torch.tensor([1, 2]), qsl, ctx, mults, vocabs, offsets, 0, 0)
    with pytest.raises(ValueError, match="invalid output buffer"):
        ops._run_ple_ngram_ids(
            torch.tensor([1, 2, 3, 4, 5]), qsl, ctx, mults, vocabs, offsets, 0, 2,
            output=torch.empty((5, 3), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="invalid output buffer"):
        ops._run_ple_ngram_ids(
            torch.tensor([1, 2, 3, 4, 5]), qsl, ctx, mults, vocabs, offsets, 0, 2,
            output=torch.empty((5, 4), dtype=torch.int32),
        )
