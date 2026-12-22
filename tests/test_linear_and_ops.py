import gc
import itertools
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_pqx import ops
from vllm_pqx.spec import LeafSpec


@pytest.fixture
def ext(monkeypatch):
    calls = []

    def gemm(x, b, c, su, scratch, sv, force, mcg, mul1, sms):
        assert (force, mcg, mul1, sms) == (-1, False, True, 0)
        assert scratch.is_contiguous() and scratch.shape == x.shape
        assert su is not None and sv is not None
        assert c.is_contiguous() and c.shape == (x.shape[0], sv.numel())
        calls.append(("gemm", b.shape[2] / 16, x.shape[0], c.dtype))
        c.fill_(b.shape[2] / 16)

    def reconstruct(w, b, su, sv, k, mcg, mul1, offset):
        assert not mcg and mul1 and su.numel() == w.shape[0]
        assert w.is_contiguous() and sv.numel() >= w.shape[1]
        calls.append(("fp16", k, offset, w.shape[1]))
        w.fill_(k)

    def hgemm(x, w, y):
        assert y.stride(-1) == 1 and y.stride(0) >= y.shape[1] and w.shape == (x.shape[1], y.shape[1])
        y.fill_(w[0, 0].item())

    def quant(x, xq, scales, su, gain):
        assert xq.dtype == torch.int8 and scales.dtype == torch.float32 and gain == 1.0
        assert su.shape == (x.shape[1],) and scales.shape == (x.shape[0],)
        xq.fill_(1)
        scales.fill_(1)

    def int8(w, b, k, mcg, mul1, offset):
        assert w.is_contiguous() and w.dtype == torch.int8 and not mcg and mul1
        calls.append(("int8", k, offset, w.shape[0]))
        return k

    def igemm(xq, wq, y, row_scales, sv, w_scale):
        assert y.stride(-1) == 1 and y.stride(0) >= y.shape[1] and wq.shape == (sv.numel(), xq.shape[1])
        assert row_scales.shape == (xq.shape[0],)
        y.fill_(w_scale)

    fake = SimpleNamespace(exl3_gemm=gemm, reconstruct_had_slice=reconstruct, hgemm_recon=hgemm,
                           had_r_128_quant_int8=quant, reconstruct_int8_slice=int8,
                           igemm_had_dequant=igemm, HAS_INT8_PREFILL=True, calls=calls)
    monkeypatch.setitem(sys.modules, "pqx_ext", fake)
    return fake


@pytest.mark.parametrize("mode", [None, "1", "2"])
def test_gemv(ext, mode, monkeypatch):
    from vllm_pqx import _runtime
    _runtime.reset_warnings()
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    monkeypatch.setitem(sys.modules, "exllamav3_ext", ext)
    monkeypatch.setenv("EXL3_INT8_GEMV", mode or "")
    if mode is None:
        monkeypatch.delenv("EXL3_INT8_GEMV")
    with pytest.warns(DeprecationWarning, match="exllamav3_ext"):
        assert ops.get_ext() is ext
    assert os.environ["EXL3_INT8_GEMV"] == (mode or "0")


def test_missing_wheel(monkeypatch):
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    monkeypatch.setitem(sys.modules, "exllamav3_ext", None)
    with pytest.raises(ImportError, match="Install the pqx_ext build"):
        ops.get_ext()


@pytest.mark.parametrize("value,scale", [(0, 1), (0.5, 1), (32768, 1), (2**121, 1),
                                         (torch.finfo(torch.bfloat16).max, 65504)])
def test_scale(value, scale):
    x = torch.full((2, 256), float(value), dtype=torch.bfloat16)
    x[1, :] = 0
    su = torch.full((256,), float(scale))
    y, s = ops.bf16_safe_rescale(x, su, su.amax())
    first, second = s
    assert y.dtype == torch.float16 and y.is_contiguous()
    assert first.dtype == second.dtype == torch.float32
    assert torch.isfinite(y).all() and torch.isfinite(first).all() and torch.isfinite(second).all()
    assert first[1].item() == second[1].item() == 1
    assert torch.equal(y[1], x[1].half())
    if value < 1:
        assert torch.equal(y, x.half()) and first[0].item() == second[0].item() == 1
    else:
        assert 0 < y[0, 0].item() * scale * math.sqrt(128) < 65504
    limit = torch.finfo(torch.bfloat16).max
    ref = (y.double() * (first.double() * second.double())).clamp(-limit, limit).bfloat16()
    restored = ops.bf16_unscale(y.float(), s)
    assert torch.equal(restored, x) and torch.equal(restored, ref)
    assert torch.equal(ops.bf16_unscale(torch.zeros_like(y, dtype=torch.float32), s),
                       torch.zeros_like(x))
    overflow = ops.bf16_unscale(y.float() * 2, s)
    assert torch.isfinite(overflow).all()


def test_clamp(runtime, monkeypatch):
    x = torch.tensor([[65536, -65536]], dtype=torch.bfloat16)
    y, s = ops.bf16_safe_rescale(x, None, None, "clamp")
    assert y.tolist() == [[65504, -65504]] and s is None
    assert torch.isinf(ops.bf16_safe_rescale(x, None, None, "off")[0]).all()
    with pytest.raises(ValueError, match="rescale"):
        ops.bf16_safe_rescale(x, None, None, "always")
    from vllm_pqx import _runtime
    _runtime.reset_warnings()
    monkeypatch.setenv("EXL3_BF16_INPUT_RESCALE", "clamp")
    with pytest.warns(DeprecationWarning, match="EXL3_BF16_INPUT_RESCALE"):
        assert runtime.method([leaf()]).rescale_mode == "clamp"
    monkeypatch.setenv("PQX_BF16_INPUT_RESCALE", "bogus")
    with pytest.raises(ValueError, match="rescale"):
        runtime.method([leaf()])


def inputs(m, n=128):
    return (torch.zeros(m, 128, dtype=torch.half), torch.zeros(8, n // 16, 48, dtype=torch.int16),
            torch.ones(128, dtype=torch.half), torch.ones(n, dtype=torch.half))


def test_empty_and_cropped(ext):
    for m in (0, 3):
        y = ops.pqx_gemm_fwd(*inputs(m), True, 111)
        assert y.shape == (m, 111) and y.dtype == torch.float32
    assert len(ext.calls) == 1


@pytest.mark.parametrize("i", [0, 1, 2, 3])
def test_invalid_operands(ext, i):
    args = list(inputs(2))
    args[i] = None if i >= 2 else args[i].float()
    with pytest.raises(ValueError):
        ops.pqx_gemm_fwd(*args, False, 128)
    assert ext.calls == []


@pytest.mark.parametrize("mode,widths", [("fp16", [32768, 128]), ("int8", [16512, 16384])])
def test_sliced_prefill(ext, mode, widths):
    n = sum(widths)
    y = getattr(ops, f"pqx_{mode}_prefill")(*inputs(2, n), 3.0, True, n - 1)
    assert ext.calls == [(mode, 3.0, 0, widths[0]), (mode, 3.0, widths[0], widths[1])]
    assert y.shape == (2, n - 1) and y.dtype == torch.float32 and (y == 3).all()


def leaf(k=3, n=128, d=128, **kwargs):
    return LeafSpec("unit", "exl3", k, d, n, has_mul1=True, **kwargs)


def create(runtime, layer, specs, *, widths=None, d=128, dtype=torch.half, **kwargs):
    method = runtime.method(specs, prefix="unit", **kwargs)
    layer.quant_method = method
    widths = widths or [s.out_pad for s in specs]
    size = getattr(layer, "tp_size", 1)
    row = isinstance(layer, runtime.linear.RowParallelLinear)
    method.create_weights(layer, d, widths, d * size if row else d, sum(widths) * (1 if row else size), dtype)
    return method


def load(layer, spec, sid=None, implicit=False, varying_signs=False, scales=None):
    def send(name, t):
        param = getattr(layer, name)
        if implicit:
            t.shard_id = sid
            param.weight_loader(param, t)
        else:
            param.weight_loader(param, t, sid)

    shape = (spec.in_pad // 16, spec.out_pad // 16, int(16 * spec.bits_per_weight))
    send("trellis", torch.arange(math.prod(shape), dtype=torch.int32).short().reshape(shape))
    for name, length in ((spec.su_suffix, spec.in_pad), (spec.sv_suffix, spec.out_pad)):
        if scales is not None:
            send(name, scales[0 if name == "suh" else 1])
            continue
        scale = (torch.arange(length, dtype=torch.half) if name.endswith("h")
                 else torch.full((length // 16,), -32767, dtype=torch.short))
        if varying_signs:
            scale = torch.arange(length // 16, dtype=torch.short)
        send(name, scale)
    send("mul1", torch.tensor(-2082680531, dtype=torch.int32))


def no_cat(*args, **kwargs):
    pytest.fail("eager stacked projection called torch.cat")


@pytest.mark.parametrize("qkv", [True, False])
def test_packed(runtime, ext, monkeypatch, qkv):
    layer = runtime.linear.QKVParallelLinear() if qkv else runtime.linear.MergedColumnParallelLinear()
    rates, ids = ([3, 3.5, 4], ["q", "k", "v"]) if qkv else ([2.5, 3.5], [0, 1])
    specs = [leaf(k) for k in rates]
    method = create(runtime, layer, specs)
    assert all(p.numel() == 0 and not p.requires_grad for p in layer.parameters())
    for s, sid in zip(specs, ids):
        load(layer, s, sid, implicit=qkv)
    for suffix in ("trellis", "suh", "svh", "mul1"):
        assert layer.loaded_shard_ids[suffix] == set(ids)
    method.process_weights_after_loading(layer)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", no_cat)
        out = method.apply(layer, torch.ones(1, 2, 128, dtype=torch.half))
    assert out.shape == (1, 2, 128 * len(ids))
    assert out[0, 0, ::128].tolist() == rates
    assert [entry[1] for entry in ext.calls] == rates
    assert all("_pqx" not in k for k in layer.state_dict())


def test_signs_and_mixed_suffixes(runtime, ext):
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(su_suffix="su", sv_suffix="sv"), leaf()]
    method = create(runtime, layer, specs)
    for i, s in enumerate(specs):
        load(layer, s, i)
    method.process_weights_after_loading(layer)
    signs = [-1] + [1] * 14 + [-1]
    assert layer._pqx_suh_0.tolist() == layer._pqx_svh_0.tolist() == signs * 8
    assert layer.loaded_shard_ids["suh"] == {0, 1} and layer.loaded_shard_ids["svh"] == {0, 1}
    assert layer._pqx_suh_abs[0] == 1 and layer._pqx_suh_max == 127


def test_invalid_load(runtime, ext):
    layer = runtime.linear.ReplicatedLinear()
    method = create(runtime, layer, [leaf()])
    with pytest.raises(ValueError, match="ready"):
        method.apply(layer, torch.zeros(2, 128))
    with pytest.raises(ValueError, match="missing"):
        method.process_weights_after_loading(layer)
    with pytest.raises(ValueError, match="mul1"):
        layer.mul1.weight_loader(layer.mul1, torch.tensor(0, dtype=torch.int32))
    with pytest.raises(ValueError, match="suh"):
        layer.suh.weight_loader(layer.suh, torch.zeros(10, dtype=torch.half))
    load(layer, leaf())
    with pytest.raises(ValueError, match="duplicate"):
        load(layer, leaf())
    layer._pqx_svh_0 = None
    with pytest.raises(ValueError, match="svh"):
        method.process_weights_after_loading(layer)
    assert not ext.calls


def test_padding_and_rotation(runtime):
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.padding_size = 1
    with pytest.raises(ValueError, match="padding_size"):
        create(runtime, layer, [leaf()])
    with pytest.raises(ValueError, match="rotation"):
        create(runtime, runtime.linear.ReplicatedLinear(), [leaf(rotation={"sides": "none"})])


def test_short_conv_in_proj(runtime, ext):
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.shard_ids = (0, 1, 2)
    s = leaf(n=384)
    method = create(runtime, layer, [s], widths=[128] * 3)
    load(layer, s)
    method.process_weights_after_loading(layer)
    assert method.ns == (384,)
    assert all(ids == {0, 1, 2} for ids in layer.loaded_shard_ids.values())
    assert method.apply(layer, torch.ones(2, 128, dtype=torch.half)).shape == (2, 384)
    layer.tp_size = 2
    with pytest.raises(ValueError, match="block_size=128.*dim=1.*tp_size=2"):
        create(runtime, layer, [s], widths=[64] * 3)
    for rank in (0, 1):
        layer = runtime.linear.MergedColumnParallelLinear()
        layer.tp_size, layer.tp_rank, layer.shard_ids = 2, rank, (0, 1, 2)
        s = leaf(n=768)
        method = create(runtime, layer, [s], widths=[128] * 3)
        ranges = [(base + rank * 128, 128) for base in (0, 256, 512)]
        check_fused(layer, method, s, ranges, 384, ext)


def check_fused(layer, method, s, ranges, width, ext):
    assert not layer._pqx_ready
    legacy = s.su_suffix == "su"
    load(layer, s, varying_signs=legacy)
    method.process_weights_after_loading(layer)
    assert layer._pqx_ready and method.ns == (width,)
    assert not hasattr(layer, "_pqx_trellis_1")
    if hasattr(layer, "loaded_shard_ids"):
        assert layer.loaded_shard_ids == dict.fromkeys(("trellis", "mul1", "suh", "svh"), set(layer.shard_ids))
    b = torch.arange(8 * (s.out_pad // 16) * 48, dtype=torch.int32).short().view(8, -1, 48)
    expected = torch.cat([b[:, a // 16:(a + w) // 16] for a, w in ranges], 1)
    assert torch.equal(layer._pqx_trellis_0, expected)

    def scale(length):
        if legacy:
            return torch.tensor([1 - 2 * ((i // 16 >> (i % 16)) & 1) for i in range(length)], dtype=torch.half)
        return torch.arange(length, dtype=torch.half)

    assert torch.equal(layer._pqx_suh_0, scale(128))
    sv = scale(s.out_pad)
    assert torch.equal(layer._pqx_svh_0, torch.cat([sv[a:a + w] for a, w in ranges]))
    for t in (layer._pqx_trellis_0, layer._pqx_suh_0, layer._pqx_svh_0):
        assert t.is_contiguous() and t.data_ptr() % 16 == 0
    before = len(ext.calls)
    result = method.apply(layer, torch.ones(2, 128, dtype=torch.half))
    assert result.shape == (2, width) and (result == 3).all()
    assert ext.calls[before:] == [("gemm", 3, 2, torch.half)]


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
@pytest.mark.parametrize("legacy", [False, True])
def test_fused_gate_up(runtime, ext, size, legacy):
    full = size * 128
    s = leaf(n=2 * full, **(dict(su_suffix="su", sv_suffix="sv") if legacy else {}))
    for rank in range(size):
        layer = runtime.linear.MergedColumnParallelLinear()
        layer.tp_size, layer.tp_rank = size, rank
        layer.shard_ids, layer.output_sizes = (0, 1), [full, full]
        method = create(runtime, layer, [s], widths=[128, 128], partition_modes=("column",))
        check_fused(layer, method, s, [(rank * 128, 128), (full + rank * 128, 128)], 256, ext)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("h,v", [(128, 128), (64, 64), (64, 16)])
def test_fused_replicated_kv(runtime, ext, size, h, v):
    q = size * 128
    tail = 256 if h == 128 else 128
    s = leaf(n=q + tail, logical_shape=(128, q + h + v))
    for rank in range(size):
        layer, widths = qkv_layer(runtime, size, rank, 1, h, v)
        method = create(runtime, layer, [s], widths=widths)
        check_fused(layer, method, s, [(rank * 128, 128), (q, tail)], sum(widths), ext)
        assert len(method.slices[0][1]) == (1 if rank == size - 1 else 2)


@pytest.mark.parametrize("size,kv", [(2, 2), (3, 6), (4, 2), (8, 2)])
def test_fused_partitioned_kv(runtime, ext, size, kv):
    h = 64 if kv > size else 128
    q, k = 128 * size, h * kv
    s = leaf(n=q + 2 * k)
    for rank in range(size):
        layer, widths = qkv_layer(runtime, size, rank, kv, h, h)
        method = create(runtime, layer, [s], widths=widths, partition_modes=("column", "kv", "kv"))
        off = rank * kv // size * h
        ranges = [(128 * rank, 128), (q + off, widths[1]), (q + k + off, widths[2])]
        check_fused(layer, method, s, ranges, sum(widths), ext)


@pytest.mark.parametrize("qkv", [False, True])
def test_fused_config(runtime, ext, tmp_path, qkv):
    from _checkpoint import configured, dense, write
    from vllm_pqx.stacked_linear import StackedLinearSpec

    prefix = "block." + ("qkv_proj" if qkv else "gate_up_proj")
    if qkv:
        layer, widths = qkv_layer(runtime, 2, 0, 1, 64, 64)
    else:
        layer, widths = runtime.linear.MergedColumnParallelLinear(), (128, 128)
        layer.tp_size, layer.shard_ids = 2, (0, 1)
    n = 384 if qkv else 512
    data = dense(prefix)
    data[prefix + ".trellis"] = ("I16", [8, n // 16, 48], bytes(48 * n))
    data[prefix + ".svh"] = ("F16", [n], bytes(n * 2))
    cfg = configured(runtime, write(tmp_path, data))
    method = cfg.get_quant_method(layer, prefix)
    s, = method.leaf_specs
    assert s.name == prefix
    method.create_weights(layer, 128, widths, 128, sum(widths) * 2, torch.half)
    check_fused(layer, method, s, [(0, 128), (256, 128)], 256, ext)
    part = "k_proj" if qkv else "up_proj"
    data.update(dense("block." + part))
    cfg = configured(runtime, write(tmp_path, data))
    with pytest.raises(ValueError, match="ambiguous fused and split " + ("QKV" if qkv else "merged")):
        cfg.get_quant_method(layer, prefix)
    layer.pqx_stacked_spec = StackedLinearSpec((part,), ("replicated",))
    assert cfg.get_quant_method(layer, prefix).leaf_specs == [cfg.checkpoint.leaves["block." + part]]
    del layer.pqx_stacked_spec
    from vllm_pqx.spec_ext import NativeLeafPlan
    cfg.checkpoint.leaves = {
        prefix: LeafSpec(prefix, "fp8_e4m3",
                         plan=NativeLeafPlan(128, n, "weight", "weight_scale", False, frozenset({"native_fp8_fp4"})))
    }
    fused_native = cfg.get_quant_method(layer, prefix)
    assert len(fused_native.leaf_specs) == 1 and fused_native.leaf_specs[0].quant_format == "fp8_e4m3"


def test_separate_replicated_kv(runtime, ext):
    for rank in (0, 1):
        layer, widths = qkv_layer(runtime, 2, rank, 1, 64, 64)
        specs = [leaf(n=256), leaf(logical_shape=(128, 64)), leaf(logical_shape=(128, 64))]
        method = create(runtime, layer, specs, widths=widths, partition_modes=("column", "kv", "kv"))
        for s, sid in zip(specs, layer.shard_ids):
            load(layer, s, sid)
        method.process_weights_after_loading(layer)
        assert method.slices[1:] == [(1, ((0, 128),))] * 2
        for i in (1, 2):
            assert torch.equal(getattr(layer, f"_pqx_svh_{i}"), torch.arange(128, dtype=torch.half))
        assert method.apply(layer, torch.ones(1, 128, dtype=torch.half)).shape == (1, 256)


@pytest.mark.parametrize("field", ["num_heads", "num_kv_heads", "total_num_heads", "total_num_kv_heads",
                                   "head_size", "v_head_size", "num_kv_head_replicas"])
def test_qkv_mismatch(runtime, field):
    layer, widths = qkv_layer(runtime, 4, 0, 1, 64, 16)
    setattr(layer, field, 2 if field == "num_kv_head_replicas" else getattr(layer, field) + 1)
    with pytest.raises(ValueError, match="QKV"):
        create(runtime, layer, [leaf(n=640)], widths=widths)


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


def test_fused_replicated(runtime, ext):
    for layer, modes in ((runtime.linear.ReplicatedLinear(), None),
                         (runtime.linear.MergedColumnParallelLinear(), ("replicated",))):
        layer.tp_size, layer.tp_rank = 3, 2
        layer.output_sizes, layer.shard_ids = [64, 192], (0, 1)
        s = leaf()
        method = create(runtime, layer, [s], widths=[64, 64], partition_modes=modes)
        check_fused(layer, method, s, [(0, 128)], 128, ext)


@pytest.mark.parametrize("rank", range(4))
def test_fused_alignment_all_ranks(runtime, rank):
    for h in (32, 64):
        layer, widths = qkv_layer(runtime, 4, rank, 2, h, h)
        with pytest.raises(ValueError, match="block_size=128.*dim=1.*tp_size=4"):
            create(runtime, layer, [leaf(n=512 + 4 * h)], widths=widths)
    layer = runtime.linear.MergedColumnParallelLinear()
    layer.tp_size, layer.tp_rank = 4, rank
    with pytest.raises(ValueError, match="block_size=128.*dim=1.*tp_size=4"):
        create(runtime, layer, [leaf(n=640)], widths=[64, 128], partition_modes=("replicated", "column"))


def test_quantized_head_tie_weights(runtime):
    head, embed = runtime.head(), torch.nn.Embedding(128, 128)
    cfg = runtime.config.from_config({"quant_method": "exl3"})
    method = create(runtime, head, [leaf()], is_lm_head=True, config=cfg)
    assert method.tie_weights(head, embed) is head and not hasattr(head, "weight")
    cfg._tied = True
    with pytest.raises(ValueError, match="cannot tie quantized lm_head"):
        method.tie_weights(head, embed)


def test_tp_alignment(runtime):
    layer = runtime.head()
    layer.tp_rank, layer.tp_size = 1, 2
    layer.padding_size = 64
    layer.num_embeddings = layer.num_embeddings_padded = 248320
    create(runtime, layer, [leaf(n=248320)], widths=[124160], is_lm_head=True)
    layer.num_embeddings = layer.num_embeddings_padded = 151936
    with pytest.raises(ValueError, match="unit.*dim=1.*first=75968.*last=151936.*tp_size=2"):
        create(runtime, layer, [leaf(n=151936)], widths=[75968], is_lm_head=True)


def test_aux_rank(runtime, ext):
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
def test_row_rank(runtime, ext, size):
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
        with pytest.raises(ValueError, match=f"block_size=128.*dim=0.*tp_size={size}"):
            create(runtime, layer, [leaf(d=ops.pad_128(64 * size))], d=64)


def test_prefill_modes(runtime, ext):
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(k, compute_hint={"prefill_activation": hint})
             for k, hint in [(3, "fp16"), (6, "int8"), (2.5, "unknown"), (6, "auto")]]
    method = create(runtime, layer, specs)
    for i, s in enumerate(specs):
        load(layer, s, i)
    method.process_weights_after_loading(layer)
    method.apply(layer, torch.zeros(144, 128, dtype=torch.half))
    assert [e[0] for e in ext.calls] == ["gemm"] * 4
    method.apply(layer, torch.zeros(145, 128, dtype=torch.half))
    assert [e[0] for e in ext.calls[4:]] == ["fp16", "fp16", "int8", "fp16"]


def test_logical_shape_and_bias(runtime, ext):
    layer = runtime.linear.ReplicatedLinear()
    spec = leaf(logical_shape=(72, 78))
    method = create(runtime, layer, [spec], d=72, widths=[78], dtype=torch.bfloat16)
    load(layer, spec)
    method.process_weights_after_loading(layer)
    x = torch.zeros(2, 72, dtype=torch.bfloat16)
    y = method.apply(layer, x, torch.ones(78, dtype=x.dtype))
    assert y.dtype == x.dtype and y.shape == (2, 78) and (y == 4).all()
    assert ext.calls[-1][-1] == torch.float32
    assert method.apply(layer, x[:0]).shape == (0, 78)
    with pytest.raises(ValueError):
        method.apply(layer, x.float())


def test_warmup(runtime, ext):
    model = torch.nn.ModuleList()
    for k, n, fp32 in [(3, 128, False), (3, 128, False), (3.5, 128, False),
                       (3, 256, False), (3, 128, True)]:
        layer = runtime.linear.ReplicatedLinear()
        spec = leaf(k, n, compute_hint={"out_dtype": "fp32" if fp32 else "fp16"})
        method = create(runtime, layer, [spec])
        load(layer, spec)
        method.process_weights_after_loading(layer)
        model.append(layer)
    keys = set()
    for layer in model:
        layer.quant_method.warmup(layer, (1, 2, 3, 4, 17, 31, 32, 128, 144), keys)
    assert len(ext.calls) == len(keys) == 24
    assert {k[0] for k in keys} == {1, 2, 3, 4, 32, 128}
    assert {c[2] for c in ext.calls} == {1, 2, 3, 4, 32, 128}
    assert (1, 2, 3, 4) == ops.CAPTURE_SIZES[:4]


def test_op_registration(runtime):
    ops.register_custom_ops()
    ops.register_custom_ops()
    assert set(runtime.custom) == {"pqx_gemm_fwd", "pqx_fp16_prefill", "pqx_int8_prefill",
                                   "pqx_ring_embedding", "pqx_reconstruct_fwd", "pqx_ext_rates_fwd",
                                   "pqx_bf16_linear_fwd", "pqx_bf16_rescale_fwd", "pqx_bf16_unscale_fwd",
                                   "pqx_moe_bf16_prep_fwd", "pqx_moe_swiglu_clamp_fwd",
                                   "pqx_moe_weighted_reduce_bf16_fwd", "pqx_utq1_linear_fwd",
                                   "pqx_utq1_columns_fwd", "pqx_utq1_tiles_fwd", "pqx_utq1_moe_fwd",
                                   "pqx_native_fp_linear_fwd"}
    args = tuple(t.to("meta") for t in inputs(2))
    x = args[0].bfloat16()

    def meta(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device="meta")

    for name, (run, fake) in runtime.custom.items():
        if name.startswith("pqx_utq1_"):
            continue  # UTQ plan, fake shapes, and compilation are covered in test_utq1_runtime.
        if name.startswith("pqx_bf16"):
            assert run is getattr(ops, name)
        if name == "pqx_bf16_linear_fwd":
            for widths in ([100], [100, 128, 256, 128]):
                leaves = [args[1:2] * len(widths), args[2:3] * len(widths), args[3:4] * len(widths), widths,
                          [3.0] * len(widths), [True] * len(widths), [False] * len(widths)]
                for mode in ops.RESCALE_MODES:
                    for bias in (None, meta(sum(widths), dtype=torch.bfloat16)):
                        y = fake(x, *leaves, meta(128), meta(), meta(128), mode, bias)
                        assert y.shape == (2, sum(widths)) and y.dtype == torch.bfloat16 and y.device.type == "meta"
            continue
        if name == "pqx_bf16_rescale_fwd":
            for mode in ops.RESCALE_MODES:
                y, scale = fake(x, meta(128), meta(), meta(128), mode)
                assert y.shape == (2, 128) and y.dtype == torch.half and scale.dtype == torch.float32
                assert scale.shape == (2 if mode == "auto" else 0, 2) and y.device.type == scale.device.type == "meta"
            continue
        if name == "pqx_bf16_unscale_fwd":
            for dtype, scale in ((torch.float32, None), (torch.float32, meta(2, 2)), (torch.half, None)):
                for bias in (None, meta(100, dtype=torch.bfloat16)):
                    y = fake(meta(2, 128, dtype=dtype), scale, 100, bias)
                    assert y.shape == (2, 100) and y.dtype == torch.bfloat16 and y.device.type == "meta"
            continue
        if name == "pqx_moe_bf16_prep_fwd":
            ids = meta(2, 3, dtype=torch.long)
            for hi, want in ((0, 128), (256, 256)):
                x16, sel, rw = fake(meta(2, 100, dtype=torch.bfloat16), ids, meta(2, 3), meta(8, dtype=torch.long), 4, hi)
                assert (x16.shape, x16.dtype, sel.shape, sel.dtype, rw.shape, rw.dtype) == (
                    (2, want), torch.half, (2, 3), torch.long, (2, 3), torch.half)
            continue
        if name == "pqx_moe_swiglu_clamp_fwd":
            for layout, up, i_pad, out_dtype, want in (("separate", meta(2, 100), 0, "", (128, torch.half)),
                                                       ("concat", None, 256, "bfloat16", (256, torch.bfloat16)),
                                                       ("interleave", None, 0, "float16", (128, torch.half))):
                gate = meta(2, 100 if up is not None else 200)
                y = fake(gate, up, layout, 10.0, None, None, None, i_pad, out_dtype)
                assert y.shape == (2, want[0]) and y.dtype == want[1] and y.device.type == "meta"
            continue
        if name == "pqx_moe_weighted_reduce_bf16_fwd":
            for hidden, want in ((0, 128), (100, 100)):
                y = fake(meta(6, 128), meta(2, 3, dtype=torch.long), meta(2, 3), None, False, None, None, hidden)
                assert y.shape == (2, want) and y.dtype == torch.bfloat16 and y.device.type == "meta"
            continue
        if name == "pqx_native_fp_linear_fwd":
            y = fake(x, meta(100, 128, dtype=torch.float8_e4m3fn), meta(100, 1), "fp8_e4m3_channel", "hw_fp8", 8, 32)
            assert y.shape == (2, 100) and y.dtype == torch.bfloat16 and y.device.type == "meta"
            continue
        if name == "pqx_ring_embedding":
            ids = torch.empty((2, 3), dtype=torch.long, device="meta")
            y = fake(ids, args[1], args[2], 128, 3, torch.bfloat16)
            assert y.shape == (2, 3, 128) and y.dtype == torch.bfloat16
            continue
        if name == "pqx_reconstruct_fwd":
            y = fake(*args, "in_only")
            assert y.shape == (2, 128) and y.dtype == torch.float32
            continue
        if name == "pqx_ext_rates_fwd":
            for fp32, wide in ((False, False), (True, False), (False, True), (True, True)):
                y = fake(args[0], args[2], args[3], 100, "in_out", fp32, wide, 1)
                want = torch.float32 if fp32 or wide else torch.float16
                assert y.shape == (2, 100) and y.dtype == want and y.device.type == "meta"
            continue
        extra = (3.0,) if name.endswith("prefill") else ()
        y = fake(*args, *extra, True, 100)
        assert y.shape == (2, 100) and y.dtype == torch.float32


@pytest.mark.parametrize("mode", ["fp16", "int8"])
def test_registered_dispatch_uses_actual_rows(runtime, ext, mode):
    ops.register_custom_ops()
    run, _ = runtime.custom[f"pqx_{mode}_prefill"]
    for m in (145, 1, 144, 145):
        y = run(*inputs(m), 3.0, True, 128)
        assert y.shape == (m, 128) and y.dtype == torch.float32
    assert [c[0] for c in ext.calls] == [mode, "gemm", "gemm", mode]


@pytest.mark.parametrize("plan", ["MixedRateMoEPlan", "OptionBMoePlan"])
def test_extension_selection(monkeypatch, plan):
    from vllm_pqx import _runtime
    _runtime.reset_warnings()
    primary = SimpleNamespace(**{plan: object()})
    legacy = SimpleNamespace(OptionBMoePlan=object())
    for name, module in {"pqx_ext": primary, "pqx_moe_ext": None, "exllamav3_ext": legacy,
                         "optionb_moe_ext": legacy, "exl3_ext": object()}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("PQX_DISABLE_LEGACY_EXT", raising=False)
    monkeypatch.setenv("PQX_INT8_GEMV", "2")
    monkeypatch.setenv("EXL3_INT8_GEMV", "")
    monkeypatch.delenv("EXL3_INT8_GEMV")
    assert ops.get_ext() is ops.get_mixed_moe_ext() is primary
    assert os.environ["EXL3_INT8_GEMV"] == "2"
    monkeypatch.delenv("EXL3_INT8_GEMV")
    monkeypatch.delenv("PQX_INT8_GEMV")
    assert ops.get_ext() is primary
    assert os.environ["EXL3_INT8_GEMV"] == "0"
    monkeypatch.delenv("EXL3_INT8_GEMV")
    assert ops.get_mixed_moe_ext() is primary
    assert os.environ["EXL3_INT8_GEMV"] == "0"
    monkeypatch.setenv("EXL3_INT8_GEMV", "1")
    monkeypatch.setenv("PQX_INT8_GEMV", "2")
    assert ops.get_ext() is primary
    assert os.environ["EXL3_INT8_GEMV"] == "1"
    monkeypatch.delenv("EXL3_INT8_GEMV")
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    legacy.ExtRatesPlan = object
    with pytest.raises(ImportError, match=r"pqx_ext >= 0\.2\.0") as exc:
        ops.get_ext_rates_ext()
    assert isinstance(exc.value.__cause__, ImportError)
    boom = ImportError("undefined symbol: pqx_boom")

    class BrokenFinder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "pqx_ext":
                raise boom
            return None

    monkeypatch.delitem(sys.modules, "pqx_ext")
    monkeypatch.setattr(sys, "meta_path", [BrokenFinder(), *sys.meta_path])
    with pytest.raises(ImportError, match=r"pqx_ext >= 0\.2\.0") as exc:
        ops.get_ext_rates_ext()
    assert exc.value.__cause__ is boom
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    with pytest.warns(DeprecationWarning) as log:
        for _ in range(2):
            assert ops.get_ext() is ops.get_mixed_moe_ext() is legacy
    assert len(log) == 2 and os.environ["EXL3_INT8_GEMV"] == "2"
    monkeypatch.setenv("PQX_DISABLE_LEGACY_EXT", "1")
    with pytest.raises(ImportError, match="pqx_ext"):
        ops.get_ext()
    with pytest.raises(ImportError, match="mixed-rate MoE"):
        ops.get_mixed_moe_ext()
    monkeypatch.setitem(sys.modules, "pqx_ext", object())
    monkeypatch.setitem(sys.modules, "pqx_moe_ext", primary)
    assert ops.get_mixed_moe_ext() is primary


@pytest.mark.parametrize("case", ["in_only", "factored", "wide", "zero", "large"])
def test_rtq1_linear(runtime, ext, tmp_path, monkeypatch, case):
    from _checkpoint import NAME, configured, dense, write
    from vllm_pqx import spec_ext

    data = dense(ext=True)
    sides = "in_only" if case == "in_only" else "in_out"
    rotation = dict(spec_ext.DEFAULT_TRELLIS_ROTATION, sides=sides)
    tokens = ["rtq1", "custom_rotation"]
    dtype = torch.float16 if case == "in_only" else torch.bfloat16
    if dtype == torch.bfloat16:
        tokens.append("bf16_scales")
        rotation["scale_dtype"] = "bf16"
        for scale in ("suh", "svh"):
            data[NAME + "." + scale] = ("BF16", [128], bytes(256))
    cfg = configured(runtime, write(tmp_path, data, extended=True, changes=dict(must_understand=tokens),
                     edit=lambda s: s[NAME].update(quant_format="rtq1", rotation=rotation)))
    layer = runtime.linear.ReplicatedLinear()
    method = cfg.get_quant_method(layer, NAME)
    method.create_weights(layer, 128, [128], 128, 128, torch.bfloat16)
    u, v = torch.full((128,), 2., dtype=dtype), torch.full((128,), 3., dtype=dtype)
    if case == "wide":
        u[1] = 2.**-60
    if case == "zero":
        v.zero_()
    if case == "large":
        u.fill_(2.**68)
        v.fill_(2.**68)
    for name, tensor in [("trellis", torch.zeros(8, 8, 48, dtype=torch.short)), ("suh", u), ("svh", v),
                         ("mul1", torch.tensor(-2082680531, dtype=torch.int32))]:
        param = getattr(layer, name)
        param.weight_loader(param, tensor)
    method.process_weights_after_loading(layer)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    calls = []

    def reconstruct(a, b, su, sv, mode):
        calls.append(mode)
        assert su.dtype == sv.dtype == dtype and torch.equal(su, u) and torch.equal(sv, v)
        return a.float() * su.float() * sv.float()

    def fused(a, b, su, sv, fp32, n):
        assert su.dtype == sv.dtype == torch.half and fp32
        calls.append("fused")
        return a.float() * su * sv

    monkeypatch.setattr(ops, "pqx_reconstruct_fwd", reconstruct)
    monkeypatch.setattr(ops, "pqx_gemm_fwd", fused)
    if case in ("in_only", "wide", "zero"):
        method.warmup(layer, [1], set())
        assert not calls
    if case == "large":
        x.fill_(2.**-12)
    result = method.apply(layer, x)
    expected = (x.double() * u.double() * v.double()).bfloat16()
    assert torch.equal(result, expected)
    assert calls == ([] if case == "zero" else [sides if case in ("in_only", "wide") else "fused"])


@pytest.fixture
def rates_ext(ext):
    # Reverse each 128-vector for an orthogonal transform. W_inner is a scaled cyclic shift.
    ext.diag = torch.tensor([1, -2, 0.5, -1], dtype=torch.half).repeat(32)
    inner = torch.diag(ext.diag).roll(1, dims=1)
    ext.plans, ext.had_calls, ext.hgemm_calls = [], [], []
    ext.plan_info = dict(has_mma=1, is_hip=0)

    def hgemm(x, w, y):
        assert x.dtype == w.dtype == torch.half and y.dtype == torch.float32
        assert x.is_contiguous() and w.is_contiguous() and y.is_contiguous()
        assert w.shape == (x.shape[1], y.shape[1]) and x.shape[0] == y.shape[0]
        ext.hgemm_calls.append((tuple(x.shape), tuple(w.shape), y.dtype))
        y.copy_(x.float() @ w.float())

    def had(x, out, pre, post, gain):
        assert x.dtype == out.dtype and x.dtype in (torch.float32, torch.half)
        assert x.is_contiguous() and out.is_contiguous() and gain == 1.0
        assert all(s is None or s.dtype == torch.half for s in (pre, post))
        ext.had_calls.append((x.dtype, pre is not None, post is not None))
        y = (x if pre is None else x * pre).flip(1)
        out.copy_(y if post is None else y * post)

    class Plan:
        def __init__(self, *, trellis, suh, svh, k2, in_features, out_features,
                     has_out_had, max_rows, out_scale, out_scale2):
            out_pad = 128 * ((out_features + 127) // 128)
            assert trellis.shape == (8, out_pad // 16, 8 * k2) and trellis.dtype == torch.int16
            assert trellis.is_contiguous() and trellis.data_ptr() % 16 == 0
            assert in_features == 128 and 0 < out_features <= 256 and k2 in (9, 11, 13)
            assert max_rows in (0, 16) and out_scale == out_scale2 == 1.0
            self.max_rows = max_rows
            assert suh.shape == (128,) and suh.dtype == torch.half
            assert svh is None or (svh.shape == (out_pad,) and svh.dtype == torch.half)
            self.u, self.v, self.rotate_out = suh, svh, has_out_had
            self.k2, self.n, self.calls = k2, out_features, []
            ext.plans.append(self)

        def info(self):
            return {"max_rows": self.max_rows} | ext.plan_info

        def serve(self, name, x, out):
            assert self.max_rows > 0
            assert 1 <= len(x) <= self.info().get("max_rows", 16)
            assert x.shape == (len(x), 128) and x.dtype == torch.half and x.is_contiguous()
            assert out.shape == (len(x), self.n) and out.is_contiguous()
            self.calls.append((name, len(x), out.dtype))
            y = (x.float() * self.u).flip(1) @ inner.float()
            y = y.flip(1) if self.rotate_out else y
            out.copy_((y.repeat(1, self.v.numel() // 128) * self.v)[:, :self.n])

        def gemv(self, x, out):
            self.serve("gemv", x, out)

        def mma(self, x, out):
            self.serve("mma", x, out)

        def reconstruct(self, out, fmt, lut, transposed):
            assert (fmt, lut, transposed) == (0, None, False)
            assert out.shape == inner.shape and out.is_contiguous() and out.data_ptr() % 16 == 0
            assert out.dtype == torch.half
            self.calls.append(("reconstruct",))
            out.copy_(inner)

    ext.ExtRatesPlan, ext.had_r_128, ext.hgemm_recon = Plan, had, hgemm
    return ext


def extended_leaf(k=4.5, sides="in_out", bf16=False):
    s = LeafSpec("proj", "rtq1", k, 128, 128, trellis_suffix="ext.trellis", has_mul1=True)
    s.rotation.update(sides=sides, scale_dtype="bf16" if bf16 else "fp16")
    if sides == "none":
        s.rotation.update(kind="none", block_size=0)
    return s


def extended_expected(ext, x, u, v, sides="in_out"):
    # Trace each output channel back through the shift to its source channel.
    j = torch.arange(128)
    row = ((127 - j if sides in ("in_out", "out_only") else j) - 1) % 128
    i = 127 - row if sides in ("in_out", "in_only") else row
    return (x[:, i].double() * u[i].double() * ext.diag[row].double() * v.double()).to(x.dtype)


@pytest.mark.parametrize("k,k2", [(4.5, 9), (5.5, 11), (6.5, 13)])
@pytest.mark.parametrize("hip", [0, 1])
def test_extended_checkpoint(runtime, rates_ext, tmp_path, k, k2, hip):
    from _checkpoint import NAME, configured, dense, write

    ext = rates_ext
    ext.plan_info.update(is_hip=hip, has_mma=1 - hip)
    assert ops.get_ext_rates_ext() is ext
    data = dense(k=k, ext=True)
    u, v = (torch.arange(128).remainder(mod).half() + 1 for mod in (3, 5))
    for suffix, scale in ((".suh", u), (".svh", v)):
        data[NAME + suffix] = "F16", [128], bytes(scale.view(torch.uint8).tolist())
    cfg = configured(runtime, write(tmp_path, data, extended=True,
                     changes=dict(must_understand=["rtq1", "extended_half_rates"]),
                     edit=lambda s: s[NAME].update(quant_format="rtq1", period16_mask=0xAAAA)))
    layer = runtime.linear.ReplicatedLinear()
    method = cfg.get_quant_method(layer, NAME)
    s, = method.leaf_specs
    assert s.plan.period16_mask == 0xAAAA
    method.create_weights(layer, 128, [128], 128, 128, torch.half)
    for key, (_, shape, block) in cfg.get_checkpoint_weight_mapper().apply(data.items()):
        param = getattr(layer, key.removeprefix(NAME + "."))
        param.weight_loader(param, torch.frombuffer(bytearray(block), dtype=param.dtype).reshape(shape))
    method.process_weights_after_loading(layer)
    cfg.verify_complete_consumption(require_writes=True)
    assert cfg.written_keys[NAME + ".ext.trellis"] == (NAME + ".trellis", None)
    plan, = ext.plans
    assert plan.k2 == k2 and plan.rotate_out and method.plan[0].ext_handle.has_mma == (not hip)
    assert set(layer.state_dict()) == {"trellis", "suh", "svh", "mul1"}
    method.warmup(layer, [1, 8, 16], set())
    assert not ext.calls and plan.calls == [("gemv", 1, torch.half)]
    plan.calls.clear()
    for m, chunks in [(0, []), (1, [1]), (8, [8]), (9, [9]), (16, [16]), (35, [16, 16, 3])]:
        x = torch.arange(m * 128).reshape(m, 128).remainder(17).half()
        y = method.apply(layer, x)
        assert y.dtype == x.dtype and torch.equal(y, extended_expected(ext, x, u, v))
        if hip and m > 8:
            assert plan.calls == [("reconstruct",)]
        else:
            assert plan.calls == [("gemv" if m <= 8 else "mma", n, torch.half) for n in chunks]
        plan.calls.clear()
    assert not ext.calls


@pytest.mark.parametrize("source,hip,mma", [
    ("plan", 0, True), ("module", 0, True), ("package", 0, True), ("missing", 0, False),
    ("plan", 1, False), ("module", 1, False), ("package", 1, False),
])
def test_extended_plan_info(runtime, rates_ext, source, hip, mma):
    ext = rates_ext
    ext.plan_info = {"max_rows": 4}
    info = dict(is_hip=hip, has_mma=1)
    if source == "plan":
        ext.plan_info.update(info)
        ext._ext_rates = SimpleNamespace(info=lambda: dict(has_mma=hip))
    elif source == "module":
        ext._ext_rates = SimpleNamespace(info=lambda: info)
        ext.info = lambda: {"ext_rates": dict(has_mma=hip)}
    elif source == "package":
        ext.info = lambda: {"ext_rates": info}
    layer, s = runtime.linear.ReplicatedLinear(), extended_leaf()
    method = create(runtime, layer, [s])
    load(layer, s)
    method.process_weights_after_loading(layer)
    p, = method.plan
    h = p.ext_handle
    assert h.max_rows == 4 and h.has_mma is mma
    x = torch.ones(9, 128, dtype=torch.half)
    method.apply(layer, x[:4])
    method.apply(layer, x)
    expected = [("mma", m, torch.half) for m in (4, 4, 1)] if mma else [("reconstruct",)]
    assert h.plan.calls == [("gemv", 4, torch.half), *expected]
    if not mma:
        with pytest.raises(ValueError, match="PQX x"):
            ops.pqx_ext_rates_fwd(torch._neg_view(x), h.plan.u, h.plan.v, 128, "in_out", False, False, h.plan_id)
        assert h.plan.calls == [("gemv", 4, torch.half), *expected]


def test_extended_warmup(runtime, rates_ext, monkeypatch):
    from vllm_pqx import linear

    seen = set()
    call = ("gemv", 1, torch.half)
    for n in (128, 256):
        layer, s = runtime.linear.ReplicatedLinear(), extended_leaf()
        s.out_pad = n
        method = create(runtime, layer, [s])
        load(layer, s)
        method.process_weights_after_loading(layer)
        plan = rates_ext.plans[-1]
        for sizes in ([], [0], (-1,)):
            method.warmup(layer, sizes, seen)
        assert not plan.calls
        method.warmup(layer, (m for m in (1, 8, 16)), seen)
        method.warmup(layer, [1], seen)
        assert plan.calls == [call]
    monkeypatch.setattr(linear, "_stream_id", lambda device: 1)
    method.warmup(layer, [8], seen)
    assert plan.calls == [call, call]


def test_extended_plan_info_preserves_plan_is_hip():
    ext = SimpleNamespace(_ext_rates=SimpleNamespace(info=lambda: dict(is_hip=0, has_mma=1)))
    plan = SimpleNamespace(info=lambda: dict(is_hip=1, max_rows=8))
    assert ops.ext_rates_has_mma(ext, plan) is False


@pytest.mark.parametrize("sides", ["in_out", "in_only", "out_only", "none"])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
def test_extended_reconstruction(runtime, rates_ext, sides, dtype):
    rates_ext.plan_info.update(is_hip=1, has_mma=0)
    layer, s = runtime.linear.ReplicatedLinear(), extended_leaf(sides=sides)
    method = create(runtime, layer, [s], widths=[111], dtype=dtype)
    u, v = (torch.arange(128).remainder(mod).half() + 1 for mod in (3, 5))
    load(layer, s, scales=(u, v))
    method.process_weights_after_loading(layer)
    p, = method.plan
    serve = sides in ("in_out", "in_only")
    assert p.path == ("ext_rates" if serve else "ext_rates_reconstruct")
    assert p.ext_handle.plan.max_rows == (16 if serve else 0)
    if not serve:
        method.warmup(layer, [1], set())
        assert not p.ext_handle.plan.calls
    x = torch.arange(9 * 128).reshape(9, 128).remainder(7).to(dtype)
    if dtype == torch.bfloat16:
        x[0, 32] = 2.**17
    for m in (1, 9):
        y = method.apply(layer, x[:m])
        assert y.is_contiguous() and y.dtype == dtype
        assert torch.equal(y, extended_expected(rates_ext, x[:m], u, v, sides)[:, :111])
    rows = (9,) if serve else (1, 9)
    assert rates_ext.hgemm_calls == [((m, 128), (128, 128), torch.float32) for m in rows]
    expected = []
    if serve:
        expected.append((torch.half, True, False))
    if sides in ("in_out", "out_only"):
        expected.append((torch.float32, False, True))
    assert rates_ext.had_calls == expected * (1 if serve else 2)
    out_type = torch.float32 if dtype == torch.bfloat16 else torch.half
    first = ("gemv", 1, out_type) if serve else ("reconstruct",)
    assert p.ext_handle.plan.rotate_out == (sides == "in_out")
    assert p.ext_handle.plan.calls == [first, ("reconstruct",)]


@pytest.mark.parametrize("case", ["factored", "large", "large_off", "tiny", "zero", "wide", "stacked_wide"])
def test_extended_bf16_scales(runtime, rates_ext, monkeypatch, case):
    if case == "large_off":
        monkeypatch.setenv("PQX_BF16_INPUT_RESCALE", "off")
    stacked = case == "stacked_wide"
    layer = runtime.linear.MergedColumnParallelLinear() if stacked else runtime.linear.ReplicatedLinear()
    s = extended_leaf(bf16=True)
    specs = [leaf(3), s] if stacked else [s]
    method = create(runtime, layer, specs, dtype=torch.bfloat16)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    u, v = x[0].clone() * 2, x[1].clone() * 3
    if case.startswith("large"):
        u.fill_(2.**68)
        v.fill_(2.**68)
        x.fill_(2.**-12)
    elif case == "tiny":
        u.fill_(2.**-128)
        v.fill_(2.**8)
    elif case == "zero":
        v.zero_()
    elif case.endswith("wide"):
        u[1] = 2.**-60
        x.fill_(2.**20)
    if stacked:
        load(layer, specs[0], 0)
    load(layer, s, len(specs) - 1, scales=(u, v))
    method.process_weights_after_loading(layer)
    p = method.plan[-1]
    if case.endswith("wide"):
        assert p.ext_handle.plan.max_rows == 0
        method.warmup(layer, [1], set())
        assert not p.ext_handle.plan.calls
    y = method.apply(layer, x)
    assert y.dtype == x.dtype and torch.isfinite(y).all()
    assert torch.equal(y[:, -128:], extended_expected(rates_ext, x, u, v))
    if case == "zero":
        assert p.path == "zero" and not rates_ext.plans
    elif case.endswith("wide"):
        assert p.path == "ext_rates_wide" and p.ext_handle.plan.calls == [("reconstruct",)]
        assert not rates_ext.hgemm_calls
        assert (p.ext_handle.plan.u == 1).all() and p.ext_handle.plan.v is None and not p.ext_handle.plan.rotate_out
        assert rates_ext.had_calls == [(torch.float32, False, False)] * 2
        if stacked:
            assert torch.equal(layer._pqx_suh_abs, layer._pqx_suh_0.float())
            assert (y[:, :128] > 3).all()
        else:
            assert layer._pqx_suh_abs is None
    else:
        assert p.path == "ext_rates" and p.gain != 1 and p.ext_handle.plan.calls == [("gemv", 2, torch.float32)]
        assert p.ext_handle.plan.u is layer._pqx_suh_0 and p.ext_handle.plan.v is layer._pqx_svh_0
        if case.startswith("large"):
            assert p.gain > torch.finfo(torch.float32).max


def test_extended_stacked_qkv(runtime, rates_ext, tmp_path, monkeypatch):
    from _checkpoint import configured, dense, write

    monkeypatch.setenv("PQX_BF16_INPUT_RESCALE", "off")
    data = dense("block.q_proj") | dense("block.k_proj", 4.5, ext=True) | dense("block.v_proj", 6.5, ext=True)

    def edit(storage):
        for name, desc in storage.items():
            desc["quant_format"] = "mul1" if name == "block.q_proj" else "rtq1"

    cfg = configured(runtime, write(tmp_path, data, extended=True, edit=edit,
                                    changes=dict(must_understand=["rtq1", "extended_half_rates"])))
    layer = runtime.linear.QKVParallelLinear()
    method = cfg.get_quant_method(layer, "block.qkv_proj")
    method.create_weights(layer, 128, [128] * 3, 128, 384, torch.bfloat16)
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    expected = [x * 3]
    for sid, s in zip("qkv", method.leaf_specs):
        u, v = torch.full((128,), s.bits_per_weight, dtype=torch.half), torch.ones(128, dtype=torch.half)
        load(layer, s, sid, scales=(u, v))
        if sid != "q":
            expected.append(extended_expected(rates_ext, x, u, v))
    method.process_weights_after_loading(layer)
    assert [p.path for p in method.plan] == ["fused", "ext_rates", "ext_rates"]
    assert [p.k2 for p in rates_ext.plans] == [9, 13]
    y = method.apply(layer, x)
    assert y.dtype == x.dtype and torch.equal(y, torch.cat(expected, 1))
    assert rates_ext.calls == [("gemm", 3, 1, torch.half)]
    assert all(p.calls == [("gemv", 1, torch.half)] for p in rates_ext.plans)


def test_registered_ext_rates_dispatch_and_gc(runtime, rates_ext, monkeypatch):
    ops.register_custom_ops()
    run, _ = runtime.custom["pqx_ext_rates_fwd"]
    layer, s = runtime.linear.ReplicatedLinear(), extended_leaf()
    method = create(runtime, layer, [s])
    u, v = (torch.ones(128, dtype=torch.half) * c for c in (2, 3))
    load(layer, s, scales=(u, v))
    method.process_weights_after_loading(layer)
    plan_id = method.plan[0].ext_handle.plan_id
    plan, = rates_ext.plans
    seen = []
    real_fwd = ops.pqx_ext_rates_fwd

    def spy(*args):
        seen.append(args[3:])
        return real_fwd(*args)

    monkeypatch.setattr(ops, "pqx_ext_rates_fwd", spy)
    x = torch.ones(20, 128, dtype=torch.half)
    assert torch.equal(method.apply(layer, x[:2]), extended_expected(rates_ext, x[:2], u, v))
    assert seen == [(128, "in_out", False, False, plan_id)]
    plan.calls.clear()
    for m in (0, 4, 8, 9, 16, 20):
        y = run(x[:m], u, v, 128, "in_out", False, False, plan_id)
        assert y.shape == (m, 128) and y.dtype == torch.half
    assert plan.calls == [("gemv", 4, torch.half), ("gemv", 8, torch.half), ("mma", 9, torch.half),
                          ("mma", 16, torch.half), ("mma", 16, torch.half), ("mma", 4, torch.half)]
    with pytest.raises(ValueError, match="Invalid rotation sides"):
        run(x[:2], u, v, 128, "bogus", False, False, plan_id)
    for bad_id in (0, -1, True, 999999):
        with pytest.raises(ValueError, match="ExtRatesPlan handle"):
            run(x[:2], u, v, 128, "in_out", False, False, bad_id)
    del plan, method, layer
    rates_ext.plans.clear()
    gc.collect()
    assert plan_id not in ops._EXT_RATES_PLANS
    with pytest.raises(ValueError, match="ExtRatesPlan handle"):
        run(x[:2], u, v, 128, "in_out", False, False, plan_id)


def test_extended_requires_plan(runtime, ext, monkeypatch):
    layer, s = runtime.linear.ReplicatedLinear(), extended_leaf()
    method = create(runtime, layer, [s])
    load(layer, s)
    monkeypatch.setenv("PQX_INT8_GEMV", "2")
    monkeypatch.delenv("EXL3_INT8_GEMV", raising=False)
    with pytest.raises(ImportError, match=r"pqx_ext >= 0\.2\.0") as exc:
        method.process_weights_after_loading(layer)
    assert exc.value.__cause__ is None and os.environ["EXL3_INT8_GEMV"] == "2" and not layer._pqx_ready


@pytest.mark.parametrize("field,value", [
    ("bits_per_weight", 7.5), ("bits_per_weight", 4.25), ("quant_format", "mul1"),
    ("trellis_suffix", "trellis"), ("su_suffix", "su"), ("sv_suffix", "sv"),
    ("period16_mask", 0x5555), ("plan", SimpleNamespace()),
])
def test_extended_invalid_wire(runtime, field, value):
    s = extended_leaf()
    setattr(s, field, value)
    with pytest.raises(ValueError, match="proj"):
        create(runtime, runtime.linear.ReplicatedLinear(), [s])


@pytest.mark.parametrize("k", [2.5, 4.5])
@pytest.mark.parametrize("mask,tokens", [
    (0x5555, ()), (0xAAAA, ("period16_mask",)), (0xAAAA, ("arbitrary_period16_mask",)),
])
def test_unsupported_plan_mask(k, mask, tokens):
    s = extended_leaf(k)
    s.plan = SimpleNamespace(period16_mask=mask, required_tokens=tokens)
    with pytest.raises(ValueError, match="period16_mask"):
        ops.wire_kinds(s, allow_extended_half=True)


@pytest.mark.parametrize("d,n", [(32769, 128), (128, 32769)])
def test_extended_dims(runtime, d, n):
    with pytest.raises(ValueError, match="32768"):
        create(runtime, runtime.linear.ReplicatedLinear(), [extended_leaf()], d=d, widths=[n])


def test_extended_operands(rates_ext):
    s = extended_leaf()
    with pytest.raises(ValueError, match="extended half"):
        ops.wire_kinds(s)
    x, _, u, v = inputs(1)
    b = torch.zeros(8, 8, 72, dtype=torch.short)
    with pytest.raises(ValueError, match="bits_per_weight"):
        ops.pqx_gemm_fwd(x, b, u, v, False, 128)
    misaligned = torch.empty(b.numel() + 1, dtype=b.dtype)[1:].view_as(b)
    for name, bad in (("trellis", b.float()), ("trellis", b.transpose(0, 1)), ("trellis", misaligned),
                      ("trellis", b[:, :, :-1]), ("suh", torch._neg_view(u)), ("suh", u[:-1]),
                      ("svh", v.bfloat16()), ("svh", v.repeat(2)[::2])):
        planes = dict(trellis=b, suh=u, svh=v)
        planes[name] = bad
        with pytest.raises(ValueError, match=name):
            ops.prepare_ext_rates(**planes, k=4.5, in_pad=128, out_n=128, sides="in_out")
    rates_ext.is_serving_k2 = lambda k2: k2 != 9
    with pytest.raises(ValueError, match="k2=9"):
        ops.prepare_ext_rates(b, u, v, 4.5, 128, 128, sides="in_out")
    assert not rates_ext.plans and not rates_ext.calls


def test_reconstruct_only_plan_info(rates_ext):
    b = torch.zeros(8, 8, 72, dtype=torch.short)
    u = torch.ones(128, dtype=torch.half)
    for limit in (1, 16, -1, False, 0.0):
        rates_ext.plan_info["max_rows"] = limit
        with pytest.raises(ValueError, match="max_rows"):
            ops.prepare_ext_rates(b, u, u, 4.5, 128, 128, sides="none")
    rates_ext.plan_info.update(max_rows=0, has_scratch=1)
    with pytest.raises(ValueError, match="scratch"):
        ops.prepare_ext_rates(b, u, u, 4.5, 128, 128, sides="out_only")


@pytest.mark.parametrize("limit", [0, 17, True, 4.0])
def test_extended_invalid_row_limit(runtime, rates_ext, limit):
    rates_ext.plan_info["max_rows"] = limit
    layer, s = runtime.linear.ReplicatedLinear(), extended_leaf()
    method = create(runtime, layer, [s])
    load(layer, s)
    with pytest.raises(ValueError, match="max_rows"):
        method.process_weights_after_loading(layer)
    assert not layer._pqx_ready


def test_partial_qkv_head_attrs(runtime):
    layer = runtime.linear.QKVParallelLinear()
    layer.tp_size, layer.tp_rank, layer.num_kv_head_replicas = 2, 0, 2
    layer.head_size = 64
    with pytest.raises(ValueError, match="incomplete QKV head attributes"):
        create(runtime, layer, [leaf(n=384, logical_shape=(128, 384))], widths=[128, 64, 64])


def test_cropped_rate_output(rates_ext):
    for out_n in (91, 111):
        for fp32, wide in ((True, False), (False, False), (False, True), (True, True)):
            u = torch.ones(128, dtype=torch.bfloat16 if wide else torch.half)
            x = torch.arange(256).reshape(2, 128).to(u.dtype)
            b = torch.zeros(8, 8, 72, dtype=torch.int16)
            handle = ops.prepare_ext_rates(b, u, u, 4.5, 128, out_n, sides="none", wide=wide)
            y = ops.pqx_ext_rates_fwd(x, u, u, out_n, "none", fp32, wide, handle.plan_id)
            assert y.is_contiguous() and y.stride() == (out_n, 1) and y.shape == (2, out_n)
            assert y.dtype == (torch.float32 if fp32 or wide else torch.half)
            assert torch.equal(y, extended_expected(rates_ext, x, u, u, "none")[:, :out_n].to(y.dtype))


def test_grouped_columns(runtime, tmp_path, ext):
    from _checkpoint import configured, dense, write
    from vllm_pqx.stacked_linear import StackedLinearSpec

    names, groups = ("part_abc", "part_d"), ((0, 1, 2), (3,))
    widths = (512, 512, 1024, 1024)
    data = {}
    for name, n, k in zip(names, (2048, 1024), (2, 3)):
        data.update(dense("block." + name, k))
        data[f"block.{name}.trellis"] = ("I16", [8, n // 16, 16 * k], bytes(n * 16 * k))
        data[f"block.{name}.svh"] = ("F16", [n], bytes(2 * n))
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
                key = s.name + ".trellis"
                assert mapper.apply_dict({key: 1}) == {"block.fused_abcd.trellis": 1}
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
                assert getattr(layer, f"_pqx_mul1_{i}").item() == -2082680531
            assert layer.loaded_shard_ids == dict.fromkeys(("trellis", "suh", "svh", "mul1"), set(range(4)))
            method.process_weights_after_loading(layer)
            cfg.verify_complete_consumption(layer, require_writes=True)
            assert cfg.written_keys["block.part_abc.trellis"] == ("block.fused_abcd.trellis", groups[0])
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
    layer.tp_size, layer.output_sizes = 4, (256, 256, 512, 512)
    with pytest.raises(ValueError, match="block_size=128"):
        create(runtime, layer, [leaf(n=1024), leaf(n=512)], widths=(64, 64, 128, 128))


def test_rescale_norm():
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(4, 256, generator=g) * 2.**20).bfloat16()
    su = torch.rand(256, generator=g) * 100
    top = su.amax().clamp(min=1.0)
    y, scale = ops.bf16_safe_rescale(x, su, top)
    y2, scale2 = ops.bf16_safe_rescale(x, su, top, suh_norm=su / top)
    assert torch.equal(y, y2) and all(map(torch.equal, scale, scale2))


def test_direct_decode(runtime, rates_ext, monkeypatch):
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(3), extended_leaf()]
    method = create(runtime, layer, specs)
    u, v = (torch.arange(128).remainder(mod).half() + 1 for mod in (3, 5))
    gemm, seen = rates_ext.exl3_gemm, []

    def record(x, b, c, su, scratch, sv, *rest):
        seen.append((x.data_ptr() % 16, scratch.data_ptr()))
        gemm(x, b, c, su, scratch, sv, *rest)

    monkeypatch.setattr(rates_ext, "exl3_gemm", record)
    load(layer, specs[0], 0)
    load(layer, specs[1], 1, scales=(u, v))
    method.process_weights_after_loading(layer)
    # The CPU suite cannot reach the CUDA branch, so select it on the fakes.
    method._is_cuda = True
    for name in ("pqx_gemm_fwd", "pqx_ext_rates_fwd", "get_ext"):
        monkeypatch.setattr(ops, name, lambda *a: pytest.fail("dispatch on the direct path"))
    base = torch.arange(144 * 128).reshape(144, 128).remainder(7).half()
    misaligned = torch.empty(144 * 128 + 1, dtype=torch.half)[1:].view(144, 128).copy_(base)
    for x in (base[:2], torch._neg_view(-base[:8]), misaligned):
        y = method.apply(layer, x)
        assert y.dtype == torch.half and (y[:, :128] == 3).all()
        assert torch.equal(y[:, 128:], extended_expected(rates_ext, base[:len(x)], u, v))
    assert {offset for offset, _ in seen} == {0}
    assert {ptr for _, ptr in seen} == {ops._GEMM_SCRATCH[torch.device("cpu"), 0].data_ptr()}
    assert rates_ext.plans[-1].calls == [("gemv", 2, torch.half), ("gemv", 8, torch.half)] + [
        ("mma", 16, torch.half)] * 9


def test_compiled_decode_uses_registered_ops(runtime, rates_ext, monkeypatch):
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(3), extended_leaf()]
    method = create(runtime, layer, specs)
    load(layer, specs[0], 0)
    load(layer, specs[1], 1)
    method.process_weights_after_loading(layer)
    method._is_cuda = True
    calls = []

    def op(name):
        def run(x, *args):
            calls.append(name)
            return torch.zeros(len(x), 128, dtype=torch.half)
        return run

    names = ("pqx_gemm_fwd", "pqx_int8_prefill", "pqx_fp16_prefill", "pqx_ext_rates_fwd")
    monkeypatch.setattr(torch.ops, "vllm", SimpleNamespace(**{n: op(n) for n in names}), raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    class Unread:
        """A row limit that fails when compared: tracing must not guard the batch size."""
        def __ge__(self, other):
            pytest.fail("batch size compared while compiling")
        __le__ = __gt__ = __lt__ = __ge__

    monkeypatch.setattr(ops, "MAX_DECODE_ROWS", Unread())
    assert method.apply(layer, torch.ones(2, 128, dtype=torch.half)).shape == (2, 256)
    prefill = "pqx_int8_prefill" if method.plan[0].prefill == "int8" else "pqx_fp16_prefill"
    assert calls == [prefill, "pqx_ext_rates_fwd"]
    assert not rates_ext.calls and not rates_ext.plans[-1].calls


def test_ext_rates_handle_args(rates_ext):
    b = torch.zeros(8, 8, 72, dtype=torch.int16)
    u = torch.ones(128, dtype=torch.half)
    handle = ops.prepare_ext_rates(b, u, u, 4.5, 128, 111, sides="in_out")
    assert (handle.gemv_limit, handle.rotate_in, handle.rotate_out, handle.out_pad) == (8, True, True, 128)
    x = torch.ones(2, 128, dtype=torch.half)
    for out_n, sides, wide in ((128, "in_out", False), (111, "in_only", False), (111, "in_out", True)):
        with pytest.raises(ValueError, match="serves"):
            ops.pqx_ext_rates_fwd(x, u, u, out_n, sides, False, wide, handle.plan_id)
    assert not rates_ext.plans[-1].calls


def test_ext_rates_requires_plan_device(rates_ext):
    b = torch.zeros(8, 8, 72, dtype=torch.int16)
    u = torch.ones(128, dtype=torch.half)
    handle = ops.prepare_ext_rates(b, u, u, 4.5, 128, 128, sides="in_out")
    assert handle.device == b.device
    x = torch.ones(2, 128, dtype=torch.half)
    mx, mu = x.to("meta"), u.to("meta")
    # Operands that agree with each other but not with the plan, a stray svh, and an empty batch.
    for args in ((mx, mu, mu), (x, u, mu), (x, mu, u), (mx, u, u), (mx[:0], u, u)):
        with pytest.raises(ValueError, match="device cpu"):
            ops.pqx_ext_rates_fwd(*args, 128, "in_out", False, False, handle.plan_id)
    assert not rates_ext.plans[-1].calls


def test_gemm_scratch_is_fp16(monkeypatch):
    monkeypatch.setattr(ops, "_GEMM_SCRATCH", {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
    for dtype in (torch.bfloat16, torch.float32, torch.half):
        scratch = ops.gemm_scratch(torch.zeros(3, 128, dtype=dtype))
        assert scratch.dtype == torch.half and scratch.shape == (3, 128) and scratch.is_contiguous()
    buf, = ops._GEMM_SCRATCH.values()
    assert buf.dtype == torch.half and buf.numel() == ops.MAX_DECODE_ROWS * 128


def test_warmup_per_stream(runtime, ext, monkeypatch):
    from vllm_pqx import linear

    layer, s = runtime.linear.ReplicatedLinear(), leaf()
    method = create(runtime, layer, [s])
    load(layer, s)
    method.process_weights_after_loading(layer)
    seen = set()
    for _ in range(2):
        method.warmup(layer, [1], seen)
    assert len(ext.calls) == 1
    # A new stream has its own scratch, so exl3_gemm warms again there.
    monkeypatch.setattr(linear, "_stream_id", lambda device: 1)
    method.warmup(layer, [1], seen)
    assert len(ext.calls) == 2


def test_direct_decode_rejects_wrong_device(runtime, rates_ext):
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(3), extended_leaf()]
    method = create(runtime, layer, specs)
    load(layer, specs[0], 0)
    load(layer, specs[1], 1)
    method.process_weights_after_loading(layer)
    method._is_cuda = True
    wrong = torch.empty(2, 128, dtype=torch.half, device="meta")
    with pytest.raises(ValueError, match="device|cpu"):
        method.apply(layer, wrong)
    assert not rates_ext.calls and not rates_ext.plans[-1].calls
    plan_id = method.plan[1].ext_handle.plan_id
    with pytest.raises(ValueError, match="device|cpu"):
        ops.pqx_ext_rates_fwd(wrong, method.plan[1].u, method.plan[1].v, 128, "in_out", False, False, plan_id)
    assert not rates_ext.plans[-1].calls


def test_linear_enforces_params_dtype(runtime, ext):
    with pytest.raises(ValueError, match="params_dtype"):
        create(runtime, runtime.linear.ReplicatedLinear(), [leaf()], dtype=torch.float32)
    for configured_dtype, wrong_dtype in ((torch.half, torch.bfloat16), (torch.bfloat16, torch.half)):
        layer = runtime.linear.ReplicatedLinear()
        s = leaf(3, compute_hint={"out_dtype": "fp16"})
        method = create(runtime, layer, [s], dtype=configured_dtype)
        load(layer, s)
        method.process_weights_after_loading(layer)
        with pytest.raises(ValueError, match="input width"):
            method.apply(layer, torch.ones(16, 128, dtype=wrong_dtype))
        assert not ext.calls


def reference_rescale(x_2d, suh_abs, suh_max, mode="auto", suh_norm=None):
    """bf16_safe_rescale as it was before the in-place rewrite: the bit-exact contract."""
    if mode == "off":
        return x_2d.half().contiguous(), None
    x = x_2d.float()
    if mode == "clamp":
        return x.clamp(-65504.0, 65504.0).half().contiguous(), None
    ax = x.abs()
    peak = ax.amax(-1, keepdim=True).clamp(min=1.0)
    norm = (ax / peak) * (suh_abs / suh_max if suh_norm is None else suh_norm)
    bound = norm.unflatten(-1, (-1, 128)).mean(-1).amax(-1, keepdim=True) * math.sqrt(128)
    ratio = (suh_max * torch.maximum(norm.amax(-1, keepdim=True), bound)).clamp(min=1.0) / 49152.0
    s = (peak.double() * ratio.double()).clamp(min=1.0)
    first = s.sqrt().float()
    second = (s / first.double()).float()
    return ((x / first) / second).half().contiguous(), (first, second)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["auto", "clamp", "off"])
def test_rescale_bit_exact(dtype, mode):
    g = torch.Generator().manual_seed(1)
    big = torch.finfo(torch.bfloat16).max
    # Normal, unit, subnormal, zero, full-range and tiny rows.
    x = torch.stack([torch.randn(256, generator=g) * 2.**20, torch.randn(256, generator=g),
                     torch.full((256,), 2.**-130), torch.zeros(256), torch.linspace(-1.0, 1.0, 256) * big,
                     torch.randn(256, generator=g) * 2.**-20]).to(dtype)
    before = x.clone()
    su = torch.rand(256, generator=g) * 100 + 0.01
    top = su.amax().clamp(min=1.0)
    for norm in (None, su / top):
        y, scale = ops.bf16_safe_rescale(x, su, top, mode, suh_norm=norm)
        want, want_scale = reference_rescale(x, su, top, mode, norm)
        assert y.dtype == torch.half and y.is_contiguous()
        assert torch.equal(y.view(torch.int16), want.view(torch.int16))
        if want_scale is None:
            assert scale is None
        else:
            assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(scale, want_scale))
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(x.view(bits), before.view(bits))


def test_unscale_writes_only_when_asked():
    g = torch.Generator().manual_seed(2)
    c = torch.randn(3, 256, generator=g) * 2.**100
    scale = torch.tensor([[1.], [2.**30], [3.]]), torch.tensor([[1.], [2.**30], [0.5]])
    big = torch.finfo(torch.bfloat16).max
    product = (c * scale[0] * scale[1]).clamp(-big, big)
    before = c.clone()
    assert torch.equal(ops.bf16_unscale(c, scale), product.bfloat16()) and torch.equal(c, before)
    out = torch.zeros(3, 512, dtype=torch.bfloat16)
    assert ops.bf16_unscale(c, scale, out=out[:, 256:]).data_ptr() == out[:, 256:].data_ptr()
    assert torch.equal(out[:, 256:], product.bfloat16()) and not out[:, :256].any()
    assert torch.equal(c, before)
    assert torch.equal(ops.bf16_unscale(c, scale, inplace=True), product.bfloat16()) and torch.equal(c, product)
    assert torch.equal(ops.bf16_unscale(before, None), before.bfloat16())
    assert torch.equal(ops.bf16_unscale(before, None, out=out[:, :256]), before.bfloat16())


@pytest.mark.parametrize("case", ["bf16_result", "out_view", "expanded", "overlapping", "scale_view", "plain",
                                  "column_slice"])
def test_unscale_writes_only_own_bytes(case):
    g = torch.Generator().manual_seed(3)
    if case == "bf16_result":
        c = torch.randn(3, 256, generator=g).bfloat16()
        before = c.clone()
        ops.bf16_unscale(c, None).fill_(0)
        assert torch.equal(c, before)
        return
    if case == "out_view":
        rows = torch.randn(4, 256, generator=g).bfloat16()
        source = rows[:3].clone()
        assert ops.bf16_unscale(rows[:3], None, out=rows[1:]).data_ptr() == rows[1:].data_ptr()
        assert torch.equal(rows[1:], source)
        return
    c = {"expanded": lambda: torch.randn(1, 256, generator=g).expand(3, -1),
         "overlapping": lambda: torch.randn(512, generator=g).as_strided((3, 256), (128, 1)),
         "column_slice": lambda: torch.randn(3, 384, generator=g)[:, :256]}.get(
        case, lambda: torch.randn(3, 256, generator=g))()
    first, second = (c[:, :1], c[:, 1:2]) if case == "scale_view" else (
        torch.tensor([[2.0], [0.5], [3.0]]), torch.tensor([[0.25], [4.0], [1.5]]))
    snapshot = c.clone()
    big = torch.finfo(torch.bfloat16).max
    product = (snapshot * first.clone() * second.clone()).clamp(-big, big)
    assert torch.equal(ops.bf16_unscale(c, (first, second), inplace=True), product.bfloat16())
    # Only a c that owns its bytes holds the product. Any other c, and a scale that views it, keep their values.
    assert torch.equal(c, product if case in ("plain", "column_slice") else snapshot)


def rtq1_leaf(k, n=128):
    s = LeafSpec("unit", "rtq1", k, 128, n, trellis_suffix="ext.trellis", has_mul1=True)
    s.rotation["scale_dtype"] = "bf16"
    return s


def test_stacked_output_without_cat(runtime, ext, monkeypatch):
    # An exl3_gemm leaf, a leaf with gain, a zero leaf and a wide-range leaf, plus a bias.
    layer = runtime.linear.MergedColumnParallelLinear()
    specs = [leaf(3), rtq1_leaf(2.5), rtq1_leaf(4), rtq1_leaf(6)]
    method = create(runtime, layer, specs)
    ones = torch.ones(128, dtype=torch.bfloat16)
    tiny = ones.clone()
    tiny[1] = 2.**-60
    for i, (s, scales) in enumerate(zip(specs, (None, (ones * 2, ones * 3), (ones, ones * 0), (tiny, ones)))):
        load(layer, s, i, scales=scales)
    method.process_weights_after_loading(layer)
    assert [(p.path, p.has_gain) for p in method.plan] == [
        ("fused", False), ("fused", True), ("zero", False), ("fp32_fallback", False)]
    assert [(p.out_start, p.out_end) for p in method.plan] == [(0, 128), (128, 256), (256, 384), (384, 512)]
    monkeypatch.setattr(ops, "pqx_reconstruct_fwd", lambda a, *rest: torch.full((len(a), 128), 7.0))
    gain = method.plan[1].gain
    bias = torch.arange(512, dtype=torch.half)
    for m in (0, 2, 145):
        values = (3.0, 2.5 * gain, 0.0, 7.0)
        want = torch.cat([torch.full((m, 128), v, dtype=torch.float64) for v in values], 1).half() + bias
        with monkeypatch.context() as patch:
            patch.setattr(torch, "cat", no_cat)
            y = method.apply(layer, torch.ones(m, 128, dtype=torch.half), bias)
        assert y.dtype == torch.half and torch.equal(y, want)


def span(t, name, dtype, shape, align):
    """Return the bytes [lo, hi) of t after the checks that a fused BF16 kernel makes before it reads or writes t."""
    assert t is not None and t.dtype == dtype and t.dim() == len(shape), name
    assert all(want < 0 or have == want for have, want in zip(t.shape, shape)), name
    assert t.is_contiguous() and not t.is_neg() and not t.is_conj(), name
    size = t.numel() * t.element_size()
    assert t.storage_offset() * t.element_size() + size <= t.untyped_storage().nbytes(), name
    assert not size or t.data_ptr() % align == 0, name
    return t.data_ptr(), t.data_ptr() + size, name


def disjoint(written, read):
    """Refuse a written tensor that overlaps another written tensor or a read one."""
    for i, (lo, hi, name) in enumerate(written):
        for other_lo, other_hi, other in written[i + 1:] + read:
            assert not (lo < hi and other_lo < other_hi and lo < other_hi and other_lo < hi), (name, other)


def fused_bf16_ext(ext, multi=True):
    """Add fake fused BF16 kernels with the native ABI to ext. Each makes the native checks, logs its call in
    ext.fused and computes the PyTorch result."""
    ext.fused = []

    def rescale_reads(x, suh_abs, suh_max, mode, has_scale):
        assert mode in ops.RESCALE_MODES
        read = [span(x, "x_bf16", torch.bfloat16, (-1, -1), 2)]
        assert x.shape[1] > 0 and x.shape[1] % 128 == 0
        # Only "auto" reads the scales and writes a scale, and the plugin gives the other modes neither.
        auto = mode == "auto"
        assert (suh_abs is not None and suh_max is not None) == auto and (auto or not has_scale)
        if auto:
            assert suh_max.dim() <= 1
            read += [span(suh_abs, "suh_abs", torch.float32, (x.shape[1],), 4),
                     span(suh_max, "suh_max", torch.float32, (1,) * suh_max.dim(), 4)]
        return read

    def rescale_into(x, suh_abs, suh_max, mode, x16, scale):
        y, factors = ops.bf16_safe_rescale(x, suh_abs, suh_max, mode)
        x16.copy_(y)
        if scale is not None:
            scale.copy_(torch.cat(factors, 1))

    def unscale_into(y, scale, out, col, bias, n):
        view = out[:, col:col + n]
        ops.bf16_unscale(y[:, :n], None if scale is None else (scale[:, :1], scale[:, 1:]), out=view)
        if bias is not None:
            view.copy_((view.float() + bias.float()).bfloat16())

    def bf16_rescale_to_fp16(x_bf16, suh_abs=None, suh_max=None, mode="auto", out_fp16=None, out_scale=None):
        read = rescale_reads(x_bf16, suh_abs, suh_max, mode, out_scale is not None)
        m, k = x_bf16.shape
        x16 = torch.empty((m, k), dtype=torch.half) if out_fp16 is None else out_fp16
        scale = (torch.empty((m, 2)) if out_scale is None else out_scale) if mode == "auto" else None
        written = [span(x16, "out_fp16", torch.half, (m, k), 2)]
        if scale is not None:
            written.append(span(scale, "out_scale", torch.float32, (m, 2), 4))
        disjoint(written, read)
        ext.fused.append(("rescale", mode, m))
        rescale_into(x_bf16, suh_abs, suh_max, mode, x16, scale)
        return x16, scale

    def fp32_unscale_to_bf16_into(y, scale, out_bf16, col_offset=0, bias=None, width=None):
        half = y.dtype == torch.half
        read = [span(y, "y", torch.half if half else torch.float32, (-1, -1), 2 if half else 4)]
        written = [span(out_bf16, "out_bf16", torch.bfloat16, (-1, -1), 2)]
        m, cols = y.shape
        n = cols if width is None else width
        assert out_bf16.shape[0] == m and not (half and scale is not None)
        assert 0 < n <= cols and 0 <= col_offset <= out_bf16.shape[1] - n
        if scale is not None:
            read.append(span(scale, "scale", torch.float32, (m, 2), 4))
        if bias is not None:
            read.append(span(bias, "bias", torch.bfloat16, (n,), 2))
        disjoint(written, read)
        ext.fused.append(("unscale", m, col_offset, n, bias is not None))
        unscale_into(y, scale, out_bf16, col_offset, bias, n)

    def pqx_multi_gemv_bf16(x_bf16, trellises, suhs, svhs, widths, fp32_flags, out_bf16, suh_abs=None,
                            suh_max=None, mode="auto", bias=None, mcg=False, mul1=True, x_fp16_buf=None,
                            a_had_buf=None, scale_buf=None, c_buf=None):
        count = len(trellises)
        assert 1 <= count <= 4 and len(suhs) == len(svhs) == len(widths) == len(fp32_flags) == count
        assert not (mcg and mul1)
        read = rescale_reads(x_bf16, suh_abs, suh_max, mode, scale_buf is not None)
        m, k = x_bf16.shape
        written = [span(out_bf16, "out_bf16", torch.bfloat16, (m, -1), 2)]
        n_pads = [b.shape[1] * 16 for b in trellises]
        for i, (b, u, v, n, n_pad) in enumerate(zip(trellises, suhs, svhs, widths, n_pads)):
            assert n_pad % 128 == 0 and 0 < n <= n_pad
            read += [span(b, f"trellises[{i}]", torch.int16, (k // 16, -1, -1), 16),
                     span(u, f"suhs[{i}]", torch.half, (k,), 16), span(v, f"svhs[{i}]", torch.half, (n_pad,), 16)]
        assert sum(widths) == out_bf16.shape[1]
        if bias is not None:
            read.append(span(bias, "bias", torch.bfloat16, (sum(widths),), 2))
        auto = mode == "auto"
        any_fp32, max_n_pad = auto or any(fp32_flags), max(n_pads)
        x16 = torch.empty((m, k), dtype=torch.half) if x_fp16_buf is None else x_fp16_buf
        a_had = torch.empty((m, k), dtype=torch.half) if a_had_buf is None else a_had_buf
        scale = (torch.empty((m, 2)) if scale_buf is None else scale_buf) if auto else None
        c = torch.empty((m, max_n_pad)) if c_buf is None else c_buf
        assert c.dtype == torch.float32 or (c.dtype == torch.half and not any_fp32)
        written += [span(x16, "x_fp16_buf", torch.half, (m, k), 16),
                    span(a_had, "a_had_buf", torch.half, (m, k), 16), span(c, "c_buf", c.dtype, (-1,) * c.dim(), 16)]
        assert c.numel() * c.element_size() >= m * max_n_pad * (4 if any_fp32 else 2)
        if scale is not None:
            written.append(span(scale, "scale_buf", torch.float32, (m, 2), 4))
        disjoint(written, read)
        given = tuple(t is not None for t in (x_fp16_buf, a_had_buf, scale_buf, c_buf))
        ext.fused.append(("multi", mode, m, tuple(widths), tuple(fp32_flags), bias is not None, given))
        rescale_into(x_bf16, suh_abs, suh_max, mode, x16, scale)
        col, flat = 0, c.reshape(-1).view(torch.uint8)
        for b, u, v, n, n_pad, fp32 in zip(trellises, suhs, svhs, widths, n_pads, fp32_flags):
            # Each leaf writes the front of c_buf, in FP32 when it has an FP32 output.
            dtype = torch.float32 if fp32 or auto else torch.half
            c_i = flat[:m * n_pad * dtype.itemsize].view(dtype).view(m, n_pad)
            ext.exl3_gemm(x16, b, c_i, u, a_had, v, -1, mcg, mul1, 0)
            unscale_into(c_i, scale, out_bf16, col, None if bias is None else bias[col:col + n], n)
            col += n

    ext.bf16_rescale_to_fp16, ext.fp32_unscale_to_bf16_into = bf16_rescale_to_fp16, fp32_unscale_to_bf16_into
    if multi:
        ext.pqx_multi_gemv_bf16 = pqx_multi_gemv_bf16
    return ext


def bf16_layer(runtime, monkeypatch, count, mode="auto"):
    """Return a BF16 layer of count exl3_gemm leaves and its method. The first leaf has 28 padding columns. Only
    the second leaf has an FP16 prefill, and with "clamp" or "off" only the second leaf has an FP32 output."""
    monkeypatch.setenv("PQX_BF16_INPUT_RESCALE", mode)
    second = leaf(2.5, compute_hint={"out_dtype": "fp32", "prefill_activation": "fp16"})
    specs = [leaf(3, logical_shape=(128, 100)), second, leaf(4), leaf(3.5, n=256), leaf(3)][:count]
    layer = runtime.linear.MergedColumnParallelLinear() if count > 1 else runtime.linear.ReplicatedLinear()
    method = create(runtime, layer, specs, widths=[100, 128, 128, 256, 128][:count], dtype=torch.bfloat16)
    for i, s in enumerate(specs):
        load(layer, s, i if count > 1 else None)
    method.process_weights_after_loading(layer)
    return layer, method


def bf16_input(m, seed=0):
    # Rows with different peaks, so each row has its own scale above 1.
    return (torch.randn(m, 128, generator=torch.Generator().manual_seed(seed)) * 2.**18).bfloat16()


def bf16_bias(n):
    return (torch.randn(n, generator=torch.Generator().manual_seed(n)) * 1000).bfloat16()


def gemm_kinds(method, m):
    """The GEMM of each leaf for m rows: exl3_gemm for decode rows, else the prefill of the leaf."""
    return ["gemm" if m <= ops.MAX_DECODE_ROWS else p.prefill for p in method.plan]


def fused_log(mode, m, widths, flags, bias, multi):
    """The fused BF16 calls of an exl3_gemm projection: one multi-gemv launch, or one rescale and an unscale for
    each leaf."""
    if multi and m <= ops.MAX_DECODE_ROWS:
        return [("multi", mode, m, widths, flags, bias, (True, True, mode == "auto", True))]
    columns = itertools.accumulate(widths, initial=0)
    return [("rescale", mode, m)] + [("unscale", m, col, n, bias) for col, n in zip(columns, widths)]


@pytest.mark.parametrize("kernels", ["multi", "split", "none"])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("mode", ops.RESCALE_MODES)
def test_bf16_linear_eager(runtime, ext, monkeypatch, mode, count, kernels):
    if kernels != "none":
        fused_bf16_ext(ext, multi=kernels == "multi")
    layer, method = bf16_layer(runtime, monkeypatch, count, mode)
    widths = (100, 128, 128, 256)[:count]
    flags = (True,) * count if mode == "auto" else (False, True, False, False)[:count]
    assert method._bf16_linear and method._bf16_leaves[3:6] == (widths, (3.0, 2.5, 4.0, 3.5)[:count], flags)
    assert method._bf16_leaves[6] == (True, False, True, True)[:count]
    assert (method._rescale_fn is None) == (method._unscale_fn is None) == (kernels == "none")
    assert (method._multi_gemv_fn is None) == (kernels != "multi")
    bias = bf16_bias(sum(widths))
    # Only a (total,) BF16 bias joins the kernels; another bias is added after them.
    biases = (None, bias, bias.float(), bias[None])
    cases = {m: bf16_input(m, m) for m in (8, 145)}
    want = {(m, i): method.apply(layer, x, b) for m, x in cases.items() for i, b in enumerate(biases)}
    method._is_cuda = True
    log = getattr(ext, "fused", [])
    for m, x in cases.items():
        misaligned = torch.empty(x.numel() + 1, dtype=torch.bfloat16)[1:].view_as(x).copy_(x)
        for i, b in enumerate(biases):
            for x_in in (x, torch._neg_view(-x), misaligned):
                log.clear()
                ext.calls.clear()
                y = method.apply(layer, x_in, b)
                assert y.dtype == want[m, i].dtype and torch.equal(y, want[m, i])
                assert [call[0] for call in ext.calls] == gemm_kinds(method, m)
                calls = fused_log(mode, m, widths, flags, i == 1, kernels == "multi")
                assert log == ([] if kernels == "none" else calls)
    log.clear()
    assert method.apply(layer, cases[8][:0], bias).shape == (0, sum(widths)) and not log


@pytest.mark.parametrize("case", ["fp16", "gain", "rates", "five"])
def test_multi_gemv_ineligible(runtime, rates_ext, monkeypatch, case):
    fused_bf16_ext(rates_ext, multi=False)
    calls = []
    rates_ext.pqx_multi_gemv_bf16 = lambda *args, **kwargs: calls.append(args)
    if case == "five":
        layer, method = bf16_layer(runtime, monkeypatch, 5)
    else:
        dtype = torch.half if case == "fp16" else torch.bfloat16
        specs = [leaf(3), {"gain": rtq1_leaf(3), "rates": extended_leaf()}.get(case, leaf(2.5))]
        layer = runtime.linear.MergedColumnParallelLinear()
        method = create(runtime, layer, specs, dtype=dtype)
        for i, s in enumerate(specs):
            bf16 = s.rotation["scale_dtype"] == "bf16"
            load(layer, s, i, scales=(torch.ones(128, dtype=torch.bfloat16),) * 2 if bf16 else None)
        method.process_weights_after_loading(layer)
    assert method._multi_gemv_fn is None and not method._bf16_linear and method._bf16_leaves is None
    assert method._bias_fusable == (case in ("rates", "five"))
    method._is_cuda = True
    x = torch.ones(2, 128, dtype=method.params_dtype)
    assert method.apply(layer, x).shape == (2, method._total_out) and not calls


def test_multi_gemv_warmup(runtime, ext, monkeypatch):
    from vllm_pqx import linear

    fused_bf16_ext(ext)
    layer, method = bf16_layer(runtime, monkeypatch, 4)
    trellises, suhs, svhs, widths, ks, flags, int8 = method._bf16_leaves
    for i in range(4):
        assert trellises[i] is getattr(layer, f"_pqx_trellis_{i}")
        assert suhs[i] is getattr(layer, f"_pqx_suh_{i}") and svhs[i] is getattr(layer, f"_pqx_svh_{i}")
    assert int8 == tuple(p.prefill == "int8" for p in method.plan)
    for name in ("_GEMM_SCRATCH", "_BF16_SCRATCH"):
        monkeypatch.setattr(ops, name, {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
    keys = set()
    method.warmup(layer, (1, 2, 2, 0, 145), keys)
    method.warmup(layer, (2, 1), keys)
    # Only the decode sizes, once each, and no exl3_gemm warmup outside the one launch.
    assert [entry[2] for entry in ext.fused] == [1, 2] and len(ext.calls) == 8
    # The first call grew the four scratch buffers of the stream to MAX_DECODE_ROWS rows.
    cpu = torch.device("cpu")
    rows = ops.MAX_DECODE_ROWS
    assert {key: buf.numel() for key, buf in ops._BF16_SCRATCH.items()} == {
        ("x_fp16", cpu, 0): rows * 128, ("scale", cpu, 0): rows * 2, ("c", cpu, 0): rows * 256}
    assert ops._GEMM_SCRATCH[cpu, 0].numel() == rows * 128 and not ops._GEMM_SCRATCH_RETIRED
    # A new stream has its own scratch, so the kernel warms again there.
    monkeypatch.setattr(linear, "_stream_id", lambda device: 1)
    method.warmup(layer, (1,), keys)
    assert len(ext.fused) == 3


@pytest.mark.parametrize("mode", ops.RESCALE_MODES)
def test_multi_gemv_scratch(monkeypatch, mode):
    for name in ("_GEMM_SCRATCH", "_BF16_SCRATCH"):
        monkeypatch.setattr(ops, name, {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
    cpu, rows = torch.device("cpu"), ops.MAX_DECODE_ROWS
    x = torch.zeros(3, 256, dtype=torch.bfloat16)
    buffers = ops.multi_gemv_scratch(x, 384, mode)
    assert (buffers[2] is None) == (mode != "auto")
    live = [t for t in buffers if t is not None]
    for t, dtype, cols in zip(buffers, (torch.half, torch.half, torch.float32, torch.float32), (256, 256, 2, 384)):
        assert t is None or (t.dtype == dtype and t.shape == (3, cols) and t.is_contiguous()
                             and t.storage_offset() == 0 and t.data_ptr() % 16 == 0)
    # Four allocations, so no buffer overlaps another.
    assert len({t.untyped_storage().data_ptr() for t in live}) == len(live)
    assert ops._GEMM_SCRATCH[cpu, 0].numel() == rows * 256
    assert ops._BF16_SCRATCH["c", cpu, 0].numel() == rows * 384
    # Every decode batch reuses them.
    again = ops.multi_gemv_scratch(torch.zeros(rows, 256, dtype=torch.bfloat16), 384, mode)
    assert [t.data_ptr() for t in again if t is not None] == [t.data_ptr() for t in live]
    # A wider leaf grows c_buf outside capture, to MAX_DECODE_ROWS rows even for one row, and the replaced buffer
    # stays alive for the graphs that hold it.
    old = ops._BF16_SCRATCH["c", cpu, 0]
    grown = ops.multi_gemv_scratch(x[:1], 512, mode)[3]
    assert grown.shape == (1, 512) and ops._BF16_SCRATCH["c", cpu, 0].numel() == rows * 512
    assert len(ops._GEMM_SCRATCH_RETIRED) == 1 and ops._GEMM_SCRATCH_RETIRED[0] is old
    # In capture, no pool changes: a buffer that holds the rows is a view, and one that is too small is None, for
    # the kernel to allocate from the graph pool.
    monkeypatch.setattr(ops, "_capturing", lambda x: True)

    def pools():
        return [{key: id(buf) for key, buf in pool.items()} for pool in (ops._GEMM_SCRATCH, ops._BF16_SCRATCH)]

    before = pools()
    assert all(t is None for t in ops.multi_gemv_scratch(torch.zeros(rows + 1, 256, dtype=torch.bfloat16), 512, mode))
    x16, a_had, scale, c = ops.multi_gemv_scratch(torch.zeros(2, 512, dtype=torch.bfloat16), 1024, mode)
    assert x16.shape == a_had.shape == (2, 512) and c.shape == (2, 1024) and (scale is None) == (mode != "auto")
    assert ops.gemm_scratch(torch.zeros(rows, 512, dtype=torch.bfloat16)).shape == (rows, 512)
    assert pools() == before and len(ops._GEMM_SCRATCH_RETIRED) == 1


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
        # Only the batch size is dynamic, so the widths and rates of the leaves stay constants.
        torch._dynamo.mark_dynamic(x, 0)
        return fn(x, bias)

    return run, graphs


def called(graph):
    """Return the name of each operation that a captured graph calls."""
    return [str(getattr(node.target, "__name__", node.target)).split(".")[0] for node in graph.nodes
            if node.op in ("call_function", "call_method")]


@pytest.mark.parametrize("kernels", ["multi", "none"])
@pytest.mark.parametrize("mode", ops.RESCALE_MODES)
def test_compiled_bf16_linear_is_one_op(runtime, ext, vllm_ops, monkeypatch, mode, kernels):
    if kernels == "multi":
        fused_bf16_ext(ext)
    layer, method = bf16_layer(runtime, monkeypatch, 3, mode)
    widths, flags = (100, 128, 128), (True,) * 3 if mode == "auto" else (False, True, False)
    bias = bf16_bias(sum(widths))
    inputs = [bf16_input(m, m) for m in (5, 9, ops.MAX_DECODE_ROWS + 1)]
    want = [method.apply(layer, x, bias) for x in inputs]
    method._is_cuda = True
    fn, graphs = compile_apply(method, layer)
    log = getattr(ext, "fused", [])
    for x, expected in zip(inputs, want):
        log.clear()
        ext.calls.clear()
        assert torch.equal(fn(x, bias), expected)
        # The op takes one launch for decode rows and the prefill of each leaf for prefill rows, or PyTorch.
        assert [call[0] for call in ext.calls] == gemm_kinds(method, len(x))
        assert log == ([] if kernels == "none" else fused_log(mode, len(x), widths, flags, True, True))
    # One graph serves every batch size, and the op is its only computation, with the bias inside it.
    graph, = graphs
    names = called(graph)
    assert names.count("pqx_bf16_linear_fwd") == 1, names
    assert set(names) <= {"pqx_bf16_linear_fwd", "reshape", "view", "size", "sym_size", "getitem"}, names


@pytest.mark.parametrize("case", ["five", "gain"])
def test_compiled_stacked_bf16_uses_fused_ops(runtime, ext, vllm_ops, monkeypatch, case):
    fused_bf16_ext(ext)
    if case == "five":
        layer, method = bf16_layer(runtime, monkeypatch, 5)
        widths, fused = (100, 128, 128, 256, 128), True
    else:
        # A leaf with a gain multiplies by the two scale factors itself, so the bias is added after the leaves.
        layer = runtime.linear.MergedColumnParallelLinear()
        specs = [leaf(3), rtq1_leaf(2.5)]
        method = create(runtime, layer, specs, dtype=torch.bfloat16)
        load(layer, specs[0], 0)
        load(layer, specs[1], 1, scales=(torch.ones(128, dtype=torch.bfloat16) * 2,
                                         torch.ones(128, dtype=torch.bfloat16) * 3))
        method.process_weights_after_loading(layer)
        assert method.plan[1].has_gain
        widths, fused = (128,), False
    assert not method._bf16_linear and method._bias_fusable == fused
    bias = bf16_bias(method._total_out)
    inputs = [bf16_input(m, m) for m in (2, 7, ops.MAX_DECODE_ROWS + 1)]
    want = [method.apply(layer, x, bias) for x in inputs]
    method._is_cuda = True
    fn, graphs = compile_apply(method, layer)
    for x, expected in zip(inputs, want):
        assert torch.equal(fn(x, bias), expected)
    graph, = graphs
    names = called(graph)
    assert names.count("pqx_bf16_rescale_fwd") == 1 and names.count("pqx_bf16_unscale_fwd") == len(widths), names
    # No PyTorch rescale, and no bias add when every leaf adds its columns.
    assert not {"abs", "amax", "sqrt", "maximum", "mean"} & set(names) and ("add" in names) != fused, names
    # Eager decode takes the bound kernels: one rescale, and the unscale of each leaf into its columns.
    ext.fused.clear()
    assert torch.equal(method.apply(layer, inputs[1], bias), want[1])
    assert ext.fused == fused_log("auto", 7, widths, None, fused, False)


def test_capturing_uses_input_device(monkeypatch):
    for name in ("_GEMM_SCRATCH", "_BF16_SCRATCH"):
        monkeypatch.setattr(ops, name, {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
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
    x1 = SimpleNamespace(is_cuda=True, device=dev1, shape=(ops.MAX_DECODE_ROWS + 1, 256))
    x0 = SimpleNamespace(is_cuda=True, device=dev0, shape=(ops.MAX_DECODE_ROWS + 1, 256))
    assert ops._capturing(x1) is True and current[0] == dev0 and entered == [dev1]
    assert ops._capturing(x0) is False and current[0] == dev0 and entered == [dev1, dev0]
    # Pool must not grow when x.device is capturing even if the thread's current device is not.
    pool = {("c", dev1, 0): torch.empty(16, dtype=torch.float32)}
    assert ops._pooled(pool, ("c", dev1, 0), x1, 512, torch.float32) is None
    assert pool[("c", dev1, 0)].numel() == 16 and not ops._GEMM_SCRATCH_RETIRED
    # And when the thread's current device is capturing but x.device is not, _capturing returns False.
    capturing[dev0], capturing[dev1] = True, False
    assert ops._capturing(x1) is False and current[0] == dev0


def test_bf16_linear_zero_rows_validates():
    x = torch.empty(0, 128, dtype=torch.bfloat16)
    b = torch.zeros(8, 8, 48, dtype=torch.int16)
    u = torch.ones(128, dtype=torch.half)
    v = torch.ones(128, dtype=torch.half)
    suh_abs = torch.ones(128, dtype=torch.float32)
    suh_max = torch.tensor(1.0, dtype=torch.float32)
    suh_norm = torch.ones(128, dtype=torch.float32)
    bias = torch.zeros(100, dtype=torch.bfloat16)
    for mode in ops.RESCALE_MODES:
        out = ops.pqx_bf16_linear_fwd(x, [b], [u], [v], [100], [3.0], [True], [False],
                                      suh_abs if mode == "auto" else None,
                                      suh_max if mode == "auto" else None,
                                      suh_norm if mode == "auto" else None, mode, bias)
        assert out.shape == (0, 100) and out.dtype == torch.bfloat16
    bad_cases = [
        dict(widths=[0]),
        dict(widths=[-1]),
        dict(widths=[129]),
        dict(widths=[True]),
        dict(x=torch.empty(0, 64, dtype=torch.bfloat16)),
        dict(suh_abs=None),
        dict(suh_max=None),
        dict(suh_abs=torch.ones(128, dtype=torch.half)),
        dict(suh_abs=torch.ones(64, dtype=torch.float32)),
        dict(suh_abs=torch.ones(128, dtype=torch.float32, device="meta")),
        dict(suh_max=torch.ones(2, dtype=torch.float32)),
        dict(ks=[4.0]),
        dict(trellises=[torch.zeros(8, 8, 48, dtype=torch.int32)]),
        dict(trellises=[torch.zeros(4, 8, 48, dtype=torch.int16)]),
        dict(suhs=[torch.ones(128, dtype=torch.float32)]),
        dict(svhs=[torch.ones(128, dtype=torch.half, device="meta")]),
        dict(bias=torch.zeros(100, dtype=torch.bfloat16, device="meta")),
    ]
    for overrides in bad_cases:
        kw = dict(x=x, trellises=[b], suhs=[u], svhs=[v], widths=[100], ks=[3.0], fp32_flags=[True],
                  int8_prefills=[False], suh_abs=suh_abs, suh_max=suh_max, suh_norm=suh_norm, mode="auto", bias=bias)
        kw.update(overrides)
        if "widths" in overrides and type(overrides["widths"][0]) is int and overrides["widths"][0] > 0:
            kw["bias"] = torch.zeros(overrides["widths"][0], dtype=torch.bfloat16)
        with pytest.raises(ValueError):
            ops.pqx_bf16_linear_fwd(kw["x"], kw["trellises"], kw["suhs"], kw["svhs"], kw["widths"], kw["ks"],
                                    kw["fp32_flags"], kw["int8_prefills"], kw["suh_abs"], kw["suh_max"],
                                    kw["suh_norm"], kw["mode"], kw["bias"])


@pytest.mark.parametrize("bad", ["non_tensor", "fp32", "fp16", "shape", "device", "strided_overlap",
                                 "expanded", "neg_view", "scale_first_overlap", "scale_second_overlap"])
def test_bf16_unscale_rejects_bad_out(bad):
    c = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    scale_buf = torch.tensor([2.0, 5.0, 3.0, 4.0], dtype=torch.float32)
    first, second = scale_buf[:2].view(2, 1), scale_buf[2:].view(2, 1)
    c_before, scale_before = c.clone(), scale_buf.clone()
    buf = torch.zeros(16, dtype=torch.bfloat16)
    out = {
        "non_tensor": "not_a_tensor",
        "fp32": torch.zeros((2, 3), dtype=torch.float32),
        "fp16": torch.zeros((2, 3), dtype=torch.float16),
        "shape": torch.zeros((2, 2), dtype=torch.bfloat16),
        "device": torch.empty((2, 3), dtype=torch.bfloat16, device="meta"),
        "strided_overlap": buf.as_strided((2, 3), (1, 1)),
        "expanded": torch.zeros((1, 3), dtype=torch.bfloat16).expand(2, 3),
        "neg_view": torch.zeros((2, 3), dtype=torch.bfloat16)._neg_view(),
        "scale_first_overlap": scale_buf.view(torch.bfloat16)[:6].view(2, 3),
        "scale_second_overlap": scale_buf.view(torch.bfloat16)[2:8].view(2, 3),
    }[bad]
    with pytest.raises(ValueError, match="bf16_unscale out"):
        ops.bf16_unscale(c, (first, second), inplace=True, out=out)
    assert torch.equal(c, c_before) and torch.equal(scale_buf, scale_before) and not buf.any()
    # A valid BF16 out that views c's own storage (disjoint from scale) still succeeds without corrupting c.
    aliased = c.view(torch.bfloat16)[:, :3]
    want = (c_before * first * second).bfloat16()
    got = ops.bf16_unscale(c, (first, second), inplace=True, out=aliased)
    assert got.data_ptr() == aliased.data_ptr() and torch.equal(got, want)


@pytest.mark.parametrize("has_scale", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_bf16_unscale_fullgraph_compile(has_scale, inplace):
    torch._dynamo.reset()
    c = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    scale = (torch.tensor([[2.0], [5.0]]), torch.tensor([[3.0], [4.0]])) if has_scale else None
    want = ops.bf16_unscale(c.clone(), scale)
    fn = torch.compile(lambda x, s, dst: ops.bf16_unscale(x, s, inplace=inplace, out=dst),
                       backend="eager", fullgraph=True)
    out = torch.empty((2, 3), dtype=torch.bfloat16)
    res = fn(c.clone(), scale, out)
    assert res.data_ptr() == out.data_ptr() and torch.equal(out, want)
    if not has_scale:
        rows = torch.arange(12, dtype=torch.bfloat16).view(4, 3)
        expected_rows = rows[:3].clone()
        res_alias = fn(rows[:3], None, rows[1:])
        assert res_alias.data_ptr() == rows[1:].data_ptr() and torch.equal(rows[1:], expected_rows)
    torch._dynamo.reset()


@pytest.mark.parametrize(
    ("backend", "bad"),
    [
        ("eager", "strided_overlap"),
        ("aot_eager", "strided_overlap"),
        ("eager", "expanded"),
        ("eager", "scale_first_overlap_bf16"),
        ("aot_eager", "scale_first_overlap_bf16"),
        ("eager", "scale_second_overlap_bf16"),
        ("aot_eager", "scale_second_overlap_bf16"),
        ("eager", "scale_first_overlap_fp32"),
        ("eager", "scale_second_overlap_fp32"),
    ],
)
def test_bf16_unscale_fullgraph_compile_rejects_bad_out(backend, bad):
    torch._dynamo.reset()
    c = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    is_bf16_scale = bad.endswith("_bf16")
    scale_buf = torch.tensor([2.0, 5.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0],
                             dtype=torch.bfloat16 if is_bf16_scale else torch.float32)
    first, second = scale_buf[:2].view(2, 1), scale_buf[2:4].view(2, 1)
    c_before, scale_before = c.clone(), scale_buf.clone()
    buf = torch.zeros(16, dtype=torch.bfloat16)
    out = {
        "strided_overlap": buf.as_strided((2, 3), (1, 1)),
        "expanded": torch.zeros((1, 3), dtype=torch.bfloat16).expand(2, 3),
        "scale_first_overlap_bf16": scale_buf[:6].view(2, 3),
        "scale_second_overlap_bf16": scale_buf[2:8].view(2, 3),
        "scale_first_overlap_fp32": scale_buf.view(torch.bfloat16)[:6].view(2, 3),
        "scale_second_overlap_fp32": scale_buf.view(torch.bfloat16)[2:8].view(2, 3),
    }[bad]
    # Reject on a fresh compiled wrapper before any valid call.
    fn_cold = torch.compile(lambda x, s, dst: ops.bf16_unscale(x, s, inplace=True, out=dst),
                            backend=backend, fullgraph=True)
    with pytest.raises(ValueError, match="bf16_unscale out"):
        fn_cold(c, (first, second), out)
    assert torch.equal(c, c_before) and torch.equal(scale_buf, scale_before) and not buf.any()
    # Warm a compiled wrapper with a valid output first, then verify bad out is still rejected.
    torch._dynamo.reset()
    fn_warm = torch.compile(lambda x, s, dst: ops.bf16_unscale(x, s, inplace=True, out=dst),
                            backend=backend, fullgraph=True)
    good = torch.empty((2, 3), dtype=torch.bfloat16)
    want = (c_before * first * second).bfloat16()
    assert torch.equal(fn_warm(c.clone(), (first, second), good), want)
    with pytest.raises(ValueError, match="bf16_unscale out"):
        fn_warm(c, (first, second), out)
    assert torch.equal(c, c_before) and torch.equal(scale_buf, scale_before) and not buf.any()
    torch._dynamo.reset()


EPILOGUE_NAMES = ("pqx_bf16_rescale_had128", "pqx_stacked_gemv_bf16", "pqx_stacked_gemv_bf16_workspace_bytes")


def epilogue_ext(ext, multi=True):
    """Add the fake kernels of fused_bf16_ext and fake stacked epilogue kernels with the native ABI to ext. The
    stacked kernels make the native checks, refuse to allocate in capture and log each call in ext.epilogue. The
    rescale writes the FP16 input times each suh to a_had. Leaf i of the stacked kernel computes what the per-leaf
    kernel of its rate computes from that: exl3_gemm fills its columns with its bits per weight, and an extended
    rate (k2 = 9 or 11) applies the ExtRatesPlan transform of rates_ext. The workspace needs no split-K buffer
    unless a test replaces it before load."""
    fused_bf16_ext(ext, multi=multi)
    ext.epilogue = []

    def pqx_bf16_rescale_had128(x_bf16, suhs, out_a_had, out_sa_part, suh_abs=None, suh_max=None, mode="auto",
                                out_scale=None):
        m, k = x_bf16.shape
        count, auto = len(suhs), mode == "auto"
        assert 1 <= m <= 8 and 0 < k <= 16384 and k % 128 == 0 and 1 <= count <= 4 and mode in ops.RESCALE_MODES
        assert (suh_abs is not None and suh_max is not None) == auto and (auto or out_scale is None)
        read = [span(x_bf16, "x_bf16", torch.bfloat16, (m, k), 2)]
        read += [span(u, f"suhs[{j}]", torch.half, (k,), 8) for j, u in enumerate(suhs)]
        written = [span(out_a_had, "out_a_had", torch.float32, (count, m, k), 16),
                   span(out_sa_part, "out_sa_part", torch.float32, (count, m, k // 128), 4)]
        scale = None
        if auto:
            read += [span(suh_abs, "suh_abs", torch.float32, (k,), 4),
                     span(suh_max, "suh_max", torch.float32, (1,) * suh_max.dim(), 4)]
            if out_scale is None and ops._capturing(x_bf16):
                raise RuntimeError("mode auto needs a preallocated out_scale under graph capture")
            scale = torch.empty((m, 2)) if out_scale is None else out_scale
            written.append(span(scale, "out_scale", torch.float32, (m, 2), 4))
        disjoint(written, read)
        ext.epilogue.append(("rescale", mode, m, count, out_scale is not None))
        x16, factors = ops.bf16_safe_rescale(x_bf16, suh_abs, suh_max, mode)
        out_a_had.copy_(torch.stack([x16.float() * u.float() for u in suhs]))
        out_sa_part.copy_(out_a_had.unflatten(-1, (-1, 128)).sum(-1))
        if scale is not None:
            scale.copy_(torch.cat(factors, 1))
        return scale

    def pqx_stacked_gemv_bf16(a_had, sa_part, trellises, svhs, widths, col_offsets, a_had_idx, out_bf16, scale=None,
                              biases=None, splitk_buf=None, ksplit=0):
        count = len(trellises)
        assert 1 <= count <= 4 and all(len(t) == count for t in (svhs, widths, col_offsets, a_had_idx))
        assert biases is None or len(biases) == count
        read = [span(a_had, "a_had", torch.float32, (-1, -1, -1), 16)]
        suh_count, m, k = a_had.shape
        read.append(span(sa_part, "sa_part", torch.float32, (suh_count, m, k // 128), 4))
        written = [span(out_bf16, "out_bf16", torch.bfloat16, (m, sum(widths)), 2)]
        if scale is not None:
            read.append(span(scale, "scale", torch.float32, (m, 2), 4))
        assert list(col_offsets) == list(itertools.accumulate(widths, initial=0))[:-1]
        n_pads, k2s = [v.numel() for v in svhs], [b.shape[2] // 8 for b in trellises]
        for i, (b, v, n, j) in enumerate(zip(trellises, svhs, widths, a_had_idx)):
            read += [span(b, f"trellises[{i}]", torch.int16, (k // 16, v.numel() // 16, -1), 16),
                     span(v, f"svhs[{i}]", torch.half, (-1,), 8)]
            assert b.shape[2] % 8 == 0 and 3 <= b.shape[2] // 8 <= 12 and 0 < n <= v.numel() and 0 <= j < suh_count
            if biases is not None:
                read.append(span(biases[i], f"biases[{i}]", torch.bfloat16, (n,), 2))
        need = ext.pqx_stacked_gemv_bf16_workspace_bytes(m, k, n_pads, k2s, 0, ksplit)
        if need and splitk_buf is None and ops._capturing(a_had):
            raise RuntimeError("needs splitk_buf under graph capture")
        if need and splitk_buf is not None:
            written.append(span(splitk_buf, "splitk_buf", torch.float32, (-1,) * splitk_buf.dim(), 16))
            assert splitk_buf.numel() * 4 >= need
        disjoint(written, read)
        ext.epilogue.append(("stacked", m, tuple(widths), tuple(col_offsets), tuple(a_had_idx), tuple(n_pads),
                             tuple(k2s), scale is not None, biases is not None, splitk_buf is not None, ksplit))
        for i, (b, v, n, c, j, k2) in enumerate(zip(trellises, svhs, widths, col_offsets, a_had_idx, k2s)):
            if k2 in (9, 11):
                inner = torch.diag(ext.diag).roll(1, dims=1).float()
                y = (a_had[j].flip(1) @ inner).flip(1).repeat(1, v.numel() // 128) * v
            else:
                y = torch.full((m, v.numel()), b.shape[2] / 16)
            view = out_bf16[:, c:c + n]
            ops.bf16_unscale(y[:, :n], None if scale is None else (scale[:, :1], scale[:, 1:]), out=view)
            if biases is not None:
                view.copy_((view.float() + biases[i].float()).bfloat16())

    ext.pqx_bf16_rescale_had128, ext.pqx_stacked_gemv_bf16 = pqx_bf16_rescale_had128, pqx_stacked_gemv_bf16
    ext.pqx_stacked_gemv_bf16_workspace_bytes = lambda m, k, n_pads, k2s, device=0, ksplit=0, num_sms=0: 0
    return ext


def bf16_op(method, x, mode="auto", bias=None):
    """Call the registered BF16 projection op directly with the bound leaves of method."""
    return ops.pqx_bf16_linear_fwd(x, *method._bf16_leaves, method._suh_abs, method._suh_max, method._suh_norm, mode,
                                   bias, method._plan_ids)


def test_epilogue_fits_and_auto():
    fits, auto = ops.epilogue_fits, ops.epilogue_auto
    # Every k2 of 1.5 to 6 bits, and none of 1, 6.5, 7 or 8 bits.
    assert [k2 for k2 in range(1, 17) if fits(128, (128,), (k2,), (100,))] == list(range(3, 13))
    # K is positive, a multiple of 128 and at most 16384. 1 to 4 leaves, each with 1 <= width <= n_pad.
    assert [k for k in (0, 64, 128, 16384, 16512) if fits(k, (128,), (6,), (128,))] == [128, 16384]
    assert fits(128, (128,) * 4, (6,) * 4, (128,) * 4) and not fits(128, (128,) * 5, (6,) * 5, (128,) * 5)
    assert not any(fits(128, (n_pad,), (6,), (n,)) for n_pad, n in ((128, 0), (128, 129), (100, 100), (0, 0)))
    # int32 bounds: the trellis words of one leaf, and m rows of every output column.
    assert fits(16384, (699008,), (12,), (1,)) and not fits(16384, (699136,), (12,), (1,))
    assert fits(128, (2**28 - 128,), (3,), (2**28 - 128,), m=8) and not fits(128, (2**28,), (3,), (2**28,), m=8)
    half, whole = 5, 6  # the k2 of 2.5 and 3 bits; 4.5 and 5.5 bits (9 and 11) are half-bit too
    cuda_on = [(4096, (half, whole, whole), 4096), (4096, (9, 11, whole), 4096), (4096, (half,) * 4, 4096),
               (2048, (whole,) * 4, 1024)]
    cuda_off = [(4096, (half,), 4096), (4096, (half,), 262144), (2048, (half, half), 1024),
                (2048, (whole,) * 3, 1024), (4224, (half,) * 3, 4096), (4096, (half,) * 3, 4224),
                (2176, (whole,) * 4, 1024), (2048, (whole,) * 4, 1152)]
    rocm_on = [(2048, (whole,) * 3, 8192), (2048, (half,) * 4, 131072), (4096, (half,), 65536),
               (4096, (whole, 11), 65536)]
    rocm_off = [(4096, (whole,), 262144), (4096, (half,), 65408), (2048, (half, half), 4096),
                (2176, (whole,) * 3, 4096), (4096, (half,) * 4, 65408)]
    for hip, on, off in ((False, cuda_on, cuda_off), (True, rocm_on, rocm_off)):
        assert all(auto(hip, k, k2s, cols) for k, k2s, cols in on)
        assert not any(auto(hip, k, k2s, cols) for k, k2s, cols in off)


def test_epilogue_mode(runtime, ext, monkeypatch):
    assert ops.epilogue_mode() == "auto"
    for mode, want in (("off", [False, False]), ("auto", [False, True]), ("force", [True, True])):
        monkeypatch.setenv("VLLM_PQX_EPILOGUE", mode)
        assert ops.epilogue_mode() == mode and [ops.epilogue_enabled(auto) for auto in (False, True)] == want
    epilogue_ext(ext)
    layer, method = bf16_layer(runtime, monkeypatch, 3)
    method._is_cuda = True
    for bad in ("", "on", "AUTO", "1"):
        monkeypatch.setenv("VLLM_PQX_EPILOGUE", bad)
        # Refused at each call, by the eager path and the registered op, and at load.
        for run in (ops.epilogue_mode, lambda: method.apply(layer, bf16_input(2)),
                    lambda: bf16_op(method, bf16_input(2)), lambda: bf16_layer(runtime, monkeypatch, 1)):
            with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
                run()
    assert not ext.epilogue


def test_epilogue_plan_rocm_waves(monkeypatch):
    b, v = torch.zeros(8, 8, 48, dtype=torch.int16), torch.ones(128, dtype=torch.half)
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    rocm_ext, cuda_ext = (SimpleNamespace(info=lambda hip=hip: {"C": {"is_hip": hip}}) for hip in (1, 0))
    seen, warp = [], [64]

    def props(device):
        seen.append(device)
        return SimpleNamespace(warp_size=warp[0])

    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    want = ((128,), (6,), False)
    assert ops.epilogue_plan(rocm_ext, gpu, 128, [b], [v], [100]) is None
    warp[0] = 32
    assert ops.epilogue_plan(rocm_ext, gpu, 128, [b], [v], [100]) == want and seen == [gpu, gpu]
    # A CUDA build, and a ROCm build with a CPU device, never read the wave size.
    warp[0] = 64
    assert ops.epilogue_plan(cuda_ext, gpu, 128, [b], [v], [100]) == want
    assert ops.epilogue_plan(rocm_ext, cpu, 128, [b], [v], [100]) == want and seen == [gpu, gpu]
    for flagged in (SimpleNamespace(info=lambda: {"is_hip": 1}),
                    SimpleNamespace(_C=SimpleNamespace(info=lambda: {"is_hip": True}))):
        assert ops.ext_is_hip(flagged)
    assert not ops.ext_is_hip(SimpleNamespace()) and not ops.ext_is_hip(cuda_ext)
    # Each trellis is (k / 16, n_pad / 16, 8 * k2), with one svh for each trellis.
    for planes in (([b[:4]], [v]), ([b[..., :44]], [v]), ([b], [v[:64]]), ([b, b], [v])):
        assert ops.epilogue_plan(cuda_ext, cpu, 128, *planes, [100] * len(planes[0])) is None
    # ROCm "auto" takes 3 leaves with K <= 2048.
    assert ops.epilogue_plan(rocm_ext, cpu, 128, [b] * 3, [v] * 3, [128] * 3) == ((128,) * 3, (6,) * 3, True)


def test_epilogue_suh_dedup():
    a = torch.tensor([1.0, -0.0, 2.0], dtype=torch.half)
    b = a.clone()
    b[0] = 3
    zero = a.clone()
    zero[1] = 0.0
    nan = torch.tensor([0x7E00, 0x7E01], dtype=torch.int16).view(torch.half)
    for suhs, count, index in (([a, a.clone(), a.clone()], 1, [0, 0, 0]), ([a, b, a.clone()], 2, [0, 1, 0]),
                               ([a, zero, zero.clone()], 2, [0, 1, 1]),
                               ([nan[:1].clone(), nan[:1].clone(), nan[1:].clone()], 2, [0, 0, 1])):
        canonical = ops.canonical_suhs(suhs)
        unique, got = ops.dedup_suhs(canonical)
        assert len(unique) == count and got == index
        # Each canonical tensor is the first one of the same bits: +0.0 and -0.0, and two NaN payloads, differ.
        assert all(c is suhs[next(i for i, u in enumerate(suhs) if u.view(torch.int16).equal(t.view(torch.int16)))]
                   for c, t in zip(canonical, suhs))
        assert all(unique[i] is c for i, c in zip(got, canonical))
    # At run time only the address, shape and strides count: two views of the same bytes share one Hadamard.
    base = torch.ones(256, dtype=torch.half)
    unique, index = ops.dedup_suhs([base[:128], base[:128], base[128:]])
    assert len(unique) == 2 and index == [0, 0, 1]


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("mode", ["auto", "clamp", "off"])
def test_epilogue_eager(runtime, ext, monkeypatch, mode, count):
    epilogue_ext(ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    layer, method = bf16_layer(runtime, monkeypatch, count, mode)
    widths, n_pads, k2s = (100, 128, 128, 256)[:count], (128, 128, 128, 256)[:count], (6, 5, 8, 7)[:count]
    cols = tuple(itertools.accumulate(widths[:-1], initial=0))
    fns, suhs, index, *rest = method._epilogue
    assert fns == tuple(getattr(ext, name) for name in EPILOGUE_NAMES) and tuple(rest) == (cols, n_pads, k2s)
    # load() gives every leaf equal suh values in its own tensor, so the input Hadamard runs once for all leaves.
    assert len(suhs) == 1 and index == (0,) * count and all(u is suhs[0] for u in method._bf16_leaves[1])
    assert all(torch.equal(suhs[0].view(torch.int16), p.u.view(torch.int16)) for p in method.plan)
    assert method._multi_gemv_fn is ext.pqx_multi_gemv_bf16 and method._plan_ids is None
    bias = bf16_bias(sum(widths))
    cases = {m: bf16_input(m, m) for m in (1, 8, 9)}
    want = {(m, b is None): method.apply(layer, x, b) for m, x in cases.items() for b in (None, bias)}
    method._is_cuda = True
    for m, x in cases.items():
        for b in (None, bias):
            ext.epilogue.clear()
            ext.fused.clear()
            assert torch.equal(method.apply(layer, x, b), want[m, b is None])
            if m > ops.EPILOGUE_MAX_ROWS:
                assert not ext.epilogue and [call[0] for call in ext.fused] == ["multi"]
                continue
            # Two launches, with a scale only for "auto", and the bias of each leaf.
            calls = [("rescale", mode, m, 1, mode == "auto"),
                     ("stacked", m, widths, cols, (0,) * count, n_pads, k2s, mode == "auto", b is not None, False, 0)]
            assert ext.epilogue == calls and not ext.fused
            ext.epilogue.clear()
            assert torch.equal(bf16_op(method, x, mode, b), want[m, b is None]) and ext.epilogue == calls


@pytest.mark.parametrize("hip", [0, 1])
@pytest.mark.parametrize("count", [2, 3])
def test_epilogue_auto_layers(runtime, ext, monkeypatch, hip, count):
    epilogue_ext(ext)
    ext.info = lambda: {"C": {"is_hip": hip}}
    layer, method = bf16_layer(runtime, monkeypatch, count)
    # K = 128: 3 leaves with a 2.5-bit leaf take the epilogue on CUDA, and 3 leaves on ROCm.
    assert method._epilogue is not None and method._epilogue_auto == (count == 3)
    x = bf16_input(2)
    want = method.apply(layer, x)
    method._is_cuda = True
    for epilogue, used in (("auto", count == 3), ("force", True), ("off", False)):
        monkeypatch.setenv("VLLM_PQX_EPILOGUE", epilogue)
        for run in (lambda: method.apply(layer, x), lambda: bf16_op(method, x)):
            ext.epilogue.clear()
            ext.fused.clear()
            assert torch.equal(run(), want)
            assert len(ext.epilogue) == 2 * used and [call[0] for call in ext.fused] == ([] if used else ["multi"])


@pytest.mark.parametrize("case", ["one_bit", "eight_bit", "five", "missing", "rows"])
def test_epilogue_fallback(runtime, ext, monkeypatch, case):
    epilogue_ext(ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    if case == "missing":
        del ext.pqx_stacked_gemv_bf16_workspace_bytes
    if case.endswith("_bit"):
        specs = [leaf(3), leaf(1 if case == "one_bit" else 8)]
        layer = runtime.linear.MergedColumnParallelLinear()
        method = create(runtime, layer, specs, dtype=torch.bfloat16)
        for i, s in enumerate(specs):
            load(layer, s, i)
        method.process_weights_after_loading(layer)
    else:
        layer, method = bf16_layer(runtime, monkeypatch, 5 if case == "five" else 3)
    # Only the 9 rows of a layer that the epilogue serves leave it.
    assert (method._epilogue is None) == (case != "rows")
    x = bf16_input(9 if case == "rows" else 2)
    want = method.apply(layer, x)
    method._is_cuda = True
    ext.fused.clear()
    assert torch.equal(method.apply(layer, x), want) and not ext.epilogue
    # pqx_multi_gemv_bf16, or for 5 leaves one rescale and the unscale of each leaf.
    assert [call[0] for call in ext.fused] == (["rescale"] + ["unscale"] * 5 if case == "five" else ["multi"])
    if method._bf16_linear:
        ext.fused.clear()
        assert torch.equal(bf16_op(method, x), want) and not ext.epilogue
        assert [call[0] for call in ext.fused] == ["multi"]


def test_epilogue_scratch_and_capture(monkeypatch):
    for name in ("_GEMM_SCRATCH", "_BF16_SCRATCH", "_EPILOGUE_WORKSPACE"):
        monkeypatch.setattr(ops, name, {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
    calls, sizes = [], {1: 0, 2: 1024, 3: 2048, 4: 4096, 5: 512, 6: 512, 7: 1024, 8: 2048}

    def workspace(m, k, n_pads, k2s, device, ksplit):
        # Not monotonic in m: the rows of one block step at m = 5, which lowers the split.
        calls.append((m, k, n_pads, k2s, device, ksplit))
        return sizes[m]

    cpu, x = torch.device("cpu"), torch.zeros(8, 256, dtype=torch.bfloat16)
    planes = (2, workspace, (128, 256), (6, 5))
    live = ops.epilogue_scratch(x[:2], *planes, "auto")
    # One query of each row count, with the padded widths, the k2 and automatic split-K.
    assert calls == [(m, 256, [128, 256], [6, 5], 0, 0) for m in range(1, 9)]
    assert [t.shape for t in live] == [(2, 2, 256), (2, 2, 2), (2, 2), (256,)]
    assert all(t.dtype == torch.float32 and t.is_contiguous() and t.storage_offset() == 0 for t in live)
    assert len({t.untyped_storage().data_ptr() for t in live}) == 4
    # Each buffer holds 8 rows, and splitk_buf the largest workspace of any 1 to 8 rows (at m = 4).
    pool = ops._BF16_SCRATCH
    assert {key[0]: buf.numel() for key, buf in pool.items()} == {
        "a_had": 2 * 8 * 256, "sa_part": 2 * 8 * 2, "splitk": 4096 // 4, "scale": ops.MAX_DECODE_ROWS * 2}
    assert ops.epilogue_scratch(x[:1], *planes, "clamp")[2:] == (None, None)
    # In capture, every row count reuses the same buffers at offset 0, and nothing allocates.
    ids = {key: id(buf) for key, buf in pool.items()}
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("allocated in capture"))
    names = ("a_had", "sa_part", "scale", "splitk")
    for m in range(1, 9):
        got = ops.epilogue_scratch(x[:m], *planes, "auto")
        assert (got[3] is None) == (m == 1)
        assert [t.data_ptr() for t in got if t is not None] == [pool[n, cpu, 0].data_ptr() for n in names][:3 + (m > 1)]
    assert {key: id(buf) for key, buf in pool.items()} == ids and len(calls) == 8
    # 8 rows of a wider input, or of more suh tensors, need more a_had and sa_part than exist: refuse, and
    # allocate nothing.
    for args in ((torch.zeros(8, 384, dtype=torch.bfloat16), *planes), (x, 3, *planes[1:])):
        with pytest.raises(RuntimeError, match="not preallocated before graph capture"):
            ops.epilogue_scratch(*args, "auto")

    def bigger(m, k, n_pads, k2s, device, ksplit):
        return 8192

    # A larger workspace, or no scale buffer, gives None: the kernel then refuses rather than allocates.
    assert ops.epilogue_scratch(x[:2], 2, bigger, (128, 256), (6, 5), "auto")[3] is None
    del pool["scale", cpu, 0]
    seen = []
    fns = (lambda *args: seen.append(args[7]), lambda *args: seen.append((args[8], args[10])), bigger)
    out = ops.epilogue_gemv_bf16(fns, x[:2], ["b0", "b1"], ["u0", "u1"], [0, 1], ["v0", "v1"], [100, 256], [0, 100],
                                 (128, 256), (6, 5), "suh_abs", "suh_max", "auto", None)
    assert out.shape == (2, 356) and out.dtype == torch.bfloat16 and seen == [None, (None, None)]
    assert {key: id(buf) for key, buf in pool.items()} == {key: ids[key] for key in pool}
    assert not ops._GEMM_SCRATCH_RETIRED


def test_epilogue_warmup(runtime, ext, monkeypatch):
    for name in ("_GEMM_SCRATCH", "_BF16_SCRATCH", "_EPILOGUE_WORKSPACE"):
        monkeypatch.setattr(ops, name, {})
    monkeypatch.setattr(ops, "_GEMM_SCRATCH_RETIRED", [])
    epilogue_ext(ext)
    calls, sizes = [], {1: 0, 2: 1024, 3: 2048, 4: 4096, 5: 512, 6: 512, 7: 1024, 8: 2048}
    ext.pqx_stacked_gemv_bf16_workspace_bytes = (
        lambda m, k, n_pads, k2s, device=0, ksplit=0, num_sms=0: calls.append(m) or sizes[m])
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    layer, method = bf16_layer(runtime, monkeypatch, 3)
    keys = set()
    method.warmup(layer, (1, 2, 2, 0, 8, 9, 16, 144, 145), keys)
    method.warmup(layer, (2, 1), keys)
    # The epilogue warms each size it serves once, and pqx_multi_gemv_bf16 still warms every decode size.
    assert [call[2] for call in ext.epilogue if call[0] == "rescale"] == [1, 2, 8]
    assert [call[2] for call in ext.fused] == [1, 2, 8, 9, 16, 144]
    # The first epilogue call sized its scratch for 8 rows and for the largest workspace of 1 to 8 rows.
    cpu, pool = torch.device("cpu"), ops._BF16_SCRATCH
    assert calls[:8] == list(range(1, 9)) and pool["splitk", cpu, 0].numel() == 4096 // 4
    assert pool["a_had", cpu, 0].numel() == 8 * 128 and pool["sa_part", cpu, 0].numel() == 8
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "off")
    ext.epilogue.clear()
    method.warmup(layer, (1, 4), set())
    assert not ext.epilogue and [call[2] for call in ext.fused][-2:] == [1, 4]


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_epilogue_is_one_op(runtime, ext, vllm_ops, monkeypatch, backend):
    epilogue_ext(ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    layer, method = bf16_layer(runtime, monkeypatch, 3)
    assert method._epilogue is not None
    widths, flags = (100, 128, 128), (True,) * 3
    bias = bf16_bias(sum(widths))
    inputs = [bf16_input(m, m) for m in (2, 8, 9, ops.MAX_DECODE_ROWS + 1)]
    want = [method.apply(layer, x, bias) for x in inputs]
    method._is_cuda = True
    traced, graphs = compile_apply(method, layer)
    compiled = torch.compile(lambda x, b: method.apply(layer, x, b), backend=backend, fullgraph=True)
    for fn in (traced, compiled):
        for x, expected in zip(inputs, want):
            ext.epilogue.clear()
            ext.fused.clear()
            assert torch.equal(fn(x, bias), expected)
            # The epilogue for 1 to 8 rows, pqx_multi_gemv_bf16 for other decode rows, and the leaves for prefill.
            small = len(x) <= ops.EPILOGUE_MAX_ROWS
            assert len(ext.epilogue) == 2 * small
            assert ext.fused == ([] if small else fused_log("auto", len(x), widths, flags, True, True))
    graph, = graphs
    names = called(graph)
    assert names.count("pqx_bf16_linear_fwd") == 1, names
    assert set(names) <= {"pqx_bf16_linear_fwd", "reshape", "view", "size", "sym_size", "getitem"}, names


@pytest.mark.parametrize("case", ["mixed", "rates", "in_only", "k2_13"])
def test_epilogue_extended_rates(runtime, rates_ext, vllm_ops, monkeypatch, case):
    epilogue_ext(rates_ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    tail = {"mixed": [extended_leaf(4.5), extended_leaf(5.5)], "rates": [extended_leaf(4.5), extended_leaf(5.5)],
            "in_only": [extended_leaf(4.5, sides="in_only")], "k2_13": [extended_leaf(6.5)]}[case]
    specs = tail if case == "rates" else [leaf(3), *tail]
    layer = runtime.linear.MergedColumnParallelLinear()
    method = create(runtime, layer, specs, dtype=torch.bfloat16)
    for i, s in enumerate(specs):
        load(layer, s, i)
    method.process_weights_after_loading(layer)
    # Only in_out leaves of 1.5 to 6 bits: 4.5 and 5.5 bits, not 6.5 bits, and not an in_only rotation.
    serves = case in ("mixed", "rates")
    assert (method._epilogue is not None) == serves == method._bf16_linear
    bias = bf16_bias(method._total_out)
    inputs = [bf16_input(m, m) for m in (2, 9)]
    want = [method.apply(layer, x, bias) for x in inputs]
    method._is_cuda = True
    def eager(x):
        # Eager rows that the epilogue does not take keep the direct path of each leaf, not the registered op.
        with monkeypatch.context() as patch:
            patch.setattr(ops, "pqx_bf16_linear_fwd", lambda *args: pytest.fail("eager call of the registered op"))
            return method.apply(layer, x, bias)

    runs = [eager]
    if serves:
        k2s = tuple(int(2 * s.bits_per_weight) for s in specs)
        ids = tuple(p.ext_handle.plan_id if p.rates else 0 for p in method.plan)
        assert method._plan_ids == ids and all(ids[-2:]) and method._multi_gemv_fn is None
        assert method._epilogue[4:] == ((128,) * len(specs), k2s)
        fn, graphs = compile_apply(method, layer)
        runs.append(lambda x: fn(x, bias))
    for run in runs:
        for x, expected in zip(inputs, want):
            rates_ext.epilogue.clear()
            assert torch.equal(run(x), expected)
            # Two launches for rows that the epilogue serves; else each ExtRatesPlan serves its own leaf.
            assert len(rates_ext.epilogue) == 2 * (serves and len(x) <= ops.EPILOGUE_MAX_ROWS)
    if serves:
        graph, = graphs
        assert called(graph).count("pqx_bf16_linear_fwd") == 1
    if case == "mixed":
        rates_ext.calls.clear()
        rates_ext.epilogue.clear()
        for plan in rates_ext.plans:
            plan.calls.clear()
        method.warmup(layer, (1, 8, 16), set())
        # With no pqx_multi_gemv_bf16, exl3_gemm warms every decode size, and one row warms the stream's
        # ExtRatesPlan scratch for both same-shape plans.
        assert [call[2] for call in rates_ext.calls] == [1, 8, 16]
        assert [[call[:2] for call in plan.calls] for plan in rates_ext.plans] == [[("gemv", 1)], []]
        assert [call[2] for call in rates_ext.epilogue if call[0] == "rescale"] == [1, 8]


def test_epilogue_fits_uses_actual_row_count():
    # K=128, k2=3, width=n_pad=2**28 fits native int32 bounds for M=1..7 and overflows only at M=8.
    assert ops.epilogue_fits(128, (2**28,), (3,), (2**28,))
    assert [ops.epilogue_fits(128, (2**28,), (3,), (2**28,), m=m) for m in range(1, 9)] == [True] * 7 + [False]
    assert ops.epilogue_max_rows((2**28,)) == 7 and ops.epilogue_max_rows((2**28 - 1,)) == 8
    assert not any(ops.epilogue_fits(128, (128,), (6,), (128,), m=m) for m in (0, 9, True))
    assert not any(ops.epilogue_fits(128, (128,), (6,), (128,), num_suh=n) for n in (0, 5, True))


def test_epilogue_suh_dedup_and_operand_checks(ext, monkeypatch):
    epilogue_ext(ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    b = torch.zeros(8, 8, 48, dtype=torch.int16)
    u = torch.ones(128, dtype=torch.half)
    v = torch.ones(128, dtype=torch.half)
    suh_abs, suh_max, suh_norm = torch.ones(128), torch.tensor(1.0), torch.ones(128)
    # Same address, shape and strides with different dtype or neg view must not collapse in dedup_suhs.
    for bad_u in (u.view(torch.bfloat16), torch._neg_view(u)):
        unique, index = ops.dedup_suhs([u, bad_u])
        assert len(unique) == 2 and index == [0, 1]
    misaligned_u = torch.empty(129, dtype=torch.half)[1:]
    non_contig_u = torch.ones(256, dtype=torch.half)[::2]
    misaligned_b = torch.empty(b.numel() + 1, dtype=torch.int16)[1:].view_as(b)
    x = bf16_input(2)
    base = dict(x=x, trellises=[b, b], suhs=[u, u], svhs=[v, v], widths=[128, 128], ks=[3.0, 3.0],
                fp32_flags=[True, True], int8_prefills=[False, False], suh_abs=suh_abs, suh_max=suh_max,
                suh_norm=suh_norm, mode="auto", bias=None)
    assert ops.pqx_bf16_linear_fwd(**base).shape == (2, 256) and len(ext.epilogue) == 2
    ext.epilogue.clear()
    bad_cases = [
        dict(suhs=[u, u.view(torch.bfloat16)]),
        dict(suhs=[u, torch._neg_view(u)]),
        dict(suhs=[u, misaligned_u]),
        dict(suhs=[u, non_contig_u]),
        dict(suhs=[u, u[:64]]),
        dict(suhs=[u, u.to("meta")]),
        dict(ks=[3.0, 4.0]),
        dict(trellises=[b, misaligned_b]),
        dict(trellises=[b, torch._neg_view(b)]),
        dict(trellises=[b, torch.zeros(8, 8, 72, dtype=torch.int16)], ks=[3.0, 4.5]),
        dict(svhs=[v, torch._neg_view(v)]),
        dict(svhs=[v, v.view(torch.bfloat16)]),
    ]
    for overrides in bad_cases:
        kw = base | overrides
        with pytest.raises(ValueError):
            ops.pqx_bf16_linear_fwd(**kw)
    assert not ext.epilogue


def test_epilogue_ext_rates_plan_validation(rates_ext, monkeypatch):
    epilogue_ext(rates_ext)
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "force")
    b1, b2 = torch.zeros(8, 8, 72, dtype=torch.int16), torch.zeros(8, 8, 72, dtype=torch.int16)
    u1, u2 = torch.ones(128, dtype=torch.half), torch.ones(128, dtype=torch.half)
    v1, v2 = torch.ones(128, dtype=torch.half), torch.ones(128, dtype=torch.half)
    h1 = ops.prepare_ext_rates(b1, u1, v1, 4.5, 128, 128, sides="in_out")
    h2 = ops.prepare_ext_rates(b2, u2, v2, 4.5, 128, 128, sides="in_out")
    h_in_only = ops.prepare_ext_rates(b1, u1, v1, 4.5, 128, 128, sides="in_only")
    h_wide = ops.prepare_ext_rates(b1, u1.bfloat16(), v1.bfloat16(), 4.5, 128, 128, sides="in_out", wide=True)
    suh_abs, suh_max, suh_norm = torch.ones(128), torch.tensor(1.0), torch.ones(128)
    for m in (0, 2, 9):
        out = ops.pqx_bf16_linear_fwd(bf16_input(m), [b1, b2], [u1, u2], [v1, v2], [128, 128], [4.5, 4.5],
                                      [True, True], [False, False], suh_abs, suh_max, suh_norm, "auto", None,
                                      [h1.plan_id, h2.plan_id])
        assert out.shape == (m, 256)
    rates_ext.epilogue.clear()
    bad_two_leaf = [
        dict(plan_ids=[h2.plan_id, h1.plan_id]),
        dict(trellises=[b1.clone(), b2]),
        dict(svhs=[v1.clone(), v2]),
        dict(suhs=[u1.clone(), u2]),
        dict(ks=[5.5, 4.5]),
        dict(widths=[100, 128]),
        dict(plan_ids=[h_in_only.plan_id, h2.plan_id]),
        dict(plan_ids=[h_wide.plan_id, h2.plan_id]),
        dict(plan_ids=[-1, h2.plan_id]),
        dict(plan_ids=[True, h2.plan_id]),
        dict(plan_ids=[False, h2.plan_id]),
        dict(plan_ids=[999999, h2.plan_id]),
        dict(plan_ids=[0, h2.plan_id]),
    ]
    for m in (0, 2, 9):
        x = bf16_input(m)
        for overrides in bad_two_leaf:
            kw = dict(x=x, trellises=[b1, b2], suhs=[u1, u2], svhs=[v1, v2], widths=[128, 128], ks=[4.5, 4.5],
                      fp32_flags=[True, True], int8_prefills=[False, False], suh_abs=suh_abs, suh_max=suh_max,
                      suh_norm=suh_norm, mode="auto", bias=None, plan_ids=[h1.plan_id, h2.plan_id])
            kw.update(overrides)
            with pytest.raises(ValueError):
                ops.pqx_bf16_linear_fwd(**kw)
    # Alias registration verifies exact bits and rejects mismatched suh.
    with pytest.raises(ValueError, match="suh alias mismatch"):
        ops.register_ext_rates_suh_alias(h2, u1 * 2)
    ops.register_ext_rates_suh_alias(h2, u1)
    assert ops.pqx_bf16_linear_fwd(bf16_input(2), [b1, b2], [u1, u1], [v1, v2], [128, 128], [4.5, 4.5],
                                   [True, True], [False, False], suh_abs, suh_max, suh_norm, "auto", None,
                                   [h1.plan_id, h2.plan_id]).shape == (2, 256)
    rates_ext.epilogue.clear()
    # Expired plan_id must fail identically at M=0, M=2 (force epilogue), and M=9.
    expired_id = h1.plan_id
    del h1
    rates_ext.plans.clear()
    gc.collect()
    assert expired_id not in ops._EXT_RATES_PLANS
    for m in (0, 2, 9):
        with pytest.raises(ValueError, match="ExtRatesPlan handle"):
            ops.pqx_bf16_linear_fwd(bf16_input(m), [b1], [u1], [v1], [128], [4.5], [True], [False],
                                    suh_abs, suh_max, suh_norm, "auto", None, [expired_id])
    assert not rates_ext.epilogue


def test_epilogue_invalid_mode_never_falls_back(runtime, ext, vllm_ops, monkeypatch):
    epilogue_ext(ext)
    layer_ok, method_ok = bf16_layer(runtime, monkeypatch, 3)
    layer_five, method_five = bf16_layer(runtime, monkeypatch, 5)
    layer_fp16 = runtime.linear.ReplicatedLinear()
    s_fp16 = leaf(3)
    method_fp16 = create(runtime, layer_fp16, [s_fp16], dtype=torch.half)
    load(layer_fp16, s_fp16)
    method_fp16.process_weights_after_loading(layer_fp16)
    layer_one = runtime.linear.MergedColumnParallelLinear()
    specs_one = [leaf(3), leaf(1)]
    method_one = create(runtime, layer_one, specs_one, dtype=torch.bfloat16)
    for i, s in enumerate(specs_one):
        load(layer_one, s, i)
    method_one.process_weights_after_loading(layer_one)
    method_ok._is_cuda = method_five._is_cuda = method_one._is_cuda = True
    torch._dynamo.reset()
    compiled = torch.compile(lambda x: method_ok.apply(layer_ok, x), backend="eager", fullgraph=True)
    # Warm compiled graph while mode is valid.
    assert compiled(bf16_input(2)).shape == (2, method_ok._total_out)
    ext.epilogue.clear()
    ext.fused.clear()
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "AUTO")
    # Eligible layer: M=0, M=2, M=9 (fallback), M=145 (prefill), CPU, compiled, and warmup all fail closed.
    for m in (0, 2, 9, ops.MAX_DECODE_ROWS + 1):
        x = bf16_input(m)
        for run in (lambda x=x: method_ok.apply(layer_ok, x), lambda x=x: bf16_op(method_ok, x),
                    lambda x=x: compiled(x)):
            with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
                run()
    torch._dynamo.reset()
    method_ok._is_cuda = False
    with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
        method_ok.apply(layer_ok, bf16_input(2))
    # Ineligible geometries (5 leaves, 1-bit, FP16) and missing kernels also refuse invalid runtime setting.
    for layer, method, x in ((layer_five, method_five, bf16_input(2)), (layer_five, method_five, bf16_input(0)),
                             (layer_one, method_one, bf16_input(2)), (layer_one, method_one, bf16_input(9)),
                             (layer_fp16, method_fp16, torch.ones(2, 128, dtype=torch.half))):
        with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
            method.apply(layer, x)
        with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
            method.warmup(layer, (1, 2), set())
    del ext.pqx_stacked_gemv_bf16_workspace_bytes
    for m in (0, 2, 9):
        with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
            bf16_op(method_ok, bf16_input(m))
    assert not ext.epilogue and not ext.fused


@pytest.mark.parametrize(
    ("case", "backend"),
    [
        ("five", "eager"),
        ("five", "aot_eager"),
        ("gain", "eager"),
        ("gain", "aot_eager"),
        ("fp16_gemm", "eager"),
        ("fp16_ext_rates", "eager"),
        ("fp16_reconstruct", "eager"),
    ],
)
def test_compiled_fallback_rejects_invalid_epilogue_mode(runtime, rates_ext, vllm_ops, monkeypatch, case, backend):
    epilogue_ext(rates_ext)
    if case == "five":
        layer, method = bf16_layer(runtime, monkeypatch, 5)
        dtype = torch.bfloat16
    elif case == "gain":
        layer = runtime.linear.MergedColumnParallelLinear()
        specs = [leaf(3), rtq1_leaf(2.5)]
        method = create(runtime, layer, specs, dtype=torch.bfloat16)
        load(layer, specs[0], 0)
        load(layer, specs[1], 1, scales=(torch.ones(128, dtype=torch.bfloat16) * 2,
                                         torch.ones(128, dtype=torch.bfloat16) * 3))
        method.process_weights_after_loading(layer)
        assert method.plan[1].has_gain
        dtype = torch.bfloat16
    else:
        layer = runtime.linear.ReplicatedLinear()
        if case == "fp16_reconstruct":
            spec = rtq1_leaf(2.5)
            spec.rotation["sides"] = "in_only"
            spec.rotation["scale_dtype"] = "fp16"
        else:
            spec = leaf(3) if case == "fp16_gemm" else extended_leaf(4.5)
        method = create(runtime, layer, [spec], dtype=torch.half)
        load(layer, spec)
        method.process_weights_after_loading(layer)
        assert (method.plan[0].path == "reconstruct") == (case == "fp16_reconstruct")
        dtype = torch.half
    recon_calls = []
    if case == "fp16_reconstruct":
        def fake_reconstruct(x, trellis, suh, svh, *, sides):
            recon_calls.append((x.shape[0], sides))
            return x.new_zeros((x.shape[0], svh.numel()), dtype=torch.float32)

        monkeypatch.setattr(ops, "reconstruct_rotated_forward", fake_reconstruct)
    assert not method._bf16_linear
    method._is_cuda = True
    torch._dynamo.reset()
    compiled = torch.compile(lambda x: method.apply(layer, x), backend=backend, fullgraph=True, dynamic=False)

    def make_x(m):
        x = bf16_input(m, m) if dtype == torch.bfloat16 else torch.ones(m, 128, dtype=torch.half)
        if m >= 2:
            torch._dynamo.mark_dynamic(x, 0)
        return x

    # Warm the compiled fallback graph while VLLM_PQX_EPILOGUE is valid.
    for m in (2, ops.MAX_DECODE_ROWS + 1):
        assert compiled(make_x(m)).shape == (m, method._total_out)
    rates_ext.calls.clear()
    rates_ext.epilogue.clear()
    rates_ext.fused.clear()
    recon_calls.clear()
    for plan in rates_ext.plans:
        plan.calls.clear()
    monkeypatch.setenv("VLLM_PQX_EPILOGUE", "AUTO")
    # Every compiled fallback invocation (decode, prefill, and zero-row) must reject an invalid mode with zero kernels.
    for m in (0, 2, ops.MAX_DECODE_ROWS + 1):
        with pytest.raises(ValueError, match="VLLM_PQX_EPILOGUE"):
            compiled(make_x(m))
    assert not rates_ext.calls and not rates_ext.epilogue and not rates_ext.fused and not recon_calls
    assert all(not plan.calls for plan in rates_ext.plans)
    torch._dynamo.reset()


def _moe_runtime(monkeypatch, kernels):
    ext = SimpleNamespace(**kernels)
    monkeypatch.setattr(ops, "get_ext", lambda: ext)
    return ext


def test_moe_fused_mode_is_validated_at_each_call(monkeypatch, runtime):
    _moe_runtime(monkeypatch, {})
    ops.register_custom_ops()
    for mode in ops.MOE_FUSED_MODES:
        monkeypatch.setenv("VLLM_PQX_MOE_FUSED", mode)
        assert ops.moe_fused_mode() == mode
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "on")
    empty = torch.empty((0, 128), dtype=torch.bfloat16)
    ids = torch.empty((0, 2), dtype=torch.long)
    calls = (lambda: ops.moe_fused_mode(),
             lambda: runtime.custom["pqx_moe_bf16_prep_fwd"][0](empty, ids, ids.float(), torch.arange(4), 4, 0),
             lambda: runtime.custom["pqx_moe_swiglu_clamp_fwd"][0](empty.float(), empty.float(), "separate", 0.0,
                                                                   None, None, None, 0, ""),
             lambda: runtime.custom["pqx_moe_weighted_reduce_bf16_fwd"][0](empty.float(), ids, None, None, True,
                                                                           None, None, 0))
    for call in calls:
        with pytest.raises(ValueError, match="Invalid VLLM_PQX_MOE_FUSED=on"):
            call()
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "force")
    with pytest.raises(RuntimeError, match="force but pqx_ext cannot serve pqx_moe_bf16_prep"):
        calls[1]()
    monkeypatch.setattr(ops, "get_ext", lambda: (_ for _ in ()).throw(ImportError("no pqx_ext")))
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "auto")
    assert ops.moe_fused_fn("pqx_moe_bf16_prep", torch.device("cpu")) is None


def test_moe_fused_supported_needs_32_lane_rocm_waves(monkeypatch):
    cuda = torch.device("cuda", 0)
    for hip, lanes, want in ((False, 64, True), (True, 32, True), (True, 64, False)):
        monkeypatch.setattr(ops, "ext_is_hip", lambda ext, hip=hip: hip)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda device, lanes=lanes: SimpleNamespace(warp_size=lanes))
        assert ops.moe_fused_supported(object(), cuda) is want
    assert ops.moe_fused_supported(object(), torch.device("cpu"))
    kernels = ops.fused_moe_kernels(SimpleNamespace(pqx_moe_bf16_prep=len, pqx_moe_swiglu_clamp=3))
    assert kernels == {"pqx_moe_bf16_prep": len, "pqx_moe_swiglu_clamp": None, "pqx_moe_weighted_reduce_bf16": None}


def test_moe_bf16_prep_fallback_clamps_pads_and_maps():
    x = torch.tensor([[1.5, 7e4, -1e38, float("nan")], [0.25, -0.5, 2.0, 65504.0]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3, -1], [5, 2, 1]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.25, 1.0], [0.0, 1.0 / 3, 2.0]])
    g2l = torch.tensor([1, -1, 0, 2, 7])
    x16, sel, rw = ops.moe_bf16_prep(None, x, ids, w, g2l, 3)
    assert x16.shape == (2, 128) and x16.dtype == torch.half and not x16[:, 4:].any()
    want = x.float().clamp(-65504.0, 65504.0).half()
    assert torch.equal(x16[:, :4].view(torch.int16), want.view(torch.int16))
    assert sel.tolist() == [[1, 2, -1], [-1, 0, -1]] and torch.equal(rw, w.half())
    buf = torch.empty(64, dtype=torch.int64)
    with pytest.raises(ValueError, match="out_sel overlaps out_x16"):
        ops.moe_bf16_prep(None, x, ids, w, g2l, 3, out_x16=buf.view(torch.half).view(2, 128), out_sel=buf[:6].view(2, 3))
    with pytest.raises(ValueError, match="hi=100"):
        ops.moe_bf16_prep(None, x, ids, w, g2l, 3, 100)
    with pytest.raises(ValueError, match="local_e=6"):
        ops.moe_bf16_prep(None, x, ids, w, g2l, 6)


def test_moe_swiglu_clamp_fallback_is_pre_silu_and_keeps_nan():
    g = torch.tensor([[20.0, float("nan"), 0.5], [3.0, -2.0, 30.0]])
    u = torch.tensor([[9.875, 1.0, float("nan")], [-12.0, 0.5, 1.0]])
    for limit in (10.0, 1.0):
        gc, uc = torch.where(g > limit, limit, g), u.clamp(-limit, limit)
        pre = (gc / (1 + torch.exp(-gc)) * uc).bfloat16()
        post = (torch.minimum(g / (1 + torch.exp(-g)), torch.tensor(limit)) * uc).bfloat16()
        assert not torch.equal(pre[0, :1], post[0, :1])
        for layout, gate, up in (("separate", g, u), ("concat", torch.cat((g, u), 1), None),
                                 ("interleave", torch.stack((g, u), 2).flatten(1), None)):
            y = ops.moe_swiglu_clamp(None, gate, up, layout=layout, limit=limit, out_dtype="bfloat16")
            assert y.shape == (2, 128) and y.dtype == torch.bfloat16 and not y[:, 3:].any()
            assert torch.equal(y[:, :3].view(torch.int16), pre.view(torch.int16))
    assert ops.moe_swiglu_clamp(None, g, u, limit=10.0, out_dtype="bfloat16")[0, 0].item() == 98.5
    w = torch.tensor([2.0, 0.5], dtype=torch.bfloat16)
    y = ops.moe_swiglu_clamp(None, g, u, slot_w=w, i_pad=256)
    assert y.shape == (2, 256) and y.dtype == torch.half
    want = (w.float()[:, None] * (g / (1 + torch.exp(-g)) * u)).half()
    assert torch.equal(y[:, :3].view(torch.int16), want.view(torch.int16))
    for limit in (-1.0, math.inf, math.nan, 1e-50, 1e39, True):
        with pytest.raises(ValueError, match="limit="):
            ops.moe_swiglu_clamp(None, g, u, limit=limit)
    with pytest.raises(ValueError, match="refuses up"):
        ops.moe_swiglu_clamp(None, g, u, layout="concat")
    with pytest.raises(ValueError, match="sel and down_suh go together"):
        ops.moe_swiglu_clamp(None, g, u, sel=torch.zeros(2, dtype=torch.long))
    out = torch.empty((2, 128))
    with pytest.raises(ValueError, match="out overlaps gate"):
        ops.moe_swiglu_clamp(None, out.view(torch.half)[:, :3], u.half(), out=out.view(torch.half)[:, :128])


def test_moe_weighted_reduce_bf16_fallback_matches_slot_order_sum():
    torch.manual_seed(0)
    m, topk, h = 3, 4, 100
    eo = torch.randn(m * topk + 2, 128)
    sel = torch.tensor([[0, 1, -1, 2], [3, 0, 1, 1], [-1, -1, 0, 2]])
    rw = torch.tensor([[0.5, 0.25, 9.0, 0.0], [1.0, 0.5, 0.25, 0.125], [1.0, 1.0, 2.0, 0.5]], dtype=torch.half)
    slot_map = torch.arange(m * topk).view(m, topk).flip(1).contiguous()
    slot_map[2, 3] = 99
    scale = torch.tensor([[2.0, 0.5], [1.0, 4.0], [1.0, 1.0]])
    shared = torch.randn(m, h).bfloat16()
    y = ops.moe_weighted_reduce_bf16(None, eo, sel, rw, slot_map=slot_map, scale=scale, shared=shared,
                                     hidden_size=h)
    want = torch.zeros(m, h)
    for i in range(m):
        for k in range(topk):
            if sel[i, k] >= 0 and rw[i, k] != 0:
                row = int(slot_map[i, k])
                want[i] += rw[i, k].float() * (eo[row, :h] if row < len(eo) else math.nan)
    want = (want * scale[:, :1]) * scale[:, 1:] + shared.float()
    assert y.dtype == torch.bfloat16 and y.shape == (m, h)
    assert torch.equal(y[:2].view(torch.int16), want[:2].bfloat16().view(torch.int16)) and y[2].isnan().all()
    pre = ops.moe_weighted_reduce_bf16(None, eo, sel, pre_weighted=True, hidden_size=h)
    want = torch.zeros(m, h)
    for i in range(m):
        for k in range(topk):
            if sel[i, k] >= 0:
                want[i] += eo[i * topk + k, :h]
    assert torch.equal(pre.view(torch.int16), want.bfloat16().view(torch.int16))
    with pytest.raises(ValueError, match="pre_weighted refuses rw"):
        ops.moe_weighted_reduce_bf16(None, eo, sel, rw, pre_weighted=True)
    with pytest.raises(ValueError, match="rw is required"):
        ops.moe_weighted_reduce_bf16(None, eo, sel)
    out = eo[:m, :h].clone().bfloat16()
    with pytest.raises(ValueError, match="out overlaps shared"):
        ops.moe_weighted_reduce_bf16(None, eo, sel, rw, shared=out, out=out)


def test_moe_fused_ops_pass_outputs_to_native_kernels(monkeypatch, runtime):
    seen = {}

    def record(name):
        def fn(*args):
            seen[name] = args
        return fn

    _moe_runtime(monkeypatch, {n: record(n) for n in ops.MOE_FUSED_KERNELS})
    ops.register_custom_ops()
    x = torch.randn(2, 100).bfloat16()
    ids = torch.tensor([[0, 1], [1, 0]])
    x16, sel, rw = runtime.custom["pqx_moe_bf16_prep_fwd"][0](x, ids, ids.float(), torch.arange(2), 2, 0)
    args = seen["pqx_moe_bf16_prep"]
    assert args[5] == 128 and args[6] is x16 and args[7] is sel and args[8] is rw and x16.data_ptr() % 16 == 0
    y = runtime.custom["pqx_moe_swiglu_clamp_fwd"][0](x.float(), x.float(), "separate", 10.0, None, None, None, 0,
                                                      "bfloat16")
    assert seen["pqx_moe_swiglu_clamp"][-1] is y and y.shape == (2, 128) and y.dtype == torch.bfloat16
    z = runtime.custom["pqx_moe_weighted_reduce_bf16_fwd"][0](torch.randn(4, 128), ids, None, None, True, None,
                                                              None, 100)
    assert seen["pqx_moe_weighted_reduce_bf16"][-1] is z and z.shape == (2, 100)
    seen.clear()
    monkeypatch.setenv("VLLM_PQX_MOE_FUSED", "off")
    x16, sel, _ = runtime.custom["pqx_moe_bf16_prep_fwd"][0](x, ids, ids.float(), torch.arange(2), 2, 0)
    assert not seen and sel.tolist() == ids.tolist()


def test_moe_fused_r1_contract_guards_and_fallbacks(monkeypatch):
    # P0: overlapping 2D output rows and non-FP16/BF16 inferred SwiGLU out dtype are refused.
    raw = torch.zeros(256, dtype=torch.half)
    overlap_swiglu = raw.as_strided((2, 128), (4, 1))
    g, u = torch.ones((2, 4), dtype=torch.float32), torch.ones((2, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="row stride"):
        ops.moe_swiglu_clamp(None, g, u, out=overlap_swiglu)
    with pytest.raises(ValueError, match="out must be"):
        ops.moe_swiglu_clamp(None, g, u, out=torch.empty((2, 128), dtype=torch.float32))
    eo = torch.ones((4, 16), dtype=torch.float32)
    sel = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    rw = torch.ones((2, 2), dtype=torch.half)
    overlap_red = torch.zeros(64, dtype=torch.bfloat16).as_strided((2, 16), (4, 1))
    with pytest.raises(ValueError, match="row stride"):
        ops.moe_weighted_reduce_bf16(None, eo, sel, rw, out=overlap_red)
    # P1: empty reduction (M=0, rw=None, pre_weighted=False) and M>0 with eo_rows=0 and slot_map match native.
    empty_red = ops.moe_weighted_reduce_bf16(None, eo, torch.empty((0, 2), dtype=torch.int64), None,
                                             pre_weighted=False, hidden_size=16)
    assert empty_red.shape == (0, 16) and empty_red.dtype == torch.bfloat16
    zero_eo = torch.empty((0, 16), dtype=torch.float32)
    sel_mix = torch.tensor([[-1, -1], [0, -1]], dtype=torch.int64)
    smap = torch.zeros((2, 2), dtype=torch.int64)
    out_zero_eo = ops.moe_weighted_reduce_bf16(None, zero_eo, sel_mix, rw, slot_map=smap, hidden_size=16)
    assert (out_zero_eo[0] == 0).all() and out_zero_eo[1].isnan().all()
    # P1: FP16 prep copies infinities unchanged (matching native csrc), while BF16 clamps.
    x_f16 = torch.tensor([[float("inf"), float("-inf"), 1.5, float("nan")]], dtype=torch.half)
    ids1 = torch.tensor([[0, 1]], dtype=torch.int64)
    w1 = torch.ones((1, 2), dtype=torch.half)
    x16_f, _, _ = ops.moe_bf16_prep(None, x_f16, ids1, w1, torch.arange(2), 2)
    assert torch.equal(x16_f[:, :4].view(torch.int16), x_f16.view(torch.int16))
    # P1: moe_swiglu_limit performs pure-host scalar conversion (no tensor allocation or device sync).
    with monkeypatch.context() as patch:
        patch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("tensor created in moe_swiglu_limit"))
        assert ops.moe_swiglu_limit(10.0) == 10.0 and ops.moe_swiglu_limit(0.0) == 0.0
    # P1: down_suh fallback computes normalized had128(v * down_suh[sel]) and zeros inactive rows (even with NaN).
    g_h = torch.tensor([[1.0, 2.0, -0.5, 0.25], [float("nan"), 1.0, 1.0, 1.0]])
    u_h = torch.tensor([[0.5, -1.0, 2.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    suh = torch.ones((2, 128), dtype=torch.half)
    suh[0, 1] = -2.0
    sel_h = torch.tensor([0, -1], dtype=torch.int64)
    y_h = ops.moe_swiglu_clamp(None, g_h, u_h, limit=10.0, sel=sel_h, down_suh=suh, out_dtype="float16")
    assert y_h.shape == (2, 128) and y_h.dtype == torch.half and not y_h[1].any() and not y_h[1].isnan().any()
    # Applying had128 twice recovers the scaled vector (H_128^2 = I).
    v0 = torch.zeros(128, dtype=torch.float32)
    v0[:4] = (torch.nn.functional.silu(g_h[0]) * u_h[0]) * suh[0, :4].float()
    recovered = ops._had128(y_h[0].float())
    assert torch.allclose(recovered, v0, atol=5e-3, rtol=5e-3)


def test_moe_swiglu_r2_neg_inf_and_independent_hadamard():
    # R2 P1: -Inf gate (e.g. FP16 overflow -70000.0) must produce NaN (matching native -Inf/Inf), not 0.
    g_ninf = torch.tensor([[-70000.0], [-70000.0]]).half()
    u_ones = torch.ones_like(g_ninf)
    for limit in (0.0, 10.0):
        y = ops.moe_swiglu_clamp(None, g_ninf[:1], u_ones[:1], limit=limit)
        assert y[0, 0].isnan().item() and not y[0, 1:].any() and not y[0, 1:].isnan().any()
    suh_ones = torch.ones((1, 128), dtype=torch.half)
    y_had = ops.moe_swiglu_clamp(None, g_ninf, u_ones, limit=10.0, sel=torch.tensor([0, -1], dtype=torch.int64),
                                 down_suh=suh_ones, out_dtype="float16")
    assert y_had[0].isnan().all() and not y_had[1].any() and not y_had[1].isnan().any()
    # Finite large negative gates underflow exp(-g) -> Inf and still give finite zero (no spurious NaN).
    g_neg = torch.tensor([[-100.0, -200.0]], dtype=torch.float32)
    y_neg = ops.moe_swiglu_clamp(None, g_neg, torch.ones_like(g_neg), limit=10.0)
    assert (y_neg[0, :2] == 0).all() and not y_neg[0, :2].isnan().any()
    # Independent Sylvester Hadamard matrix reference H_128 = H_2^(x7) / sqrt(128) (does not call ops._had128).
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    h128 = h2
    for _ in range(6):
        h128 = torch.kron(h128, h2)
    h128 = h128 / math.sqrt(128.0)
    g = torch.Generator().manual_seed(7)
    gate = (torch.randn(2, 19, generator=g) * 3.0).float()
    up = (torch.randn(2, 19, generator=g) * 2.0).float()
    suh = (torch.randint(0, 2, (3, 128), generator=g) * 2 - 1).half() * 0.75
    sel = torch.tensor([2, 0], dtype=torch.int64)
    got = ops.moe_swiglu_clamp(None, gate, up, limit=10.0, sel=sel, down_suh=suh, out_dtype="float16")
    gc, uc = torch.where(gate > 10.0, 10.0, gate).double(), up.clamp(-10.0, 10.0).double()
    v = torch.zeros(2, 128, dtype=torch.float64)
    v[:, :19] = (gc / (1.0 + torch.exp(-gc))) * uc
    ref = ((v * suh[sel].double()) @ h128.T).half()
    assert torch.allclose(got.float(), ref.float(), atol=2e-3, rtol=2e-3)
