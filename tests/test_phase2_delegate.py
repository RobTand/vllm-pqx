import json
import math
import struct
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_pqx import delegate, hints, ring, spec_ext as spec


@pytest.mark.parametrize("declared,required,supported,profile,error", [
    (["future"], [], ["future"], "pqx-1.0", "unknown"),
    ([], ["custom_rotation"], ["custom_rotation"], "pqx-1.0", "undeclared"),
    (["period16_mask"], [], [], "pqx-1.0", "unsupported"),
    (["pad_tensors"], [], ["pad_tensors"], "exllamav3-1.7-strict", "strict"),
    ("bf16_scales", [], [], "pqx-1.0", "invalid"),
    ([True], [], [], "pqx-1.0", "invalid"),
    ([], [], [], "other", "compat_profile"),
])
def test_tokens(declared, required, supported, profile, error):
    all_tokens = spec.RESERVED_MUST_UNDERSTAND_TOKENS
    assert spec.validate_extended_tokens(list(all_tokens), all_tokens, all_tokens, "pqx-1.0") == all_tokens
    assert not spec.validate_extended_tokens([], [], [], "exllamav3-1.7-strict")
    with pytest.raises(ValueError, match=error):
        spec.validate_extended_tokens(declared, required, supported, profile)


def periodic(**changes):
    args = dict(name="linear", bits_per_weight=2.5, ka=2, period16_mask=0xAAAA,
                rotation=spec.DEFAULT_TRELLIS_ROTATION, trellis_suffix="trellis", tile_words=40)
    return spec.validate_trellis_ext_leaf(**(args | changes))


@pytest.mark.parametrize("k", [4.5, 5.5, 6.5])
def test_extended_rates(k):
    args = dict(bits_per_weight=k, ka=int(k), tile_words=int(16 * k))
    with pytest.raises(ValueError, match="ext.trellis"):
        periodic(**args)
    args["trellis_suffix"] = ".ext.trellis"
    with pytest.raises(NotImplementedError, match="extended_half_rates"):
        periodic(**args)
    plan = periodic(**args, available_backends={"extended_half_rates"})
    assert plan.required_tokens == {"extended_half_rates"} and plan.execution_path == "fused"


@pytest.mark.parametrize("changes,field", [
    ({"ka": True}, "ka"), ({"ka": 2.0}, "ka"), ({"bits_per_weight": True}, "bits_per_weight"),
    ({"period16_mask": -1}, "period16_mask"), ({"period16_mask": True}, "period16_mask"),
    ({"period16_mask": 65536}, "period16_mask"), ({"tile_words": True}, "tile_words"),
    ({"tile_words": 40.0}, "tile_words"), ({"period16_mask": 1}, "tile_words"),
    ({"bits_per_weight": 2.25}, "bits_per_weight"), ({"trellis_suffix": "ext.trellis"}, "trellis"),
    ({"period16_mask": 0x5555}, "ext.trellis"),
])
def test_periodic_fields(changes, field):
    assert periodic().required_tokens == set()
    with pytest.raises(ValueError, match=field):
        periodic(**changes)


def test_canonical_masks():
    masks = spec.CANONICAL_PERIOD16_MASKS
    assert len(masks) == 16 and masks[8] == spec.HALF_MASK == 0xAAAA
    for p, mask in enumerate(masks):
        assert mask.bit_count() == p
        assert mask == sum(1 << i for i in range(16) if (i + 1) * p // 16 > i * p // 16)


@pytest.mark.parametrize("mask,k", [(0x8888, 2.25), (0x1111, 2.25), (0x5555, 2.5), (7, 2.1875)])
def test_mask_needs_backend_even_at_same_width(mask, k):
    args = dict(quant_format="rtq1", period16_mask=mask, tile_words=int(k * 16), bits_per_weight=k,
                trellis_suffix="ext.trellis")
    with pytest.raises(NotImplementedError, match="capability period16_mask"):
        periodic(**args)
    needed = {"period16_mask"}
    if mask != 0x8888:
        with pytest.raises(NotImplementedError, match="arbitrary_period16_mask"):
            periodic(**args, available_backends=needed)
        needed.add("arbitrary_period16_mask")
    plan = periodic(**args, available_backends=needed)
    assert plan.required_tokens == {"rtq1"} | needed and plan.tile_words == k * 16


@pytest.mark.parametrize("update", [dict(kind="dct"), dict(block_size=0), dict(sides="both"), dict(sides="none"),
                                    dict(scale_dtype="float"), dict(scale_dtype="none"), dict(extra=True)])
def test_rotation_fields(update):
    with pytest.raises(ValueError, match="rotation"):
        periodic(rotation=spec.DEFAULT_TRELLIS_ROTATION | update)


@pytest.mark.parametrize("sides", ["in_only", "out_only", "none"])
def test_custom_rotation(sides):
    rotation = dict(spec.DEFAULT_TRELLIS_ROTATION, sides=sides, scale_dtype="bf16")
    if sides == "none":
        rotation.update(kind="none", block_size=0)
    with pytest.raises(ValueError, match="ext.trellis"):
        periodic(rotation=rotation)
    plan = periodic(rotation=rotation, trellis_suffix="ext.trellis")
    assert plan.execution_path == "reconstruct_" + sides
    assert plan.needs_bf16_scale_factoring and plan.required_tokens == {"custom_rotation", "bf16_scales"}


def bf(*values):
    return torch.tensor(values, dtype=torch.bfloat16)


@pytest.mark.parametrize("a,b", [(-20, -20), (20, 20), (-20, 20), (-100, -100), (100, 100)])
def test_signed_bf16_factoring(a, b):
    u, v = bf(-1, 0, 4, -2) * 2.**a, bf(2, -3, 1, -1) * 2.**b
    f = spec.factor_bf16_scales(u, v)
    assert f.mode == "factored" and not f.is_zero
    mid = math.sqrt(65504 * 2.**-14)
    assert f.alpha_u == 2.**(a + 1) / mid
    assert f.alpha_v == math.sqrt(3 * 2.**(2*b)) / mid
    for original, half in ((u, f.suh_f16), (v, f.svh_f16)):
        assert half.dtype == torch.float16 and torch.isfinite(half).all()
        assert torch.equal(half.sign(), original.sign())
        assert (half[original != 0].abs() >= 2.**-14).all()
    result = (f.suh_f16.double() @ f.svh_f16.double()) * f.alpha_u * f.alpha_v
    torch.testing.assert_close(result, u.double() @ v.double(), rtol=2 * torch.finfo(torch.half).eps, atol=0)


def test_scale_exceptions():
    zero = spec.factor_bf16_scales(bf(0, 0), bf(-1))
    assert zero.is_zero and zero.suh_f16.dtype == torch.half and not zero.suh_f16.any()
    for value in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="non-finite"):
            spec.factor_bf16_scales(bf(0), bf(value))
    assert spec.factor_bf16_scales(bf(-1), bf(2.**-20, 2.**20)) == spec.ScaleFactorResult(
        "fp32_fallback", None, None, None, None, False)


def dense_h():
    h = torch.ones(1, 1, dtype=torch.double)
    while h.shape[0] < 128:
        h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]], dtype=torch.double))
    return h / math.sqrt(128)


@pytest.mark.parametrize("sides", ["in_only", "out_only", "none", "in_out"])
@pytest.mark.parametrize("wide", [False, True])
def test_reconstruct(sides, wide):
    h = dense_h().float()
    w = torch.cat((torch.eye(128), -torch.eye(128)), 1).half()
    trellis = torch.zeros((8, 16, 40), dtype=torch.short)
    x = torch.arange(128).half().reshape(1, -1)
    u, v = torch.ones(128).half(), torch.ones(256).half()
    u[1::2], v[::3] = -2, -1
    if wide:
        u, v = u.bfloat16(), v.bfloat16()
        v[0], v[1] = 2.**-20, 2.**20
    starts = []

    def reconstruct(buf, packed, k, mcg, mul1, offset):
        assert packed is trellis and k == 2.5 and not mcg and mul1 and buf.dtype == torch.half
        starts.append(offset)
        buf.copy_(w[:, offset:offset + 128])

    def had(t, out, pre, post, scale):
        assert scale == 1 and t.dtype == out.dtype
        if wide:
            assert t.dtype == torch.float32 and pre is post is None
        y = (t.float() if pre is None else t.float() * pre) @ h
        out.copy_(y if post is None else y * post)

    def gemm(a, b, c):
        assert not wide and a.dtype == b.dtype == torch.half
        c.copy_(a.float() @ b.float())

    ext = SimpleNamespace(reconstruct_slice=reconstruct, had_r_128=had, hgemm_recon=gemm)
    actual = spec.reconstruct_rotated_forward(x, trellis, u, v, sides=sides, ext=ext, slice_width=128)
    a = x.float() * u
    if sides in ("in_only", "in_out"):
        a = a @ h
        if not wide:
            a = a.half().float()
    expected = a @ w.float()
    if sides in ("out_only", "in_out"):
        expected = expected @ torch.block_diag(h, h)
    assert starts == [0, 128]
    torch.testing.assert_close(actual, expected * v.float())


@pytest.mark.parametrize("fmt,strategy,group,block,weight,scale", [
    ("fp8_e4m3", "channel", None, None, "F8_E4M3", ("F32", [128, 1])),
    ("fp8_e4m3", "block", None, [128, 128], "F8_E4M3", ("F32", [1, 1])),
    ("mxfp8_e4m3", "group", 32, None, "F8_E4M3", ("U8", [128, 4])),
    ("mxfp8_e5m2", "group", 32, None, "F8_E5M2", ("U8", [128, 4])),
    ("mxfp4", "group", 32, None, "U8", ("U8", [128, 4])),
    ("nvfp4", "tensor_group", 16, None, "U8", ("F8_E4M3", [128, 8])),
])
def test_native_leaf(fmt, strategy, group, block, weight, scale):
    parts = dict(weight_scale=scale)
    if weight == "U8":
        parts["weight_packed"] = (weight, [128, 64])
    else:
        parts["weight"] = (weight, [128, 128])
    if fmt == "nvfp4":
        parts["weight_global_scale"] = ("F32", [1])

    def validate(rotation=spec.DEFAULT_NATIVE_ROTATION, **updates):
        return spec.validate_native_leaf("a", fmt, parts | updates, strategy, group, block, rotation)

    if block:
        with pytest.raises(ValueError, match="weight_scale"):
            validate()
        parts["weight_scale_inv"] = parts.pop("weight_scale")
    assert validate().required_tokens == {"native_fp8_fp4"}
    if fmt == "nvfp4":
        assert validate(input_global_scale=("F32", [1])).has_input_global_scale
        with pytest.raises(ValueError, match="weight_global_scale"):
            validate(weight_global_scale=("F32", []))
    with pytest.raises(ValueError, match="weight_scale"):
        validate(weight_scale=("F8_E8M0", scale[1]))
    with pytest.raises(ValueError, match="weight_scale"):
        validate(weight_scale=(scale[0], [1, 2, 3]))
    with pytest.raises(ValueError, match="suffix"):
        validate(unused=("F32", [1]))
    assert validate(bias=("F16", [128])).out_features == 128
    assert validate(bias=("BF16", [128])).out_features == 128
    with pytest.raises(ValueError, match="bias"):
        validate(bias=("I32", [128]))
    with pytest.raises(ValueError, match="bias"):
        validate(bias=("F16", [64]))
    rot = dict(spec.DEFAULT_TRELLIS_ROTATION, scale_dtype="bf16")
    with pytest.raises(ValueError, match="ext.weight"):
        validate(rot, suh=("BF16", [128]), svh=("BF16", [128]))
    key = "weight_packed" if weight == "U8" else "weight"
    parts["ext." + key] = parts.pop(key)
    with pytest.raises(ValueError, match="suh"):
        validate(rot)
    plan = validate(rot, suh=("BF16", [128]), svh=("BF16", [128]))
    assert plan.required_tokens == {"native_fp8_fp4", "custom_rotation", "bf16_scales"}


def test_ragged_fp8_block():
    parts = dict(weight=("F8_E4M3", [129, 127]), weight_scale_inv=("F32", [2, 1]))
    args = ("a", "fp8_e4m3", parts, "block", None, [128, 128])
    assert spec.validate_native_leaf(*args, spec.DEFAULT_NATIVE_ROTATION).weight_scale_name == "weight_scale_inv"
    with pytest.raises(ValueError, match="alignment"):
        parts["ext.weight"] = parts.pop("weight")
        spec.validate_native_leaf(*args, spec.DEFAULT_TRELLIS_ROTATION)


def test_pads():
    pad = "__exl3_pad__.000000"
    shards = ["e.shard_0.trellis", "e.shard_1.trellis"]
    assert spec.validate_pad_tensors([*shards, pad], True, "pqx-1.0", ["pad_tensors"]) == {pad}
    for indexed, profile, tokens in ((False, "pqx-1.0", ["pad_tensors"]), (True, "pqx-1.0", []),
                                     (True, "pqx-1.0", "pad_tensors"),
                                     (True, "exllamav3-1.7-strict", ["pad_tensors"])):
        with pytest.raises(ValueError, match="pad_tensors"):
            spec.validate_pad_tensors([pad], indexed, profile, tokens)
    with pytest.raises(ValueError, match="between PLE"):
        spec.validate_pad_tensors([shards[0], pad, shards[1]], True, "pqx-1.0", ["pad_tensors"])


@pytest.fixture
def resolve(monkeypatch):
    hints.reset_logged_warnings()
    monkeypatch.delenv("PQX_INT8_PREFILL_MAX_K", raising=False)
    monkeypatch.delenv("PQX_INT8_PREFILL", raising=False)

    def resolve(hint=None, k=5, **caps):
        return hints.resolve_compute_hint(hint, bits_per_weight=k, **({"has_int8_prefill": True} | caps))

    return resolve


@pytest.mark.parametrize("value", ["auto", 1, 2])
def test_prefill_terms(resolve, value):
    hint = resolve({"prefill_activation_terms": value})
    assert not hint.warnings and hint.prefill_terms == value and type(hint.prefill_terms) is type(value)


@pytest.mark.parametrize("value", [True, False, 0, 3, 1.0, 2.0, "2"])
def test_invalid_prefill_terms(resolve, value):
    hint = resolve({"prefill_activation_terms": value})
    assert hint.prefill_terms == "auto" and "prefill_activation_terms" in hint.warnings[0]


def test_compute_policy(resolve, monkeypatch):
    assert resolve() == hints.ResolvedHint("int8", "fp16", "fp16")
    assert resolve(k=5.5).prefill == "fp16"
    assert resolve(k=2, is_mul1=False).prefill == "fp16"
    assert resolve(k=2, has_int8_prefill=False).prefill == "fp16"
    assert resolve(dict(prefill_activation="fp16")).prefill == "fp16"
    assert resolve(dict(out_dtype="fp32")).out_dtype == "fp32"
    assert resolve(dict(out_dtype="fp16"), force_fp32_out=True).out_dtype == "fp32"
    explicit = dict(prefill_activation="int8", decode_activation="int8")
    assert resolve(explicit, k=5, int8_decode_enabled=True) == hints.ResolvedHint("int8", "int8", "fp16")
    capped = resolve(explicit, k=8, int8_decode_enabled=True)
    assert (capped.prefill, capped.decode, capped.out_dtype) == ("fp16", "int8", "fp16")
    assert len(capped.warnings) == 1
    assert resolve(explicit, is_mul1=False, int8_decode_enabled=True).decode == "fp16"
    monkeypatch.setenv("PQX_INT8_PREFILL_MAX_K", "6.5")
    assert resolve(k=6.5).prefill == "int8"
    assert resolve(explicit, k=6.5).prefill == "int8"
    assert resolve(explicit, k=8).prefill == "fp16"
    monkeypatch.setenv("PQX_INT8_PREFILL", "00")
    assert resolve(dict(prefill_activation="auto"), k=1).prefill == "fp16"
    assert resolve(explicit, k=1).prefill == "fp16"
    monkeypatch.setenv("PQX_INT8_PREFILL", "invalid")
    assert resolve(explicit, k=1).prefill == "fp16"
    monkeypatch.setenv("PQX_INT8_PREFILL", "2")
    assert resolve(explicit, k=1).prefill == "int8"
    monkeypatch.setenv("PQX_INT8_PREFILL", "0")
    assert resolve(dict(prefill_activation="auto"), k=1).prefill == "fp16"
    assert resolve(explicit, k=1).prefill == "fp16"


@pytest.mark.parametrize("kind", ["fp8", "bf16"])
def test_advisory_prefill(resolve, kind):
    hint = dict(prefill_activation=kind)
    fallback = resolve(hint)
    assert fallback.prefill == "int8" and len(fallback.warnings) == 1
    assert resolve(hint, **{f"has_{kind}_prefill": True}).prefill == kind


def test_warning_once(resolve, caplog):
    invalid = dict(prefill_activation="other", decode_activation="int8", out_dtype=[], other={})
    first = resolve(invalid, layer_name="a")
    assert (first.prefill, first.decode, first.out_dtype) == ("int8", "fp16", "fp16")
    assert len(first.warnings) == 4 and caplog.messages == list(first.warnings)
    assert not resolve(invalid, layer_name="b").warnings and len(caplog.messages) == 4
    assert resolve(dict(decode_activation="unknown")).decode == "fp16"
    assert len(caplog.messages) == 5
    hints.reset_logged_warnings()
    assert len(resolve(invalid).warnings) == 4


Key = delegate.DelegateKey
CHANNEL = Key("fp8_e4m3", "channel")
BLOCK = Key("fp8_e4m3", "block", block_structure=[128, 128])
INV = Key("fp8_e4m3", "block", None, (128, 128), ".weight_scale_inv")
MX8 = Key("mxfp8_e4m3", "group", 32)
MX4 = Key("mxfp4", "group", 32)
NV4 = Key("nvfp4", "tensor_group", 16, has_input_global_scale=True)
NV16 = Key("nvfp4", "tensor_group", 16)
NATIVE = {"native_fp8_fp4", "custom_rotation", "bf16_scales"}


class FakeConfig:
    def __init__(self, kind, args):
        self.kind, self.args = kind, args
        self.maps = []

    def apply_vllm_mapper(self, mapper):
        self.maps.append(mapper)

    def get_quant_method(self, layer, prefix):
        return layer.method


def test_lazy_config_and_mapper():
    calls = []

    def factory(kind, args):
        calls.append(kind)
        return FakeConfig(kind, args)

    registry = delegate.NativeDelegationRegistry([], config_factory=factory)
    with pytest.raises(ValueError, match="native_fp8_fp4"):
        registry.get_config(CHANNEL)
    registry = delegate.NativeDelegationRegistry(NATIVE, config_factory=factory)
    registry.apply_vllm_mapper("first")
    assert not calls
    fp8 = registry.get_config(INV)
    assert fp8.kind == "Fp8Config"
    assert fp8.args == dict(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    assert fp8 is registry.get_config(Key("fp8_e4m3", "block", None, [128, 128], "weight_scale_inv"))
    channel = registry.get_config(CHANNEL)
    registry.apply_vllm_mapper("second")
    with pytest.raises(ValueError, match="weight_scale"):
        registry.get_config(BLOCK)
    assert fp8.maps == channel.maps == ["first", "second"]
    assert calls == ["Fp8Config", "CompressedTensorsConfig"]
    assert registry.get_config(Key("mxfp4", "group", 32)).maps == ["first", "second"]
    assert channel.args["format"] == "float-quantized"
    group = channel.args["config_groups"]["native"]
    assert group["weights"]["strategy"] == "channel" and group["input_activations"] is None


@pytest.mark.parametrize("key,label,bits,scale", [
    (MX8, "mxfp8-pack-quantized", 8, "uint8"), (MX4, "mxfp4-pack-quantized", 4, "uint8"),
    (NV4, "nvfp4-pack-quantized", 4, "float8_e4m3fn"),
    (NV16, "nvfp4-pack-quantized", 4, "float8_e4m3fn"),
])
def test_compressed_scheme(key, label, bits, scale):
    registry = delegate.NativeDelegationRegistry(NATIVE, config_factory=FakeConfig)
    config = registry.get_config(key)
    assert config.kind == "CompressedTensorsConfig" and config.args["format"] == label
    group = config.args["config_groups"]["native"]
    assert group["weights"] == dict(type="float", num_bits=bits, symmetric=True, dynamic=False,
                                    strategy=key.scale_strategy, group_size=key.group_size, scale_dtype=scale)
    if key == NV16:
        assert group["input_activations"] is None
    else:
        assert group["input_activations"]["dynamic"] == ("local" if key == NV4 else True)
    if key == NV4:
        assert registry.get_config(NV16) is not config


def test_unknown_and_unsupported_delegates():
    registry = delegate.NativeDelegationRegistry(NATIVE, config_factory=FakeConfig)
    with pytest.raises(NotImplementedError, match="float8_e4m3fn"):
        registry.get_config(Key("mxfp8_e5m2", "group", 32))
    for key in (Key("other", "group", 32), Key("mxfp4", "group", 16), Key("nvfp4", "group", 16),
                Key("fp8_e4m3", "channel", weight_scale_name="weight_scale_inv"),
                Key("fp8_e4m3", "block", None, (128, 64)), Key("mxfp4", "group", 32.0),
                Key("mxfp8_e4m3", "group", 32, has_input_global_scale=True)):
        with pytest.raises(ValueError):
            registry.get_config(key)
    layer = SimpleNamespace(method=None)
    with pytest.raises(NotImplementedError, match="no native method"):
        registry.get_quant_method(CHANNEL, layer, "q")
    layer.method = object()
    assert registry.get_quant_method(CHANNEL, layer, "q") is layer.method
    method = registry.get_quant_method(CHANNEL, layer, "q", rotation=spec.DEFAULT_TRELLIS_ROTATION)
    assert isinstance(method, delegate.RotatedNativeLinearMethod) and method.inner is layer.method


def test_fp8_reference():
    weight = torch.tensor([[2., -1.], [1., 4.]]).to(torch.float8_e4m3fn)
    result = delegate.dequant_native_reference(CHANNEL, weight, torch.tensor([[3.], [.5]]))
    assert result.tolist() == [[6, -3], [.5, 2]]
    weight = torch.full((129, 130), 2.).to(torch.float8_e4m3fn)
    scales = torch.tensor([[1., 2.], [4., 8.]])
    with pytest.raises(ValueError, match="weight_scale"):
        delegate.dequant_native_reference(BLOCK, weight, scales)
    result = delegate.dequant_native_reference(INV, weight, scales)
    assert result[::128, ::128].tolist() == [[2, 4], [8, 16]]


def test_mx_reference():
    scales = torch.tensor([[125, 127, 130]], dtype=torch.uint8)
    weight = torch.full((1, 96), -2.).to(torch.float8_e4m3fn)
    mx8 = delegate.dequant_native_reference(MX8, weight, scales)
    assert mx8.tolist() == [[-0.5] * 32 + [-2.] * 32 + [-16.] * 32]
    codes = torch.full((1, 48), 0xF3, dtype=torch.uint8)
    mx4 = delegate.dequant_native_reference(MX4, codes, scales)
    assert mx4.tolist() == [[.375, -1.5] * 16 + [1.5, -6.] * 16 + [12., -48.] * 16]
    bad = torch.tensor([[125, 255, 130]], dtype=torch.uint8)
    for key, data in ((MX8, weight), (MX4, codes)):
        with pytest.raises(ValueError, match="0xFF"):
            delegate.dequant_native_reference(key, data, bad)


def test_nvfp4_divisor_and_nibble_order():
    codes = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    groups = torch.tensor([[2.]]).to(torch.float8_e4m3fn)
    values = [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]
    for key in (NV4, NV16):
        w = delegate.dequant_native_reference(key, codes, groups, torch.tensor([8.]))
        assert w.tolist() == [[v * 2 / 8 for v in values]]
    with pytest.raises(ValueError, match="divisor"):
        delegate.dequant_native_reference(NV4, codes, groups, torch.tensor([0.]))


class DenseMethod:
    def create_weights(self, layer, d, ns, input_size, output_size, params_dtype, **attrs):
        layer.weight = nn.Parameter(torch.randn(sum(ns), d, dtype=params_dtype,
                                                generator=torch.Generator().manual_seed(1)), requires_grad=False)

    def process_weights_after_loading(self, layer):
        layer.processed = True

    def apply(self, layer, x, bias):
        assert layer.processed and bias is None
        return x @ layer.weight.T


def load_param(layer, name, value):
    param = getattr(layer, name)
    param.weight_loader(param, value)


@pytest.mark.parametrize("sides", ["in_only", "out_only", "in_out", "none"])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
def test_rotated_linear(sides, dtype):
    rotation = dict(spec.DEFAULT_TRELLIS_ROTATION, sides=sides,
                    scale_dtype="bf16" if dtype == torch.bfloat16 else "fp16")
    if sides == "none":
        with pytest.raises(ValueError, match="rotation"):
            delegate.RotatedNativeLinearMethod(DenseMethod(), rotation, must_understand=NATIVE)
        return
    method = delegate.RotatedNativeLinearMethod(DenseMethod(), rotation, must_understand=NATIVE)
    layer = nn.Module()
    method.create_weights(layer, 256, [128], 256, 128, torch.double)
    weight = layer.weight.clone()
    u = torch.tensor([2, -1, 0, .5], dtype=dtype).repeat(64)
    v = torch.tensor([-2, 1], dtype=dtype).repeat(64)
    if sides == "out_only":
        assert not hasattr(layer, "suh")
        u.fill_(1)
    else:
        load_param(layer, "suh", u)
    if sides == "in_only":
        assert not hasattr(layer, "svh")
        v.fill_(1)
    else:
        load_param(layer, "svh", v)
    method.process_weights_after_loading(layer)
    x = torch.randn(2, 3, 256, dtype=torch.double, generator=torch.Generator().manual_seed(5))
    bias = torch.arange(128, dtype=torch.double)
    h = dense_h()
    hi = torch.block_diag(h, h) if sides in ("in_only", "in_out") else torch.eye(256, dtype=torch.double)
    ho = h if sides in ("out_only", "in_out") else torch.eye(128, dtype=torch.double)
    dense = v.double().diag() @ ho @ weight @ hi @ u.double().diag()
    actual = method.apply(layer, x, bias)
    torch.testing.assert_close(actual, x @ dense.T + bias, atol=1e-12, rtol=1e-12)
    assert torch.equal(weight, layer.weight)


def test_rotation_loading():
    with pytest.raises(ValueError, match="custom_rotation"):
        delegate.RotatedNativeLinearMethod(DenseMethod(), spec.DEFAULT_TRELLIS_ROTATION,
                                          must_understand={"native_fp8_fp4"})
    method = delegate.RotatedNativeLinearMethod(DenseMethod(), spec.DEFAULT_TRELLIS_ROTATION,
                                               must_understand=NATIVE)
    layer = nn.Module()
    layer.tp_rank = 1
    with pytest.raises(ValueError, match="alignment"):
        method.create_weights(layer, 127, [128], 127, 128, torch.float)
    method.create_weights(layer, 128, [128], 256, 128, torch.float)
    with pytest.raises(ValueError, match="suh"):
        load_param(layer, "suh", torch.ones(128).half())
    load_param(layer, "suh", torch.arange(256).half())
    assert torch.equal(layer.suh, torch.arange(128, 256).half())
    with pytest.raises(ValueError, match="missing.*svh"):
        method.process_weights_after_loading(layer)


def test_rotated_linear_opts_out_of_fused_act_quant():
    class PreQuantDenseMethod(DenseMethod):
        def create_weights(self, layer, d, ns, input_size, output_size, params_dtype, **attrs):
            super().create_weights(layer, d, ns, input_size, output_size, params_dtype, **attrs)
            layer._input_quant_key = "kNvfp4Dynamic"
            layer.requires_unquantized_input = False

    method = delegate.RotatedNativeLinearMethod(PreQuantDenseMethod(), spec.DEFAULT_TRELLIS_ROTATION,
                                                must_understand=NATIVE)
    layer = nn.Module()
    method.create_weights(layer, 128, [128], 128, 128, torch.float)
    assert layer._input_quant_key == "kNvfp4Dynamic"
    assert layer.requires_unquantized_input is True
    load_param(layer, "suh", torch.ones(128).half())
    load_param(layer, "svh", torch.ones(128).half())
    method.process_weights_after_loading(layer)
    fake_quantized = SimpleNamespace(data=torch.zeros(1, 64, dtype=torch.uint8), scale=torch.ones(1, 8))
    with pytest.raises(TypeError, match="unquantized Tensor"):
        method.apply(layer, fake_quantized)


def embed_spec(**changes):
    args = dict(name="embed", trellis_shape=[7, 66], trellis_dtype="I16", signs_shape=[2, 256],
                signs_dtype="F16", hidden_size=257)
    return ring.validate_embed_ring_spec(**(args | changes))


@pytest.mark.parametrize("changes", [
    dict(tied=True), dict(trellis_shape=[7, 65]), dict(trellis_shape=[7, 290]),
    dict(signs_shape=[1, 256]), dict(trellis_dtype="U16"), dict(signs_dtype="BF16"),
    dict(trellis_shape=[0, 66]), dict(hidden_size=256), dict(hidden_size=True),
])
def test_ring_spec(changes):
    assert embed_spec() == ring.EmbedRingSpec(7, 257, 2, 2)
    with pytest.raises(ValueError):
        embed_spec(**changes)


class RingExt:
    def __init__(self):
        self.calls = []

    def ngram_dequant(self, packed, k, heads, aux, out, rotate):
        assert packed.dtype == torch.int16 and k == 2 and aux.dtype == torch.half
        assert out.dtype in (torch.half, torch.float) and out.size(0) == packed.size(0)
        assert packed.is_contiguous() and out.is_contiguous() and aux.is_contiguous()
        self.calls.append((packed.shape, heads, aux, out.dtype, rotate))
        index = torch.arange(len(packed)) % len(aux) if heads is None else heads
        assert heads is None or heads.dtype == torch.int
        data = packed[:, :1].float()
        out.copy_(data * aux[index] if rotate else data + aux[index])


def make_embedding(dtype, *, shard=None):
    layer = nn.Module()
    layer.num_embeddings_per_partition = 3
    layer.vocab_start_index = 3
    layer.shard_indices = shard
    ext = RingExt()
    method = ring.PqxRingEmbeddingMethod(embed_spec(), ext=ext)
    assert method.requires_device_loading is False
    method.create_weights(layer, 257, [3], 257, 9, params_dtype=dtype)
    rows = torch.arange(7, dtype=torch.int16)[:, None].expand(7, 66)
    load_param(layer, "trellis", rows)
    with pytest.raises(ValueError, match="signs"):
        method.process_weights_after_loading(layer)
    signs = torch.ones(2, 256).half()
    signs[1] = -1
    load_param(layer, "signs", signs)
    method.process_weights_after_loading(layer)
    return layer, method, ext


@pytest.mark.parametrize("tokens,capture,dedup", [(16, False, False), (17, False, True),
                                                  (19, True, False), (0, False, False)])
def test_ring_embedding(monkeypatch, tokens, capture, dedup):
    layer, method, ext = make_embedding(torch.bfloat16)
    with pytest.raises(ValueError, match="tied lm_head"):
        method.tie_weights(layer, layer)
    ids = (torch.arange(tokens) % 3).reshape(1, tokens)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    if not dedup:
        monkeypatch.setattr(torch, "unique", lambda *a, **kw: pytest.fail("unexpected unique"))
    output = method.embedding(layer, ids)
    assert output.shape == (1, tokens, 257) and output.dtype == torch.bfloat16
    assert torch.equal(output[..., 0], ids + 3) and torch.equal(output[..., -1], -ids - 3)
    (shape, heads, signs, dtype, rotate), = ext.calls
    assert shape == (2 * (3 if dedup else tokens), 33) and dtype == torch.half
    assert heads is None and signs is layer.signs and rotate is True


def test_ring_final_partition():
    shard = SimpleNamespace(org_vocab_start_index=6, org_vocab_end_index=7)
    layer, method, ext = make_embedding(torch.float, shard=shard)
    output = method.embedding(layer, torch.tensor([0, 1, 2]))
    assert output[:, 0].tolist() == [6, 0, 0]
    assert output.dtype == ext.calls[0][3] == torch.float


SHARD0, SHARD1 = "ple.shard_0.trellis", "ple.shard_1.trellis"


def sidecar():
    metadata = dict(format="exl3_ngram_trellis", version="1", K="2", codebook="mul1",
                    row_dim="32", rows="5", shard_rows="3", source="")
    tensors = {
        "ple.head_offsets": dict(dtype="I64", shape=[2]),
        "ple.head_vocab_sizes": dict(dtype="I64", shape=[2]),
        "ple.layer_multipliers": dict(dtype="I64", shape=[1]),
        "ple.head_bias": dict(dtype="F16", shape=[2, 32]),
        SHARD0: dict(dtype="I16", shape=[3, 5]),
        SHARD1: dict(dtype="I16", shape=[2, 5]),
    }
    return metadata, tensors


def write_sidecar(tmp_path, metadata, tensors, *, change=None, tail=b""):
    cursor = 0
    for desc in tensors.values():
        end = cursor + math.prod(desc["shape"]) * {"I16": 2, "F16": 2, "I64": 8, "U8": 1}[desc["dtype"]]
        desc["data_offsets"] = [cursor, end]
        cursor = end
    if change:
        change(tensors)
    # Reverse the JSON keys to distinguish JSON order from physical order.
    header = json.dumps({"__metadata__": metadata, **dict(reversed(list(tensors.items())))}).encode()
    header += b" " * (-len(header) % 8)
    path = tmp_path / "ngram_embedding.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(cursor) + tail)
    return path


@pytest.mark.parametrize("field,value", [
    ("version", "2"), ("format", "unknown"), ("source", "local"), ("codebook", "other"),
    ("K", "9"), ("K", "1.5"), ("K", True), ("row_dim", "17"), ("row_dim", "272"),
    ("rows", "0"), ("shard_rows", "0"),
])
def test_ple_metadata(tmp_path, field, value):
    metadata, tensors = sidecar()
    metadata[field] = value
    with pytest.raises(ValueError):
        ring.inspect_ple_sidecar(write_sidecar(tmp_path, metadata, tensors))


def test_ple_header_reads_only(tmp_path, monkeypatch):
    path = write_sidecar(tmp_path, *sidecar())
    file = path.open("rb", buffering=0)
    length, = struct.unpack("<Q", file.read(8))
    file.seek(0)
    sizes = []
    read = file.read

    def read_header(n):
        sizes.append(n)
        return read(n)

    monkeypatch.setattr(file, "read", read_header)
    monkeypatch.setattr(ring, "open", lambda *a, **kw: file, raising=False)
    spec = ring.inspect_ple_sidecar(path)
    assert sizes == [8, length] and spec.shard_names == (SHARD0, SHARD1)
    assert (spec.rows, spec.row_dim, spec.k, spec.num_heads, spec.num_layers) == (5, 32, 2, 2, 1)


@pytest.mark.parametrize("error", ["pad", "other", "gap", "shape", "dtype", "heads", "missing"])
def test_ple_physical_sequence(tmp_path, error):
    meta, tensors = sidecar()
    last = tensors.pop(SHARD1)
    if error == "pad":
        tensors["__exl3_pad__.000000"] = dict(dtype="U8", shape=[2])
    elif error == "other":
        tensors["ple.head_bias"] = tensors.pop("ple.head_bias")
    elif error == "shape":
        last["shape"][0] += 1
    elif error == "dtype":
        last["dtype"] = "F16"
    elif error == "heads":
        tensors["ple.head_offsets"]["shape"] = [1]
    elif error == "missing":
        tensors.pop("ple.layer_multipliers")
    tensors["ple.shard_2.trellis" if error == "gap" else SHARD1] = last
    with pytest.raises(ValueError):
        ring.inspect_ple_sidecar(write_sidecar(tmp_path, meta, tensors))


def test_ple_bad_offsets(tmp_path):
    def gap(tensors):
        tensors[SHARD1]["data_offsets"][0] += 2

    with pytest.raises(ValueError, match="offsets"):
        ring.inspect_ple_sidecar(write_sidecar(tmp_path, *sidecar(), change=gap))
    with pytest.raises(ValueError, match="trailing"):
        ring.inspect_ple_sidecar(write_sidecar(tmp_path, *sidecar(), tail=b"x"))
    path = tmp_path / "large"
    with path.open("wb") as file:
        file.write(struct.pack("<Q", 100_000_001))
        file.truncate(100_000_009)
    with pytest.raises(ValueError, match="header length"):
        ring.inspect_ple_sidecar(path)


def ple_adapter(spec, offsets=(0, 3), sizes=(3, 2)):
    bias = torch.tensor([[-1], [4]], dtype=torch.half).expand(2, 32)
    return ring.PleRingAdapter(spec, bias, torch.tensor(offsets), torch.tensor(sizes), torch.tensor([7]))


@pytest.mark.parametrize("offsets,sizes", [([0, 2], [3, 2]), ([0, 4], [3, 2]),
                                           ([0, 3], [3, 0]), ([-1, 3], [3, 2])])
def test_ple_head_values(offsets, sizes):
    metadata, tensors = sidecar()
    spec = ring.validate_ple_sidecar_header(metadata, tensors)
    with pytest.raises(ValueError, match="head_offsets"):
        ple_adapter(spec, offsets, sizes)
    tensors["ple.head_offsets"]["values"] = offsets
    tensors["ple.head_vocab_sizes"]["values"] = sizes
    with pytest.raises(ValueError, match="head_offsets"):
        ring.validate_ple_sidecar_header(metadata, tensors)


def test_ple_adapter(tmp_path):
    adapter = ple_adapter(ring.inspect_ple_sidecar(write_sidecar(tmp_path, *sidecar())))
    pairs = adapter.resolve_row_shards(torch.tensor([4, 2, 3, 0, 2]))
    assert pairs == [(SHARD1, 1), (SHARD0, 2), (SHARD1, 0), (SHARD0, 0), (SHARD0, 2)]
    for bad in (-1, 5, True):
        with pytest.raises(ValueError, match="row"):
            adapter.resolve_row_shards([bad])
    ext = RingExt()
    rows = torch.zeros(2, 5, dtype=torch.int16)
    rows[:, 0] = torch.tensor([10, 20])
    y = adapter.decode_rows(rows, torch.tensor([1, 0]), ext=ext, out_dtype=torch.bfloat16)
    assert y.shape == (2, 32) and y.dtype == torch.bfloat16 and y[:, 0].tolist() == [14, 19]
    (shape, heads, bias, dtype, rotate), = ext.calls
    assert shape == (2, 5) and heads.tolist() == [1, 0] and bias is adapter.head_bias
    assert not rotate and dtype == torch.half
    assert adapter.decode_rows(rows, ext=ext)[:, 0].tolist() == [9, 24]
    with pytest.raises(ValueError, match="head_ids"):
        adapter.decode_rows(rows, torch.tensor([1, 2]), ext=ext)
    assert len(ext.calls) == 2


def test_ple_head_validation(monkeypatch):
    adapter = ple_adapter(ring.validate_ple_sidecar_header(*sidecar()))
    ext, rows, heads = RingExt(), torch.zeros(2, 5, dtype=torch.int16), torch.tensor([1, 0])
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "all", lambda *a, **k: pytest.fail("synchronizing head check"))
        adapter.decode_rows(rows, heads, ext=ext, validate_heads=False)
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        patch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        with pytest.raises(RuntimeError, match="validate_heads=False"):
            adapter.decode_rows(rows, heads, ext=ext)
        adapter.decode_rows(rows, heads, ext=ext, validate_heads=False)
    assert len(ext.calls) == 2 and ext.calls[0][1].tolist() == [1, 0]


def test_single_ple_table(tmp_path):
    meta, tensors = sidecar()
    del tensors[SHARD0], tensors[SHARD1]
    tensors["ple.trellis"] = dict(dtype="I16", shape=[5, 5])
    adapter = ple_adapter(ring.inspect_ple_sidecar(write_sidecar(tmp_path, meta, tensors)))
    assert adapter.resolve_row_shards([4]) == [("ple.trellis", 4)]


def test_native_index_limits():
    with torch.device("meta"):
        x = torch.empty(0, 524288, dtype=torch.half)
        trellis = torch.empty(32768, 1024, 128, dtype=torch.short)
        rows = torch.empty(2**31, 5, dtype=torch.short)
    with pytest.raises(ValueError, match="reconstruct_slice exceeds native index"):
        spec.reconstruct_rotated_forward(x, trellis, None, None, sides="none", ext=object())
    adapter = ple_adapter(ring.validate_ple_sidecar_header(*sidecar()))
    with pytest.raises(ValueError, match="ngram_dequant exceeds native index"):
        adapter.decode_rows(rows, ext=RingExt())


@pytest.mark.parametrize("ka,mask", [(1, 0xFFFF), (8, 1)])
def test_mask_bounds(ka, mask):
    with pytest.raises(ValueError, match="period16_mask"):
        periodic(ka=ka, period16_mask=mask, tile_words=16 * ka + mask.bit_count(),
                 bits_per_weight=ka + mask.bit_count() / 16, trellis_suffix="ext.trellis")


def test_mask_capabilities():
    plan = periodic(ka=7, bits_per_weight=7.5, tile_words=120, trellis_suffix="ext.trellis",
                    quant_format="rtq1", available_backends={"period16_mask"})
    assert plan.required_tokens == {"rtq1", "period16_mask"}
    assert not periodic(ka=3, bits_per_weight=3, period16_mask=0, tile_words=48).required_tokens
    assert not periodic(in_mixed_k_cohort=True, trellis_suffix="ext.trellis").required_tokens
    with pytest.raises(ValueError, match="ext.trellis"):
        periodic(in_mixed_k_cohort=True)


@pytest.mark.parametrize("sides", ["in_only", "out_only", "in_out"])
@pytest.mark.parametrize("packed", [True, False])
def test_native_mapper_and_delegate(runtime, tmp_path, sides, packed):
    from _checkpoint import configured, write

    base = "weight_packed" if packed else "weight"
    raw = "orig.proj.ext." + base
    weight = ("U8", [128, 64], bytes(8192)) if packed else ("F8_E4M3", [128, 128], bytes(16384))
    scale = ("U8", [128, 4], bytes(512)) if packed else ("F32", [128, 1], bytes(512))
    data = {raw: weight, "orig.proj.weight_scale": scale}
    rotation = dict(spec.DEFAULT_TRELLIS_ROTATION, sides=sides)
    names = {"suh", "svh"} if sides == "in_out" else {"suh" if sides == "in_only" else "svh"}
    for name in names:
        data["orig.proj." + name] = ("F16", [128], bytes(256))

    def edit(storage):
        storage["orig.proj"].update(dict(quant_format="mxfp4", scale_strategy="group", group_size=32)
                                    if packed else dict(quant_format="fp8_e4m3", scale_strategy="channel"))

    def load(tensors):
        return configured(runtime, write(tmp_path, tensors, extended=True, edit=edit,
                          changes=dict(rotation_defaults={"native": rotation},
                                       must_understand=["native_fp8_fp4", "custom_rotation"])))

    cfg = load(data)
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.verify_complete_consumption()
    model_mapper = runtime.mapper({"orig.": ""})
    cfg.apply_vllm_mapper(model_mapper)
    mapper = cfg.get_checkpoint_weight_mapper()
    assert type(mapper) is runtime.mapper
    combined = runtime.mapper() | model_mapper | mapper | runtime.mapper({"rotary.inv_freq": None})
    mapped = "orig.proj." + base
    assert mapper.apply_dict({"__pqx_pad__.x": 2, "__exl3_pad__.y": 3, "a.g_idx": 4}) == {"a.g_idx": 4}
    with pytest.raises(ValueError, match="unclaimed"):
        next(combined.apply([(raw, 1)]))
    cfg.native._factory = FakeConfig
    layer = runtime.linear.ColumnParallelLinear()
    layer.method = DenseMethod()
    layer.input_size, layer.output_size = 127, 128
    with pytest.raises(ValueError, match="shape|dimension"):
        cfg.get_quant_method(layer, "proj")
    layer.input_size = 128
    method = cfg.get_quant_method(layer, "proj")
    assert isinstance(method, delegate.RotatedNativeLinearMethod)
    assert list(mapper.apply([(raw, 1), ("__pqx_pad__.x", 2), ("__exl3_pad__.y", 3)])) == [(mapped, 1)]
    assert list(combined.apply([(raw, 1), ("__pqx_pad__.x", 2), ("__exl3_pad__.y", 3), ("rotary.inv_freq", 4)])) == [
        ("proj." + base, 1)]
    for suffix in ("weight", "weight_packed", "trellis", "unknown"):
        with pytest.raises(ValueError, match="unvalidated"):
            list(combined.apply([("other.ext." + suffix, 0)]))
    method.create_weights(layer, 128, [128], 128, 128, torch.double)
    assert layer.requires_unquantized_input is True
    for name in names:
        load_param(layer, name, torch.ones(128).half())
    method.process_weights_after_loading(layer)
    cfg.verify_complete_consumption()
    for name in ("suh", "svh"):
        key = "orig.proj." + name
        invalid = dict(data)
        if name in names:
            del invalid[key]
        else:
            invalid[key] = ("F16", [128], bytes(256))
        with pytest.raises(ValueError, match=name):
            load(invalid)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp8_e5m2", "mxfp4"])
def test_physical_e8m0(tmp_path, fmt):
    from _checkpoint import write
    from vllm_pqx.spec import load_and_validate_checkpoint

    n = 65537
    key = "proj.weight_packed" if fmt == "mxfp4" else "proj.weight"
    dtype = {"mxfp4": "U8", "mxfp8_e5m2": "F8_E5M2"}.get(fmt, "F8_E4M3")
    d = 16 if fmt == "mxfp4" else 32
    for last in (0xFE, 0xFF):
        data = {key: (dtype, [n, d], bytes(n*d)),
                "proj.weight_scale": ("U8", [n, 1], bytes(n-1) + bytes([last]))}
        write(tmp_path, data, extended=True, changes=dict(must_understand=["native_fp8_fp4"]),
              edit=lambda s: s["proj"].update(quant_format=fmt, scale_strategy="group", group_size=32))
        if last == 0xFE:
            assert load_and_validate_checkpoint(tmp_path).leaves["proj"].plan.out_features == n
        else:
            with pytest.raises(ValueError, match="E8M0"):
                load_and_validate_checkpoint(tmp_path)


def test_hint_aliases(resolve, monkeypatch):
    from vllm_pqx import _runtime
    _runtime.reset_warnings()
    monkeypatch.setenv("EXL3_INT8_PREFILL", "1")
    monkeypatch.setenv("EXL3_INT8_PREFILL_MAX_K", "3")
    with pytest.warns(DeprecationWarning) as log:
        for _ in range(2):
            assert resolve(dict(out_dtype="auto")).prefill == "fp16"
    assert len(log) == 2
    monkeypatch.setenv("PQX_INT8_PREFILL_MAX_K", "5")
    monkeypatch.setenv("PQX_INT8_PREFILL", "1")
    assert resolve(dict(out_dtype="auto")) == hints.ResolvedHint("int8", "fp16", "fp16")
    assert resolve(dict(out_dtype="bf16")).warnings
    assert not resolve(dict(out_dtype="bf16")).warnings
    monkeypatch.setenv("PQX_INT8_PREFILL", "bad")
    assert resolve().prefill == "fp16" and not resolve().warnings


def test_ring_dispatch(runtime, tmp_path, monkeypatch):
    from _checkpoint import configured, write
    from vllm_pqx import ops
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    data = {"embed_tokens.trellis": ("I16", [3, 33], bytes(198)),
            "embed_tokens.signs": ("F16", [1, 256], bytes(512))}
    cfg = configured(runtime, write(tmp_path, data, extended=True,
                     edit=lambda s: s["embed_tokens"].update(quant_format="mul1_ring")))
    layer = runtime.embedding()
    layer.num_embeddings_per_partition = 3
    method = cfg.get_quant_method(layer, "embed_tokens")
    assert isinstance(method, ring.PqxRingEmbeddingMethod) and isinstance(method, QuantizeMethodBase)
    method.create_weights(layer, 128, [3], 128, 3, torch.half)
    load_param(layer, "trellis", torch.arange(3, dtype=torch.int16)[:, None].expand(3, 33))
    load_param(layer, "signs", torch.ones(1, 256).half())
    method.process_weights_after_loading(layer)
    model = torch.nn.Module()
    model.embed_tokens = layer
    cfg.verify_complete_consumption(model, require_writes=True)
    ops.register_custom_ops()
    op, _ = runtime.custom["pqx_ring_embedding"]
    calls = []
    ext = RingExt()

    def dispatch(*args):
        calls.append(args[0].shape)
        return op(*args)

    monkeypatch.setattr(torch.ops.vllm, "pqx_ring_embedding", dispatch, raising=False)
    decode = ring._decode

    def with_ext(*args):
        return decode(*args[:-1], ext.ngram_dequant)

    monkeypatch.setattr(ring, "_decode", with_ext)
    monkeypatch.setattr(ring.EmbedRingSpec, "__post_init__", lambda self: pytest.fail("spec built per call"))
    ids = torch.tensor([[1, 1, 2]] * 8)
    result = method.embedding(layer, ids)
    assert result.shape == (8, 3, 128) and torch.equal(result[..., 0], ids.half())
    assert calls == [ids.shape] and ext.calls[0][0] == (2, 33)


@pytest.mark.parametrize("side,d,n", [("in_only", 128, 103), ("out_only", 99, 128)])
def test_native_partial_alignment(side, d, n):
    rotation = dict(spec.DEFAULT_TRELLIS_ROTATION, sides=side)

    def check(d, n):
        parts = {"ext.weight": ("F8_E4M3", [n, d]), "weight_scale": ("F32", [n, 1])}
        if side == "in_only":
            parts["suh"] = ("F16", [d])
        else:
            parts["svh"] = ("F16", [n])
        return spec.validate_native_leaf("a", "fp8_e4m3", parts, "channel", None, None, rotation)

    assert check(d, n).is_rotated
    with pytest.raises(ValueError, match="alignment"):
        check(n, d)


def test_reconstruction_capability():
    x = torch.ones((1, 128), dtype=torch.half)
    b = torch.zeros((8, 8, 32), dtype=torch.int16)
    with pytest.raises(NotImplementedError, match="reconstruct_slice is not exposed"):
        spec.reconstruct_rotated_forward(x, b, x[0], x[0], sides="none", ext=object(), period16_mask=0)


def test_ring_method_preserves_injected_extension(runtime):
    spec = ring.EmbedRingSpec(1, 256, 1, 2)
    method = ring.make_ring_embedding_method(spec, ext=RingExt())
    layer = nn.Module()
    layer.num_embeddings_per_partition = 1
    method.create_weights(layer, 256, [1], 256, 1, torch.half)
    load_param(layer, "trellis", torch.ones((1, 33), dtype=torch.short))
    load_param(layer, "signs", torch.ones((1, 256), dtype=torch.half))
    method.process_weights_after_loading(layer)
    assert torch.equal(method.embedding(layer, torch.tensor([0])), layer.signs)


def test_ring_custom_op_validates_dims(monkeypatch):
    from vllm_pqx import ops

    ext = RingExt()
    decode = ring._decode
    monkeypatch.setattr(ring, "_decode", lambda *args: decode(*args[:-1], ext.ngram_dequant))
    ids = torch.tensor([0])
    # hidden=256 requires 1 group, not 2; width=66 matches 2 groups at k=2 and must be rejected.
    with pytest.raises(ValueError, match="mul1_ring"):
        ops.pqx_ring_embedding(ids, torch.zeros((4, 66), dtype=torch.int16),
                               torch.ones((2, 256), dtype=torch.half), 256, 2, torch.half)
    for trellis, signs, hidden, k in (
        (torch.zeros((4, 33), dtype=torch.int16), torch.ones((1, 256), dtype=torch.half), 256, 0),
        (torch.zeros((4, 145), dtype=torch.int16), torch.ones((1, 256), dtype=torch.half), 256, 9),
        (torch.zeros((4, 33), dtype=torch.int16), torch.ones((1, 256), dtype=torch.half), 0, 2),
        (torch.zeros((4, 32), dtype=torch.int16), torch.ones((1, 256), dtype=torch.half), 256, 2),
        (torch.zeros((33,), dtype=torch.int16), torch.ones((1, 256), dtype=torch.half), 256, 2),
    ):
        with pytest.raises(ValueError, match="mul1_ring"):
            ops.pqx_ring_embedding(ids, trellis, signs, hidden, k, torch.half)
    assert not ext.calls
