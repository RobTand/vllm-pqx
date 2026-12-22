"""Tests for pqx-1.0 per-leaf activation precision schema & fail-closed monotonic runtime safety."""
from __future__ import annotations

import pytest

from vllm_pqx.spec import SUPPORTED_TOKENS, LeafSpec, _leaf
from vllm_pqx.spec_ext import (
    ACTIVATION_FORMAT_BITS,
    ACTIVATION_PRECISION_BITS,
    COMPAT_PQX,
    RESERVED_MUST_UNDERSTAND_TOKENS,
    assert_activation_precision_monotonic,
    resolve_effective_activation_bits,
    resolve_fused_group_activation_bits,
    validate_leaf_activation_precision,
)


def test_token_registered_and_supported():
    assert "per_leaf_activation_precision" in RESERVED_MUST_UNDERSTAND_TOKENS
    assert "per_leaf_activation_precision" in SUPPORTED_TOKENS


def test_validate_leaf_activation_precision_valid_cases():
    # Omitted -> backward-compatible A16 with no extra must_understand token.
    assert validate_leaf_activation_precision("l0.q") == (16, None, frozenset())
    assert validate_leaf_activation_precision("l0.q", 16, "bf16") == (16, "bf16", frozenset())
    assert validate_leaf_activation_precision("l0.q", 8, "fp8_e4m3") == (
        8, "fp8_e4m3", frozenset({"per_leaf_activation_precision"})
    )
    assert validate_leaf_activation_precision("l0.q", 4, "nvfp4") == (
        4, "nvfp4", frozenset({"per_leaf_activation_precision"})
    )
    assert validate_leaf_activation_precision("l0.q", None, "mxfp4") == (
        4, "mxfp4", frozenset({"per_leaf_activation_precision"})
    )
    assert validate_leaf_activation_precision(
        "l0.q", 4, "nvfp4_static", has_input_global_scale=True
    ) == (4, "nvfp4_static", frozenset({"per_leaf_activation_precision"}))


def test_validate_leaf_activation_precision_fail_closed():
    # Reject bool, float, unsupported widths.
    for bad_bits in (True, False, 4.0, 2, 6, 12, 32, "8"):
        with pytest.raises(ValueError, match="invalid activation_bits"):
            validate_leaf_activation_precision("l0.q", bad_bits, None)
    # Reject unknown format.
    with pytest.raises(ValueError, match="unknown activation_format"):
        validate_leaf_activation_precision("l0.q", 8, "int8_fake")
    # Reject mismatch between bits and format.
    with pytest.raises(ValueError, match="conflicts"):
        validate_leaf_activation_precision("l0.q", 16, "nvfp4")
    with pytest.raises(ValueError, match="conflicts"):
        validate_leaf_activation_precision("l0.q", 4, "fp8_e4m3")
    # Reject nvfp4_static without input_global_scale.
    with pytest.raises(ValueError, match="input_global_scale"):
        validate_leaf_activation_precision("l0.q", 4, "nvfp4_static", has_input_global_scale=False)


def test_monotonic_runtime_safety_invariant_all_silicon():
    # Blackwell (hw_min=4), Ada/RDNA4 (hw_min=8), Ampere/RDNA3.5/Metal (hw_min=16)
    for hw_min in ACTIVATION_PRECISION_BITS:
        for leaf_bits in ACTIVATION_PRECISION_BITS:
            eff_prefill = resolve_effective_activation_bits(
                leaf_bits, hw_min_supported_act_bits=hw_min, is_decode=False
            )
            assert eff_prefill == max(leaf_bits, hw_min)
            assert eff_prefill >= leaf_bits
            # Decode ALWAYS uses A16.
            eff_decode = resolve_effective_activation_bits(
                leaf_bits, hw_min_supported_act_bits=hw_min, is_decode=True
            )
            assert eff_decode == 16

    # Sensitive layer pinned to A16 MUST execute at A16 even on Blackwell (hw_min=4)!
    assert resolve_effective_activation_bits(16, hw_min_supported_act_bits=4, is_decode=False) == 16

    # Demotion guard fails closed with RuntimeError!
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        assert_activation_precision_monotonic(16, 4, name="model.layers.0.mlp.down_proj")
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        assert_activation_precision_monotonic(8, 4, name="model.layers.0.self_attn.o_proj")
    # Upgrading or matching passes silently.
    assert_activation_precision_monotonic(4, 4, name="ok")
    assert_activation_precision_monotonic(4, 8, name="ok")
    assert_activation_precision_monotonic(4, 16, name="ok")


def test_fused_group_monotonic_join():
    # q=4, k=8, v=16 -> fused must run at 16 even on Blackwell!
    assert resolve_fused_group_activation_bits([4, 8, 16], hw_min_supported_act_bits=4) == 16
    assert resolve_fused_group_activation_bits([4, 8, 4], hw_min_supported_act_bits=4) == 8
    assert resolve_fused_group_activation_bits([4, 4, 4], hw_min_supported_act_bits=8) == 8
    assert resolve_fused_group_activation_bits([4, 4, 4], hw_min_supported_act_bits=16) == 16
    assert resolve_fused_group_activation_bits([4, 4, 4], hw_min_supported_act_bits=4, is_decode=True) == 16


def test_leaf_parser_attaches_activation_fields_and_requires_token():
    name = "model.layers.0.mlp.down_proj"
    tensors = {
        f"{name}.weight_packed": {"dtype": "U8", "shape": [64, 64], "n_bytes": 4096},
        f"{name}.weight_scale": {"dtype": "F8_E4M3", "shape": [64, 8], "n_bytes": 512},
        f"{name}.weight_global_scale": {"dtype": "F32", "shape": [1], "n_bytes": 4},
    }
    meta = {
        "quant_format": "nvfp4",
        "scale_strategy": "tensor_group",
        "group_size": 16,
        "activation_bits": 8,
        "activation_format": "fp8_e4m3",
    }
    q = {"compat_profile": COMPAT_PQX}
    required = set()
    leaf = _leaf(name, meta, q, tensors, None, required, None)
    assert isinstance(leaf, LeafSpec)
    assert leaf.activation_bits == 8
    assert leaf.activation_format == "fp8_e4m3"
    assert "per_leaf_activation_precision" in required
    assert "native_fp8_fp4" in required

    # Sensitive leaf pinned to A16 needs no per_leaf_activation_precision token.
    meta_a16 = dict(meta, activation_bits=16, activation_format="bf16")
    req_a16 = set()
    leaf_a16 = _leaf(name, meta_a16, q, tensors, None, req_a16, None)
    assert leaf_a16.activation_bits == 16
    assert "per_leaf_activation_precision" not in req_a16


def test_leaf_parser_rejects_explicit_json_null():
    name = "model.layers.0.mlp.down_proj"
    tensors = {
        f"{name}.weight_packed": {"dtype": "U8", "shape": [64, 64], "n_bytes": 4096},
        f"{name}.weight_scale": {"dtype": "F8_E4M3", "shape": [64, 8], "n_bytes": 512},
        f"{name}.weight_global_scale": {"dtype": "F32", "shape": [1], "n_bytes": 4},
    }
    base = {
        "quant_format": "nvfp4",
        "scale_strategy": "tensor_group",
        "group_size": 16,
    }
    q = {"compat_profile": COMPAT_PQX}
    with pytest.raises(ValueError, match="explicit null activation_bits"):
        _leaf(name, dict(base, activation_bits=None), q, tensors, None, set(), None)
    with pytest.raises(ValueError, match="explicit null activation_format"):
        _leaf(name, dict(base, activation_format=None), q, tensors, None, set(), None)


def test_static_input_global_scale_value_validation():
    import torch
    from vllm_pqx.spec_ext import validate_input_global_scale_value

    assert validate_input_global_scale_value(torch.tensor([1.5], dtype=torch.float32), name="l0") == 1.5
    assert validate_input_global_scale_value(2.0, name="l0") == 2.0
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="invalid input_global_scale"):
            validate_input_global_scale_value(torch.tensor([bad], dtype=torch.float32), name="l0")
    with pytest.raises(ValueError, match="must have 1 element"):
        validate_input_global_scale_value(torch.tensor([1.0, 2.0]), name="l0")
    with pytest.raises(ValueError, match="invalid input_global_scale"):
        validate_leaf_activation_precision(
            "l0", 4, "nvfp4_static", has_input_global_scale=True, input_global_scale_value=0.0
        )


def test_linear_dispatch_enforces_activation_precision_floor(runtime):
    """P0 regression: PqxLinearMethod._project must NEVER call pqx_int8_prefill on A16 or decode."""
    from types import SimpleNamespace
    import torch
    from vllm_pqx.linear import _Projection
    PqxLinearMethod = runtime.method

    class _FakeKernel:
        def __init__(self):
            self.calls = []

        def pqx_int8_prefill(self, x, b, u, v, k, fp32, n):
            self.calls.append("pqx_int8_prefill")
            return torch.zeros((x.shape[0], n), dtype=x.dtype)

        def pqx_fp16_prefill(self, x, b, u, v, k, fp32, n):
            self.calls.append("pqx_fp16_prefill")
            return torch.zeros((x.shape[0], n), dtype=x.dtype)

        def pqx_gemm_fwd(self, x, b, u, v, fp32, n):
            self.calls.append("pqx_gemm_fwd")
            return torch.zeros((x.shape[0], n), dtype=x.dtype)

    def _make_method(leaf_bits_list):
        m = PqxLinearMethod.__new__(PqxLinearMethod)
        m.prefix = "model.layers.0.self_attn.qkv_proj"
        m.leaf_specs = [SimpleNamespace(activation_bits=b) for b in leaf_bits_list]
        m._need_bf16_rescale = False
        return m

    plan = _Projection(
        k=4.0, width=16, fp32=False, prefill="int8", path="fused", sides="in_out",
        gain=1.0, ext_handle=None, b=None, u=None, v=None, wide=False, rates=False,
        ext_gemm=None, out_start=0, out_end=16, has_gain=False,
    )
    from vllm_pqx import ops
    x_prefill = torch.zeros((ops.MAX_DECODE_ROWS + 16, 16), dtype=torch.float16)
    x_decode = torch.zeros((1, 16), dtype=torch.float16)

    # 1) Single A16 leaf: even if plan.prefill == "int8", dispatch MUST fall back to pqx_fp16_prefill!
    k1 = _FakeKernel()
    _make_method([16])._project(plan, x_prefill, x_prefill, None, k1, False, True, False, None)
    assert k1.calls == ["pqx_fp16_prefill"]

    # 2) Fused [A4, A8, A16] group: max=16 -> MUST dispatch pqx_fp16_prefill!
    k2 = _FakeKernel()
    _make_method([4, 8, 16])._project(plan, x_prefill, x_prefill, None, k2, False, True, False, None)
    assert k2.calls == ["pqx_fp16_prefill"]

    # 3) Fused [A4, A8, A8] group on prefill -> eff=8 -> pqx_int8_prefill allowed!
    k3 = _FakeKernel()
    _make_method([4, 8, 8])._project(plan, x_prefill, x_prefill, None, k3, False, True, False, None)
    assert k3.calls == ["pqx_int8_prefill"]

    # 4) Decode (M=1 <= MAX_DECODE_ROWS) on A4 leaf -> MUST dispatch pqx_gemm_fwd (A16 decode)!
    k4 = _FakeKernel()
    _make_method([4])._project(plan, x_decode, x_decode, None, k4, False, True, False, None)
    assert k4.calls == ["pqx_gemm_fwd"]


def test_native_delegation_enforces_monotonic_floor_and_static_scale():
    """P0/P1.3 regression: NativeDelegationRegistry rejects precision demotion & invalid static scales."""
    from types import SimpleNamespace
    import torch
    from vllm_pqx.delegate import DelegateKey, NativeDelegationRegistry, native_executed_activation_bits

    class _FakeInner:
        def __init__(self):
            self.processed = False

        def create_weights(self, *args, **kwargs):
            pass

        def process_weights_after_loading(self, layer):
            self.processed = True

        def apply(self, layer, x, bias=None):
            return x

    class _FakeConfig:
        def get_quant_method(self, layer, prefix):
            return _FakeInner()

        def apply_vllm_mapper(self, mapper):
            pass

    reg = NativeDelegationRegistry(
        {"native_fp8_fp4", "per_leaf_activation_precision"},
        config_factory=lambda kind, args: _FakeConfig(),
    )
    key_nvfp4_w4a4 = DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale", True)
    key_nvfp4_w4a16 = DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale", False)
    key_mxfp4 = DelegateKey("mxfp4", "group", 32, None, "weight_scale", False)
    key_mxfp8 = DelegateKey("mxfp8_e4m3", "group", 32, None, "weight_scale", False)
    key_fp8_w8a8 = DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv", False)
    key_fp8_w8a16 = DelegateKey("fp8_e4m3", "channel", None, None, "weight_scale", False)

    assert native_executed_activation_bits(key_nvfp4_w4a4) == 4
    assert native_executed_activation_bits(key_nvfp4_w4a16) == 16
    assert native_executed_activation_bits(key_mxfp4) == 4
    assert native_executed_activation_bits(key_mxfp8) == 8
    assert native_executed_activation_bits(key_fp8_w8a8) == 8
    assert native_executed_activation_bits(key_fp8_w8a16) == 16

    # Refuses demotion of A16 or A8 leaves to W4A4 / W8A8 native kernels!
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        reg.get_quant_method(key_nvfp4_w4a4, object(), "l0.down", leaf_activation_bits=16)
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        reg.get_quant_method(key_mxfp4, object(), "l0.down", leaf_activation_bits=8)
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        reg.get_quant_method(key_mxfp8, object(), "l0.down", leaf_activation_bits=16)
    with pytest.raises(RuntimeError, match="monotonic activation safety violation"):
        reg.get_quant_method(key_fp8_w8a8, object(), "l0.down", leaf_activation_bits=16)

    # Allows monotonic upgrades (A4 leaf on W4A16 or W8A8, A8 leaf on W8A16).
    assert reg.get_quant_method(key_nvfp4_w4a16, object(), "l0.q", leaf_activation_bits=4) is not None
    assert reg.get_quant_method(key_fp8_w8a16, object(), "l0.q", leaf_activation_bits=8) is not None

    # Static NVFP4 checks finite positive input_global_scale on process_weights_after_loading.
    method_static = reg.get_quant_method(key_nvfp4_w4a4, object(), "l0.q", leaf_activation_bits=4)
    with pytest.raises(ValueError, match="invalid input_global_scale"):
        method_static.process_weights_after_loading(SimpleNamespace(input_global_scale=torch.tensor([0.0])))
    with pytest.raises(ValueError, match="invalid input_global_scale"):
        method_static.process_weights_after_loading(SimpleNamespace(input_global_scale=torch.tensor([-2.0])))
    with pytest.raises(ValueError, match="invalid input_global_scale"):
        method_static.process_weights_after_loading(SimpleNamespace(input_global_scale=torch.tensor([float("nan")])))
    method_static.process_weights_after_loading(SimpleNamespace(input_global_scale=torch.tensor([1.5])))
    assert method_static.inner.processed is True


def test_published_json_schema_includes_activation_precision_fields():
    import json
    from pathlib import Path

    schema_path = Path(__file__).resolve().parents[1] / "docs" / "pqx_config.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    defs = schema["$defs"]
    assert "per_leaf_activation_precision" in defs["mustUnderstandToken"]["enum"]
    assert defs["activationBits"]["enum"] == [4, 8, 16]
    assert set(defs["activationFormat"]["enum"]) == set(ACTIVATION_FORMAT_BITS.keys())
    for leaf_def in ("baseLeaf", "utq1Leaf", "leafDefaults", "leafOverride"):
        props = defs[leaf_def]["properties"]
        assert "activation_bits" in props, f"{leaf_def} missing activation_bits"
        assert "activation_format" in props, f"{leaf_def} missing activation_format"


def test_exl3_int8_gemv_decode_guard(runtime, monkeypatch):
    """P0 regression: EXL3_INT8_GEMV / PQX_INT8_GEMV must NEVER silently demote decode below A16."""
    import os
    from types import SimpleNamespace
    import torch
    from vllm_pqx import ops
    from vllm_pqx.linear import _Projection
    PqxLinearMethod = runtime.method

    # 1) Unset env vars are pinned to EXL3_INT8_GEMV="0" before C++ exl3_gemm can latch default 2.
    monkeypatch.delenv("EXL3_INT8_GEMV", raising=False)
    monkeypatch.delenv("PQX_INT8_GEMV", raising=False)
    assert not ops.int8_gemv_enabled()
    ops.assert_a16_decode_env(name="unit")
    assert os.environ["EXL3_INT8_GEMV"] == "0"

    # Explicit zero or non-numeric strings (C atoi == 0) are permitted.
    for val in ("0", "  0", "", "off"):
        monkeypatch.setenv("EXL3_INT8_GEMV", val)
        monkeypatch.setenv("PQX_INT8_GEMV", "0")
        assert not ops.int8_gemv_enabled()
        ops.assert_a16_decode_env(name="unit")

    # 2) Any C-atoi-nonzero EXL3_INT8_GEMV / PQX_INT8_GEMV (especially EXL3_INT8_GEMV=2) fails closed
    #    across ops.gemm_unchecked, ops.pqx_gemm_fwd, ops.multi_gemv_bf16, and PqxLinearMethod._project!
    trellis = torch.zeros((8, 8, 64), dtype=torch.int16)
    suh = torch.ones((128,), dtype=torch.float16)
    svh = torch.ones((128,), dtype=torch.float16)
    x_f16 = torch.zeros((1, 128), dtype=torch.float16)
    x_bf16 = torch.zeros((1, 128), dtype=torch.bfloat16)

    called = []

    def _forbidden_kernel(*args, **kwargs):
        called.append("called")
        raise AssertionError("kernel must not be invoked when INT8 GEMV is enabled")

    class _FakeKernel:
        def pqx_gemm_fwd(self, *args, **kwargs):
            called.append("pqx_gemm_fwd")
            return torch.zeros((1, 128), dtype=torch.float16)

    m_lin = PqxLinearMethod.__new__(PqxLinearMethod)
    m_lin.prefix = "model.layers.0.self_attn.q_proj"
    m_lin.leaf_specs = [SimpleNamespace(activation_bits=4)]
    m_lin._need_bf16_rescale = False
    plan = _Projection(
        k=4.0, width=128, fp32=False, prefill="fp16", path="fused", sides="in_out",
        gain=1.0, ext_handle=None, b=trellis, u=suh, v=svh, wide=False, rates=False,
        ext_gemm=_forbidden_kernel, out_start=0, out_end=128, has_gain=False,
    )

    for env_key, env_val in (
        ("EXL3_INT8_GEMV", "2"),
        ("EXL3_INT8_GEMV", "1"),
        ("EXL3_INT8_GEMV", "  +2abc"),
        ("EXL3_INT8_GEMV", "-1"),
        ("PQX_INT8_GEMV", "2"),
        ("PQX_INT8_GEMV", "1"),
    ):
        monkeypatch.setenv("EXL3_INT8_GEMV", "0")
        monkeypatch.setenv("PQX_INT8_GEMV", "0")
        monkeypatch.setenv(env_key, env_val)
        assert ops.int8_gemv_enabled()

        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            ops.assert_a16_decode_env(name="test")
        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            ops.gemm_unchecked(_forbidden_kernel, x_f16, trellis, suh, svh, False, 128)
        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            ops.pqx_gemm_fwd(x_f16, trellis, suh, svh, False, 128)
        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            ops.multi_gemv_bf16(
                _forbidden_kernel, x_bf16, [trellis], [suh], [svh], [128], [False], None, None, "off", None
            )
        # Direct decode path in PqxLinearMethod._project
        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            m_lin._project(plan, x_f16, x_f16, None, _FakeKernel(), True, True, False, None)
        # Non-direct decode path (M=1 <= MAX_DECODE_ROWS) in PqxLinearMethod._project
        with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
            m_lin._project(plan, x_f16, x_f16, None, _FakeKernel(), False, False, False, None)

    assert called == [], f"decode kernels must never run under nonzero EXL3_INT8_GEMV: {called}"

    # 3) PqxLinearMethod.process_weights_after_loading refuses EXL3_INT8_GEMV=2 on fused leaves at load time!
    from vllm_pqx.spec_ext import MUL1_MULTIPLIER
    leaf_fused = LeafSpec("proj", "mul1", 4, 128, 128, (128, 128), activation_bits=4)
    layer_fused = runtime.linear.ReplicatedLinear()
    method_fused = PqxLinearMethod([leaf_fused], prefix="proj")
    method_fused.create_weights(layer_fused, 128, [128], 128, 128, torch.float16)
    layer_fused.trellis.weight_loader(layer_fused.trellis, trellis, None)
    layer_fused.suh.weight_loader(layer_fused.suh, suh, None)
    layer_fused.svh.weight_loader(layer_fused.svh, svh, None)
    mul1_val = torch.tensor(MUL1_MULTIPLIER - (1 << 32), dtype=torch.int32)
    layer_fused.mul1.weight_loader(layer_fused.mul1, mul1_val, None)
    monkeypatch.setenv("EXL3_INT8_GEMV", "2")
    monkeypatch.setenv("PQX_INT8_GEMV", "0")
    with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
        method_fused.process_weights_after_loading(layer_fused)
    assert not layer_fused._pqx_ready


def test_native_delegation_decode_a16_guard_and_routing():
    """P0 regression: NativeDelegationRegistry guards M <= decode_m_threshold on W4A4/W8A8 delegates."""
    from types import SimpleNamespace
    import torch
    from vllm_pqx.delegate import (
        DelegateKey,
        NativeDelegationRegistry,
        RotatedNativeLinearMethod,
        _DecodeA16GuardedNativeMethod,
    )
    from vllm_pqx.spec_ext import DEFAULT_DECODE_M_THRESHOLD, DEFAULT_TRELLIS_ROTATION

    class _TrackingNativeMethod:
        def __init__(self, tag):
            self.tag = tag
            self.calls = []
            self.processed = False

        def create_weights(self, layer, *args, **kwargs):
            layer.created = True

        def process_weights_after_loading(self, layer):
            self.processed = True

        def apply(self, layer, x, bias=None):
            self.calls.append((self.tag, tuple(x.shape)))
            return torch.full_like(x, 1.0 if self.tag == "quant_prefill" else 2.0)

    class _FakeConfig:
        def __init__(self, tracker_box):
            self._box = tracker_box

        def get_quant_method(self, layer, prefix):
            inner = _TrackingNativeMethod("quant_prefill")
            self._box.append(inner)
            return inner

        def apply_vllm_mapper(self, mapper):
            pass

    quant_keys = [
        (DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale", True), 4),
        (DelegateKey("mxfp4", "group", 32, None, "weight_scale", False), 4),
        (DelegateKey("mxfp8_e4m3", "group", 32, None, "weight_scale", False), 8),
        (DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv", False), 8),
    ]

    # 1) Unguarded W4A4/W8A8 delegate (decode_method=None) MUST fail closed for 0 < M <= 8,
    #    while permitting prefill M > 8 and opting out of fused pre-quantization!
    for key, leaf_bits in quant_keys:
        box = []
        reg = NativeDelegationRegistry(
            {"native_fp8_fp4", "per_leaf_activation_precision"},
            config_factory=lambda kind, args, _b=box: _FakeConfig(_b),
        )
        layer = SimpleNamespace(input_global_scale=torch.tensor([1.5]))
        method = reg.get_quant_method(key, layer, "l0.proj", leaf_activation_bits=leaf_bits)
        method.create_weights(layer, 128, [128], 128, 128, torch.float16)
        assert layer.requires_unquantized_input is True
        method.process_weights_after_loading(layer)
        assert box[-1].processed is True

        # Decode shapes (M=1, M=8, 3D 2x4=8, 1D unbatched M=1) MUST fail closed!
        for dec_shape in ((1, 128), (DEFAULT_DECODE_M_THRESHOLD, 128), (2, 4, 128), (128,)):
            with pytest.raises(RuntimeError, match="decode A16 activation invariant violation"):
                method.apply(layer, torch.zeros(dec_shape, dtype=torch.float16))
        assert box[-1].calls == []

        # Non-Tensor pre-quantized input fails closed with TypeError!
        with pytest.raises(TypeError, match="unquantized Tensor"):
            method.apply(layer, (torch.zeros((16, 128)), torch.ones(16)))

        # Prefill shapes (M=9, M=32, 3D 3x4=12) dispatch to quantized inner delegate!
        for pre_shape in ((DEFAULT_DECODE_M_THRESHOLD + 1, 128), (32, 128), (3, 4, 128)):
            out = method.apply(layer, torch.zeros(pre_shape, dtype=torch.float16))
            assert float(out.mean().item()) == 1.0
        assert len(box[-1].calls) == 3

    # 2) Row-dependent routing with explicit A16 decode_method_factory (and custom threshold=4):
    #    M <= threshold routes to A16 decode_method; M > threshold routes to quantized inner!
    box2 = []
    decode_box = []

    def _decode_factory(key, layer, prefix):
        dm = _TrackingNativeMethod("a16_decode")
        decode_box.append(dm)
        return dm

    reg_routed = NativeDelegationRegistry(
        {"native_fp8_fp4", "per_leaf_activation_precision"},
        config_factory=lambda kind, args: _FakeConfig(box2),
        decode_method_factory=_decode_factory,
        decode_m_threshold=4,
    )
    key_nv4 = DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale", True)
    layer2 = SimpleNamespace(input_global_scale=torch.tensor([2.0]))
    m2 = reg_routed.get_quant_method(key_nv4, layer2, "l0.q", leaf_activation_bits=4)
    m2.create_weights(layer2, 128, [128], 128, 128, torch.float16)
    m2.process_weights_after_loading(layer2)
    assert box2[0].processed is True and decode_box[0].processed is True

    # Decode rows (M=1, M=4, 3D 2x2=4) -> A16 decode_method (returns 2.0), NEVER quantized inner!
    for dec_shape in ((1, 128), (4, 128), (2, 2, 128)):
        out_dec = m2.apply(layer2, torch.zeros(dec_shape, dtype=torch.float16))
        assert float(out_dec.mean().item()) == 2.0
    assert len(decode_box[0].calls) == 3 and len(box2[0].calls) == 0

    # Prefill rows (M=5, M=64, 3D 2x3=6) -> quantized inner (returns 1.0), NEVER decode_method!
    for pre_shape in ((5, 128), (64, 128), (2, 3, 128)):
        out_pre = m2.apply(layer2, torch.zeros(pre_shape, dtype=torch.float16))
        assert float(out_pre.mean().item()) == 1.0
    assert len(decode_box[0].calls) == 3 and len(box2[0].calls) == 3

    # Empty batch M=0 passes safely to inner without triggering decode path.
    out_empty = m2.apply(layer2, torch.zeros((0, 128), dtype=torch.float16))
    assert out_empty.shape == (0, 128)

    # 3) Composes cleanly with RotatedNativeLinearMethod + static scale check!
    box3 = []
    reg_rot = NativeDelegationRegistry(
        {"native_fp8_fp4", "custom_rotation", "per_leaf_activation_precision"},
        config_factory=lambda kind, args: _FakeConfig(box3),
    )
    dec_callable_calls = []
    m_rot = reg_rot.get_quant_method(
        key_nv4,
        SimpleNamespace(),
        "l0.rot",
        rotation=DEFAULT_TRELLIS_ROTATION,
        leaf_activation_bits=4,
        decode_method=lambda lyr, x, bias=None: (dec_callable_calls.append(tuple(x.shape)) or x),
    )
    assert isinstance(m_rot, RotatedNativeLinearMethod)
    # Build minimal torch.nn.Module layer for rotation parameter registration.
    mod = torch.nn.Module()
    mod.input_global_scale = torch.tensor([1.5])
    m_rot.create_weights(mod, 128, [128], 128, 128, torch.float16)
    mod.suh.weight_loader(mod.suh, torch.ones(128, dtype=torch.float16))
    mod.svh.weight_loader(mod.svh, torch.ones(128, dtype=torch.float16))
    m_rot.process_weights_after_loading(mod)
    m_rot.apply(mod, torch.ones((2, 128), dtype=torch.float16))
    assert dec_callable_calls == [(2, 128)] and box3[0].calls == []
    m_rot.apply(mod, torch.ones((16, 128), dtype=torch.float16))
    assert dec_callable_calls == [(2, 128)] and box3[0].calls == [("quant_prefill", (16, 128))]

    # 4) Already-A16 native keys (nvfp4 W4A16, fp8 channel W8A16) are NOT wrapped in decode guard,
    #    and legacy pre-WS-18 checkpoints without per_leaf_activation_precision stay backward-compatible!
    box4 = []
    reg_a16 = NativeDelegationRegistry(
        {"native_fp8_fp4", "per_leaf_activation_precision"},
        config_factory=lambda kind, args: _FakeConfig(box4),
    )
    key_nv16 = DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale", False)
    m_nv16 = reg_a16.get_quant_method(key_nv16, SimpleNamespace(), "l0.w4a16", leaf_activation_bits=4)
    assert not isinstance(m_nv16, _DecodeA16GuardedNativeMethod)

    box5 = []
    reg_legacy = NativeDelegationRegistry(
        {"native_fp8_fp4"},
        config_factory=lambda kind, args: _FakeConfig(box5),
    )
    m_legacy = reg_legacy.get_quant_method(
        DelegateKey("mxfp4", "group", 32, None, "weight_scale", False), SimpleNamespace(), "l0.legacy"
    )
    assert not isinstance(m_legacy, _DecodeA16GuardedNativeMethod)
