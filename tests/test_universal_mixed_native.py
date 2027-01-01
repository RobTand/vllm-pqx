"""Tests for WS-17 universal mixed-format serving (Linear, Stacked, FusedMoE, Hardware-Maximal Dispatch)."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from _checkpoint import configured, write
from _urtq1 import checkpoint as urtq_checkpoint, decode as urtq_decode, descriptor as urtq_desc, payload as urtq_payload, tensors as urtq_tensors, weight as urtq_weight
from test_linear_and_ops import called, compile_apply, vllm_ops
from vllm_pqx import delegate, native_dispatch, ops
from vllm_pqx.delegate import DelegateKey, dequant_native_reference, fwht_128
from vllm_pqx.native_dispatch import (
    NATIVE_FP_ABI_VERSION,
    SILICON_PROFILES,
    hardware_profile_override,
    native_fp_override,
    plan_native_dispatch,
    profile_for_arch,
)
from vllm_pqx.runtime_contract import URTQ1_RUNTIME_CONTRACT, stacked_launch_structure


# ---------------------------------------------------------------------------
# Spec-exact WS-16 pqx_ext.native_fp ABI v1 CPU contract stub for deterministic tests
# ---------------------------------------------------------------------------

def _key_for_abi(fmt: str, scale_strategy: str | None) -> DelegateKey:
    if fmt == "fp8_e4m3_block" or (fmt == "fp8_e4m3" and scale_strategy == "block"):
        return DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv")
    if fmt in ("fp8_e4m3_channel", "fp8_e4m3"):
        return DelegateKey("fp8_e4m3", "channel", None, None, "weight_scale")
    raise ValueError(f"unsupported fmt {fmt}")


class StubNativeFpMoePlan:
    def __init__(
        self,
        gate_up_weights,
        gate_up_scales,
        down_weights,
        down_scales,
        *,
        expert_formats,
        scale_strategies=None,
        activation="silu",
        limit=0.0,
        g2l=None,
    ):
        self.gu_w = list(gate_up_weights)
        self.gu_s = list(gate_up_scales)
        self.d_w = list(down_weights)
        self.d_s = list(down_scales)
        self.fmts = [expert_formats] * len(self.gu_w) if isinstance(expert_formats, str) else list(expert_formats)
        self.strats = list(scale_strategies) if scale_strategies is not None else [None] * len(self.gu_w)
        self.activation = activation
        self.limit = float(limit)
        self.g2l = g2l
        # Enforce WS-16 ABI dtype contracts for passthrough formats (P1-7) and block-FP8 scale shapes (P0-1).
        for w_gu, w_d, s_gu, fmt in zip(self.gu_w, self.d_w, self.gu_s, self.fmts):
            if fmt == "bf16":
                assert w_gu.dtype == torch.bfloat16 and w_d.dtype == torch.bfloat16, "WS-16 bf16 requires bfloat16"
            elif fmt == "fp16":
                assert w_gu.dtype == torch.float16 and w_d.dtype == torch.float16, "WS-16 fp16 requires float16"
            elif fmt == "fp8_e4m3_block":
                expected_n_blks = (w_gu.shape[0] + 127) // 128
                assert s_gu.shape[0] == expected_n_blks, f"WS-16 fp8_block scale rows {s_gu.shape[0]} != {expected_n_blks}"
        self.table = torch.zeros(128 * len(self.gu_w), dtype=torch.uint8)
        self.calls = []

    def workspace_bytes(self, rows, topk):
        return max(512, rows * topk * 16)

    def resident_tensors(self):
        # Match WS-16 NativeFpMoeDevicePlan::resident_tensors() EXACTLY: only table_ and g2l_ (NOT weights!).
        tensors = [self.table]
        if self.g2l is not None:
            tensors.append(self.g2l)
        return tensors

    def _dequant(self, w, s, fmt, strat):
        if fmt in ("bf16", "fp16"):
            return w.double()
        return dequant_native_reference(_key_for_abi(fmt, strat), w, s)

    def run_into(self, x, topk_ids, topk_weights, out, work, *, backend="auto"):
        self.calls.append((x.shape[0], backend))
        self.work = work
        bsz, hidden = x.shape
        acc = torch.zeros((bsz, hidden), dtype=torch.float64, device=x.device)
        for row in range(bsz):
            for slot in range(topk_ids.shape[1]):
                gid = int(topk_ids[row, slot].item())
                w_r = float(topk_weights[row, slot].item())
                if w_r == 0.0 or gid < 0:
                    continue
                lid = int(self.g2l[gid].item()) if self.g2l is not None else gid
                if lid < 0:
                    continue
                fmt, strat = self.fmts[lid], self.strats[lid]
                w_gu = self._dequant(self.gu_w[lid], self.gu_s[lid], fmt, strat)
                w_d = self._dequant(self.d_w[lid], self.d_s[lid], fmt, strat)
                xr = x[row].double()
                if self.activation == "relu2":
                    h = torch.relu(xr @ w_gu.T).square()
                else:
                    inter = w_gu.shape[0] // 2
                    g = xr @ w_gu[:inter].T
                    u = xr @ w_gu[inter:].T
                    if self.limit:
                        g = g.clamp(max=self.limit)
                        u = u.clamp(-self.limit, self.limit)
                    if self.activation == "silu":
                        h = F.silu(g) * u
                    elif self.activation == "swiglu_oai":
                        h = (g * torch.sigmoid(1.702 * g)) * (u + 1.0)
                    else:
                        h = F.gelu(g, approximate="tanh") * u
                acc[row] += (h @ w_d.T) * w_r
        out.copy_(acc.to(out.dtype))


class StubNativeFpModule:
    NATIVE_FP_ABI_VERSION = NATIVE_FP_ABI_VERSION
    NativeFpMoePlan = StubNativeFpMoePlan

    def __init__(self, arch="sm_121a"):
        self.arch = arch
        self.calls = []

    def native_fp_capabilities(self, device=-1):
        p = SILICON_PROFILES[self.arch]
        return {
            "abi_version": NATIVE_FP_ABI_VERSION,
            "backend": p["backend"],
            "arch": p["arch"],
            "is_uma": p["is_uma"],
            "has_hw_fp8": p["has_hw_fp8"],
            "decode_m_threshold": p["decode_m_threshold"],
            "hw_fp8_m_threshold": p["hw_fp8_m_threshold"],
        }

    def native_fp_linear(
        self,
        x,
        weight,
        weight_scale,
        fmt,
        *,
        bias=None,
        scale_strategy=None,
        out=None,
        workspace=None,
        backend="auto",
    ):
        # Enforce WS-16 native_fp_host.cu exact forced-backend eligibility checks (P1-1).
        caps = self.native_fp_capabilities()
        n = int(weight.shape[0])
        k = int(weight.shape[1])
        if backend == "hw_fp8":
            if fmt != "fp8_e4m3_channel" or not caps["has_hw_fp8"] or (k % 16) != 0 or (n % 16) != 0:
                raise RuntimeError(f"native_fp_linear: backend='hw_fp8' unavailable for fmt={fmt}")
        self.calls.append((fmt, x.shape[0], backend))
        w_ref = dequant_native_reference(_key_for_abi(fmt, scale_strategy), weight, weight_scale)
        y = (x.double() @ w_ref.T).to(x.dtype)
        if bias is not None:
            y = y + bias.to(x.dtype)
        if out is not None:
            out.copy_(y)
            return out
        return y


# ---------------------------------------------------------------------------
# Helpers to build exact physical native safetensors payloads
# ---------------------------------------------------------------------------

def _to_bytes(t: torch.Tensor) -> bytes:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).numpy().tobytes()
    if t.dtype == torch.float8_e4m3fn:
        return t.contiguous().view(torch.uint8).numpy().tobytes()
    return t.contiguous().numpy().tobytes()


def _make_fp8_rotated(prefix: str, k: int, n: int, *, seed: int = 1, sides: str = "in_out"):
    data, meta, ref = _make_fp8_channel(prefix, k, n, seed=seed)
    data[f"{prefix}.ext.weight"] = data.pop(f"{prefix}.weight")
    meta["rotation"] = dict(kind="hadamard", block_size=128, sides=sides, scale_dtype="fp16")
    g = torch.Generator().manual_seed(seed + 1000)
    for name, size in (("suh", k), ("svh", n)):
        if sides in ("in_out", "in_only" if name == "suh" else "out_only"):
            sign = torch.where(torch.randint(0, 2, (size,), generator=g) == 0, 1.0, -1.0).half()
            data[f"{prefix}.{name}"] = ("F16", [size], _to_bytes(sign))
    return data, meta, ref


def _make_fp8_channel(prefix: str, k: int, n: int, *, seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((n, k), generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = (torch.rand((n, 1), generator=g) * 0.5 + 0.1).float()
    data = {
        f"{prefix}.weight": ("F8_E4M3", [n, k], _to_bytes(w)),
        f"{prefix}.weight_scale": ("F32", [n, 1], _to_bytes(s)),
    }
    meta = dict(quant_format="fp8_e4m3", scale_strategy="channel")
    ref = dequant_native_reference(DelegateKey("fp8_e4m3", "channel"), w, s)
    return data, meta, ref


def _make_fp8_block(prefix: str, k: int, n: int, *, seed: int = 4):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((n, k), generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = (torch.rand((math.ceil(n / 128), math.ceil(k / 128)), generator=g) * 0.5 + 0.1).float()
    data = {
        f"{prefix}.weight": ("F8_E4M3", [n, k], _to_bytes(w)),
        f"{prefix}.weight_scale_inv": ("F32", list(s.shape), _to_bytes(s)),
    }
    meta = dict(quant_format="fp8_e4m3", scale_strategy="block", block_structure=[128, 128])
    ref = dequant_native_reference(DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv"), w, s)
    return data, meta, ref


def _make_bf16(prefix: str, k: int, n: int, *, seed: int = 6):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((n, k), generator=g) * 0.1).to(torch.bfloat16)
    data = {f"{prefix}.weight": ("BF16", [n, k], _to_bytes(w))}
    meta = dict(quant_format="bf16")
    return data, meta, w.double()


def _tensors_from_payload(data: dict) -> dict[str, torch.Tensor]:
    out = {}
    dtype_map = {
        "I16": torch.int16,
        "I32": torch.int32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "U8": torch.uint8,
        "F8_E4M3": torch.float8_e4m3fn,
    }
    for key, (tag, shape, raw) in data.items():
        if tag == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).reshape(shape).clone()
        elif tag == "F8_E4M3":
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(shape).clone()
        else:
            t = torch.frombuffer(bytearray(raw), dtype=dtype_map[tag]).reshape(shape).clone()
        out[key] = t
    return out


# ---------------------------------------------------------------------------
# 1. Hardware-Maximal Dispatch Matrix across all 8 silicon profiles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch,want_fp8_ch_pre,want_uma", [
    ("sm_121a", "hw_fp8", True),
    ("sm_120", "hw_fp8", False),
    ("sm_89", "hw_fp8", False),
    ("sm_86", "dequant_blas", False),
    ("sm_80", "dequant_blas", False),
    ("gfx1201", "hw_fp8", False),
    ("gfx1151", "dequant_blas", True),
    ("apple_metal", "dequant_blas", True),
])
def test_dispatch_matrix_with_native_fp(arch, want_fp8_ch_pre, want_uma):
    profile = profile_for_arch(arch, has_native_fp=True)
    assert profile.is_uma is want_uma
    fp8c = plan_native_dispatch(DelegateKey("fp8_e4m3", "channel"), profile)
    fp8b = plan_native_dispatch(DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv"), profile)

    for plan in (fp8c, fp8b):
        assert plan.decode_backend == "gemv"
        assert plan.decode_m_threshold == 8
    assert fp8c.prefill_backend == want_fp8_ch_pre
    # P1-1: WS-16 hw_fp8_gemm_into accepts fp8_e4m3_channel only; block FP8 routes to dequant_blas.
    assert fp8b.prefill_backend == "dequant_blas"


@pytest.mark.parametrize("arch,admits_fp8", [
    ("sm_121a", True),
    ("sm_120", True),
    ("sm_89", True),
    ("sm_86", False),
    ("sm_80", False),
    ("gfx1201", True),
    ("gfx1151", False),
    ("apple_metal", False),
])
def test_dispatch_fail_closed_without_native_fp(arch, admits_fp8):
    profile = profile_for_arch(arch, has_native_fp=False)
    for key, ok in (
        (DelegateKey("fp8_e4m3", "channel"), admits_fp8),
        (DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv"), admits_fp8),
    ):
        if ok:
            plan = plan_native_dispatch(key, profile, stock_supported=True)
            assert plan.decode_backend == "stock_vllm" and plan.prefill_backend == "stock_vllm"
        else:
            with pytest.raises(NotImplementedError, match=arch):
                plan_native_dispatch(key, profile, stock_supported=True)
        # Without stock delegation AND without native_fp, even Blackwell fails closed.
        with pytest.raises(NotImplementedError, match=arch):
            plan_native_dispatch(key, profile, stock_supported=False)


# ---------------------------------------------------------------------------
# 2. Stacked & Mixed Linear (QKV, gate_up, fused single native leaf, rotated native, TP=2)
# ---------------------------------------------------------------------------

def test_stacked_qkv_mixed_urtq1_fp8_channel_fp8_block_tp2_and_kv_replication(runtime, monkeypatch, tmp_path):
    from test_urtq1_runtime import ReferenceLinear

    ext = SimpleNamespace(URTQ1_ABI_VERSION=1, urtq1_target=lambda index: "sm_121a", Urtq1LinearPlan=ReferenceLinear)
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    stub = StubNativeFpModule("sm_121a")

    k = 128
    nq, nk, nv = 256, 128, 128
    q_data = urtq_payload("q_proj", k, nq, rate=4.0, seed=10)
    k_data, k_meta, k_ref = _make_fp8_channel("k_proj", k, nk, seed=11)
    v_data, v_meta, v_ref = _make_fp8_block("v_proj", k, nv, seed=12)
    all_data = q_data | k_data | v_data
    leaves = {"q_proj": urtq_desc(4.0), "k_proj": k_meta, "v_proj": v_meta}
    urtq_checkpoint(tmp_path, all_data, leaves, defaults=urtq_desc(4.0), tokens=("native_fp8_fp4",))

    raw = _tensors_from_payload(all_data)
    q_ref = urtq_weight(raw["q_proj.ext.trellis"], raw["q_proj.su"], raw["q_proj.sv"], 8).T.double()

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        for rank in (0, 1):
            layer = runtime.linear.QKVParallelLinear()
            layer.tp_size, layer.tp_rank, layer.num_kv_head_replicas = 2, rank, 2
            cfg = configured(runtime, tmp_path)
            method = layer.quant_method = cfg.get_quant_method(layer, "qkv_proj")
            method.create_weights(layer, k, [nq // 2, nk, nv], k, nq + nk + nv, torch.bfloat16)
            mapper = cfg.get_checkpoint_weight_mapper()
            ids = {"q_proj": "q", "k_proj": "k", "v_proj": "v"}
            for name, val in mapper.apply(raw.items()):
                prefix, _, kind = name.rpartition(".")
                p = getattr(layer, kind)
                p.weight_loader(p, val, ids[prefix])
            method.process_weights_after_loading(layer)
            cfg.verify_complete_consumption(require_writes=True)

            # Decode (M=2 <= 8) routes native slices to zero-spill GEMV
            gen_x = torch.Generator().manual_seed(4200 + rank)
            stub.calls.clear()
            x_dec = torch.randn((2, k), generator=gen_x, dtype=torch.bfloat16)
            y_dec = method.apply(layer, x_dec)
            assert [b for _, _, b in stub.calls] == ["gemv", "gemv"]

            # Prefill (M=64 >= hw_fp8_m_threshold): fp8_e4m3_channel delegates to WS-16 auto (hw_fp8 with capture-safe fallback),
            # while fp8_e4m3_block routes to dequant_blas (WS-16 hw_fp8 accepts channel FP8 only).
            stub.calls.clear()
            x_pre = torch.randn((64, k), generator=gen_x, dtype=torch.bfloat16)
            y_pre = method.apply(layer, x_pre)
            assert stub.calls == [("fp8_e4m3_channel", 64, "auto"), ("fp8_e4m3_block", 64, "dequant_blas")]

            q_slice = q_ref[rank * (nq // 2):(rank + 1) * (nq // 2)]
            want_dec = torch.cat([
                (x_dec.double() @ q_slice.T).to(torch.bfloat16),
                (x_dec.double() @ k_ref.T).to(torch.bfloat16),
                (x_dec.double() @ v_ref.T).to(torch.bfloat16),
            ], dim=-1)
            want_pre = torch.cat([
                (x_pre.double() @ q_slice.T).to(torch.bfloat16),
                (x_pre.double() @ k_ref.T).to(torch.bfloat16),
                (x_pre.double() @ v_ref.T).to(torch.bfloat16),
            ], dim=-1)
            torch.testing.assert_close(y_dec, want_dec, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(y_pre, want_pre, atol=2e-2, rtol=2e-2)
            assert ops.urtq1_route_census(layer) == {
                "urtq1": {"native": 1, "fallback": 0, "plain": 0},
                "fp8_e4m3": {"native": 2, "fallback": 0, "plain": 0},
            }


def test_stacked_gate_up_block_fp8_and_rotated_fp8(runtime, tmp_path):
    stub = StubNativeFpModule("gfx1201")
    k, n = 128, 128
    g_data, g_meta, g_ref = _make_fp8_block("gate_proj", k, n, seed=21)
    u_data, u_meta, u_ref = _make_fp8_block("up_proj", k, n, seed=22)
    r_data, r_meta, r_ref = _make_fp8_rotated("rot_proj", k, n, seed=23)
    b_data, b_meta, b_ref = _make_bf16("plain_proj", k, n, seed=24)

    all_data = g_data | u_data | r_data | b_data
    def edit(storage):
        storage["gate_proj"].update(g_meta)
        storage["up_proj"].update(u_meta)
        storage["rot_proj"].update(r_meta)
        storage["plain_proj"].update(b_meta)

    write(tmp_path, all_data, extended=True, edit=edit,
          changes=dict(must_understand=["native_fp8_fp4", "custom_rotation"]))
    raw = _tensors_from_payload(all_data)
    suh, svh = raw["rot_proj.suh"], raw["rot_proj.svh"]

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("gfx1201", has_native_fp=True)):
        cfg = configured(runtime, tmp_path)
        gate_up = runtime.linear.MergedColumnParallelLinear()
        rot_layer = runtime.linear.ColumnParallelLinear()
        plain_layer = runtime.linear.ColumnParallelLinear()
        rot_layer.input_size, rot_layer.output_size = k, n

        m_gu = cfg.get_quant_method(gate_up, "gate_up_proj")
        m_rot = cfg.get_quant_method(rot_layer, "rot_proj")
        assert isinstance(cfg.get_quant_method(plain_layer, "plain_proj"), runtime.linear.UnquantizedLinearMethod)

        m_gu.create_weights(gate_up, k, [n, n], k, 2 * n, torch.float16)
        m_rot.create_weights(rot_layer, k, [n], k, n, torch.float16)

        mapper = cfg.get_checkpoint_weight_mapper()
        for name, val in mapper.apply(raw.items()):
            prefix, _, kind = name.rpartition(".")
            if prefix in ("gate_proj", "up_proj"):
                p = getattr(gate_up, kind)
                p.weight_loader(p, val, 0 if prefix == "gate_proj" else 1)
            elif prefix == "rot_proj":
                p = getattr(rot_layer, kind)
                p.weight_loader(p, val, None)
            elif prefix == "plain_proj":
                cfg.record_write("plain_proj.weight", "plain_proj.weight")

        m_gu.process_weights_after_loading(gate_up)
        m_rot.process_weights_after_loading(rot_layer)
        cfg.verify_complete_consumption(require_writes=True)
        assert "rot_proj.ext.weight" in cfg.written_keys

        # On gfx1201 (RDNA 4): prefill M=32 uses dequant_blas for block FP8
        stub.calls.clear()
        x = torch.randn((32, k), dtype=torch.float16)
        y_gu = m_gu.apply(gate_up, x)
        assert stub.calls == [("fp8_e4m3_block", 32, "dequant_blas")] * 2
        want_gu = torch.cat([(x.double() @ g_ref.T).half(), (x.double() @ u_ref.T).half()], dim=-1)
        torch.testing.assert_close(y_gu, want_gu, atol=1e-3, rtol=1e-3)

        # Rotated FP8 exact parity with fwht_128(x * suh) @ W_ref.T -> fwht_128 * svh
        y_rot = m_rot.apply(rot_layer, x[:2])
        x_rot = fwht_128(x[:2].float() * suh.float()).half()
        want_rot = (fwht_128((x_rot.double() @ r_ref.T).float()) * svh.float()).half()
        torch.testing.assert_close(y_rot, want_rot, atol=2e-2, rtol=2e-2)


def test_stock_vllm_delegation_in_stacked_native_without_native_fp(runtime, tmp_path):
    """When pqx_ext.native_fp is absent on HW-FP8 silicon, stacked native delegates cleanly with zero duplication."""
    k, n = 128, 128
    g_data, g_meta, g_ref = _make_fp8_channel("gate_proj", k, n, seed=31)
    u_data, u_meta, u_ref = _make_bf16("up_proj", k, n, seed=32)
    all_data = g_data | u_data

    def edit(storage):
        storage["gate_proj"].update(g_meta)
        storage["up_proj"].update(u_meta)

    write(tmp_path, all_data, extended=True, edit=edit, changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(all_data)

    class StockFp8Method:
        def create_weights(self, layer, d, widths, full_d, full_n, dtype):
            layer.register_parameter("weight", torch.nn.Parameter(torch.empty((widths[0], d), dtype=torch.float8_e4m3fn), requires_grad=False))
            layer.register_parameter("weight_scale", torch.nn.Parameter(torch.empty((widths[0], 1), dtype=torch.float32), requires_grad=False))

        def process_weights_after_loading(self, layer):
            layer._processed = True

        def apply(self, layer, x, bias=None):
            w = layer.weight.double() * layer.weight_scale.double()
            return (x.double() @ w.T).to(x.dtype)

    class StockFactory:
        def __init__(self, kind, args):
            self.kind, self.args = kind, args

        def apply_vllm_mapper(self, mapper):
            pass

        def get_quant_method(self, layer, prefix):
            return StockFp8Method()

    with native_fp_override(None), hardware_profile_override(profile_for_arch("sm_89", has_native_fp=False)):
        cfg = configured(runtime, tmp_path)
        cfg.native._factory = StockFactory
        layer = runtime.linear.MergedColumnParallelLinear()
        method = cfg.get_quant_method(layer, "gate_up_proj")
        method.create_weights(layer, k, [n, n], k, 2 * n, torch.bfloat16)
        for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
            prefix, _, kind = name.rpartition(".")
            p = getattr(layer, kind)
            p.weight_loader(p, val, 0 if prefix == "gate_proj" else 1)
        method.process_weights_after_loading(layer)
        cfg.verify_complete_consumption(require_writes=True)

        # Staging buffers for slot 0 were released after stock delegation (zero duplicate weight bytes).
        assert "_pqx_weight_0" not in layer._buffers
        assert "_pqx_weight_scale_0" not in layer._buffers
        res_bytes = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
        expected_bytes = (n * k) + (n * 4) + (n * k * 2)  # fp8 weight + fp32 scale + bf16 weight
        assert res_bytes == expected_bytes

        x = torch.randn((4, k), dtype=torch.bfloat16)
        got = method.apply(layer, x)
        want = torch.cat([(x.double() @ g_ref.T).bfloat16(), (x.double() @ u_ref.T).bfloat16()], dim=-1)
        torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 3. Heterogeneous & All-Native FusedMoE (URTQ1 + FP8 + BF16)
# ---------------------------------------------------------------------------

def _reference_moe_forward(x, topk_ids, topk_weights, expert_refs, *, gated=True, activation="silu", limit=0.0):
    bsz, hidden = x.shape
    acc = torch.zeros((bsz, hidden), dtype=torch.float64)
    for row in range(bsz):
        for slot in range(topk_ids.shape[1]):
            e = int(topk_ids[row, slot].item())
            w_r = float(topk_weights[row, slot].item())
            if e < 0 or w_r == 0.0 or e not in expert_refs:
                continue
            xr = x[row].double()
            if gated:
                w1, w3, w2 = expert_refs[e]
                g = xr @ w1.T
                u = xr @ w3.T
                if limit:
                    g = g.clamp(max=limit)
                    u = u.clamp(-limit, limit)
                mid = (F.silu(g) if activation == "silu" else F.gelu(g, approximate="tanh")) * u
            else:
                w1, w2 = expert_refs[e]
                mid = torch.relu(xr @ w1.T).square()
            acc[row] += (mid @ w2.T) * w_r
    return acc.to(x.dtype)


def test_heterogeneous_moe_all_served_formats_tp2_and_ep(runtime, monkeypatch, tmp_path):
    """One FusedMoE layer combining URTQ1 + FP8 channel + FP8 block + BF16 + split-role expert."""
    from test_urtq1_runtime import ReferenceLinear, ReferenceMoe

    ext = SimpleNamespace(
        URTQ1_ABI_VERSION=1,
        urtq1_target=lambda index: "sm_121a",
        Urtq1LinearPlan=ReferenceLinear,
        Urtq1MoePlan=ReferenceMoe,
    )
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    stub = StubNativeFpModule("sm_121a")

    hidden, full_inter = 128, 256
    num_experts = 6
    # Expert 0: URTQ1 (Bucket A)
    # Expert 1: FP8 channel (Bucket B -> NativeFpMoePlan)
    # Expert 2: FP8 block (Bucket B -> NativeFpMoePlan)
    # Expert 3: FP8 block 128x128 (Bucket B -> NativeFpMoePlan)
    # Expert 4: FP8 block + FP8_channel split-role (Bucket C -> NativeSliceRunner)
    # Expert 5: BF16 (Bucket B -> NativeFpMoePlan)
    data = {}
    leaves = {}
    expert_refs_full = {}

    # E0: URTQ1
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 100),
        ("up_proj", (hidden, full_inter), 101),
        ("down_proj", (full_inter, hidden), 102),
    ):
        p = f"moe.experts.0.{role}"
        data |= urtq_payload(p, d_in, d_out, rate=4.0, seed=seed)
        leaves[p] = urtq_desc(4.0)

    # E1: FP8 channel
    e1 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 110),
        ("up_proj", (hidden, full_inter), 111),
        ("down_proj", (full_inter, hidden), 112),
    ):
        p = f"moe.experts.1.{role}"
        d, m, ref = _make_fp8_channel(p, d_in, d_out, seed=seed)
        data |= d
        leaves[p] = m
        e1.append(ref)
    expert_refs_full[1] = tuple(e1)

    # E2: FP8 block
    e2 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 120),
        ("up_proj", (hidden, full_inter), 121),
        ("down_proj", (full_inter, hidden), 122),
    ):
        p = f"moe.experts.2.{role}"
        d, m, ref = _make_fp8_block(p, d_in, d_out, seed=seed)
        data |= d
        leaves[p] = m
        e2.append(ref)
    expert_refs_full[2] = tuple(e2)

    # E3: FP8 block 128x128
    e3 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 130),
        ("up_proj", (hidden, full_inter), 131),
        ("down_proj", (full_inter, hidden), 132),
    ):
        p = f"moe.experts.3.{role}"
        d, m, ref = _make_fp8_block(p, d_in, d_out, seed=seed)
        data |= d
        leaves[p] = m
        e3.append(ref)
    expert_refs_full[3] = tuple(e3)

    # E4: Split-role FP8 block (gate) + FP8 channel (up, down) -> Bucket C!
    d_g, m_g, ref_g = _make_fp8_block("moe.experts.4.gate_proj", hidden, full_inter, seed=140)
    d_u, m_u, ref_u = _make_fp8_channel("moe.experts.4.up_proj", hidden, full_inter, seed=141)
    d_d, m_d, ref_d = _make_fp8_channel("moe.experts.4.down_proj", full_inter, hidden, seed=142)
    data |= d_g | d_u | d_d
    leaves["moe.experts.4.gate_proj"] = m_g
    leaves["moe.experts.4.up_proj"] = m_u
    leaves["moe.experts.4.down_proj"] = m_d
    expert_refs_full[4] = (ref_g, ref_u, ref_d)

    # E5: BF16
    e5 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 150),
        ("up_proj", (hidden, full_inter), 151),
        ("down_proj", (full_inter, hidden), 152),
    ):
        p = f"moe.experts.5.{role}"
        d, m, ref = _make_bf16(p, d_in, d_out, seed=seed)
        data |= d
        leaves[p] = m
        e5.append(ref)
    expert_refs_full[5] = tuple(e5)

    urtq_checkpoint(tmp_path, data, leaves, defaults=urtq_desc(4.0), tokens=("native_fp8_fp4",))
    raw = _tensors_from_payload(data)
    expert_refs_full[0] = (
        urtq_weight(raw["moe.experts.0.gate_proj.ext.trellis"], raw["moe.experts.0.gate_proj.su"], raw["moe.experts.0.gate_proj.sv"], 8).T.double(),
        urtq_weight(raw["moe.experts.0.up_proj.ext.trellis"], raw["moe.experts.0.up_proj.su"], raw["moe.experts.0.up_proj.sv"], 8).T.double(),
        urtq_weight(raw["moe.experts.0.down_proj.ext.trellis"], raw["moe.experts.0.down_proj.su"], raw["moe.experts.0.down_proj.sv"], 8).T.double(),
    )

    g = torch.Generator().manual_seed(999)
    x = (torch.randn((4, hidden), generator=g) * 0.15).to(torch.bfloat16)
    topk_ids = torch.tensor([[0, 1, 4], [2, 3, 5], [1, 4, 5], [0, 2, 3]], dtype=torch.int64)
    topk_weights = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.5, 0.25, 0.25], [0.6, 0.2, 0.2]], dtype=torch.float32)

    # Test TP=2: sum of both TP ranks equals full reference (both combined and per-expert)!
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        tp_layers_methods = []
        tp_partials = []
        for rank in (0, 1):
            layer = runtime.experts(num_experts=num_experts, topk=3)
            layer.moe_config.hidden_dim = hidden
            layer.moe_config.intermediate_size_per_partition = full_inter // 2
            layer.moe_config.tp_size = 2
            layer.moe_config.tp_rank = rank
            layer.swiglu_limit = 7.0
            layer.load_weights = lambda w: iter(())
            cfg = configured(runtime, tmp_path)
            method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
            method.create_weights(layer, num_experts, hidden, full_inter // 2, torch.bfloat16)
            mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
            list(layer.load_weights(mapped))
            method.process_weights_after_loading(layer)
            cfg.verify_complete_consumption(require_writes=True)

            # Verify all 3 buckets bound cleanly!
            assert method._urtq_handle is not None  # Bucket A: E0
            assert method._native_fp_plan is not None  # Bucket B: E1, E2, E3, E5
            assert len(method._general_experts) == 1  # Bucket C: E4
            # Verify staged gate/up buffers were released for Bucket B experts (zero duplication)
            for lid in (1, 2, 3, 5):
                assert f"_pqx_moe_w1_weight_{lid}" not in layer._buffers
            assert ops.resident_tensors(layer)

            tp_layers_methods.append((layer, method))
            tp_partials.append(method.apply(layer, x, topk_weights, topk_ids).float())

        got_tp = (tp_partials[0] + tp_partials[1]).to(torch.bfloat16)
        want = _reference_moe_forward(x, topk_ids, topk_weights, expert_refs_full, gated=True, activation="silu", limit=7.0)
        torch.testing.assert_close(got_tp, want, atol=3e-2, rtol=3e-2)

        # Also assert every single expert (E0..E5) individually under TP=2 so no format can hide behind another!
        for e in range(num_experts):
            solo_ids = torch.full((4, 3), e, dtype=torch.int64)
            solo_w = torch.tensor([[1.0, 0.0, 0.0]] * 4, dtype=torch.float32)
            p0 = tp_layers_methods[0][1].apply(tp_layers_methods[0][0], x, solo_w, solo_ids).float()
            p1 = tp_layers_methods[1][1].apply(tp_layers_methods[1][0], x, solo_w, solo_ids).float()
            got_e = (p0 + p1).to(torch.bfloat16)
            want_e = _reference_moe_forward(x, solo_ids, solo_w, expert_refs_full, gated=True, activation="silu", limit=7.0)
            torch.testing.assert_close(got_e, want_e, atol=3e-2, rtol=3e-2)

        # Test EP=2: rank 0 owns experts {0, 2, 4}, rank 1 owns experts {1, 3, 5}
        ep_partials = []
        for ep_map in ([0, -1, 1, -1, 2, -1], [-1, 0, -1, 1, -1, 2]):
            layer = runtime.experts(num_experts=num_experts, topk=3, expert_map=ep_map)
            layer.moe_config.hidden_dim = hidden
            layer.moe_config.intermediate_size_per_partition = full_inter
            layer.load_weights = lambda w: iter(())
            cfg = configured(runtime, tmp_path)
            method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
            method.create_weights(layer, 3, hidden, full_inter, torch.bfloat16)
            mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
            list(layer.load_weights(mapped))
            method.process_weights_after_loading(layer)
            ep_partials.append(method.apply(layer, x, topk_weights, topk_ids).float())
        got_ep = (ep_partials[0] + ep_partials[1]).to(torch.bfloat16)
        want_unclamped = _reference_moe_forward(x, topk_ids, topk_weights, expert_refs_full, gated=True, activation="silu", limit=0.0)
        torch.testing.assert_close(got_ep, want_unclamped, atol=3e-2, rtol=3e-2)


def test_all_native_moe_relu2_non_gated(runtime, tmp_path):
    """All-native non-gated relu2_no_mul MoE with fp8_e4m3_block + fp8_e4m3_channel."""
    stub = StubNativeFpModule("sm_86")
    hidden, inter = 128, 128
    data, leaves, refs = {}, {}, {}
    d1, m1, r1 = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=200)
    d2, m2, r2 = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=201)
    d3, m3, r3 = _make_fp8_channel("moe.experts.1.gate_proj", hidden, inter, seed=202)
    d4, m4, r4 = _make_fp8_channel("moe.experts.1.down_proj", inter, hidden, seed=203)
    data |= d1 | d2 | d3 | d4
    leaves = {
        "moe.experts.0.gate_proj": m1,
        "moe.experts.0.down_proj": m2,
        "moe.experts.1.gate_proj": m3,
        "moe.experts.1.down_proj": m4,
    }
    refs = {0: (r1, r2), 1: (r3, r4)}

    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_86", has_native_fp=True)):
        layer = runtime.experts(num_experts=2, topk=2)
        layer.ckpt_up_proj_name = None
        layer.moe_config.is_act_and_mul = False
        layer.moe_config.activation = "relu2_no_mul"
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda w: iter(())

        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 2, hidden, inter, torch.float16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)
        cfg.verify_complete_consumption(require_writes=True)

        g_x = torch.Generator().manual_seed(204)
        x = torch.randn((3, hidden), generator=g_x, dtype=torch.float16)
        ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int64)
        w = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
        got = method.apply(layer, x, w, ids)
        want = _reference_moe_forward(x, ids, w, refs, gated=False, activation="relu2")
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 6. R1 Anti-Sabotage Regression Tests (P0-1..P0-3, P1-1..P1-20, P3)
# ---------------------------------------------------------------------------

def test_p0_1_gated_block_fp8_non_128_inter_routes_bucket_c_and_matches_reference(runtime, tmp_path):
    """P0-1: I=96, H=128 gated block-FP8 must NOT fuse gate+up scales into Bucket B; Bucket C matches reference."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 96
    d1, m1, r1 = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=301)
    d3, m3, r3 = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=302)
    d2, m2, r2 = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=303)
    data = d1 | d3 | d2
    leaves = {
        "moe.experts.0.gate_proj": m1,
        "moe.experts.0.up_proj": m3,
        "moe.experts.0.down_proj": m2,
    }
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=1, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda w: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 1, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)
        assert method._native_fp_plan is None  # Must NOT fuse misaligned block-FP8 gate/up into Bucket B
        assert len(method._general_experts) == 1  # Executed separately in Bucket C

        gen = torch.Generator().manual_seed(304)
        x = (torch.randn((4, hidden), generator=gen) * 0.25).to(torch.bfloat16)
        ids = torch.zeros((4, 1), dtype=torch.int64)
        w = torch.ones((4, 1), dtype=torch.float32)
        got = method.apply(layer, x, w, ids)
        want = _reference_moe_forward(x, ids, w, {0: (r1, r3, r2)}, gated=True, activation="silu")
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_p0_2_limited_silu_vs_swiglu_oai_separate_formulas(runtime, tmp_path):
    """P0-2: silu with limit=7 on (g=1, u=0) MUST produce 0.0, whereas swiglu_oai with limit=7 produces ~0.846."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    w_gate = torch.zeros((inter, hidden), dtype=torch.bfloat16)
    w_gate[:, 0] = 1.0  # g = x[:, 0] = 1.0
    w_up = torch.zeros((inter, hidden), dtype=torch.bfloat16)  # u = 0.0
    w_down = torch.zeros((hidden, inter), dtype=torch.bfloat16)
    w_down[0, 0] = 1.0  # out[:, 0] = act(g=1.0, u=0.0)
    data = {
        "moe.experts.0.gate_proj.weight": ("BF16", [inter, hidden], _to_bytes(w_gate)),
        "moe.experts.0.up_proj.weight": ("BF16", [inter, hidden], _to_bytes(w_up)),
        "moe.experts.0.down_proj.weight": ("BF16", [hidden, inter], _to_bytes(w_down)),
    }
    # Add a dummy native expert 1 so PqxMixedMoEMethod is selected.
    d1, m1, _ = _make_fp8_block("moe.experts.1.gate_proj", hidden, inter, seed=310)
    d3, m3, _ = _make_fp8_block("moe.experts.1.up_proj", hidden, inter, seed=311)
    d2, m2, _ = _make_fp8_block("moe.experts.1.down_proj", inter, hidden, seed=312)
    data |= d1 | d3 | d2
    leaves = {
        "moe.experts.0.gate_proj": {"quant_format": "bf16"},
        "moe.experts.0.up_proj": {"quant_format": "bf16"},
        "moe.experts.0.down_proj": {"quant_format": "bf16"},
        "moe.experts.1.gate_proj": m1,
        "moe.experts.1.up_proj": m3,
        "moe.experts.1.down_proj": m2,
    }
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    x = torch.zeros((1, hidden), dtype=torch.bfloat16)
    x[0, 0] = 1.0
    ids = torch.zeros((1, 1), dtype=torch.int64)
    w = torch.ones((1, 1), dtype=torch.float32)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        for act_name, expected_val in (("silu", 0.0), ("swiglu_oai", 1.0 / (1.0 + math.exp(-1.702)))):
            layer = runtime.experts(num_experts=2, topk=1)
            layer.moe_config.activation = act_name
            layer.moe_config.hidden_dim = hidden
            layer.moe_config.intermediate_size_per_partition = inter
            layer.swiglu_limit = 7.0
            layer.load_weights = lambda ws: iter(())
            cfg = configured(runtime, tmp_path)
            method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
            method.create_weights(layer, 2, hidden, inter, torch.bfloat16)
            mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
            list(layer.load_weights(mapped))
            method.process_weights_after_loading(layer)
            assert method._native_fp_plan.activation == act_name
            got = method.apply(layer, x, w, ids)
            assert abs(float(got[0, 0].item()) - expected_val) < 1e-2


def test_p0_3_and_p1_8_stream_workspace_pool_and_capture_guards(runtime, tmp_path, monkeypatch):
    """P0-3 & P1-8: Bucket B uses stream workspace pool & forces decode under capture; Bucket C refuses capture."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    # E0: Bucket B (FP8 block), E1: Bucket C (rotated FP8)
    d0g, m0g, _ = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=320)
    d0u, m0u, _ = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=321)
    d0d, m0d, _ = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=322)
    d1g, m1g, _ = _make_fp8_rotated("moe.experts.1.gate_proj", hidden, inter, seed=323, sides="in_only")
    d1u, m1u, _ = _make_fp8_rotated("moe.experts.1.up_proj", hidden, inter, seed=324, sides="in_only")
    d1d, m1d, _ = _make_fp8_rotated("moe.experts.1.down_proj", inter, hidden, seed=325, sides="in_only")
    data = d0g | d0u | d0d | d1g | d1u | d1d
    leaves = {
        "moe.experts.0.gate_proj": m0g, "moe.experts.0.up_proj": m0u, "moe.experts.0.down_proj": m0d,
        "moe.experts.1.gate_proj": m1g, "moe.experts.1.up_proj": m1u, "moe.experts.1.down_proj": m1d,
    }
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4", "custom_rotation"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=2, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 2, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)

        gen = torch.Generator().manual_seed(326)
        x = torch.randn((4, hidden), generator=gen, dtype=torch.bfloat16)
        ids = torch.zeros((4, 1), dtype=torch.int64)
        w = torch.ones((4, 1), dtype=torch.float32)

        # Simulate capture: Bucket C must refuse fail-closed BEFORE running Bucket B;
        # Bucket B forces decode and allocates graph-owned work!
        monkeypatch.setattr(ops, "_capturing", lambda _x: True)
        method._native_fp_plan.calls.clear()
        with pytest.raises(RuntimeError, match="capture-safe"):
            method.apply(layer, x, w, ids)
        assert method._native_fp_plan.calls == [], "apply() must refuse Bucket C capture before running Bucket B"
        # Call Bucket B directly under capture: must force backend="decode" and leave eager pool untouched.
        method._native_fp_plan.calls.clear()
        method._urtq_pool._eager.clear()
        method._apply_native_fp_plan(x, ids, w)
        assert method._native_fp_plan.calls == [(4, "decode")]
        assert len(method._urtq_pool._eager) == 0


def test_p1_2_and_p1_5_exact_zero_byte_resident_reconciliation(runtime, tmp_path):
    """P1-2 & P1-5: resident_tensors(layer) matches exact independent byte formula to 0 B (including Bucket B weights)."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    d1, m1, _ = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=330)
    d3, m3, _ = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=331)
    d2, m2, _ = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=332)
    data = d1 | d3 | d2
    leaves = {
        "moe.experts.0.gate_proj": m1,
        "moe.experts.0.up_proj": m3,
        "moe.experts.0.down_proj": m2,
    }
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=1, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 1, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)

        # Independent exact byte calculation for 1 gated block-FP8 expert (H=128, I=128): FP8 weights, one FP32 scale
        # per 128x128 block (2 for gate_up, 1 for down), the 128 B Bucket B table entry and the int32 map.
        expected_bytes = 2 * inter * hidden + 2 * 4 + hidden * inter + 4 + 128 * 1 + 4 * 1
        actual_bytes = sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer))
        assert actual_bytes == expected_bytes, f"0-byte reconciliation mismatch: {actual_bytes} != {expected_bytes}"
        assert not method._native_tensors, "All staging dict references must be released after Bucket B bind"


def test_p1_6_stock_delegation_refuses_missing_destination_param():
    """P1-6: _load_into_sublayer must fail closed if stock sublayer is missing an expected parameter."""
    sub = torch.nn.Module()
    sub.register_parameter("weight", torch.nn.Parameter(torch.empty((4, 4), dtype=torch.float32), requires_grad=False))
    with pytest.raises(RuntimeError, match="missing required destination"):
        native_dispatch._load_into_sublayer(
            sub,
            {"weight": torch.zeros((4, 4)), "weight_scale": torch.ones((4,))},
            torch.device("cpu"),
            "test_layer",
        )


def test_p1_7_fp16_passthrough_moe_declares_fp16_format(runtime, tmp_path):
    """P1-7: BF16 expert weights cast to FP16 params_dtype must pass fmt='fp16' to WS-16 (not 'bf16')."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    d0g, m0g, _ = _make_bf16("moe.experts.0.gate_proj", hidden, inter, seed=340)
    d0u, m0u, _ = _make_bf16("moe.experts.0.up_proj", hidden, inter, seed=341)
    d0d, m0d, _ = _make_bf16("moe.experts.0.down_proj", inter, hidden, seed=342)
    d1g, m1g, _ = _make_fp8_block("moe.experts.1.gate_proj", hidden, inter, seed=343)
    d1u, m1u, _ = _make_fp8_block("moe.experts.1.up_proj", hidden, inter, seed=344)
    d1d, m1d, _ = _make_fp8_block("moe.experts.1.down_proj", inter, hidden, seed=345)
    data = d0g | d0u | d0d | d1g | d1u | d1d
    leaves = {
        "moe.experts.0.gate_proj": m0g, "moe.experts.0.up_proj": m0u, "moe.experts.0.down_proj": m0d,
        "moe.experts.1.gate_proj": m1g, "moe.experts.1.up_proj": m1u, "moe.experts.1.down_proj": m1d,
    }
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=2, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 2, hidden, inter, torch.float16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)
        assert method._native_fp_plan.fmts == ["fp16", "fp8_e4m3_block"]


def test_p1_9_rejects_float_topk_ids(runtime, tmp_path):
    """P1-9: Floating-point topk_ids must fail closed BEFORE any bucket executes."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    d1, m1, _ = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=350)
    d3, m3, _ = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=351)
    d2, m2, _ = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=352)
    data = d1 | d3 | d2
    leaves = {"moe.experts.0.gate_proj": m1, "moe.experts.0.up_proj": m3, "moe.experts.0.down_proj": m2}
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(data)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=1, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 1, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)

        x = torch.zeros((2, hidden), dtype=torch.bfloat16)
        bad_ids = torch.tensor([[0.9], [0.1]], dtype=torch.float32)
        w = torch.ones((2, 1), dtype=torch.float32)
        with pytest.raises(ValueError, match="int32/int64"):
            method.apply(layer, x, w, bad_ids)


def test_p1_10_native_padded_lm_head_uses_org_vocab_size(runtime, tmp_path):
    """P1-10: Native ParallelLMHead with org_vocab_size=129 padded to 192 must bind cleanly and pad virtual output."""
    stub = StubNativeFpModule("sm_121a")
    hidden, org_vocab, padded_vocab = 128, 129, 192
    d, m, ref = _make_fp8_channel("lm_head", hidden, org_vocab, seed=360)
    write(tmp_path, d, extended=True, edit=lambda s: s["lm_head"].update(m),
          changes=dict(must_understand=["native_fp8_fp4"]),
          config=dict(tie_word_embeddings=False))
    raw = _tensors_from_payload(d)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        head = runtime.head()
        head.input_size = hidden
        head.embedding_dim = hidden
        head.org_vocab_size = org_vocab
        head.num_embeddings = org_vocab
        head.num_embeddings_padded = padded_vocab
        head.output_size = padded_vocab
        head.padding_size = 64
        head.tp_size = 1
        head.tp_rank = 0
        cfg = configured(runtime, tmp_path)
        method = head.quant_method = cfg.get_quant_method(head, "lm_head")
        method.create_weights(head, hidden, [padded_vocab], hidden, padded_vocab, torch.bfloat16)
        for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
            _, _, kind = name.rpartition(".")
            p = getattr(head, kind)
            p.weight_loader(p, val)
        method.process_weights_after_loading(head)
        cfg.verify_complete_consumption(require_writes=True)

        gen = torch.Generator().manual_seed(361)
        x = torch.randn((2, hidden), generator=gen, dtype=torch.bfloat16)
        y = method.apply(head, x)
        assert y.shape == (2, padded_vocab)
        torch.testing.assert_close(y[:, :org_vocab], (x.double() @ ref.T).to(torch.bfloat16), atol=2e-2, rtol=2e-2)
        assert torch.equal(y[:, org_vocab:], torch.zeros((2, padded_vocab - org_vocab), dtype=torch.bfloat16))


def test_p1_11_native_linear_bias_records_consumption(runtime, tmp_path):
    """P1-11: Loading bias via layer.bias.weight_loader records write so verify_complete_consumption(require_writes=True) passes."""
    stub = StubNativeFpModule("sm_121a")
    k, n = 128, 128
    d, m, ref = _make_fp8_channel("proj", k, n, seed=370)
    bias_val = torch.linspace(-0.5, 0.5, n, dtype=torch.bfloat16)
    d["proj.bias"] = ("BF16", [n], _to_bytes(bias_val))
    write(tmp_path, d, extended=True, edit=lambda s: s["proj"].update(m),
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(d)

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.linear.ColumnParallelLinear()
        layer.has_bias = True
        layer.input_size = k
        layer.output_size = n
        layer.weight_loader = lambda param, loaded: param.data.copy_(loaded)
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "proj")
        method.create_weights(layer, k, [n], k, n, torch.bfloat16)
        # Simulate vLLM registering layer.bias AFTER create_weights using layer.weight_loader
        bias_param = torch.nn.Parameter(torch.empty(n, dtype=torch.bfloat16), requires_grad=False)
        bias_param.weight_loader = layer.weight_loader
        layer.register_parameter("bias", bias_param)

        for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
            _, _, kind = name.rpartition(".")
            p = getattr(layer, kind)
            p.weight_loader(p, val)
        method.process_weights_after_loading(layer)
        cfg.verify_complete_consumption(require_writes=True)

        gen = torch.Generator().manual_seed(371)
        x = torch.randn((2, k), generator=gen, dtype=torch.bfloat16)
        y = method.apply(layer, x, bias=layer.bias)
        want = (x.double() @ ref.T).to(torch.bfloat16) + bias_val
        torch.testing.assert_close(y, want, atol=2e-2, rtol=2e-2)


def test_p1_19_rejects_nonfinite_fp8_and_scales(runtime, tmp_path):
    """P1-19: Non-finite FP8 weights and FP32 scales must be rejected at shard admission."""
    k, n = 128, 128
    d, m, _ = _make_fp8_channel("proj", k, n, seed=380)
    write(tmp_path, d, extended=True, edit=lambda s: s["proj"].update(m),
          changes=dict(must_understand=["native_fp8_fp4"]))
    cfg = configured(runtime, tmp_path)
    spec = cfg.checkpoint.leaves["proj"]
    dummy_param = torch.empty(0)
    bad_w = torch.full((n, k), float("nan"), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="non-finite"):
        native_dispatch.load_native_shard(dummy_param, bad_w, spec, "weight", 1, ((0, n),))
    bad_s = torch.full((n,), float("inf"), dtype=torch.float32)
    with pytest.raises(ValueError, match="non-finite"):
        native_dispatch.load_native_shard(dummy_param, bad_s, spec, "weight_scale", 1, ((0, n),))


def test_p1_20_uma_vs_discrete_sm120_sm121_and_mps_selection(monkeypatch):
    """P1-20: sm_121a stays UMA even if is_integrated is absent; sm_120 stays discrete; implicit MPS resolves before extension."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)

    # sm_121a without is_integrated attribute -> still authoritative UMA!
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(major=12, minor=1))
    with native_fp_override(None):
        p_gb10 = native_dispatch.detect_hardware_profile()
    assert (
        p_gb10.arch == "sm_121a"
        and p_gb10.is_uma is True
    )

    # sm_120 without is_integrated attribute -> discrete!
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(major=12, minor=0))
    with native_fp_override(None):
        p_5090 = native_dispatch.detect_hardware_profile()
    assert (
        p_5090.arch == "sm_120"
        and p_5090.is_uma is False
    )

    # Implicit MPS: detect_hardware_profile resolves device='mps' BEFORE calling get_native_fp(dev).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen_devs = []
    monkeypatch.setattr(native_dispatch, "get_native_fp", lambda d=None: (seen_devs.append(d), None)[1])
    fake_mps = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr(torch.backends, "mps", fake_mps, raising=False)
    p_mps = native_dispatch.detect_hardware_profile()
    assert p_mps.arch == "apple_metal" and p_mps.is_uma is True
    assert seen_devs == [torch.device("mps")]


def test_row_parallel_native_and_gelu_tanh_moe(runtime, tmp_path):
    """P3: Direct RowParallelLinear native TP=2 sharding and gelu_tanh gated MoE parity."""
    stub = StubNativeFpModule("sm_89")
    k, n = 256, 128
    d, m, ref = _make_fp8_block("down_proj", k, n, seed=390)
    (tmp_path / "row").mkdir()
    write(tmp_path / "row", d, extended=True, edit=lambda s: s["down_proj"].update(m),
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(d)

    gen = torch.Generator().manual_seed(391)
    x_full = (torch.randn((4, k), generator=gen) * 0.25).to(torch.bfloat16)
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_89", has_native_fp=True)):
        partials = []
        for rank in (0, 1):
            layer = runtime.linear.RowParallelLinear()
            layer.tp_size, layer.tp_rank = 2, rank
            layer.input_size, layer.output_size = k, n
            cfg = configured(runtime, tmp_path / "row")
            method = layer.quant_method = cfg.get_quant_method(layer, "down_proj")
            method.create_weights(layer, k // 2, [n], k, n, torch.bfloat16)
            for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
                _, _, kind = name.rpartition(".")
                p = getattr(layer, kind)
                p.weight_loader(p, val)
            method.process_weights_after_loading(layer)
            cfg.verify_complete_consumption(require_writes=True)
            x_shard = x_full[:, rank * (k // 2):(rank + 1) * (k // 2)]
            partials.append(method.apply(layer, x_shard).float())
        got = (partials[0] + partials[1]).to(torch.bfloat16)
        want = (x_full.double() @ ref.T).to(torch.bfloat16)
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)

    # gelu_tanh MoE with Bucket B (block FP8)
    hidden, inter = 128, 128
    dg, mg, rg = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=392)
    du, mu, ru = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=393)
    dd, md, rd = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=394)
    mdata = dg | du | dd
    mleaves = {"moe.experts.0.gate_proj": mg, "moe.experts.0.up_proj": mu, "moe.experts.0.down_proj": md}
    (tmp_path / "gelu").mkdir()
    write(tmp_path / "gelu", mdata, extended=True, edit=lambda s: [s[k].update(v) for k, v in mleaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    mraw = _tensors_from_payload(mdata)
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_89", has_native_fp=True)):
        layer = runtime.experts(num_experts=1, topk=1)
        layer.moe_config.activation = "gelu_tanh"
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path / "gelu")
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 1, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(mraw.items())]
        list(layer.load_weights(mapped))
        method.process_weights_after_loading(layer)
        x = (torch.randn((3, hidden), generator=gen) * 0.25).to(torch.bfloat16)
        ids = torch.zeros((3, 1), dtype=torch.int64)
        w = torch.ones((3, 1), dtype=torch.float32)
        got_m = method.apply(layer, x, w, ids)
        want_m = _reference_moe_forward(x, ids, w, {0: (rg, ru, rd)}, gated=True, activation="gelu")
        torch.testing.assert_close(got_m, want_m, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 7. WS-17b Slice A Regression Tests (Live-GPU P1, P1-8 bind-time)
# ---------------------------------------------------------------------------

def test_slice_a_delegated_sublayer_matches_compressed_tensors_targets_standalone_and_stacked(runtime, monkeypatch, tmp_path):
    """Live-GPU P1: _make_delegated_sublayer exposes Linear(ColumnParallelLinear) so stock vLLM
    CompressedTensorsConfig (targets=['Linear', 'ParallelLMHead']) resolves FP8 on both
    standalone and stacked slices."""
    import vllm_pqx.config as config_mod

    sub = native_dispatch._make_delegated_sublayer(128, 64, torch.bfloat16)
    assert type(sub).__name__ == "Linear"
    assert isinstance(sub, runtime.linear.LinearBase)
    assert isinstance(sub, runtime.linear.ColumnParallelLinear)
    assert sub.output_partition_sizes == [64]
    assert callable(sub.weight_loader)

    k, n = 128, 128
    g_data, g_meta, g_ref = _make_fp8_channel("gate_proj", k, n, seed=401)
    u_data, u_meta, u_ref = _make_fp8_channel("up_proj", k, n, seed=402)
    s_data, s_meta, s_ref = _make_fp8_channel("solo_proj", k, n, seed=403)
    all_data = g_data | u_data | s_data

    def edit(storage):
        storage["gate_proj"].update(g_meta)
        storage["up_proj"].update(u_meta)
        storage["solo_proj"].update(s_meta)

    write(tmp_path, all_data, extended=True, edit=edit, changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(all_data)

    seen_layers = []

    class StrictCompressedTensorsLinearMethod:
        def __init__(self):
            self.received_weight_loader = False

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, **extra_weight_attrs):
            self.received_weight_loader = callable(extra_weight_attrs.get("weight_loader"))
            wl = extra_weight_attrs.get("weight_loader")
            out_n = output_partition_sizes[0]
            w = torch.nn.Parameter(torch.empty((out_n, input_size_per_partition), dtype=torch.float8_e4m3fn), requires_grad=False)
            # Register 1D (N,) scale to also verify (N, 1) -> (N,) channel scale equivalence.
            sc = torch.nn.Parameter(torch.empty((out_n,), dtype=torch.float32), requires_grad=False)
            if wl is not None:
                w.weight_loader = wl
                sc.weight_loader = wl
            layer.register_parameter("weight", w)
            layer.register_parameter("weight_scale", sc)

        def process_weights_after_loading(self, layer):
            layer._processed = True

        def apply(self, layer, x, bias=None):
            w = layer.weight.double() * layer.weight_scale.double().unsqueeze(-1)
            return (x.double() @ w.T).to(x.dtype)

    class StrictTargetMatchingFactory:
        """Mirrors stock vLLM CompressedTensorsConfig target matching against targets=['Linear', 'ParallelLMHead']."""

        def __init__(self, kind, args):
            self.kind = kind
            self.args = args

        def apply_vllm_mapper(self, mapper):
            pass

        def get_quant_method(self, layer, prefix):
            assert self.kind == "CompressedTensorsConfig"
            group = self.args["config_groups"]["native"]
            targets = set(group["targets"])
            seen_layers.append((prefix, type(layer).__name__, isinstance(layer, runtime.linear.LinearBase)))
            if not isinstance(layer, runtime.linear.LinearBase) or type(layer).__name__ not in targets:
                return runtime.linear.UnquantizedLinearMethod()
            return StrictCompressedTensorsLinearMethod()

    # Patch _stock_config so standalone native leaves take the exact production PqxLinearMethod ->
    # build_native_slice_runner -> _make_delegated_sublayer path as well as stacked layers.
    monkeypatch.setattr(delegate, "_stock_config", StrictTargetMatchingFactory)
    monkeypatch.setattr(config_mod, "_stock_config", StrictTargetMatchingFactory)

    with native_fp_override(None), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=False)):
        cfg = configured(runtime, tmp_path)

        solo = runtime.linear.ColumnParallelLinear()
        solo.input_size, solo.output_size = k, n
        m_solo = solo.quant_method = cfg.get_quant_method(solo, "solo_proj")
        m_solo.create_weights(solo, k, [n], k, n, torch.bfloat16)

        gu = runtime.linear.MergedColumnParallelLinear()
        m_gu = gu.quant_method = cfg.get_quant_method(gu, "gate_up_proj")
        m_gu.create_weights(gu, k, [n, n], k, 2 * n, torch.bfloat16)

        for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
            prefix, _, kind = name.rpartition(".")
            if prefix == "solo_proj":
                p = getattr(solo, kind)
                p.weight_loader(p, val)
            else:
                p = getattr(gu, kind)
                p.weight_loader(p, val, 0 if prefix == "gate_proj" else 1)

        m_solo.process_weights_after_loading(solo)
        m_gu.process_weights_after_loading(gu)
        cfg.verify_complete_consumption(require_writes=True)

        assert all(cls_name == "Linear" and is_lin for _, cls_name, is_lin in seen_layers)
        assert len(seen_layers) == 3  # solo_proj + gate_proj + up_proj
        assert solo.quant_method._native_runners[0][1].stock_method.received_weight_loader is True
        assert all(r.stock_method.received_weight_loader for _, r in gu.quant_method._native_runners)

        gen = torch.Generator().manual_seed(404)
        x = (torch.randn((4, k), generator=gen) * 0.2).to(torch.bfloat16)
        torch.testing.assert_close(m_solo.apply(solo, x), (x.double() @ s_ref.T).bfloat16(), atol=1e-2, rtol=1e-2)
        want_gu = torch.cat([(x.double() @ g_ref.T).bfloat16(), (x.double() @ u_ref.T).bfloat16()], dim=-1)
        torch.testing.assert_close(m_gu.apply(gu, x), want_gu, atol=1e-2, rtol=1e-2)


def test_slice_a_rocm_stock_fp8_falls_back_from_w8a16_to_w8a8_dynamic(runtime, monkeypatch, tmp_path):
    """Live-GPU P1 (ROCm gfx1201): when stock vLLM W8A16 FP8 has no ScaledMM kernel, retry with
    dynamic per-token W8A8 FP8 on a fresh Linear(ColumnParallelLinear) sublayer."""
    import vllm_pqx.config as config_mod

    k, n = 128, 128
    g_data, g_meta, g_ref = _make_fp8_channel("gate_proj", k, n, seed=411)

    def edit(storage):
        storage["gate_proj"].update(g_meta)

    write(tmp_path, g_data, extended=True, edit=edit, changes=dict(must_understand=["native_fp8_fp4"]))
    raw = _tensors_from_payload(g_data)

    seen_schemes = []

    class RocmStockFp8Method:
        def __init__(self, dynamic_inputs):
            self.dynamic_inputs = dynamic_inputs
            # Mirror live CompressedTensorsW8A8Fp8.__init__: captures torch.get_default_dtype() as out_dtype.
            self.out_dtype = torch.get_default_dtype()

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, **extra_weight_attrs):
            assert torch.get_default_dtype() == params_dtype
            assert layer.orig_dtype == params_dtype
            if not self.dynamic_inputs:
                raise ValueError("Failed to find a kernel that can implement the ScaledMM linear layer. Reasons: ")
            wl = extra_weight_attrs.get("weight_loader")
            out_n = output_partition_sizes[0]
            w = torch.nn.Parameter(torch.empty((out_n, input_size_per_partition), dtype=torch.float8_e4m3fn), requires_grad=False)
            sc = torch.nn.Parameter(torch.empty((out_n, 1), dtype=torch.float32), requires_grad=False)
            if wl is not None:
                w.weight_loader = wl
                sc.weight_loader = wl
            layer.register_parameter("weight", w)
            layer.register_parameter("weight_scale", sc)

        def process_weights_after_loading(self, layer):
            layer._processed = True

        def apply(self, layer, x, bias=None):
            if self.out_dtype != torch.bfloat16:
                raise ValueError(f"hipblaslt rowwise _scaled_mm only supports BFloat16 output but got {self.out_dtype}")
            w = layer.weight.double() * layer.weight_scale.double()
            return (x.double() @ w.T).to(self.out_dtype)

    class RocmFactory:
        def __init__(self, kind, args):
            self.kind = kind
            self.args = args

        def apply_vllm_mapper(self, mapper):
            pass

        def get_quant_method(self, layer, prefix):
            group = self.args["config_groups"]["native"]
            assert type(layer).__name__ in set(group["targets"])
            inp = group.get("input_activations")
            is_dyn = bool(inp and inp.get("dynamic") is True and inp.get("strategy") == "token")
            seen_schemes.append((prefix, "w8a8_dynamic" if is_dyn else "w8a16"))
            return RocmStockFp8Method(is_dyn)

    monkeypatch.setattr(delegate, "_stock_config", RocmFactory)
    monkeypatch.setattr(config_mod, "_stock_config", RocmFactory)

    assert torch.get_default_dtype() == torch.float32
    with native_fp_override(None), hardware_profile_override(profile_for_arch("gfx1201", has_native_fp=False)):
        cfg = configured(runtime, tmp_path)
        layer = runtime.linear.ColumnParallelLinear()
        layer.input_size, layer.output_size = k, n
        method = layer.quant_method = cfg.get_quant_method(layer, "gate_proj")
        method.create_weights(layer, k, [n], k, n, torch.bfloat16)
        for name, val in cfg.get_checkpoint_weight_mapper().apply(raw.items()):
            _, _, kind = name.rpartition(".")
            p = getattr(layer, kind)
            p.weight_loader(p, val)
        method.process_weights_after_loading(layer)
        cfg.verify_complete_consumption(require_writes=True)

        assert torch.get_default_dtype() == torch.float32
        assert seen_schemes == [("gate_proj.slot_0", "w8a16"), ("gate_proj.slot_0", "w8a8_dynamic")]
        assert method._native_runners[0][1].stock_method.dynamic_inputs is True
        assert method._native_runners[0][1].stock_method.out_dtype == torch.bfloat16
        x = (torch.randn((4, k), generator=torch.Generator().manual_seed(412)) * 0.2).to(torch.bfloat16)
        torch.testing.assert_close(method.apply(layer, x), (x.double() @ g_ref.T).bfloat16(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("arch", sorted(SILICON_PROFILES))
@pytest.mark.parametrize("key", [DelegateKey(*k) for k in (("nvfp4", "tensor_group", 16), ("mxfp4", "group", 32), ("mxfp8_e4m3", "group", 32), ("mxfp8_e5m2", "group", 32))])
def test_removed_formats_have_no_serving_route(arch, key):
    """FP8 E4M3 is the one native format: no profile, native plan, stock plan or leaf bind serves another one."""
    assert set(SILICON_PROFILES[arch]["formats"]) == {"urtq1", "fp8_e4m3", "fp8_e4m3_block", "bf16"}
    assert URTQ1_RUNTIME_CONTRACT["native_dispatch"]["formats"] == ("fp8_e4m3",)
    for native_fp in (True, False):
        with pytest.raises(ValueError, match="unknown quant_format"):
            plan_native_dispatch(key, profile_for_arch(arch, has_native_fp=native_fp), stock_supported=True)
    with pytest.raises(ValueError, match="expected validated native leaf"):
        native_dispatch.native_leaf_kinds(SimpleNamespace(name="l", quant_format=key.quant_format, plan=object()))


def test_slice_a_p1_8_bucket_c_refused_at_bind_time_under_cudagraph_config(runtime, tmp_path):
    """P1-8: Bucket C heterogeneous/rotated MoE fails closed at bind time (process_weights_after_loading)
    whenever active vLLM config enables CUDA/HIP graph capture, leaving the layer unready with zero
    allocated plans; eager/NONE/empty-capture and Bucket A/B-only MoE bind cleanly."""
    stub = StubNativeFpModule("sm_121a")
    hidden, inter = 128, 128
    # E0: Bucket B (FP8 block), E1: Bucket C (rotated FP8)
    d0g, m0g, r0g = _make_fp8_block("moe.experts.0.gate_proj", hidden, inter, seed=410)
    d0u, m0u, r0u = _make_fp8_block("moe.experts.0.up_proj", hidden, inter, seed=411)
    d0d, m0d, r0d = _make_fp8_block("moe.experts.0.down_proj", inter, hidden, seed=412)
    d1g, m1g, _ = _make_fp8_rotated("moe.experts.1.gate_proj", hidden, inter, seed=413, sides="in_only")
    d1u, m1u, _ = _make_fp8_rotated("moe.experts.1.up_proj", hidden, inter, seed=414, sides="in_only")
    d1d, m1d, _ = _make_fp8_rotated("moe.experts.1.down_proj", inter, hidden, seed=415, sides="in_only")

    mixed_dir = tmp_path / "with_bucket_c"
    mixed_dir.mkdir()
    data_c = d0g | d0u | d0d | d1g | d1u | d1d
    leaves_c = {
        "moe.experts.0.gate_proj": m0g, "moe.experts.0.up_proj": m0u, "moe.experts.0.down_proj": m0d,
        "moe.experts.1.gate_proj": m1g, "moe.experts.1.up_proj": m1u, "moe.experts.1.down_proj": m1d,
    }
    write(mixed_dir, data_c, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves_c.items()],
          changes=dict(must_understand=["native_fp8_fp4", "custom_rotation"]))
    raw_c = _tensors_from_payload(data_c)

    bucket_b_dir = tmp_path / "bucket_b_only"
    bucket_b_dir.mkdir()
    data_b = d0g | d0u | d0d
    leaves_b = {"moe.experts.0.gate_proj": m0g, "moe.experts.0.up_proj": m0u, "moe.experts.0.down_proj": m0d}
    write(bucket_b_dir, data_b, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves_b.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    raw_b = _tensors_from_payload(data_b)

    mode_pw = SimpleNamespace(name="PIECEWISE", value=1)
    mode_none = SimpleNamespace(name="NONE", value=0)
    state = {"cfg": None}
    runtime.module("vllm.config", get_current_vllm_config_or_none=lambda: state["cfg"])

    def _build_and_load(ckpt_path, raw_tensors, num_experts):
        layer = runtime.experts(num_experts=num_experts, topk=1)
        layer.moe_config.hidden_dim = hidden
        layer.moe_config.intermediate_size_per_partition = inter
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, ckpt_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, num_experts, hidden, inter, torch.bfloat16)
        mapped = [(k.removeprefix("moe.experts."), v) for k, v in cfg.get_checkpoint_weight_mapper().apply(raw_tensors.items())]
        list(layer.load_weights(mapped))
        return layer, method

    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        # 1. Active CUDA/HIP graph config (cudagraph_capture_sizes) -> refused at bind time!
        state["cfg"] = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=[1, 2, 4],
                                               max_cudagraph_capture_size=4),
        )
        layer, method = _build_and_load(mixed_dir, raw_c, 2)
        with pytest.raises(RuntimeError, match=r"Bucket C.*experts=\[1\].*enforce-eager"):
            method.process_weights_after_loading(layer)
        assert layer._pqx_ready is False
        assert method._ready is False
        assert method._native_fp_plan is None
        assert layer._pqx_native_fp_plans == ()
        assert not method._general_experts

        # 2. Active CUDA/HIP graph config via max_cudagraph_capture_size alone -> refused at bind time!
        state["cfg"] = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=None,
                                               max_cudagraph_capture_size=16),
        )
        layer2, method2 = _build_and_load(mixed_dir, raw_c, 2)
        with pytest.raises(RuntimeError, match="Bucket C"):
            method2.process_weights_after_loading(layer2)
        assert layer2._pqx_ready is False

        # 3. Bucket B only (zero Bucket C experts) binds cleanly under the exact same CUDA/HIP graph config!
        layer_b, method_b = _build_and_load(bucket_b_dir, raw_b, 1)
        method_b.process_weights_after_loading(layer_b)
        assert layer_b._pqx_ready is True and method_b._native_fp_plan is not None and not method_b._general_experts
        gen = torch.Generator().manual_seed(416)
        x = (torch.randn((2, hidden), generator=gen) * 0.2).to(torch.bfloat16)
        ids = torch.zeros((2, 1), dtype=torch.int64)
        w = torch.ones((2, 1), dtype=torch.float32)
        torch.testing.assert_close(
            method_b.apply(layer_b, x, w, ids),
            _reference_moe_forward(x, ids, w, {0: (r0g, r0u, r0d)}, gated=True, activation="silu"),
            atol=2e-2, rtol=2e-2,
        )

        # 4. enforce_eager=True, cudagraph_mode=NONE, and empty cudagraph_capture_sizes all admit Bucket C!
        for cfg_ok in (
            SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=True),
                compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=[1, 2, 4],
                                                   max_cudagraph_capture_size=4),
            ),
            SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=False),
                compilation_config=SimpleNamespace(cudagraph_mode=mode_none, cudagraph_capture_sizes=[1, 2, 4],
                                                   max_cudagraph_capture_size=4),
            ),
            SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=False),
                compilation_config=SimpleNamespace(cudagraph_mode=mode_pw, cudagraph_capture_sizes=[],
                                                   max_cudagraph_capture_size=0),
            ),
        ):
            state["cfg"] = cfg_ok
            layer_ok, method_ok = _build_and_load(mixed_dir, raw_c, 2)
            method_ok.process_weights_after_loading(layer_ok)
            assert layer_ok._pqx_ready is True and len(method_ok._general_experts) == 1


# ---------------------------------------------------------------------------
# Consolidation seams: WS-18 activation contract and WS-20 plan identity on the WS-17 dispatch path
# ---------------------------------------------------------------------------

_ACT_TOKENS = {None: [], 16: [], 8: ["per_leaf_activation_precision"]}


def _bind_fp8_leaf(runtime, path, make, bits, tokens=()):
    data, meta, ref = make("gate_proj", 128, 128, seed=511)
    if bits is not None:
        meta = meta | dict(activation_bits=bits, activation_format={16: "bf16", 8: "fp8_e4m3"}[bits])
    path.mkdir()
    write(path, data, extended=True, edit=lambda s: s["gate_proj"].update(meta), changes=dict(must_understand=["native_fp8_fp4", *_ACT_TOKENS[bits], *tokens]))
    cfg = configured(runtime, path)
    layer = runtime.linear.ColumnParallelLinear()
    layer.input_size, layer.output_size = 128, 128
    method = layer.quant_method = cfg.get_quant_method(layer, "gate_proj")
    method.create_weights(layer, 128, [128], 128, 128, torch.bfloat16)
    for name, val in cfg.get_checkpoint_weight_mapper().apply(_tensors_from_payload(data).items()):
        p = getattr(layer, name.rpartition(".")[2])
        p.weight_loader(p, val)
    return layer, method


@pytest.mark.parametrize("bits,tokens,prefill", [
    (16, (), "dequant_blas"), (8, (), "auto"), (None, (), "auto"),
    (None, ("per_leaf_activation_precision_v2",), "auto"),        # the URTQ1 token does not change a native leaf
    (None, ("per_leaf_activation_precision",), "dequant_blas"),   # the v1 token covers each native leaf
])
def test_activation_bits_bound_the_native_fp_prefill_route(runtime, tmp_path, bits, tokens, prefill):
    """An A16 leaf never gets the A8 hardware FP8 prefill; an A8 or undeclared channel leaf does. Decode is always A16."""
    stub = StubNativeFpModule("sm_121a")
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer, method = _bind_fp8_leaf(runtime, tmp_path / "ckpt", _make_fp8_channel, bits, tokens)
        method.process_weights_after_loading(layer)
        for rows in (64, 4):
            method.apply(layer, torch.zeros((rows, 128), dtype=torch.bfloat16))
    assert [(m, backend) for _, m, backend in stub.calls] == [(64, prefill), (4, "gemv")]


def _bind_fp8_head(runtime, path, bits=None, *, urtq1_body=False):
    """An untied, aligned 128 x 128 channel FP8 lm_head, alone or with a URTQ1 body leaf that declares A8 (the v2 token)."""
    head, meta, ref = _make_fp8_channel("lm_head", 128, 128, seed=512)
    body = "model.layers.0.mlp.gate_proj"
    kwargs = dict(config=dict(tie_word_embeddings=False))
    if bits:
        meta = meta | dict(activation_bits=bits)
    tokens = ["native_fp8_fp4", *_ACT_TOKENS[bits]]
    path.mkdir()
    if urtq1_body:
        tokens.append("per_leaf_activation_precision_v2")
        urtq_checkpoint(path, urtq_payload(body, 128, 128, rate=4.0, seed=513) | head,
                       {body: urtq_desc(4.0) | dict(activation_bits=8, activation_format="fp8_e4m3"), "lm_head": meta}, tokens=tokens, **kwargs)
    else:
        write(path, head, extended=True, edit=lambda s: s["lm_head"].update(meta), changes=dict(must_understand=tokens), **kwargs)
    cfg = configured(runtime, path)
    if urtq1_body:
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), body)
    layer = runtime.head()
    layer.input_size, layer.output_size = 128, 128
    method = layer.quant_method = cfg.get_quant_method(layer, "lm_head")
    method.create_weights(layer, 128, [128], 128, 128, torch.bfloat16)
    for name, val in cfg.get_checkpoint_weight_mapper().apply(_tensors_from_payload(head).items()):
        p = getattr(layer, name.rpartition(".")[2])
        p.weight_loader(p, val)
    return layer, method, ref


@pytest.mark.parametrize("bits", [None, 8])
@pytest.mark.parametrize("urtq1_body", [False, True])
def test_untied_fp8_head_runs_a16_with_and_without_a_v2_urtq1_body(runtime, tmp_path, urtq1_body, bits):
    """K, N and M = 64 are eligible for the A8 hardware prefill, but a head has the A16 floor of a routed expert. A low-bit declaration is refused."""
    stub = StubNativeFpModule("sm_121a")
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer, method, ref = _bind_fp8_head(runtime, tmp_path / "ckpt", bits, urtq1_body=urtq1_body)
        if bits:
            with pytest.raises(ValueError, match="output heads run A16"):
                method.process_weights_after_loading(layer)
            assert not layer._pqx_ready and not stub.calls
            return
        method.process_weights_after_loading(layer)
        x = torch.randn((64, 128), generator=torch.Generator().manual_seed(514)).bfloat16()
        torch.testing.assert_close(method.apply(layer, x), (x.double() @ ref.T).bfloat16(), atol=2e-2, rtol=2e-2)
        method.apply(layer, x[:4])
    assert stub.calls == [("fp8_e4m3_channel", 64, "dequant_blas"), ("fp8_e4m3_channel", 4, "gemv")]


class _StockFp8:
    def __init__(self, scale_name, scale_shape, kernel):
        self.scale_name, self.scale_shape, self.kernel = scale_name, scale_shape, kernel

    def create_weights(self, layer, *args, **kwargs):
        if not self.kernel:
            raise ValueError("Failed to find a kernel that can implement the ScaledMM linear layer")
        for name, shape, dtype in (("weight", (128, 128), torch.float8_e4m3fn), (self.scale_name, self.scale_shape, torch.float32)):
            layer.register_parameter(name, torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def process_weights_after_loading(self, layer):
        pass

    def apply(self, layer, x, bias=None):
        return x


def _stock_factory(monkeypatch, *method_args):
    import vllm_pqx.config as config_mod

    factory = lambda kind, args: SimpleNamespace(get_quant_method=lambda layer, prefix: _StockFp8(*method_args),
                                                 apply_vllm_mapper=lambda mapper: None)
    monkeypatch.setattr(delegate, "_stock_config", factory)
    monkeypatch.setattr(config_mod, "_stock_config", factory)


def test_stock_block_fp8_keeps_the_activation_contract(runtime, monkeypatch, tmp_path):
    """Stock block FP8 runs A8 for all rows: an A16 leaf, an undeclared leaf and an A8 leaf (A16 decode) are refused at bind."""
    _stock_factory(monkeypatch, "weight_scale_inv", (1, 1), True)
    with native_fp_override(None), hardware_profile_override(profile_for_arch("sm_89", has_native_fp=False)):
        for name, bits, error in (("a16", 16, "monotonic activation safety violation"), ("undeclared", None, "monotonic activation safety violation"),
                                  ("a8", 8, "decode A16 activation invariant violation")):
            layer, method = _bind_fp8_leaf(runtime, tmp_path / name, _make_fp8_block, bits)
            with pytest.raises(RuntimeError, match=error):
                method.process_weights_after_loading(layer)
            assert not layer._pqx_ready


@pytest.mark.parametrize("module", [SimpleNamespace(NATIVE_FP_ABI_VERSION=2, native_fp_linear=print), SimpleNamespace(NATIVE_FP_ABI_VERSION=1)])
def test_installed_native_fp_with_another_abi_is_refused(module):
    """Only a missing module selects the stock route. An installed module that this reader cannot call stops the load."""
    with native_fp_override(module), pytest.raises(RuntimeError, match="native_fp has ABI"):
        native_dispatch.get_native_fp()


def test_rocm_w8a8_retry_refuses_a_leaf_with_an_activation_contract(runtime, monkeypatch, tmp_path):
    """The W8A8 retry has no A16 decode, so a leaf that declares its activation bits and an output head keep the kernel error."""
    _stock_factory(monkeypatch, "weight_scale", (128, 1), False)
    monkeypatch.setattr(native_dispatch, "_build_stock_w8a8_fp8_channel_config",
                        lambda registry: pytest.fail("A8 retry for a leaf with an activation contract"))
    with native_fp_override(None), hardware_profile_override(profile_for_arch("gfx1201", has_native_fp=False)):
        for layer, method, *_ in (_bind_fp8_leaf(runtime, tmp_path / "leaf", _make_fp8_channel, 16), _bind_fp8_head(runtime, tmp_path / "head")):
            with pytest.raises(ValueError, match="Failed to find a kernel"):
                method.process_weights_after_loading(layer)


@pytest.mark.parametrize("low", [None, 0, 2])                # the expert whose gate declares INT8: bucket A or bucket C
def test_mixed_moe_plan_keys_carry_the_checkpoint_identity(runtime, forbid_plan_lookup, monkeypatch, tmp_path, low):
    """Each URTQ1 plan of a mixed MoE layer has the sidecar digest, its prefix and its ranks in the plan key. A low-bit expert is refused.
    The layer counts each eager call of its URTQ1 experts once, also beside FP8 experts. The bind does not count."""
    from test_urtq1_runtime import ReferenceLinear, ReferenceMoe

    ext = SimpleNamespace(URTQ1_ABI_VERSION=1, urtq1_target=lambda index: "sm_121a",
                          Urtq1LinearPlan=ReferenceLinear, Urtq1MoePlan=ReferenceMoe)
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    seen, plan_key = [], ops._urtq1_plan_key
    monkeypatch.setattr(ops, "_urtq1_plan_key", lambda kind, **kw: seen.append((kind, kw)) or plan_key(kind, **kw))
    data, leaves = {}, {}
    for e, codecs in ((0, "uuu"), (1, "fff"), (2, "uff")):  # one expert for each of the buckets A, B and C
        for role, codec in zip(("gate_proj", "up_proj", "down_proj"), codecs):
            name = f"moe.experts.{e}.{role}"
            if codec == "u":
                data |= urtq_payload(name, 128, 128, rate=4.0, seed=521 + e)
                leaves[name] = urtq_desc(4.0)
            else:
                part, leaves[name], _ = _make_fp8_block(name, 128, 128, seed=521 + e)
                data |= part
    if low is not None:
        leaves[f"moe.experts.{low}.gate_proj"] |= dict(activation_bits=8, activation_format="int8")
    urtq_checkpoint(tmp_path, data, leaves, tokens=("native_fp8_fp4", *(() if low is None else ("per_leaf_activation_precision_v2",))))
    with native_fp_override(StubNativeFpModule("sm_121a")), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        layer = runtime.experts(num_experts=3, topk=1)
        layer.moe_config.hidden_dim = layer.moe_config.intermediate_size_per_partition = 128
        layer.load_weights = lambda ws: iter(())
        cfg = configured(runtime, tmp_path)
        method = layer.quant_method = cfg.get_quant_method(layer, "moe.experts")
        method.create_weights(layer, 3, 128, 128, torch.bfloat16)
        mapped = cfg.get_checkpoint_weight_mapper().apply(_tensors_from_payload(data).items())
        list(layer.load_weights([(k.removeprefix("moe.experts."), v) for k, v in mapped]))
        if low is not None:
            with pytest.raises(ValueError, match="routed experts run A16"):
                method.process_weights_after_loading(layer)
            assert not seen
            return
        method.process_weights_after_loading(layer)
        assert method._urtq_handle is not None and method._native_fp_plan is not None and ops.urtq1_dispatch_counts(layer) == {}
        forbid_plan_lookup()
        for calls in (1, 2):
            method.apply(layer, torch.ones((2, 128), dtype=torch.bfloat16), torch.ones((2, 1)), torch.tensor([[0], [1]]))
            assert ops.urtq1_dispatch_counts(layer) == {"urtq1": dict(native=calls, fallback=0, plain=0)}
        method.apply(layer, torch.ones((1, 128), dtype=torch.bfloat16), torch.ones((1, 1)), torch.tensor([[2]]))  # The split expert has a plan too.
    assert ops.urtq1_activation_census(layer) == {f"moe.experts.{e}.{p}": ("bf16", "bf16") for e, ps in
                                                 ((0, ("gate_proj", "up_proj", "down_proj")), (2, ("gate_proj",))) for p in ps}
    assert [(kind, kw["prefix"]) for kind, kw in seen] == [("moe", "moe.experts"), ("linear", "moe.experts.2.gate_proj")]
    assert all(kw["sidecar_sha256"] == cfg.checkpoint.sidecar_sha256 != "" for _, kw in seen)
    assert all((kw["tp_rank"], kw["tp_size"], kw["ep_rank"], kw["ep_size"]) == (0, 1, 0, 1) for _, kw in seen[:1])


# ---------------------------------------------------------------------------
# PR #20 review: shared scratch, compiled native linears and the undeclared activation precision
# ---------------------------------------------------------------------------

def _load_one_expert_layers(runtime, cfg, data, topk_by_prefix):
    """Load a one-expert 128 x 128 MoE layer for each prefix, all from one config: [(layer, method)]."""
    layers = {prefix: runtime.experts(num_experts=1, topk=topk) for prefix, topk in topk_by_prefix.items()}
    for prefix, layer in layers.items():
        layer.moe_config.hidden_dim = layer.moe_config.intermediate_size_per_partition = 128
        layer.load_weights = lambda ws: iter(())
        layer.quant_method = cfg.get_quant_method(layer, prefix)
        layer.quant_method.create_weights(layer, 1, 128, 128, torch.bfloat16)
    mapped = list(cfg.get_checkpoint_weight_mapper().apply(_tensors_from_payload(data).items()))
    for prefix, layer in layers.items():
        list(layer.load_weights([(k.removeprefix(prefix + "."), v) for k, v in mapped if k.startswith(prefix + ".")]))
    return [(layer, layer.quant_method) for layer in layers.values()]


def test_bucket_b_layers_share_one_workspace(runtime, monkeypatch, tmp_path):
    """Two Bucket B layers of one model run in one buffer of the larger need, not in one buffer for each layer."""
    data, leaves = {}, {}
    for i, prefix in enumerate(("a.experts", "b.experts")):
        for j, role in enumerate(("gate_proj", "up_proj", "down_proj")):
            part, leaves[f"{prefix}.0.{role}"], _ = _make_fp8_channel(f"{prefix}.0.{role}", 128, 128, seed=600 + 3 * i + j)
            data |= part
    write(tmp_path, data, extended=True, edit=lambda s: [s[k].update(v) for k, v in leaves.items()],
          changes=dict(must_understand=["native_fp8_fp4"]))
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), 64))
    with native_fp_override(StubNativeFpModule("sm_121a")), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        cfg = configured(runtime, tmp_path)
        bound = _load_one_expert_layers(runtime, cfg, data, {"a.experts": 1, "b.experts": 2})
        for layer, method in bound:
            method.process_weights_after_loading(layer)
        needs, buffers = [], []
        for layer, method in bound:
            shape = (64, method.topk)
            method.apply(layer, torch.zeros((64, 128), dtype=torch.bfloat16), torch.ones(shape), torch.zeros(shape, dtype=torch.int64))
            needs.append(method._native_fp_plan.workspace_bytes(*shape))
            buffers.append(method._native_fp_plan.work.data_ptr())
    pool = bound[0][0]._pqx_urtq1_workspace
    assert pool is bound[1][0]._pqx_urtq1_workspace is cfg._urtq_pool
    assert needs == [1024, 2048] and pool.workspace_bytes() == 2048 and len(set(buffers)) == 1


def test_native_slice_compiles_to_one_graph_that_selects_the_backend_at_run_time(runtime, vllm_ops, monkeypatch, tmp_path):
    """One fullgraph trace of a URTQ1 + FP8 stack serves decode and both prefill routes, although vLLM drops the guards."""
    from test_urtq1_runtime import ReferenceLinear

    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: SimpleNamespace(URTQ1_ABI_VERSION=1, Urtq1LinearPlan=ReferenceLinear))
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 64))
    fp8, meta, ref = _make_fp8_channel("up_proj", 128, 128, seed=611)
    data = urtq_payload("gate_proj", 128, 128, rate=4.0, seed=610) | fp8
    urtq_checkpoint(tmp_path, data, {"gate_proj": urtq_desc(4.0), "up_proj": meta}, defaults=urtq_desc(4.0), tokens=("native_fp8_fp4",))
    stub = StubNativeFpModule("sm_121a")
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        cfg = configured(runtime, tmp_path)
        layer = runtime.linear.MergedColumnParallelLinear()
        method = layer.quant_method = cfg.get_quant_method(layer, "gate_up_proj")
        method.create_weights(layer, 128, [128, 128], 128, 256, torch.bfloat16)
        for name, val in cfg.get_checkpoint_weight_mapper().apply(_tensors_from_payload(data).items()):
            prefix, _, kind = name.rpartition(".")
            p = getattr(layer, kind)
            p.weight_loader(p, val, 0 if prefix == "gate_proj" else 1)
        method.process_weights_after_loading(layer)
        run, graphs = compile_apply(method, layer)
        gen = torch.Generator().manual_seed(612)
        for rows in (64, 4, 16):  # the first trace is a long prefill, as in a vLLM start
            x = torch.randn((rows, 128), generator=gen, dtype=torch.bfloat16)
            got, eager = run(x, None), method.apply(layer, x)
            assert torch.equal(got, eager)
            torch.testing.assert_close(got[:, 128:], (x.double() @ ref.T).bfloat16(), atol=2e-2, rtol=2e-2)
    assert len(graphs) == 1 and called(graphs[0]).count("pqx_native_fp_linear_fwd") == 1
    assert [call[1:] for call in stub.calls] == [(64, "auto")] * 2 + [(4, "gemv")] * 2 + [(16, "dequant_blas")] * 2


@pytest.mark.parametrize("bits", [None, 8])
def test_bucket_c_fp8_roles_run_a16_at_each_row_count(runtime, monkeypatch, tmp_path, bits):
    """A routed channel-FP8 role next to a URTQ1 role never gets the A8 hardware prefill, and a low-bit declaration is refused."""
    from test_urtq1_runtime import ReferenceLinear

    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: SimpleNamespace(URTQ1_ABI_VERSION=1, Urtq1LinearPlan=ReferenceLinear))
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), 64))
    name = "moe.experts.0."
    up, up_meta, up_ref = _make_fp8_channel(name + "up_proj", 128, 128, seed=621)
    down, down_meta, down_ref = _make_fp8_channel(name + "down_proj", 128, 128, seed=622)
    data = urtq_payload(name + "gate_proj", 128, 128, rate=4.0, seed=620) | up | down
    if bits:
        up_meta = up_meta | dict(activation_bits=bits)
    leaves = {name + "gate_proj": urtq_desc(4.0), name + "up_proj": up_meta, name + "down_proj": down_meta}
    urtq_checkpoint(tmp_path, data, leaves, tokens=("native_fp8_fp4", *_ACT_TOKENS[bits]))
    stub = StubNativeFpModule("sm_121a")
    with native_fp_override(stub), hardware_profile_override(profile_for_arch("sm_121a", has_native_fp=True)):
        (layer, method), = _load_one_expert_layers(runtime, configured(runtime, tmp_path), data, {"moe.experts": 1})
        if bits:
            with pytest.raises(ValueError, match="routed experts run A16"):
                method.process_weights_after_loading(layer)
            return
        method.process_weights_after_loading(layer)
        assert len(method._general_experts) == 1
        raw = _tensors_from_payload(data)
        gate = urtq_weight(raw[name + "gate_proj.ext.trellis"], raw[name + "gate_proj.su"], raw[name + "gate_proj.sv"], 8).T.double()
        for rows, backend in ((31, "dequant_blas"), (64, "dequant_blas"), (4, "gemv")):
            stub.calls.clear()
            x = (torch.randn((rows, 128), generator=torch.Generator().manual_seed(623)) * 0.15).bfloat16()
            ids, w = torch.zeros((rows, 1), dtype=torch.int64), torch.ones((rows, 1))
            got = method.apply(layer, x, w, ids)
            assert stub.calls == [("fp8_e4m3_channel", rows, backend)] * 2
            torch.testing.assert_close(got, _reference_moe_forward(x, ids, w, {0: (gate, up_ref, down_ref)}), atol=3e-2, rtol=3e-2)
