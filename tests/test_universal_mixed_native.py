"""Tests for WS-17 universal mixed-format serving (Linear, Stacked, FusedMoE, Hardware-Maximal Dispatch)."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from _checkpoint import configured, write
from _utq1 import checkpoint as utq_checkpoint, decode as utq_decode, descriptor as utq_desc, payload as utq_payload, tensors as utq_tensors, weight as utq_weight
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
from vllm_pqx.runtime_contract import UTQ1_RUNTIME_CONTRACT, stacked_launch_structure


# ---------------------------------------------------------------------------
# Spec-exact WS-16 pqx_ext.native_fp ABI v1 CPU contract stub for deterministic tests
# ---------------------------------------------------------------------------

def _key_for_abi(fmt: str, scale_strategy: str | None) -> DelegateKey:
    if fmt == "fp8_e4m3_block" or (fmt == "fp8_e4m3" and scale_strategy == "block"):
        return DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv")
    if fmt in ("fp8_e4m3_channel", "fp8_e4m3"):
        return DelegateKey("fp8_e4m3", "channel", None, None, "weight_scale")
    if fmt == "nvfp4":
        return DelegateKey("nvfp4", "tensor_group", 16, None, "weight_scale")
    if fmt == "mxfp4":
        return DelegateKey("mxfp4", "group", 32, None, "weight_scale")
    if fmt == "mxfp8_e4m3":
        return DelegateKey("mxfp8_e4m3", "group", 32, None, "weight_scale")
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
        gate_up_global_scales=None,
        down_global_scales=None,
        scale_strategies=None,
        activation="silu",
        limit=0.0,
        g2l=None,
        validate_scales=True,
    ):
        self.gu_w = list(gate_up_weights)
        self.gu_s = list(gate_up_scales)
        self.d_w = list(down_weights)
        self.d_s = list(down_scales)
        self.fmts = [expert_formats] * len(self.gu_w) if isinstance(expert_formats, str) else list(expert_formats)
        self.gu_gs = list(gate_up_global_scales) if gate_up_global_scales is not None else [None] * len(self.gu_w)
        self.d_gs = list(down_global_scales) if down_global_scales is not None else [None] * len(self.gu_w)
        self.strats = list(scale_strategies) if scale_strategies is not None else [None] * len(self.gu_w)
        self.activation = activation
        self.limit = float(limit)
        self.g2l = g2l
        self.table = torch.zeros(128 * len(self.gu_w), dtype=torch.uint8)
        self.calls = []

    def workspace_bytes(self, rows, topk):
        return max(64, rows * topk * 16)

    def resident_tensors(self):
        tensors = [self.table]
        if self.g2l is not None:
            tensors.append(self.g2l)
        for seq in (self.gu_w, self.gu_s, self.d_w, self.d_s, self.gu_gs, self.d_gs):
            for t in seq:
                if t is not None:
                    tensors.append(t)
        return tensors

    def _dequant(self, w, s, gs, fmt, strat):
        if fmt in ("bf16", "fp16"):
            return w.double()
        return dequant_native_reference(_key_for_abi(fmt, strat), w, s, gs)

    def run_into(self, x, topk_ids, topk_weights, out, work, *, backend="auto"):
        self.calls.append((x.shape[0], backend))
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
                w_gu = self._dequant(self.gu_w[lid], self.gu_s[lid], self.gu_gs[lid], fmt, strat)
                w_d = self._dequant(self.d_w[lid], self.d_s[lid], self.d_gs[lid], fmt, strat)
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
                    if self.activation in ("silu", "swiglu_oai"):
                        h = F.silu(g) * u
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
            "has_hw_fp4": p["has_hw_fp4"],
            "has_hw_fp8": p["has_hw_fp8"],
            "decode_m_threshold": p["decode_m_threshold"],
            "hw_fp8_m_threshold": p["hw_fp8_m_threshold"],
            "hw_fp4_m_threshold": p["hw_fp4_m_threshold"],
        }

    def native_fp_linear(
        self,
        x,
        weight,
        weight_scale,
        fmt,
        *,
        weight_global_scale=None,
        input_global_scale=None,
        bias=None,
        scale_strategy=None,
        out=None,
        workspace=None,
        backend="auto",
        validate_scales=False,
    ):
        self.calls.append((fmt, x.shape[0], backend))
        w_ref = dequant_native_reference(_key_for_abi(fmt, scale_strategy), weight, weight_scale, weight_global_scale)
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


def _make_nvfp4(prefix: str, k: int, n: int, *, seed: int = 1, gscale: float = 16.0,
                rotated: bool = False, sides: str = "in_out", has_input_gscale: bool = False):
    g = torch.Generator().manual_seed(seed)
    lo = torch.randint(0, 16, (n, k // 2), generator=g, dtype=torch.uint8)
    hi = torch.randint(0, 16, (n, k // 2), generator=g, dtype=torch.uint8)
    packed = (lo | (hi << 4)).to(torch.uint8)
    scales = (torch.randint(1, 5, (n, k // 16), generator=g).float() * 0.25).to(torch.float8_e4m3fn)
    gs = torch.tensor([gscale], dtype=torch.float32)
    w_key = f"{prefix}.ext.weight_packed" if rotated else f"{prefix}.weight_packed"
    data = {
        w_key: ("U8", [n, k // 2], _to_bytes(packed)),
        f"{prefix}.weight_scale": ("F8_E4M3", [n, k // 16], _to_bytes(scales)),
        f"{prefix}.weight_global_scale": ("F32", [1], _to_bytes(gs)),
    }
    if has_input_gscale:
        igs = torch.tensor([1.5], dtype=torch.float32)
        data[f"{prefix}.input_global_scale"] = ("F32", [1], _to_bytes(igs))
    meta = dict(quant_format="nvfp4", scale_strategy="tensor_group", group_size=16)
    suh = svh = None
    if rotated:
        meta["rotation"] = dict(kind="hadamard", block_size=128, sides=sides, scale_dtype="fp16")
        if sides in ("in_only", "in_out"):
            suh = torch.where(torch.randint(0, 2, (k,), generator=g) == 0, 1.0, -1.0).half()
            data[f"{prefix}.suh"] = ("F16", [k], _to_bytes(suh))
        if sides in ("out_only", "in_out"):
            svh = torch.where(torch.randint(0, 2, (n,), generator=g) == 0, 1.0, -1.0).half()
            data[f"{prefix}.svh"] = ("F16", [n], _to_bytes(svh))
    ref = dequant_native_reference(DelegateKey("nvfp4", "tensor_group", 16), packed, scales, gs)
    return data, meta, ref, suh, svh


def _make_mxfp4(prefix: str, k: int, n: int, *, seed: int = 2):
    g = torch.Generator().manual_seed(seed)
    lo = torch.randint(0, 16, (n, k // 2), generator=g, dtype=torch.uint8)
    hi = torch.randint(0, 16, (n, k // 2), generator=g, dtype=torch.uint8)
    packed = (lo | (hi << 4)).to(torch.uint8)
    scales = torch.randint(120, 124, (n, k // 32), generator=g, dtype=torch.uint8)
    data = {
        f"{prefix}.weight_packed": ("U8", [n, k // 2], _to_bytes(packed)),
        f"{prefix}.weight_scale": ("U8", [n, k // 32], _to_bytes(scales)),
    }
    meta = dict(quant_format="mxfp4", scale_strategy="group", group_size=32)
    ref = dequant_native_reference(DelegateKey("mxfp4", "group", 32), packed, scales)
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


def _make_mxfp8(prefix: str, k: int, n: int, *, seed: int = 5):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((n, k), generator=g) * 0.5).to(torch.float8_e4m3fn)
    s = torch.randint(122, 126, (n, k // 32), generator=g, dtype=torch.uint8)
    data = {
        f"{prefix}.weight": ("F8_E4M3", [n, k], _to_bytes(w)),
        f"{prefix}.weight_scale": ("U8", [n, k // 32], _to_bytes(s)),
    }
    meta = dict(quant_format="mxfp8_e4m3", scale_strategy="group", group_size=32)
    ref = dequant_native_reference(DelegateKey("mxfp8_e4m3", "group", 32), w, s)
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

@pytest.mark.parametrize("arch,want_fp4_pre,want_fp8_pre,want_mx8_pre,want_uma", [
    ("sm_121a", "hw_fp4", "hw_fp8", "hw_fp8", True),
    ("sm_120", "hw_fp4", "hw_fp8", "hw_fp8", False),
    ("sm_89", "dequant_blas", "hw_fp8", "dequant_blas", False),
    ("sm_86", "dequant_blas", "dequant_blas", "dequant_blas", False),
    ("sm_80", "dequant_blas", "dequant_blas", "dequant_blas", False),
    ("gfx1201", "dequant_blas", "hw_fp8", "dequant_blas", False),
    ("gfx1151", "dequant_blas", "dequant_blas", "dequant_blas", True),
    ("apple_metal", "dequant_blas", "dequant_blas", "dequant_blas", True),
])
def test_dispatch_matrix_with_native_fp(arch, want_fp4_pre, want_fp8_pre, want_mx8_pre, want_uma):
    profile = profile_for_arch(arch, has_native_fp=True)
    assert profile.is_uma is want_uma
    nv4 = plan_native_dispatch(DelegateKey("nvfp4", "tensor_group", 16), profile)
    mx4 = plan_native_dispatch(DelegateKey("mxfp4", "group", 32), profile)
    fp8c = plan_native_dispatch(DelegateKey("fp8_e4m3", "channel"), profile)
    fp8b = plan_native_dispatch(DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv"), profile)
    mx8 = plan_native_dispatch(DelegateKey("mxfp8_e4m3", "group", 32), profile)

    for plan in (nv4, mx4, fp8c, fp8b, mx8):
        assert plan.decode_backend == "gemv"
        assert plan.decode_m_threshold == 8
    assert nv4.prefill_backend == want_fp4_pre
    assert mx4.prefill_backend == want_fp4_pre
    assert fp8c.prefill_backend == want_fp8_pre
    assert fp8b.prefill_backend == want_fp8_pre
    assert mx8.prefill_backend == want_mx8_pre


@pytest.mark.parametrize("arch,admits_fp4,admits_fp8", [
    ("sm_121a", True, True),
    ("sm_120", True, True),
    ("sm_89", False, True),
    ("sm_86", False, False),
    ("sm_80", False, False),
    ("gfx1201", False, True),
    ("gfx1151", False, False),
    ("apple_metal", False, False),
])
def test_dispatch_fail_closed_without_native_fp(arch, admits_fp4, admits_fp8):
    profile = profile_for_arch(arch, has_native_fp=False)
    for key, ok in (
        (DelegateKey("nvfp4", "tensor_group", 16), admits_fp4),
        (DelegateKey("mxfp4", "group", 32), admits_fp4),
        (DelegateKey("mxfp8_e4m3", "group", 32), admits_fp4),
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

def test_stacked_qkv_mixed_utq1_nvfp4_fp8_block_tp2_and_kv_replication(runtime, monkeypatch, tmp_path):
    from test_utq1_runtime import ReferenceLinear

    ext = SimpleNamespace(UTQ1_ABI_VERSION=1, utq1_target=lambda index: "sm_121a", Utq1LinearPlan=ReferenceLinear)
    monkeypatch.setattr(ops, "get_utq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "utq1_capture_bounds", lambda: ((1, 2), 8))
    stub = StubNativeFpModule("sm_121a")

    k = 128
    nq, nk, nv = 256, 128, 128
    q_data = utq_payload("q_proj", k, nq, rate=4.0, seed=10)
    k_data, k_meta, k_ref, _, _ = _make_nvfp4("k_proj", k, nk, seed=11)
    v_data, v_meta, v_ref = _make_fp8_block("v_proj", k, nv, seed=12)
    all_data = q_data | k_data | v_data
    leaves = {"q_proj": utq_desc(4.0), "k_proj": k_meta, "v_proj": v_meta}
    utq_checkpoint(tmp_path, all_data, leaves, defaults=utq_desc(4.0), tokens=("native_fp8_fp4",))

    raw = _tensors_from_payload(all_data)
    q_ref = utq_weight(raw["q_proj.ext.trellis"], raw["q_proj.su"], raw["q_proj.sv"], 8).T.double()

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
            stub.calls.clear()
            x_dec = torch.randn((2, k), dtype=torch.bfloat16)
            y_dec = method.apply(layer, x_dec)
            assert [b for _, _, b in stub.calls] == ["gemv", "gemv"]

            # Prefill (M=64 >= hw_fp4_m_threshold) routes nvfp4 -> hw_fp4, fp8_block -> hw_fp8
            stub.calls.clear()
            x_pre = torch.randn((64, k), dtype=torch.bfloat16)
            y_pre = method.apply(layer, x_pre)
            assert stub.calls == [("nvfp4", 64, "hw_fp4"), ("fp8_e4m3_block", 64, "hw_fp8")]

            q_slice = q_ref[rank * (nq // 2):(rank + 1) * (nq // 2)]
            want_dec = torch.cat([
                (x_dec.double() @ q_slice.T).to(torch.bfloat16),
                (x_dec.double() @ k_ref.T).to(torch.bfloat16),
                (x_dec.double() @ v_ref.T).to(torch.bfloat16),
            ], dim=-1)
            torch.testing.assert_close(y_dec, want_dec, atol=2e-2, rtol=2e-2)
            assert ops.utq1_route_census(layer) == {
                "utq1": {"native": 1, "fallback": 0, "plain": 0},
                "nvfp4": {"native": 1, "fallback": 0, "plain": 0},
                "fp8_e4m3": {"native": 1, "fallback": 0, "plain": 0},
            }


def test_stacked_gate_up_mxfp4_mxfp8_and_rotated_nvfp4(runtime, tmp_path):
    stub = StubNativeFpModule("gfx1201")
    k, n = 128, 128
    g_data, g_meta, g_ref = _make_mxfp4("gate_proj", k, n, seed=21)
    u_data, u_meta, u_ref = _make_mxfp8("up_proj", k, n, seed=22)
    r_data, r_meta, r_ref, suh, svh = _make_nvfp4("rot_proj", k, n, seed=23, rotated=True, sides="in_out")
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
        assert "rot_proj.ext.weight_packed" in cfg.written_keys

        # On gfx1201 (RDNA 4): prefill M=32 uses dequant_blas for mxfp4 and mxfp8_e4m3 (no HW FP4/MXFP8)
        stub.calls.clear()
        x = torch.randn((32, k), dtype=torch.float16)
        y_gu = m_gu.apply(gate_up, x)
        assert stub.calls == [("mxfp4", 32, "dequant_blas"), ("mxfp8_e4m3", 32, "dequant_blas")]
        want_gu = torch.cat([(x.double() @ g_ref.T).half(), (x.double() @ u_ref.T).half()], dim=-1)
        torch.testing.assert_close(y_gu, want_gu, atol=1e-3, rtol=1e-3)

        # Rotated NVFP4 exact parity with fwht_128(x * suh) @ W_ref.T -> fwht_128 * svh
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
# 3. Heterogeneous & All-Native FusedMoE (UTQ1 + NVFP4 + MXFP4 + FP8 + MXFP8 + BF16)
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


def test_heterogeneous_moe_all_six_formats_tp2_and_ep(runtime, monkeypatch, tmp_path):
    """One FusedMoE layer combining UTQ1 + NVFP4 + MXFP4 + FP8_block + MXFP8 + BF16 + split-role expert."""
    from test_utq1_runtime import ReferenceLinear, ReferenceMoe

    ext = SimpleNamespace(
        UTQ1_ABI_VERSION=1,
        utq1_target=lambda index: "sm_121a",
        Utq1LinearPlan=ReferenceLinear,
        Utq1MoePlan=ReferenceMoe,
    )
    monkeypatch.setattr(ops, "get_utq_ext", lambda device: ext)
    monkeypatch.setattr(ops, "utq1_capture_bounds", lambda: ((1, 2), 8))
    stub = StubNativeFpModule("sm_121a")

    hidden, full_inter = 128, 256
    num_experts = 6
    # Expert 0: UTQ1 (Bucket A)
    # Expert 1: NVFP4 (Bucket B -> NativeFpMoePlan)
    # Expert 2: MXFP4 (Bucket B -> NativeFpMoePlan)
    # Expert 3: FP8 block 128x128 (Bucket B -> NativeFpMoePlan)
    # Expert 4: MXFP8 + FP8_channel split-role (Bucket C -> NativeSliceRunner)
    # Expert 5: BF16 (Bucket B -> NativeFpMoePlan)
    data = {}
    leaves = {}
    expert_refs_full = {}

    # E0: UTQ1
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 100),
        ("up_proj", (hidden, full_inter), 101),
        ("down_proj", (full_inter, hidden), 102),
    ):
        p = f"moe.experts.0.{role}"
        data |= utq_payload(p, d_in, d_out, rate=4.0, seed=seed)
        leaves[p] = utq_desc(4.0)

    # E1: NVFP4 (same gscale on gate & up so eligible for Bucket B NativeFpMoePlan)
    e1 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 110),
        ("up_proj", (hidden, full_inter), 111),
        ("down_proj", (full_inter, hidden), 112),
    ):
        p = f"moe.experts.1.{role}"
        d, m, ref, _, _ = _make_nvfp4(p, d_in, d_out, seed=seed, gscale=16.0)
        data |= d
        leaves[p] = m
        e1.append(ref)
    expert_refs_full[1] = tuple(e1)

    # E2: MXFP4
    e2 = []
    for role, (d_in, d_out), seed in (
        ("gate_proj", (hidden, full_inter), 120),
        ("up_proj", (hidden, full_inter), 121),
        ("down_proj", (full_inter, hidden), 122),
    ):
        p = f"moe.experts.2.{role}"
        d, m, ref = _make_mxfp4(p, d_in, d_out, seed=seed)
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

    # E4: Split-role MXFP8 (gate) + FP8 channel (up) + NVFP4 (down) -> Bucket C!
    d_g, m_g, ref_g = _make_mxfp8("moe.experts.4.gate_proj", hidden, full_inter, seed=140)
    d_u, m_u, ref_u = _make_fp8_channel("moe.experts.4.up_proj", hidden, full_inter, seed=141)
    d_d, m_d, ref_d, _, _ = _make_nvfp4("moe.experts.4.down_proj", full_inter, hidden, seed=142)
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

    utq_checkpoint(tmp_path, data, leaves, defaults=utq_desc(4.0), tokens=("native_fp8_fp4",))
    raw = _tensors_from_payload(data)
    expert_refs_full[0] = (
        utq_weight(raw["moe.experts.0.gate_proj.ext.trellis"], raw["moe.experts.0.gate_proj.su"], raw["moe.experts.0.gate_proj.sv"], 8).T.double(),
        utq_weight(raw["moe.experts.0.up_proj.ext.trellis"], raw["moe.experts.0.up_proj.su"], raw["moe.experts.0.up_proj.sv"], 8).T.double(),
        utq_weight(raw["moe.experts.0.down_proj.ext.trellis"], raw["moe.experts.0.down_proj.su"], raw["moe.experts.0.down_proj.sv"], 8).T.double(),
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
            assert method._utq_handle is not None  # Bucket A: E0
            assert method._native_fp_plan is not None  # Bucket B: E1, E2, E3, E5
            assert len(method._general_experts) == 1  # Bucket C: E4
            # Verify staged gate/up buffers were released for Bucket B experts (zero duplication)
            for lid in (1, 2, 3, 5):
                assert f"_pqx_moe_w1_weight_{lid}" not in layer._buffers
                assert f"_pqx_moe_w1_weight_packed_{lid}" not in layer._buffers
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
    """All-native non-gated relu2_no_mul MoE with mxfp4 + fp8_e4m3_channel."""
    stub = StubNativeFpModule("sm_86")
    hidden, inter = 128, 128
    data, leaves, refs = {}, {}, {}
    d1, m1, r1 = _make_mxfp4("moe.experts.0.gate_proj", hidden, inter, seed=200)
    d2, m2, r2 = _make_mxfp4("moe.experts.0.down_proj", inter, hidden, seed=201)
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

        x = torch.randn((3, hidden), dtype=torch.float16)
        ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int64)
        w = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
        got = method.apply(layer, x, w, ids)
        want = _reference_moe_forward(x, ids, w, refs, gated=False, activation="relu2")
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
