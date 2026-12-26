"""CPU exercise of the v1 facade, the serving adapters and their reader lifetimes."""

import gc
import hashlib
import os
import sys
import weakref
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from _qwen4 import SMALL_TEXT_CONFIG, fake_ngram_ext, write_ple_sidecar
from test_row_tables import raw_engram, small_config
from vllm_pqx import dsv41_model as dm, ops, qwen4_ple as ple, row_tables, tier_planner as tp, tiering
from vllm_pqx import uva_gather as uva
from vllm_pqx.dsv41_tables import FileRowSource, UvaEngramRowSource

DEV = torch.device("cuda:0")
HOST = tiering.HostTopology(False, 1 << 30, 4 << 30)
BF16 = torch.bfloat16
RAW = (BF16, torch.half, torch.int16)


class Pinned(torch.Tensor):
    def is_pinned(self, device=None):
        return True


class Accelerator(torch.Tensor):
    device = DEV
    is_cuda = True

    def cpu(self, *args, **kwargs):
        pytest.fail("device read on the hot path")

    def item(self):
        pytest.fail("scalar read on the hot path")

    def tolist(self):
        pytest.fail("device read on the hot path")


def host(t):
    return t.as_subclass(torch.Tensor)


def extent(t):
    s = t.untyped_storage()
    assert t.layout == torch.strided and not t.is_nested and not t.is_meta
    assert t.is_contiguous() and not t.is_neg() and not t.is_conj()
    assert 0 <= t.storage_offset() * t.element_size() <= s.nbytes() - t.nbytes < 2**63
    assert not t.nbytes or (t.data_ptr() and t.data_ptr() % t.element_size() == 0
                            and t.data_ptr() + t.nbytes <= 2**64)
    return t.data_ptr(), s._cdata, s.data_ptr(), s.nbytes(), t.shape, t.dtype


class FakeUvaGatherExt:
    UVA_GATHER_ABI_VERSION = 1
    CODEC_RAW16, CODEC_FP8_E8M0, CODEC_FP8_ROWSCALE = 0, 1, 2
    OOB_ZERO_MASK, OOB_SENTINEL_MINUS1 = 0, 1

    def __init__(self, **changes):
        self.caps = dict(is_hip=False, device_index=0, device_name="Discrete", integrated=0,
                         is_uma=False, unified_addressing=1, can_map_host_memory=1, discrete_uva_eligible=True)
        self.caps.update(changes)
        self.capturing = self.fail_sync = False
        self.events = []

        class Plan:
            @classmethod
            def from_raw16(cls, weight, device_index, row_offset=0, run_canary=True):
                return cls(0, (weight,), device_index, row_offset, run_canary)

            @classmethod
            def from_fp8_e8m0(cls, weight, scale, device_index, row_offset=0, run_canary=True):
                return cls(1, (weight, scale), device_index, row_offset, run_canary)

            @classmethod
            def from_fp8_rowscale(cls, weight, row_scale, device_index, row_offset=0, run_canary=True):
                return cls(2, (weight, row_scale), device_index, row_offset, run_canary)

            def __init__(p, codec, planes, index, offset, canary):
                if self.capturing:
                    raise RuntimeError("capture")
                assert index == 0
                self.validate_discrete_uva_topology(self.uva_device_capabilities(index))
                for t in planes:
                    assert t.device.type == "cpu" and t.is_pinned()
                w = planes[0]
                v, d = w.shape
                assert v > 0 and d > 0 and 0 <= offset <= 2**63 - v
                assert w.dtype in (RAW if codec == 0 else (torch.uint8, torch.float8_e4m3fn))
                if codec == 1:
                    assert d % 32 == 0 and planes[1].shape == (v, d // 32) and planes[1].dtype == torch.uint8
                if codec == 2:
                    assert planes[1].shape == (v,) and planes[1].dtype == torch.float32
                p.owners = [(t, t.detach(), extent(t)) for t in planes]
                p.codec, p.num_rows, p.dim, p.row_offset = codec, v, d, offset
                p.device_index, p.is_closed = index, False
                p.weight_nbytes, p.scale_nbytes = w.nbytes, planes[1].nbytes if codec else 0
                self.events.append(("bind", codec, canary))
                if canary:
                    probes = {0, v // 2, v - 1}
                    for t in planes:
                        for boundary in (4 << 30, 8 << 30, 16 << 30):
                            r = boundary // (t.nbytes // v)
                            if r < v:
                                probes.update(range(max(0, r - 1), min(v, r + 2)))
                    raw = torch.tensor(sorted(probes), dtype=torch.long)
                    ids = Accelerator(raw + offset)
                    dest = Accelerator(torch.empty((len(raw), d), dtype=w.dtype if not codec else BF16))
                    p.gather_into(ids, dest)
                    assert torch.equal(host(dest).view(torch.int16), p.decode()[raw].view(torch.int16))

            def decode(p):
                w = host(p.owners[0][1])
                if not p.codec:
                    return w
                scale = host(p.owners[1][1])
                if p.codec == 1:
                    scale = (scale.int() << 23).view(torch.float32).masked_fill(scale == 255, float("nan"))
                    scale = scale.repeat_interleave(32, 1)
                else:
                    scale = scale[:, None]
                x = w.view(torch.float8_e4m3fn).float() * scale
                y = x.bfloat16()
                y.view(torch.int16)[x.isnan()] = 0x7fc0
                return y

            def gather_into(p, row_ids, out, oob_policy=0, oob_count=None):
                if p.is_closed:
                    raise RuntimeError("plan closed")
                for t, retained, key in p.owners:
                    if t.device.type != "cpu" or extent(t) != key or extent(retained) != key:
                        raise RuntimeError("storage or view changed")
                assert oob_policy in (0, 1)
                assert row_ids.dtype in (torch.int32, torch.int64)
                assert out.shape == (*row_ids.shape, p.dim)
                assert out.dtype == (BF16 if p.codec else p.owners[0][0].dtype)
                buffers = [row_ids, out]
                if oob_count is not None:
                    assert oob_count.dtype == torch.int32 and oob_count.numel() == 1
                    buffers.append(oob_count)
                for i, t in enumerate(buffers):
                    assert t.device == DEV and t.is_cuda
                    extent(t)
                    for other in buffers[:i]:
                        if t.nbytes and other.nbytes and max(t.data_ptr(), other.data_ptr()) < min(
                                t.data_ptr() + t.nbytes, other.data_ptr() + other.nbytes):
                            raise RuntimeError("buffers overlap")
                if not row_ids.numel():
                    return
                assert row_ids.numel() <= 2**31 - 1
                ids = host(row_ids).long()
                valid = (ids >= p.row_offset) & (ids <= p.row_offset + p.num_rows - 1)
                host(out).zero_()[valid] = p.decode()[ids[valid] - p.row_offset]
                if oob_count is not None:
                    host(oob_count).add_((~valid & ((ids != -1) | (oob_policy == 0))).sum().int())

            def close(p, sync_device=True):
                if not p.owners:
                    return
                if self.capturing:
                    raise RuntimeError("capture")
                sync_device |= p.is_closed
                p.is_closed = True
                self.events.append(("close", sync_device, tuple(t.data_ptr() for _, t, _ in p.owners)))
                if sync_device and self.fail_sync:
                    raise RuntimeError("reader fence failed")
                p.owners.clear()

        self.UvaRowTablePlan = Plan

    def uva_device_capabilities(self, index):
        assert index == 0
        return self.caps.copy()

    @staticmethod
    def validate_discrete_uva_topology(c):
        assert type(c["is_hip"]) is bool and c["is_uma"] is False
        assert c["integrated"] == 0 and (c["is_hip"] or c["unified_addressing"] == 1)
        assert c["can_map_host_memory"] == c["discrete_uva_eligible"] == 1

    def _forward(codec):
        def call(self, ids, plan, out, *, oob_policy=0, oob_count=None):
            assert isinstance(plan, self.UvaRowTablePlan) and plan.codec == codec
            self.events.append(("gather", codec, oob_policy))
            plan.gather_into(ids, out, oob_policy, oob_count)
            return out
        return call

    uva_embed_gather_fwd = _forward(0)
    uva_fp8_e8m0_gather_dequant_fwd = _forward(1)
    uva_fp8_rowscale_gather_dequant_fwd = _forward(2)


@pytest.fixture
def gpu(monkeypatch):
    ext = FakeUvaGatherExt()
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", ext)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: ext.capturing)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("unexpected sync"))
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: None, raising=False)
    empty = torch.empty

    def allocate(*args, device=None, pin_memory=False, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return Accelerator(empty(*args, device="cpu", **kwargs))
        out = empty(*args, device=device, **kwargs)
        return Pinned(out) if pin_memory else out

    monkeypatch.setattr(torch, "empty", allocate)
    zeros = torch.zeros

    def zeroed(*args, device=None, **kwargs):
        if device == DEV:
            return allocate(*args, device=device, **kwargs).zero_()
        return zeros(*args, device=device, **kwargs)

    monkeypatch.setattr(torch, "zeros", zeroed)
    return ext


@pytest.mark.parametrize("hip", [True, False])
@pytest.mark.parametrize("change, reason", [
    ({}, "eligible"), (dict(integrated=1), "integrated_gpu_prohibited"),
    (dict(is_uma=True), "uma_prohibited"), (dict(is_uma=None), "uma_prohibited"),
    (dict(is_uma=1), "uma_prohibited"), (dict(is_hip=1), "invalid_capabilities"),
    (dict(can_map_host_memory=0), "cannot_map_host_memory"), (dict(can_map_host_memory=1.), "invalid_capabilities"),
    (dict(discrete_uva_eligible=False), "discrete_uva_ineligible"), (dict(unified_addressing=None), "invalid_capabilities"),
    (dict(device_index=1), "invalid_capabilities"), (dict(unified_addressing=0), "cuda_unified_addressing_required"),
])
def test_probe(hip, change, reason):
    ext = FakeUvaGatherExt(**({"is_hip": hip} | change))
    if hip and change == {"unified_addressing": 0}:
        reason = "eligible"
    cap = uva.probe_uva_capability(DEV, ext=ext)
    assert cap.available and cap.reason == reason and cap.eligible == (reason == "eligible")
    triton = uva.probe_uva_capability(DEV, ext=ext, backend="triton")
    assert triton.available and not triton.eligible
    assert triton.reason == ("backend_disabled" if cap.eligible else reason)
    if not cap.eligible:
        with pytest.raises(RuntimeError, match=reason):
            uva.require_discrete_uva_capability(DEV, ext=ext)


def test_loader_and_probe_fail_closed(gpu, monkeypatch):
    assert uva.get_uva_gather_ext(required=True) is gpu
    for key in gpu.caps.copy():
        value = gpu.caps.pop(key)
        assert not uva.probe_uva_capability(0).eligible
        gpu.caps[key] = value
    for flag in (True, None, 0):
        assert uva.probe_uva_capability(0, topology=NS(is_uma=flag), backend="triton").reason == "uma_prohibited"
    for name, value in (("UVA_GATHER_ABI_VERSION", 2), ("CODEC_RAW16", False),
                        ("uva_fp8_rowscale_gather_dequant_fwd", None), ("UvaRowTablePlan", None)):
        with monkeypatch.context() as patch:
            patch.setattr(gpu, name, value)
            assert uva.get_uva_gather_ext() is None
            assert uva.probe_uva_capability(DEV).reason == "abi_mismatch"
            with pytest.raises(RuntimeError, match=name):
                uva.get_uva_gather_ext(required=True)
    for key in ("validate_discrete_uva_topology", "uva_device_capabilities"):
        with monkeypatch.context() as patch:
            patch.setattr(gpu, key, lambda *_: 1 / 0)
            assert uva.probe_uva_capability(DEV).reason == "capability_probe_failed"
    assert uva.probe_uva_capability("cpu").reason == "not_cuda_device"
    for backend in ("staged", "triton"):
        monkeypatch.setenv(uva.UVA_BACKEND_ENV, backend)
        assert uva.probe_uva_capability(DEV).reason == "backend_disabled"
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    assert uva.probe_uva_capability(DEV, backend="auto").reason == "ext_unavailable"
    with pytest.raises(RuntimeError, match="unavailable"):
        uva.get_uva_gather_ext(required=True)


def test_strict_policy(monkeypatch):
    for parse, default in ((uva.parse_uva_backend, "auto"), (uva.parse_engram_uva_policy, "disabled")):
        assert parse(None) == default
        for value in ("", True, "AUTO", "staged ", "unknown"):
            with pytest.raises(ValueError):
                parse(value)
    monkeypatch.setenv(uva.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    assert uva.EngramUvaPolicy.from_env().min_host_free_bytes == 1 << 30
    for value in ("-1", "0.5", " ", "0_0"):
        monkeypatch.setenv(uva.ENGRAM_UVA_MAX_BYTES_ENV, value)
        with pytest.raises(ValueError, match="MAX_BYTES"):
            uva.EngramUvaPolicy.from_env()


@pytest.mark.parametrize("dtype", RAW)
@pytest.mark.parametrize("policy,count", [(0, 8), (1, 7)])
def test_raw16_shards_empty_and_count(gpu, dtype, policy, count):
    weight = Pinned(torch.arange(4 * 33).reshape(4, 33).to(dtype))
    plan = uva.NativeUvaTable.from_raw16(weight, DEV, row_offset=10)
    ids = Accelerator(torch.tensor([[-1, 10, 13, 9], [14, 10, -2**63, 2**63-1]]))
    counter = Accelerator(torch.tensor(3, dtype=torch.int32))
    gpu.capturing = True
    out = plan.gather(ids, oob_count=counter, oob_policy=policy)
    expected = torch.zeros(8, 33, dtype=dtype)
    expected[[1, 2, 5]] = host(weight)[[0, 3, 0]]
    assert torch.equal(host(out).flatten(0, 1), expected)
    assert plan.gather(ids[:0], oob_count=counter).shape == (0, 4, 33)
    assert host(counter).item() == count
    with pytest.raises(RuntimeError, match="capture"):
        plan.close()
    gpu.capturing = False
    plan.close()
    plan.close()
    assert gpu.events[-1] == ("close", True, (weight.data_ptr(),))
    with pytest.raises(RuntimeError, match="closed"):
        plan.gather_into(ids, out)


def test_bad_buffers(gpu):
    w = Pinned(torch.zeros(4, 32, dtype=BF16))
    for bad in (host(w), w.t(), torch._neg_view(w), w.float(), w[:0], w[0], torch.empty(4, 32, device="meta")):
        with pytest.raises(ValueError):
            uva.NativeUvaTable.from_raw16(bad, DEV)
    for offset in (-1, 2**63 - 3, 1.0):
        with pytest.raises(ValueError, match="row_offset"):
            uva.NativeUvaTable.from_raw16(w, DEV, row_offset=offset)
    for scale in (w.byte(), w.float(), w.byte()[:, :1].clone().float()):
        with pytest.raises(ValueError):
            uva.NativeUvaTable.from_fp8_e8m0(w.byte(), scale, DEV)
    with pytest.raises(ValueError):
        uva.NativeUvaTable.from_fp8_rowscale(w.byte(), w[0].float(), DEV)
    assert not gpu.events
    plan = uva.NativeUvaTable.from_raw16(w, DEV)
    ids = Accelerator(torch.tensor([0], dtype=torch.int32))
    out = Accelerator(torch.zeros(1, 32, dtype=BF16))
    for bad in (host(ids), ids.float()):
        with pytest.raises(ValueError, match="row_ids"):
            plan.gather_into(bad, out)
    for bad in (host(out), out.half(), out[:, :10]):
        with pytest.raises(ValueError, match="out"):
            plan.gather_into(ids, bad)
    with pytest.raises(RuntimeError, match="overlap"):
        plan.gather_into(out.view(torch.int32).flatten()[:1], out)
    for count in (ids, out.view(torch.int32).flatten()[:1]):
        with pytest.raises(RuntimeError, match="overlap"):
            plan.gather_into(ids, out, oob_count=count)
    plan.close(sync_device=False)
    assert gpu.events[-1][1] is False


@pytest.mark.parametrize("mutate", ["set_", "data", "resize_", "dtype"])
def test_native_detects_rebound_plane(gpu, mutate):
    w = Pinned(torch.arange(32).short().view(4, 8))
    plan = uva.NativeUvaTable.from_raw16(w, DEV)
    if mutate == "set_":
        w.set_(w.clone())
    elif mutate == "resize_":
        w.resize_(2, 16)
    else:
        w.data = w.clone() if mutate == "data" else w.view(BF16)
    with pytest.raises(RuntimeError, match="storage or view changed"):
        plan.gather(Accelerator(torch.tensor([0])))
    plan.close()


def test_embedding_binding_and_close(gpu):
    owner = torch.nn.Module()
    data = torch.arange(64).reshape(8, 8).bfloat16()
    owner.weight = Pinned(data[4:])
    ids = Accelerator(torch.tensor([[4, 5, 3], [8, 7, -1]], dtype=torch.int32))
    gpu.capturing = True
    with pytest.raises(RuntimeError, match="capture"):
        ops.ensure_host_ram_uva_view(owner, owner.weight, DEV)
    with pytest.raises(RuntimeError, match="capture"):
        uva.NativeUvaTable.from_raw16(owner.weight, DEV)
    assert not gpu.events
    gpu.capturing = False
    desc = ops.ensure_host_ram_uva_view(owner, owner.weight, DEV, freeze=True, row_offset=4, oob_policy=1)
    assert desc.is_cuda and desc.shape == (0, 8) and desc.untyped_storage().nbytes() == 0
    entry = owner._pqx_uva_weight_cache
    assert entry.backend == "native" and gpu.events == [("bind", 0, True)]
    other = torch.empty((0, 8), dtype=BF16, device=DEV)
    assert other.data_ptr() == desc.data_ptr() == 0
    with pytest.raises(ValueError, match="view pointer mismatch"):
        ops.pqx_uva_embedding(ids, other, entry.binding_id, owner.weight)
    for changes in (dict(row_offset=0), dict(row_offset=4, backend="triton")):
        with pytest.raises(RuntimeError, match="frozen"):
            ops.ensure_host_ram_uva_view(owner, owner.weight, DEV, oob_policy=1, **changes)
    with pytest.raises(RuntimeError, match="allow_frozen"):
        ops.invalidate_host_ram_uva_view(owner)
    gpu.capturing = True
    got = ops.host_ram_embedding_forward(ids, owner.weight, owner=owner)
    expected = data[[4, 5, 0, 0, 7, 0]].reshape(2, 3, 8)
    assert torch.equal(host(got), expected.masked_fill((host(ids) < 4).unsqueeze(-1) | (host(ids) > 7).unsqueeze(-1), 0))
    assert gpu.events[-1] == ("gather", 0, 1)
    with pytest.raises(RuntimeError, match="capture"):
        ops.invalidate_host_ram_uva_view(owner, allow_frozen=True)
    gpu.capturing, gpu.fail_sync = False, True
    with pytest.raises(RuntimeError, match="reader fence"):
        ops.invalidate_host_ram_uva_view(owner, allow_frozen=True)
    assert ops._verify_uva_binding(entry.binding_id) is owner._pqx_uva_weight_cache is entry
    assert not entry.native_plan.closed and entry.native_plan._binding.planes[0][1] is owner.weight.untyped_storage()
    gpu.fail_sync = False
    ops.invalidate_host_ram_uva_view(owner, allow_frozen=True)
    assert gpu.events[-1] == ("close", True, (owner.weight.data_ptr(),))
    assert owner._pqx_uva_weight_cache is None and entry.binding_id not in ops._UVA_BINDING_REGISTRY
    assert entry.native_plan.closed and not entry.native_plan._binding.planes
    entry.native_plan._binding.close(True)


def test_second_bind_wins_before_first_publishes(gpu, monkeypatch):
    owner = NS(weight=Pinned(torch.ones(4, 8, dtype=BF16)))
    bind, plans = uva.NativeUvaTable.from_raw16, []

    def interleave(*args, **kwargs):
        plan = bind(*args, **kwargs)
        plans.append(plan)
        if len(plans) == 1:
            ops.ensure_host_ram_uva_view(owner, owner.weight, DEV)
        return plan

    monkeypatch.setattr(uva.NativeUvaTable, "from_raw16", interleave)
    view = ops.ensure_host_ram_uva_view(owner, owner.weight, DEV)
    loser, winner = plans
    assert loser.closed and not loser._binding.planes and not winner.closed
    assert owner._pqx_uva_weight_cache.native_plan is winner and view is owner._pqx_uva_weight_cache.view
    ops.invalidate_host_ram_uva_view(owner)
    assert winner.closed


def test_binding_replacement(gpu):
    buf = Pinned(torch.arange(32).reshape(8, 4).half())
    owner = NS()
    for w, offset in ((buf[:4], 0), (buf[4:], 0), (buf[4:], 4)):
        ops.ensure_host_ram_uva_view(owner, w, DEV, row_offset=offset)
        got = ops.host_ram_embedding_forward(Accelerator(torch.tensor([offset])), w, owner=owner)
        assert torch.equal(host(got), host(w)[:1])
    ops.invalidate_host_ram_uva_view(owner)
    assert [e[0] for e in gpu.events] == ["bind", "gather", "bind", "close", "gather", "bind", "close", "gather", "close"]


def test_native_fullgraph_dispatch(gpu):
    # Only the operator's CPU dispatch shim changes the device. The registered binding is live.
    mod = torch.nn.Module()
    mod.weight = torch.arange(64).reshape(8, 8).bfloat16()
    mod.weight.is_pinned = lambda: True
    ops.ensure_host_ram_uva_view(mod, mod.weight, DEV, freeze=True)
    entry = mod._pqx_uva_weight_cache
    cpu_entry = NS(key=(*entry.key[:6], torch.device("cpu"), entry.key[7]), binding_id=entry.binding_id, view=host(entry.view))
    owner = NS(_pqx_uva_weight_cache=cpu_entry)
    graphs = []
    lib = torch.library.Library("vllm", "FRAGMENT")
    name = "pqx_uva_embedding"
    lib.define(name + torch.library.infer_schema(ops.pqx_uva_embedding, mutates_args=[]))

    def dispatch(ids, view, bid, weight):
        return host(ops.pqx_uva_embedding(Accelerator(ids), Accelerator(view), bid, weight))

    lib.impl(name, dispatch, "CPU")
    lib._register_fake(name, ops._uva_embedding_fake)
    try:
        fn = torch.compile(lambda x: ops.host_ram_embedding_forward(x, mod.weight, owner=owner),
                           backend=lambda gm, inputs: graphs.append(gm.graph) or gm.forward, fullgraph=True)
        for ids in (torch.tensor([1, 2, 7]), torch.tensor([0, 3, 3])):
            assert torch.equal(fn(ids), mod.weight[ids])
        assert len(graphs) == 1
        assert sum(name in str(n.target) for n in graphs[0].nodes) == 1
        assert gpu.events[1:] == [("gather", 0, 0)] * 2
    finally:
        ops.invalidate_host_ram_uva_view(mod, allow_frozen=True)
        torch._dynamo.reset()
        lib._destroy()


def test_strict_and_auto_fallback(gpu, monkeypatch, runtime, caplog):
    w, owner = Pinned(torch.arange(8).view(4, 2).half()), NS()
    with pytest.raises(ValueError, match="owner"):
        ops.ensure_host_ram_uva_view(None, w, DEV)
    for backend in ("auto", "native", "triton"):
        with pytest.raises(RuntimeError, match="uma_prohibited"):
            ops.ensure_host_ram_uva_view(owner, w, DEV, topology=replace(HOST, is_uma=None), backend=backend)
    with pytest.raises(RuntimeError, match="raw16"):
        ops.ensure_host_ram_uva_view(owner, w.float(), DEV, backend="native")
    with pytest.raises(RuntimeError, match="disables"):
        ops.ensure_host_ram_uva_view(owner, w, DEV, backend="staged")
    for flag in (dict(is_uma=True), dict(integrated=1), dict(can_map_host_memory=0),
                 dict(discrete_uva_eligible=False), dict(unified_addressing=0)):
        with pytest.raises(RuntimeError, match="unavailable"):
            ops.ensure_host_ram_uva_view(owner, w, DEV, ext=FakeUvaGatherExt(**flag))
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    with pytest.raises(RuntimeError, match="native unavailable: ext_unavailable"):
        ops.ensure_host_ram_uva_view(owner, w, DEV, backend="native")
    runtime.module("vllm.utils.torch_utils", get_accelerator_view_from_cpu_tensor=lambda t: Accelerator(host(t)))
    monkeypatch.setattr(ops, "_make_canary_ids", lambda rows, dev: torch.tensor(rows))
    monkeypatch.setattr(ops, "pqx_uva_embedding", lambda ids, view: host(view)[ids])
    with caplog.at_level("INFO"):
        desc = ops.ensure_host_ram_uva_view(owner, w, DEV)
    assert "backend=triton reason=ext_unavailable" in caplog.text
    assert owner._pqx_uva_weight_cache.backend == "triton" and torch.equal(host(desc), host(w))
    ops.invalidate_host_ram_uva_view(owner)


@pytest.mark.parametrize("backend", ["auto", "triton"])
@pytest.mark.parametrize("prop", [
    NS(is_integrated=1, major=12, minor=1), NS(is_integrated=0, major=12, minor=1),
    NS(is_integrated=0, gcnArchName="gfx1151"), NS(is_integrated=False, gcnArchName="GFX1150:xnack-"),
    NS(is_integrated=True), NS(),
])
def test_uma_without_extension(gpu, monkeypatch, runtime, backend, prop):
    from vllm_pqx.config import _HostRamEmbeddingMethod

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: prop)
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    monkeypatch.setenv(uva.UVA_BACKEND_ENV, backend)
    monkeypatch.setattr(ops, "_triton_uva_view", lambda *_: pytest.fail("mapped UMA"))
    layer = NS(weight=Pinned(torch.ones(4, 8, dtype=BF16)), _pqx_host_ram_exec_device=DEV)
    reason = f"PQX_UVA_BACKEND={backend} unavailable: uma_prohibited"
    for topology in (None, HOST):
        with pytest.raises(RuntimeError, match=reason):
            ops.ensure_host_ram_uva_view(layer, layer.weight, DEV, topology=topology)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError, match=reason):
        _HostRamEmbeddingMethod().process_weights_after_loading(layer)
    assert not hasattr(layer, "_pqx_uva_weight_cache")


@pytest.mark.parametrize("backend", ["auto", "native", "triton"])
def test_hardware_veto_before_mapping(gpu, monkeypatch, backend):
    w = Pinned(torch.ones(4, 8, dtype=BF16))
    for prop in (NS(is_integrated=1, major=12, minor=1), NS(is_integrated=0, gcnArchName="gfx1151"),
                 NS(is_integrated=False)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: prop)
        gpu.caps["is_uma"] = True
        with pytest.raises(RuntimeError, match="uma_prohibited"):
            ops.ensure_host_ram_uva_view(NS(), w, DEV, backend=backend)
    gpu.caps["is_uma"] = False
    monkeypatch.setattr(gpu, "validate_discrete_uva_topology", lambda caps: False)
    with pytest.raises(RuntimeError, match="topology_validation_failed"):
        ops.ensure_host_ram_uva_view(NS(), w, DEV, backend=backend)
    assert not gpu.events


def test_triton_close_fences_live_binding(gpu, monkeypatch):
    owner = NS(weight=Pinned(torch.ones(4, 8, dtype=BF16)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ops, "_triton_uva_view", lambda w, dev: Accelerator(host(w)))

    def failed_probe(dev):
        raise RuntimeError("properties unavailable")

    monkeypatch.setattr(torch.cuda, "get_device_properties", failed_probe)
    with pytest.raises(RuntimeError, match="properties unavailable"):
        ops.ensure_host_ram_uva_view(owner, owner.weight, DEV, backend="triton")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: NS(is_integrated=0))
    ops.ensure_host_ram_uva_view(owner, owner.weight, DEV, backend="triton")
    entry = owner._pqx_uva_weight_cache
    gpu.capturing = True
    with pytest.raises(RuntimeError, match="capture"):
        ops.invalidate_host_ram_uva_view(owner)
    gpu.capturing = False

    def fence(dev):
        assert dev == DEV and ops._verify_uva_binding(entry.binding_id) is entry
        if gpu.fail_sync:
            raise RuntimeError("reader fence")
        gpu.events.append(("fenced", entry.binding_id))

    monkeypatch.setattr(torch.cuda, "synchronize", fence)
    gpu.fail_sync = True
    with pytest.raises(RuntimeError, match="reader fence"):
        ops.invalidate_host_ram_uva_view(owner)
    assert ops._verify_uva_binding(entry.binding_id) is owner._pqx_uva_weight_cache is entry
    gpu.fail_sync = False
    ops.invalidate_host_ram_uva_view(owner)
    assert gpu.events == [("fenced", entry.binding_id)]
    assert entry.binding_id not in ops._UVA_BINDING_REGISTRY and owner._pqx_uva_weight_cache is None


@pytest.mark.parametrize("explicit", [True, False])
def test_ple_native_gather_and_release(gpu, monkeypatch, tmp_path, explicit):
    path = tmp_path / "ple.safetensors"
    write_ple_sidecar(path)
    layout = ple.read_and_validate_ple_companions(path, SMALL_TEXT_CONFIG)
    resident = ple.PqxPleRingEmbedding(layout, ext=fake_ngram_ext()).load_from_sidecar(path)
    placement = tiering.select_ple_placement(HOST, ple_bytes=layout.row_bytes * layout.spec.rows, ple_source="pinned_ram")
    monkeypatch.setattr(ops, "register_custom_ops", lambda: None)

    class Table(ple.PqxPleRingEmbedding):
        def _bind_companions(self, parent, dev):
            self.head_bias = Accelerator(self.head_bias)
            self._decoder.head_bias = self.head_bias

    def decode(packed, k, heads, bias, out, rotate):
        fake_ngram_ext().ngram_dequant(host(packed), k, heads, host(bias), host(out), rotate)

    table = Table(layout, ext=NS(ngram_dequant=decode)).bind_streaming_sidecar(path, device=DEV, placement=placement)
    assert table.uva_backend == "native" and table.is_uva_pinned and table.supports_cuda_graph
    source, bid = table._row_source, table._uva_binding_id
    ref, ptr = weakref.ref(source.table), source.table.data_ptr()
    close = source.close

    def drop():
        gpu.events.append(("drop", bid in ops._UVA_BINDING_REGISTRY, ref() is not None))
        close()

    monkeypatch.setattr(source, "close", drop)
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: gpu.events.append(("empty", ref() is None)), raising=False)
    for n in (1, 24):
        ids = torch.tensor([[0, 19, 38, 57]]).repeat(n, 1)
        want = resident(ids)
        gpu.capturing = n == 1
        assert torch.equal(host(table.forward_trusted(Accelerator(ids))), want)
    if explicit:
        gpu.capturing = True
        with pytest.raises(RuntimeError, match="capture"):
            table.close()
        assert source.table is ref() and bid in ops._UVA_BINDING_REGISTRY
        gpu.capturing = False
        table.close()
        table.close()
        assert table.uva_backend == "none"
    else:
        del table
        gc.collect()
    assert gpu.events[-3:] == [("close", True, (ptr,)), ("drop", False, True), ("empty", True)]


@pytest.mark.parametrize("as_fp8", [False, True])
def test_rowscale_and_gc(gpu, as_fp8):
    w = Pinned(torch.arange(256).byte().reshape(4, 64))
    scale = Pinned(torch.tensor([-0.375, 2., 0.5, 3.25]))
    if as_fp8:
        w = w.view(torch.float8_e4m3fn)
    plan = uva.UvaFp8RowScaleTable(w, scale, DEV)
    ref = weakref.ref(plan)
    ids = torch.tensor([2, 0, 1, 3, 2])
    expected = (host(w).view(torch.float8_e4m3fn).float() * host(scale)[:, None]).bfloat16()
    expected.view(torch.int16)[expected.isnan()] = 0x7fc0
    assert torch.equal(host(plan.gather(Accelerator(ids))).view(torch.int16), expected[ids].view(torch.int16))
    if as_fp8:
        plan.close()
    del plan
    gc.collect()
    assert ref() is None and gpu.events[-1] == ("close", True, (w.data_ptr(), scale.data_ptr()))


def test_engram_verified_planes_and_tp(gpu, tmp_path, monkeypatch, runtime):
    from vllm_pqx.config import _HostRamEmbeddingMethod

    cfg, text = engram_release(tmp_path, monkeypatch)
    source, = dm.open_engram(cfg, text, [1]).values()
    assert isinstance(source, FileRowSource) and tiering.parse_engram_mode(None) == "nvme"
    with pytest.raises(ValueError, match="PQX_ENGRAM_MODE"):
        tiering.parse_engram_mode("resident")
    ids = torch.tensor([[0, 10, 10, 2], [0, -1, 5, 7], [0, 0, -1, -1]])[:, 1:]
    expected = torch.empty(3, 3, 32, dtype=BF16)
    source.finish(source.start(ids, 3), expected)
    source.close()
    monkeypatch.setenv(uva.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    monkeypatch.setattr(torch, "get_default_device", lambda: DEV)
    monkeypatch.setattr(dm, "detect_host_topology", lambda **kw: HOST)
    bound = dm.open_engram(cfg, text, [1])
    src, = bound.values()
    assert src.supports_cuda_graph and src.owner == "layers.1.engram.embed_tokens"
    gpu.capturing = True
    row_ids = Accelerator(ids)
    out = Accelerator(torch.empty_like(expected))
    for first in (-1, 4):
        with pytest.raises(ValueError, match="head slice"):
            src.start(row_ids, first)
    for bad in (ids, row_ids.float()):
        with pytest.raises(ValueError, match="integer"):
            src.start(bad)
    ticket = src.start(row_ids, 3)
    assert ticket[0] is row_ids and ticket[1] == 3
    src.cancel(ticket)
    src.cancel(ticket)
    src.finish(src.start(row_ids, 3), out)
    assert torch.equal(host(out).view(torch.int16), expected.view(torch.int16))
    assert gpu.events[-1] == ("gather", 1, 1)
    model = dm._PqxDeepseekV41.__new__(dm._PqxDeepseekV41)
    model._pqx_tables = bound
    with pytest.raises(RuntimeError, match="capture"):
        model.close()
    gpu.capturing = False
    embed = NS(weight=Pinned(torch.ones(3, 4, dtype=BF16)), quant_method=_HostRamEmbeddingMethod())
    model.language_model = NS(model=NS(embed_tokens=embed))
    ops.ensure_host_ram_uva_view(embed, embed.weight, DEV, freeze=True)
    entry = embed._pqx_uva_weight_cache
    model.close()
    model.close()
    assert src.plan.closed and gpu.events[-1][:2] == ("close", True)
    assert entry.native_plan.closed and entry.binding_id not in ops._UVA_BINDING_REGISTRY
    assert embed._pqx_uva_weight_cache is None


def engram_release(tmp_path, monkeypatch):
    text = small_config()
    root = tmp_path / "engram"
    root.mkdir()
    path, digest, *_ = raw_engram(root, rows=text["engram_num_embeddings"][0], dim=32)
    monkeypatch.setattr(tiering, "storage_of", lambda fd: NS(kind="nvme"))
    release = NS(root=tmp_path, verified={}, digest={f"engram/{path.name}": digest}.__getitem__)
    return NS(release=release, checkpoint=NS(sidecar_specs=[], sidecar_files={})), text


def test_engram_refuses_unsafe_opt_in(gpu, tmp_path, monkeypatch):
    cfg, text = engram_release(tmp_path, monkeypatch)
    monkeypatch.setenv(uva.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    monkeypatch.setattr(torch, "get_default_device", lambda: DEV)
    for topo, match in ((replace(HOST, is_uma=True), "uma_prohibited"), (replace(HOST, host_free_bytes=20), "insufficient_host")):
        monkeypatch.setattr(dm, "detect_host_topology", lambda **kw: topo)
        with pytest.raises(RuntimeError, match=match):
            dm.open_engram(cfg, text, [1])
    monkeypatch.setattr(dm, "detect_host_topology", lambda **kw: HOST)
    monkeypatch.setenv(uva.ENGRAM_UVA_MAX_BYTES_ENV, "0")
    with pytest.raises(RuntimeError, match="max_bytes"):
        dm.open_engram(cfg, text, [1])
    monkeypatch.delenv(uva.ENGRAM_UVA_MAX_BYTES_ENV)
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    with pytest.raises(RuntimeError, match="ext_unavailable"):
        dm.open_engram(cfg, text, [1])
    cfg.checkpoint.sidecar_specs = [NS(prefix="layers.1.engram.embed_tokens", k=4)]
    with pytest.raises(ValueError, match="ring refused"):
        dm.open_engram(cfg, text, [1])
    assert not gpu.events


def test_engram_pinned_budgets_and_partial_cleanup(gpu, tmp_path, monkeypatch, runtime):
    cfg, text = engram_release(tmp_path, monkeypatch)
    monkeypatch.setenv(uva.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    monkeypatch.setattr(torch, "get_default_device", lambda: DEV)
    dist = runtime.module("vllm.distributed", model_parallel_is_initialized=lambda: True,
                          get_tensor_model_parallel_world_size=lambda: 2)
    with pytest.raises(ValueError, match="requires TP=1"):
        dm.open_engram(cfg, text, [1])
    dist.model_parallel_is_initialized = lambda: False
    # Each table fits in one 32 KiB allocation. Together they need 64 KiB.
    topo = replace(HOST, host_free_bytes=(1 << 30) + 32768)
    monkeypatch.setattr(dm, "detect_host_topology", lambda **kw: topo)
    with pytest.raises(ValueError, match="all pinned allocations"):
        dm.open_engram(cfg, text, [1, 14])
    with monkeypatch.context() as pin:
        pin.setenv(tiering.EMBED_MODE_ENV, "host_ram")
        with pytest.raises(ValueError, match="all pinned allocations"):
            dm.open_engram(cfg, text, [1])
    assert not gpu.events
    topo = replace(topo, host_free_bytes=(1 << 30) + 65536)
    second, *_ = raw_engram(tmp_path / "engram", "layers.14.engram.embed",
                            rows=text["engram_num_embeddings"][1], dim=32, name="L14")
    cfg.release.digest = {"engram/L1.safetensors": cfg.release.digest("engram/L1.safetensors"),
                          f"engram/{second.name}": "0" * 64}.__getitem__
    first = []
    load = UvaEngramRowSource.from_open_table

    def keep(*args, **kwargs):
        first.append(load(*args, **kwargs))
        return first[-1]

    monkeypatch.setattr(UvaEngramRowSource, "from_open_table", keep)
    with pytest.raises(ValueError, match="sha256 differs"):
        dm.open_engram(cfg, text, [1, 14])
    assert first[0].plan.closed and not first[0].plan._binding.planes


@pytest.mark.parametrize("case", ["partial", "changed", "nonfinite", "budget", "short"])
def test_verified_engram_load_and_release(gpu, tmp_path, monkeypatch, case):
    path, sha, spec, weight, scales = raw_engram(tmp_path, rows=8, dim=64)
    if case == "nonfinite":
        path.write_bytes(path.read_bytes()[:-1] + bytes([255]))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    table = row_tables.OpenTable(path, spec, sha, tiering.storage_of(path).kind)
    policy = uva.EngramUvaPolicy("pinned_host_uva")
    topology = replace(HOST, host_free_bytes=4095 if case == "budget" else 4096)
    preadv = os.preadv
    flushed = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: flushed.append(tuple(gpu.events)), raising=False)

    def read(fd, buffers, offset):
        if fd != table.fd:
            return preadv(fd, buffers, offset)
        if case == "short":
            return 0
        n = preadv(fd, [buffers[0][:7]], offset)
        if case == "changed" and offset == table.offsets[0]:
            with path.open("ab") as f:
                f.write(b"x")
        return n

    monkeypatch.setattr(os, "preadv", read)

    def load():
        return UvaEngramRowSource.from_open_table(table, 1, device=DEV, topology=topology, policy=policy)

    if case == "partial":
        source = load()
        values, scale = source.plan._binding.planes
        assert torch.equal(host(values[0]), weight) and torch.equal(host(scale[0]), scales)
        del values, scale
        gpu.fail_sync = True
        with pytest.raises(RuntimeError, match="reader fence"):
            source.close()
        assert not flushed and source.plan._binding.planes
        gpu.fail_sync = False
        source.close()
        assert flushed == [tuple(gpu.events)] and flushed[0][-1][:2] == ("close", True)
        assert not source.plan._binding.planes
    else:
        reason = {"changed": "file changed", "nonfinite": "scale that is not finite",
                  "budget": "insufficient_host_memory for pinned allocation", "short": "short Engram plane"}
        with pytest.raises(ValueError, match=reason[case]):
            load()
        assert not gpu.events and flushed == [()]
    assert not table.close.alive


def test_engram_counts_only_invalid_ids_outside_capture(gpu, monkeypatch):
    spec = row_tables.TableSpec("layers.1.engram.embed", 4, 32, "e4m3_ue8m0")
    source = UvaEngramRowSource(spec, 1, Pinned(torch.full((4, 32), 56, dtype=torch.uint8)),
                                Pinned(torch.full((4, 1), 127, dtype=torch.uint8)), device=DEV, topology=HOST)
    out = Accelerator(torch.empty(6, 1, 32, dtype=BF16))
    gpu.capturing = True
    ids = Accelerator(torch.tensor([[-1], [3], [4], [-2], [-1], [0]]))
    for _ in range(2):
        source.finish(source.start(ids), out)
    assert torch.equal(host(out), torch.tensor([0, 1, 0, 0, 0, 1], dtype=BF16)[:, None, None].expand_as(host(out)))
    with pytest.raises(RuntimeError, match="capture"):
        source.read_oob_count(reset=True)
    gpu.capturing = False
    monkeypatch.setattr(Accelerator, "item", lambda t: host(t).item())
    assert source.read_oob_count() == source.read_oob_count(reset=True) == 4
    assert source.read_oob_count() == 0
    source.close()


@pytest.mark.parametrize("as_fp8", [False, True])
def test_e8m0_special_values_and_sentinels(gpu, tmp_path, as_fp8):
    path, sha, spec, *_ = raw_engram(tmp_path, rows=4, dim=64)
    table = row_tables.RowTable(row_tables.OpenTable(path, spec, sha, tiering.storage_of(path).kind), budget_bytes=256)
    w = torch.arange(256).byte().view(4, 64)
    scales = torch.tensor([[0, 127], [255, 128], [129, 0], [126, 1]], dtype=torch.uint8)
    ref = table.decode(torch.cat((w, scales), dim=1))
    table.close()
    ref.view(torch.int16)[ref.isnan()] = 0x7fc0  # The ABI specifies one NaN payload, even for vector casts.
    weight = Pinned(w.view(torch.float8_e4m3fn) if as_fp8 else w)
    with pytest.raises(ValueError, match="scale that is not finite"):
        UvaEngramRowSource(spec, 1, weight, Pinned(scales), device=DEV, topology=HOST)
    assert not gpu.events
    source = uva.NativeUvaTable.from_fp8_e8m0(weight, Pinned(scales), DEV, topology=HOST)
    out = Accelerator(torch.empty((5, 1, 64), dtype=BF16))
    source.gather_into(Accelerator(torch.tensor([[0], [1], [2], [3], [-1]])), out, oob_policy=1)
    got = host(out).view(torch.int16).squeeze(1)
    assert torch.equal(got[:4], ref.view(torch.int16))
    assert (got[0, :32] == 0).all() and (got[1, :32] == 0x7fc0).all() and (got[-1] == 0).all()
    source.close()


def placement(topo):
    items = tuple(tp.TableInventoryItem(kind, kind, 4, 32, 128, 1, explicit_tier="pinned_host")
                  for kind in ("embed_tokens", "ngram_embedding", "engram"))
    return tp.plan_table_placement(topo, items, tp.PlacementConstraints(0, 0, 0, 0))


def test_activation_matrix(gpu, monkeypatch):
    topo = uva.detect_uva_hardware_topology(device=DEV, host_probe=lambda **kw: HOST)
    assert topo.uva_supported
    plan = placement(topo)

    def routes(**changes):
        return uva.resolve_tier_plan_activations(plan, topo, device=DEV, **changes)

    for uma in (True, None):
        shared = replace(topo, is_uma=uma)
        with pytest.raises(tp.PlacementError, match="UMA_PINNED_HOST_PROHIBITED"):
            placement(shared)
        with pytest.raises(RuntimeError, match="uma_prohibited"):
            uva.resolve_tier_plan_activations(plan, shared, device=DEV, backend="triton", triton_uva_available=True)
    active = routes()
    assert [a.runtime_backend for a in active.values()] == ["native_uva", "native_uva", "staged"]
    assert active["engram"].reason == "engram_uva_disabled_by_default_p2_1"
    enabled = uva.EngramUvaPolicy("pinned_host_uva", 128, 1)
    assert routes(engram_policy=enabled)["engram"].runtime_backend == "native_uva"
    for policy, reason in ((replace(enabled, max_table_bytes=127), "engram_uva_max_bytes_exceeded"),
                           (replace(enabled, min_host_free_bytes=topo.host_free_bytes), "insufficient_host_memory")):
        assert routes(engram_policy=policy)["engram"].reason == reason
        with pytest.raises(RuntimeError, match=reason):
            routes(backend="native", engram_policy=policy)
    assert routes(backend="staged")["embed_tokens"].reason == "backend_forced_staged"
    assert routes(backend="triton", triton_uva_available=True)["embed_tokens"].runtime_backend == "triton_uva"
    with pytest.raises(RuntimeError, match="triton_unavailable"):
        routes(backend="triton", triton_uva_available=False)
    gpu.caps["is_uma"] = True
    assert routes(triton_uva_available=True)["embed_tokens"].runtime_backend == "staged"
    assert uva.detect_uva_hardware_topology(device=DEV, host_probe=lambda **kw: HOST).is_uma
    monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    assert routes(triton_uva_available=True)["ngram_embedding"].runtime_backend == "triton_uva"
    assert routes(triton_uva_available=False)["embed_tokens"].reason == "ext_unavailable"
    with pytest.raises(RuntimeError, match="ext_unavailable"):
        routes(backend="native")
    assert not uva.detect_uva_hardware_topology(device=DEV, host_probe=lambda **kw: HOST,
                                                triton_uva_available=False).uva_supported


@pytest.mark.parametrize("backend, installed", [("auto", False), ("triton", True), ("triton", False)])
def test_detect_plan_activate_triton(gpu, monkeypatch, backend, installed):
    from vllm_pqx import qwen4_model as qm

    if not installed:
        monkeypatch.setitem(sys.modules, "pqx_ext.uva_gather", None)
    options = dict(device=DEV, backend=backend, triton_uva_available=True)
    topo = uva.detect_uva_hardware_topology(host_probe=lambda **kw: HOST, **options)
    assert topo.uva_supported and topo.is_uma is False
    plan = placement(topo)
    routes = uva.resolve_tier_plan_activations(plan, topo, **options)
    assert [a.runtime_backend for a in routes.values()] == ["triton_uva", "triton_uva", "staged"]
    assert qm._planned_modes(plan, None, None, None) == ("host_ram", "streaming", "pinned_ram")
    with pytest.raises(ValueError, match="requires device or pinned_host UVA"):
        qm._planned_modes(placement(replace(topo, uva_supported=False)), None, None, None)
    for flag in (True, None):
        gpu.caps["is_uma"] = flag
        denied = uva.detect_uva_hardware_topology(host_probe=lambda **kw: HOST, ext=gpu, **options)
        assert denied.is_uma is flag and not denied.uva_supported
        with pytest.raises(tp.PlacementError, match="UMA_PINNED_HOST_PROHIBITED"):
            placement(denied)
        if backend == "triton":
            with pytest.raises(RuntimeError, match="uma_prohibited"):
                uva.resolve_tier_plan_activations(plan, topo, ext=gpu, **options)
    gpu.caps.update(is_uma=False, can_map_host_memory=0)
    assert not uva.detect_uva_hardware_topology(host_probe=lambda **kw: HOST, ext=gpu, **options).uva_supported


def test_qwen4_model_honors_plan_and_closes_both_bindings(gpu, monkeypatch, tmp_path):
    from vllm_pqx import qwen4_model as qm

    path = tmp_path / "table.safetensors"
    write_ple_sidecar(path)
    layout = ple.read_and_validate_ple_companions(path, SMALL_TEXT_CONFIG)
    topo = tp.HardwareTopology.from_host_topology(HOST)
    items = (tp.TableInventoryItem("embed_tokens", "embed_tokens", 8, 16, 128, 1, explicit_tier="pinned_host"),
             tp.TableInventoryItem(ple.PLE_SIDECAR_OWNER, "ngram_embedding", layout.spec.rows, layout.row_bytes,
                                   layout.spec.rows * layout.row_bytes, 4, explicit_tier="pinned_host"))
    plan = tp.plan_table_placement(topo, items, tp.PlacementConstraints(0, 0, 0, 0, cudagraph_mode="full"))

    class Base(torch.nn.Module):
        def load_weights(self, weights):
            assert not list(weights)
            self.embed_tokens.weight.copy_(torch.arange(64).view(8, 8))
            return set()

    class Model(qm._PqxQwen4Model, Base):
        def __init__(self):
            Base.__init__(self)
            self.embed_tokens = torch.nn.Module()
            self.embed_tokens.weight = Pinned(torch.zeros(8, 8, dtype=BF16))
            self.ple = torch.nn.Module()
            table = self.ple.ngram_embedding = ple.PqxPleRingEmbedding(layout)
            table.packed, table.head_bias = Accelerator(table.packed), Accelerator(table.head_bias)
            self._pqx_ple_topology, self._pqx_placement_plan, self._pqx_ple_kv_bytes = HOST, plan, 0
            leaves = {qm.EMBED: NS(name="embed_tokens", is_ring_embedding=False),
                      ple.PLE_SIDECAR_OWNER: NS(name="ple.ngram_embedding")}
            cfg = NS(_raw_leaves=leaves, release=None, verify_complete_consumption=lambda *a, **kw: None,
                     mark_sidecar_bound=lambda *a: None)
            self._pqx_source = (cfg, path, None, False, True, "resident", "resident", None, "device", None, 0)

    m = Model()
    monkeypatch.setattr(ops, "register_custom_ops", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: None, raising=False)
    monkeypatch.setattr(m.ple.ngram_embedding, "_bind_companions", lambda parent, dev: None)
    bind = ops.ensure_host_ram_uva_view

    def check_topology(owner, *args, **kwargs):
        if owner is m.embed_tokens and kwargs.get("freeze"):
            assert kwargs.get("topology") is HOST
        return bind(owner, *args, **kwargs)

    monkeypatch.setattr(ops, "ensure_host_ram_uva_view", check_topology)
    m.load_weights([])
    assert m._pqx_embed_decision.mode == "host_ram" and m.ple.ngram_embedding.uva_backend == "native"
    assert all(a.runtime_backend == "native_uva" for a in m._pqx_activations.values())
    assert torch.equal(host(m.embed_tokens(Accelerator(torch.tensor([7])))), torch.arange(56, 64).view(1, 8))
    entries = [t._pqx_uva_weight_cache for t in (m.embed_tokens, m.ple.ngram_embedding)]
    m.close()
    assert all(e.native_plan.closed and e.binding_id not in ops._UVA_BINDING_REGISTRY for e in entries)


def test_resident_staged_and_external_routes_need_no_mapper(gpu, tmp_path):
    h = tp.HardwareTopology(False, 4096, host_free_bytes=4096, uva_supported=False,
                            nvme_mounts=(tp.NvmeMount("disk", tmp_path, 4096),))
    items = tuple(tp.TableInventoryItem(tier, "other", 4, 8, 32, 1, explicit_tier=tier)
                  for tier in ("device", "pinned_host", "nvme"))
    plan = tp.plan_table_placement(h, items, tp.PlacementConstraints(0, 0, 0, 0,
                                   pinned_power_of_two=False, discrete_staging_bytes_per_table=128))
    actual = uva.resolve_tier_plan_activations(plan, h, device="cpu", backend="native")
    assert [(r.runtime_backend, r.reason) for r in actual.values()] == [
        ("resident_device", "resident_device"), ("staged", "staged_host"), ("staged", "staged_nvme")]


def test_full_graph_requires_device_reads(runtime, monkeypatch):
    from test_dsv41_model import engine

    cfg = engine(eager=False, graphs="FULL")
    with pytest.raises(ValueError, match="full CUDA graph"):
        dm.check_engine(cfg, HOST)
    monkeypatch.setenv(uva.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    dm.check_engine(cfg, HOST)
    for uma in (True, None):
        with pytest.raises(ValueError, match="uma_prohibited"):
            dm.check_engine(cfg, replace(HOST, is_uma=uma))
    for tier in ("nvme", "rdma"):
        monkeypatch.setenv(tiering.EMBED_MODE_ENV, tier)
        with pytest.raises(ValueError, match="full CUDA graph"):
            dm.check_engine(cfg, HOST)


@pytest.mark.parametrize("mixed", [False, True])
def test_native_engram_capture_keeps_live_tp_hashes(gpu, runtime, mixed):
    from vllm_pqx import dsv41

    runtime.module("vllm.distributed", get_tensor_model_parallel_rank=lambda: 1,
                   get_tensor_model_parallel_world_size=lambda: 2)
    runtime.module("vllm.compilation.breakable_cudagraph",
                   BreakableCUDAGraphCapture=NS(is_active=lambda: True),
                   eager_break_during_capture=lambda fn: fn if mixed else pytest.fail("native read requested a graph break"))

    class Base(torch.nn.Module):
        def __init__(self, prefix):
            super().__init__()
            layout = NS(num_embeddings=[4], head_dim=32, max_ngram_size=3, n_heads=2)
            self.embed_tokens = self._create_embedding(layout, 0)
            self.staged_rows = Accelerator(torch.zeros(2, 2, 32, dtype=BF16))

    spec = row_tables.TableSpec("layers.1.engram.embed", 4, 32, "e4m3_ue8m0", heads=4)
    w = Pinned(torch.arange(1, 5).float().view(4, 1).expand(4, 32).to(torch.float8_e4m3fn).contiguous())
    scale = Pinned(torch.full((4, 1), 127, dtype=torch.uint8))
    source = UvaEngramRowSource(spec, 1, w, scale, device=DEV, topology=HOST)
    steps = dsv41.Steps()
    sources = {source.owner: source}
    if mixed:
        sources["layers.2.engram.embed_tokens"] = NS(supports_cuda_graph=False)
    layer = dsv41.tiered_engram(Base, sources, steps)(prefix="layers.1.engram")
    gpu.capturing = True
    steps.begin()
    layer.prepare_embeddings(Accelerator(torch.tensor([[1, 2, 0, 3], [0, 0, 2, -1]])))
    out = layer._ready_rows(2)
    expected = [[0, 0], [0, 0]] if mixed else [[1, 4], [3, 0]]
    assert torch.equal(host(out), torch.tensor(expected, dtype=BF16)[..., None].expand_as(host(out)))
    gpu.capturing = False
    source.close()


def test_generic_host_method_binds_loaded_bytes_and_closes(gpu, runtime, monkeypatch):
    from vllm_pqx.config import _HostRamEmbeddingMethod

    layer = torch.nn.Module()
    layer._pqx_host_ram_exec_device = DEV
    layer.weight = Pinned(torch.arange(16).view(4, 4).half())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    method = _HostRamEmbeddingMethod()
    method.process_weights_after_loading(layer)
    entry = layer._pqx_uva_weight_cache
    assert entry.frozen and entry.backend == "native"
    ids = Accelerator(torch.tensor([3, 0]))
    assert torch.equal(host(method.embedding(layer, ids)), torch.tensor([[12, 13, 14, 15], [0, 1, 2, 3]]).half())
    method.close(layer)
    assert entry.native_plan.closed and layer._pqx_uva_weight_cache is None
