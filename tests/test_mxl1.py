"""MXL1 admission, rank slicing, native MMA calls and live storage."""

import contextlib
import gc
import itertools
import json
import runpy
import struct
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from jsonschema import Draft202012Validator

import _mxl1
import _native
from _checkpoint import MODEL, QCFG, configured, write
from _urtq1 import QUARTER, V11, payload, tensors
from test_dsv41 import FFN, PARTIAL, REFERENCE, ROLES, WO_A, grouped_layer
from test_dsv41_native import BF, SHARED, TAGS, abi2, dense, linear, native, packed, reference_boundary_v2, urtq_native
from test_linear_and_ops import called, compile_apply, vllm_ops
from test_universal_mixed_native import _make_fp8_channel, _make_fp8_rotated
from vllm_pqx import mxl1, ops, spec, tp_spans
from vllm_pqx.ledger import reconcile
from vllm_pqx.mxl1 import plane_bytes
from vllm_pqx.runtime_contract import (DSV41_NATIVE_CONTRACT, MXL1_RUNTIME_CONTRACT, URTQ1_CUDA_TARGETS, URTQ1_ROCM_TARGETS,
                                       dsv41_moe_table_bytes, mxl1_leaf_bytes, mxl1_moe_table_bytes, stacked_launch_structure)
from vllm_pqx.spec_ext import MX_TOKEN, MXFP4, MXFP8, MXL1, MXL1_TOKEN

NAME = "layers.0.attn.wq_a"
SCHEMA = Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/pqx_config.schema.json").read_text()))
MIXED = MXL1, "urtq1", MXFP4  # the codec of each global expert ID
LAYERS = (MXL1,), (MXL1, MXL1), (MXL1, "urtq1"), MIXED, (*MIXED, MXL1)


def wire(planes):
    tags = TAGS | {torch.int16: "I16"}
    return {key: (tags[t.dtype], list(t.shape), t.view(torch.uint8).numpy().tobytes()) for key, t in planes.items()}


def artifact(root, planes, formats, *, token=REFERENCE, urtq=None, extra=(), edit=None):
    data = wire(planes)
    tokens = [token, MXL1_TOKEN, *extra]
    if MXFP4 in formats.values() or MXFP8 in formats.values():
        tokens.append(MX_TOKEN)

    def metadata(storage):
        for name, fmt in formats.items():
            if isinstance(fmt, str):
                storage[name].update(quant_format=fmt)
            else:
                storage[name].update(quant_format=MXL1, bits_per_weight=fmt)
        if edit:
            edit(storage)

    write(root, data | (urtq or {}), tokens=tokens, edit=metadata, changes=V11 if QUARTER in tokens else {})
    return planes | tensors(urtq or {})


@pytest.fixture
def cpu(native, monkeypatch):
    monkeypatch.setattr(ops, "require_mxl1", lambda device: _mxl1.Plan)
    monkeypatch.setattr(ops, "require_mxl1_moe", lambda device: _mxl1.MoePlan)
    return native


def config(runtime, root):
    cfg = configured(runtime, root)
    cfg.joins_moe_fp32 = True
    return cfg


@pytest.mark.parametrize("q", [10, 12, 13, 14, 15])
def test_dense_rates_and_private_plane(cpu, tmp_path, q):
    planes, ref = _mxl1.source(NAME, 32, 32, q)
    artifact(tmp_path, planes, {NAME: 3 if q == 12 else q/4})
    SCHEMA.validate(json.loads((tmp_path/QCFG).read_text()))
    cfg = config(cpu, tmp_path)
    layer = cpu.linear.ColumnParallelLinear()
    with torch.inference_mode():
        method = linear(cfg, layer, NAME, planes, 32, 32)
        x = torch.eye(32, dtype=BF)
        assert ops.urtq1_dispatch_counts(layer) == {}
        assert torch.equal(method.apply(layer, x), ref.to(BF))
    h, = layer._pqx_mxl1_plans
    assert {t.data_ptr() for t in ops.resident_tensors(layer)} == {h.plan.tr.data_ptr(), h.plan.plane.data_ptr()}
    assert ops.resident_bytes_by_device(layer) == {"cpu": 32*q + 124}
    assert ops.urtq1_route_census(layer) == ops.urtq1_dispatch_counts(layer) == {MXL1: dict(native=1, fallback=0, plain=0)}
    cfg.verify_complete_consumption(require_writes=True)


def test_each_dense_copy_runs_its_own_plan(cpu, tmp_path):
    """Equal content gives equal plan IDs. An eager call, also during graph capture, must use the plan of its own layer."""
    planes, _ = _mxl1.source(NAME, 32, 32, 12)
    artifact(tmp_path, planes, {NAME: 3})
    layers = [cpu.linear.ColumnParallelLinear() for _ in range(2)]
    methods = [linear(config(cpu, tmp_path), layer, NAME, planes, 32, 32) for layer in layers]
    handles = [layer._pqx_mxl1_plans[0] for layer in layers]
    assert handles[0].plan_id == handles[1].plan_id
    for i, (method, layer) in enumerate(zip(methods, layers)):
        method.apply(layer, torch.ones(3, 32, dtype=BF))
        assert [h.plan.calls for h in handles] == [[3], [3]*i]


@pytest.mark.parametrize("bad", [2, 2.75, 3.125, 4, True, "3", None])
def test_invalid_rate_before_shard(tmp_path, bad):
    data, _ = _mxl1.source(NAME, 32, 32, 12)
    artifact(tmp_path, data, {NAME: 3}, edit=lambda m: m[NAME].update(bits_per_weight=bad))
    assert not SCHEMA.is_valid(json.loads((tmp_path/QCFG).read_text()))
    (tmp_path/MODEL).unlink()
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("drop", ["mxl1_trellis", "mxl1_plane", "rotation", "wrong_words", "extra", "shape", "no_token"])
def test_physical_planes_and_descriptors(tmp_path, drop):
    data, _ = _mxl1.source(NAME, 32, 32, 13)
    if drop in mxl1.KINDS:
        del data[NAME+"."+drop]
    if drop == "extra":
        data[NAME+".su"] = torch.ones(32, dtype=BF)
    fields = {"rotation": {"rotation": {"kind": "hadamard"}}, "shape": {"logical_shape": [32, 64]}}
    artifact(tmp_path, data, {NAME: 3 if drop == "wrong_words" else 3.25},
             edit=lambda storage: storage[NAME].update(fields.get(drop, {})))
    if drop == "no_token":
        for file in ("config.json", QCFG):
            path = tmp_path/file
            obj = json.loads(path.read_text())
            obj.get("quantization_config", obj)["must_understand"].remove(MXL1_TOKEN)
            path.write_text(json.dumps(obj))
    if drop not in ("wrong_words", "shape"):
        assert not SCHEMA.is_valid(json.loads((tmp_path/QCFG).read_text()))
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("offset,fmt,value", [
    (0, "B", 0), (4, "B", 113), (5, "B", 0), (6, "B", 129), (8, "I", 16), (12, "I", 0),
    (16, "f", float("nan")), (16, "f", float("inf")), (16, "f", 0.), (16, "f", 1.),
    (20, "f", -0.), (36, "I", 1), (40, "I", 5), (44, "H", 1), (48, "H", 1), (108, "B", 114)
])
def test_preflight_tamper_before_model(tmp_path, offset, fmt, value):
    data, _ = _mxl1.source(NAME, 32, 32, 13)
    raw = data[NAME+".mxl1_plane"].numpy()
    struct.pack_into("<"+fmt, raw, offset, value)
    artifact(tmp_path, data, {NAME: 3.25})
    with pytest.raises(ValueError, match="MXL1"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_noncanonical_exception_and_equal_selectors():
    raw = _mxl1.pack(np.full((16, 1), 127, "u1"), {127: 4}).numpy().tobytes()
    mxl1.inspect_plane(raw)
    for bad in (raw[:-2], raw+b"\0\0", raw[:28]+b"\x01"+raw[29:],
                raw[:24]+b"\x01"+raw[25:]+bytes([127])*16):
        with pytest.raises(ValueError):
            mxl1.inspect_plane(bad)


def test_token_profile_and_defaults(tmp_path):
    data, _ = _mxl1.source(NAME, 32, 32, 15)
    other = "layers.0.attn.wkv"
    artifact(tmp_path, data, {NAME: 3.75}, urtq=payload(other, 32, 32, 1.75), extra=[QUARTER])
    path = tmp_path/QCFG
    q = json.loads(path.read_text())
    for compact in (False, True):
        if compact:
            desc = q.pop("tensor_storage")
            q.update(leaf_defaults=dict(quant_format=MXL1, bits_per_weight=3.75), leaf_overrides={other: desc[other]})
            path.write_text(json.dumps(q))
        SCHEMA.validate(q)
        spec.load_and_validate_checkpoint(tmp_path)
    q["leaf_overrides"][NAME] = {"quant_format": MXL1}
    SCHEMA.validate(q)
    path.write_text(json.dumps(q))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].bits_per_weight == 3.75
    path.write_text(path.read_text().replace("3.75", "3.75000000000000001"))
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.load_and_validate_checkpoint(tmp_path)


WAVE_B = {  # The tokens, planes and descriptor that put an artifact with a URTQ1 leaf in the DSV4.1 scope.
    MXL1: ([REFERENCE, MXL1_TOKEN], lambda: wire(_mxl1.source(NAME, 32, 32, 12)[0]), dict(quant_format=MXL1, bits_per_weight=3)),
    MXFP8: ([PARTIAL, MX_TOKEN], lambda: wire(dense(NAME, torch.eye(32))), dict(quant_format=MXFP8)),
    "urtq1": ([PARTIAL], dict, {}),
    "legacy": ([], dict, {}),
}


def admission(root, refused, match):
    """The schema and the loader must agree. Return the checkpoint if both accept it."""
    assert SCHEMA.is_valid(json.loads((root/QCFG).read_text())) != refused
    if not refused:
        return spec.load_and_validate_checkpoint(root)
    with pytest.raises(ValueError, match=match):
        spec.load_and_validate_checkpoint(root)


@pytest.mark.parametrize("sides", ["none", "in_only", "out_only", "in_out"])
@pytest.mark.parametrize("scope", WAVE_B)
def test_dsv41_refuses_a_rotated_fp8_peer(tmp_path, scope, sides):
    peer, (tokens, planes, desc) = "layers.0.attn.wq_b", WAVE_B[scope]
    data, meta, _ = _make_fp8_channel(peer, 128, 128) if sides == "none" else _make_fp8_rotated(peer, 128, 128, sides=sides)
    write(tmp_path, data | payload("layers.0.attn.wkv", 32, 32, 2) | planes(), tokens=[*tokens, "native_fp8_fp4"],
          edit=lambda storage: [storage[k].update(v) for k, v in ((peer, meta), (NAME, desc)) if v])
    ck = admission(tmp_path, scope != "legacy" and sides != "none", r"no Hadamard transform.*attn\.wq_b")
    assert ck is None or ck.leaves[peer].plan.is_rotated == (sides != "none")


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("case", ["inherited", "ring"])
def test_dsv41_refuses_an_implicit_hadamard(tmp_path, case, boundary):
    """The rotation can come from the defaults. The ring code of a token embedding has no rotation field."""
    name, changes = "layers.0.attn.wq_b" if case == "inherited" else "embed", {}
    if case == "inherited":
        data, meta, _ = _make_fp8_rotated(name, 128, 128, sides="in_only")
        changes["rotation_defaults"] = {"native": meta.pop("rotation")}
    else:
        data, meta = {"embed.trellis": ("I16", [8, 33], bytes(528)), "embed.signs": ("F16", [1, 256], bytes(512))}, {}
    write(tmp_path, data | payload("layers.0.attn.wkv", 32, 32, 2), changes=changes, edit=lambda storage: storage[name].update(meta),
          tokens=["native_fp8_fp4"]*(case == "inherited") + [REFERENCE]*boundary)
    ck = admission(tmp_path, boundary, "no Hadamard transform.*" + name)
    assert ck is None or ck.leaves[name].is_ring_embedding or ck.leaves[name].plan.is_rotated


@pytest.mark.parametrize("scope,match", [(MXL1, "requires an MXL1 leaf"), (MXFP8, "requires a native MX leaf")])
def test_capability_token_needs_its_leaf(tmp_path, scope, match):
    (tokens, planes, desc), peer = WAVE_B[scope], payload("layers.0.attn.wkv", 32, 32, 2)
    write(tmp_path, peer | planes(), tokens=tokens, edit=lambda storage: storage[NAME].update(desc))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].quant_format == scope
    write(tmp_path, peer, tokens=tokens)
    with pytest.raises(ValueError, match=match):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.fixture
def extension(monkeypatch):
    """A pqx_ext with both plans behind the real device, ABI and target checks."""
    ext = _native.extension()
    ext.urtq1_target, ext.Mxfp4LatticePlan, ext.Mxfp4MoePlan = lambda index: "sm_121a", _mxl1.Plan, _mxl1.MoePlan
    monkeypatch.setitem(sys.modules, "pqx_ext", ext)
    return ext


@pytest.mark.parametrize("hip,target,ok", [
    *((None, t, True) for t in sorted(URTQ1_CUDA_TARGETS)), *(("7.2.4", t, True) for t in sorted(URTQ1_ROCM_TARGETS)),
    *((None, t, False) for t in ("", "sm_75", "sm_121", "gfx1201")), *(("7.2.4", t, False) for t in ("", "gfx1030", "gfx90a", "sm_121a"))])
def test_each_native_target_of_the_active_backend(extension, monkeypatch, hip, target, ok):
    monkeypatch.setattr(torch.version, "hip", hip)
    extension.urtq1_target = {2: target}.get
    for check, plan in ((ops.require_mxl1, _mxl1.Plan), (ops.require_mxl1_moe, _mxl1.MoePlan)):
        if ok:
            assert check(torch.device("cuda", 2)) is plan
        else:
            with pytest.raises(ValueError, match="target for cuda:2"):
                check(torch.device("cuda", 2))
        with pytest.raises(ValueError, match="cannot serve on cpu"):
            check(torch.device("cpu"))


METHODS = {"Mxfp4LatticePlan": ("run_into", "decode_into", "resident_tensors"),
           "Mxfp4MoePlan": ("run_into", "workspace_bytes", "resident_tensors")}


@pytest.mark.parametrize("name,missing", [(name, m) for name, methods in METHODS.items() for m in (None, *methods)])
def test_a_missing_plan_or_method_is_refused(extension, name, missing):
    """An older extension has no routed plan. It can still serve dense projections."""
    old = type(name, (), {m: lambda self: None for m in METHODS[name] if m != missing})
    setattr(extension, name, None if missing is None else old)
    device = torch.device("cuda", 0)
    with pytest.raises(ValueError, match=f"requires pqx_ext.{name}"):
        ops.require_mxl1_moe(device)
    if name == "Mxfp4MoePlan":
        assert ops.require_mxl1(device) is _mxl1.Plan
    else:
        with pytest.raises(ValueError, match=f"requires pqx_ext.{name}"):
            ops.require_mxl1(device)


@pytest.mark.parametrize("plan", ["Mxfp4LatticePlan", "Mxfp4MoePlan"])
def test_plans_are_checked_before_weights(native, monkeypatch, tmp_path, plan):
    ext = _native.extension()
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: ext)
    if plan == "Mxfp4MoePlan":
        ext.Mxfp4LatticePlan = _mxl1.Plan
        layer = native.experts(num_experts=1, topk=1)
        monkeypatch.setattr(native, "experts", lambda **kwargs: layer)
        create = lambda: routed(native, tmp_path, 1, 0, (MXL1,))
    else:
        planes, _ = _mxl1.source(NAME, 32, 32, 13)
        artifact(tmp_path, planes, {NAME: 3.25})
        layer = native.linear.ColumnParallelLinear()
        create = lambda: config(native, tmp_path).get_quant_method(layer, NAME).create_weights(layer, 32, [32], 32, 32, BF)
    with pytest.raises(ValueError, match=f"requires pqx_ext.{plan}"):
        create()
    assert not list(layer.parameters())


def test_missing_or_changed_at_load(cpu, tmp_path):
    data, _ = _mxl1.source(NAME, 32, 32, 12)
    artifact(tmp_path, data, {NAME: 3})
    layer = cpu.linear.ColumnParallelLinear()
    method = config(cpu, tmp_path).get_quant_method(layer, NAME)
    method.create_weights(layer, 32, [32], 32, 32, BF)
    with pytest.raises(ValueError, match="missing shards"):
        method.process_weights_after_loading(layer)
    t = data[NAME+".mxl1_plane"]
    t[8] += 1
    with pytest.raises(ValueError, match="changed"):
        layer.mxl1_plane.weight_loader(layer.mxl1_plane, t)
    assert not layer._pqx_ready


@pytest.mark.parametrize("row", [False, True])
def test_tp2_slices_ledger_and_fake_stride(cpu, tmp_path, row):
    name = SHARED if row else NAME
    data, ref = _mxl1.source(name, 64, 64, 14)
    artifact(tmp_path, data, {name: 3.5}, token=PARTIAL)
    ranks = []
    for rank in (0, 1):
        cfg = config(cpu, tmp_path)
        layer = (cpu.linear.RowParallelLinear if row else cpu.linear.ColumnParallelLinear)()
        method = linear(cfg, layer, name, data, 64, 64, size=2, rank=rank, row=row)
        w = ref.chunk(2, int(not row))[rank]
        x = torch.eye(len(w), dtype=BF)
        got = method.apply(layer, x)
        assert torch.equal(got, w) and got.dtype == (torch.float32 if row else BF)
        h, = layer._pqx_mxl1_plans
        assert got.stride() == ops._mxl1_linear_fake(x, h.plan_id, w.size(1), row).stride() == (w.size(1), 1)
        header, length = tp_spans.read_safetensors_header(tmp_path/MODEL)
        spans = tp_spans.plan_leaf_spans(cfg.checkpoint.leaves[name], header, length, axis="row" if row else "col", tp_rank=rank, tp_size=2)
        raw = tp_spans.assemble_span_bytes(tmp_path/MODEL, spans)
        assert raw[name+".mxl1_trellis"] == h.plan.tr.numpy().tobytes()
        assert raw[name+".mxl1_plane"] == data[name+".mxl1_plane"].numpy().tobytes()
        ranks.append(((0, rank, 0), cfg.rank_ledger()))
        entry = ranks[-1][1][name+".mxl1_plane"]
        assert entry[:3] == ("held", h.plan.plane.numel(), data[name+".mxl1_plane"].numel())
        assert entry[3:5] == tuple(w.shape) and entry[7:10] == (14, 64, 64)
        assert sum(t.untyped_storage().nbytes() for t in ops.resident_tensors(layer)) == 2*sum(v[1] for v in ranks[-1][1].values())
    assert reconcile(ranks) == {place: sum(v[1] for v in ledger.values()) for place, ledger in ranks}
    ranks[0][1][name+".mxl1_plane"] = ("held", 0, data[name+".mxl1_plane"].numel())
    with pytest.raises(ValueError, match="MXL1 split"):
        reconcile(ranks)


def test_split_ledger_rejects_impossible_counts(cpu, tmp_path):
    key = NAME + ".mxl1_plane"
    data = {key: _mxl1.pack(np.full((32, 1), 127, "u1"), {127: 4}),
            NAME+".mxl1_trellis": torch.zeros(2, 2, 40, dtype=torch.int16)}
    artifact(tmp_path, data, {NAME: 2.5}, token=PARTIAL)
    ranks = []
    for rank in (0, 1):
        cfg = config(cpu, tmp_path)
        linear(cfg, cpu.linear.ColumnParallelLinear(), NAME, data, 32, 32, size=2, rank=rank)
        ledger = json.loads(json.dumps(cfg.rank_ledger()))
        assert ledger[key] == ["held", 46, 46, 32, 16, 1, 0, 10, 32, 32, 1, 0]
        ranks.append(((0, rank, 0), ledger))
    assert reconcile(ranks) == {(0, 0, 0): 126, (0, 1, 0): 126}
    both = lambda **edit: (edit, edit)
    for edits in (({"w": 48}, {}), ({"w": 1_000_000}, {}), ({"w": 46.}, {}),       # The local count alone.
                  ({"w": 48, "span": 2}, {}), ({}, {"w": 48, "span": 2}),          # A slice of one exponent has no span of 2.
                  both(stored=1_000_000), both(stored=48), both(stored=46.),       # No such source has this length.
                  ({"q": 12}, {}), both(q=12), both(q=11), both(q=10.),            # The rate.
                  ({"L": 2}, {}), both(L=2), both(R=1), both(stored=48, L=2, q=12),
                  ({"K": 64}, {}), both(K=64), both(N=64), ({"n": 32}, {}), ({"k": 64, "n": 32}, {}), ({"k": 0}, {})):
        changed = json.loads(json.dumps(ranks))
        for (_, ledger), edit in zip(changed, edits):
            for field, value in edit.items():
                ledger[key]["how w stored k n span x q K N L R".split().index(field)] = value
        with pytest.raises(ValueError, match="MXL1"):
            reconcile([(tuple(place), ledger) for place, ledger in changed])
    with pytest.raises(ValueError, match="MXL1 split"):  # An entry without the source inventory.
        reconcile([(place, ledger | {key: ledger[key][:8]}) for place, ledger in ranks])


def test_split_ledger_uses_each_ranks_exceptions(cpu, tmp_path):
    ranks = [((0, rank, 0), routed(cpu, tmp_path, 2, rank, (MXL1,))[3].rank_ledger()) for rank in (0, 1)]
    key = FFN + ".0.w1.mxl1_plane"
    left, right = (ledger[key] for _, ledger in ranks)
    assert left[3:] == (32, 32, 4, 1, 10, 32, 64, 5, 2) and right[3:] == (32, 32, 2, 0, 10, 32, 64, 5, 2)
    assert reconcile(ranks) == {(0, 0, 0): 608 + 3*60, (0, 1, 0): 608 + 48 + 48 + 58}
    # A source with span 9 and one exception has the same length as this source. Only its inventory refuses a slice of span 9.
    assert plane_bytes(32, 64, 9, 1) == plane_bytes(32, 64, 5, 2) == 2*left[2]
    for bad in (right[1], *left[2:]), (plane_bytes(32, 32, 9, 0)//2, left[2], 32, 32, 9, 0, *left[7:]):
        ranks[0][1][key] = (left[0], *bad)
        with pytest.raises(ValueError, match="MXL1 split"):
            reconcile(ranks)


@pytest.mark.parametrize("slices,q,ok", [(((8, 0), (8, 0)), 10, True), (((1, 0), (8, 0)), 10, True), (((1, 0), (1, 0)), 10, True),
                                         (((3, 0), (8, 0)), 10, False), (((8, 0), (2, 0)), 10, False), (((8, 1), (8, 0)), 10, False),
                                         (((8, 0), (8, 0)), 11, False)])
def test_split_of_two_exponents(slices, q, ok):
    """A source without exceptions has two exponents at most. A slice has one of them, or both with the full span. No kernel has q=11."""
    stored, words = plane_bytes(64, 32, 8, 0)//2, [plane_bytes(32, 32, *s)//2 for s in slices]
    ranks = [((0, r, 0), {"w2.mxl1_trellis": ("held", 16*q, 32*q),
                          "w2.mxl1_plane": ("held", w, stored, 32, 32, *s, q, 64, 32, 8, 0)}) for r, (s, w) in enumerate(zip(slices, words))]
    if ok:
        assert reconcile(ranks) == {(0, r, 0): 16*q + w for r, w in enumerate(words)}
    else:
        with pytest.raises(ValueError, match="MXL1 split"):
            reconcile(ranks)


def bind(runtime, cfg, stored, prefix, count, *, h=32, tp=1, rank=0, ep=1, topk=None):
    """Load one routed layer. With more than one expert, each local ID differs from the global ID."""
    layer = runtime.experts(num_experts=count, topk=topk or count, expert_map=[count-1, *range(count-1)] if count > 1 else None)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = ROLES
    layer.swiglu_limit = 10.
    layer.moe_config.tp_rank, layer.moe_config.tp_size, layer.moe_config.ep_size = rank, tp, ep
    layer.load_weights = lambda weights: pytest.fail(f"stock route {next(iter(weights))[0]}")
    method = cfg.get_quant_method(layer, prefix)
    method.create_weights(layer, count, h, 32, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(stored.items()))
    list(layer.load_weights((key.removeprefix(prefix+"."), t) for key, t in mapped if key.startswith(prefix+".")))
    method.process_weights_after_loading(layer)
    return layer, method


def routed(runtime, root, tp, rank, codecs=MIXED, *, h=32, ep=1, token=None, extras=(), topk=None):
    planes, formats, urtq, ref = {}, {}, {}, {}
    for e, codec in enumerate(codecs):
        for i, (role, code) in enumerate(zip(ROLES, (0x21, 0xB4, 0x53))):
            k, n = (32*tp, h) if role == "w2" else (h, 32*tp)
            name, q = f"{FFN}.{e}.{role}", (10, 13, 15)[(i + e) % 3]
            if codec == MXL1:
                parts, weight = _mxl1.source(name, k, n, q, seed=1 + i + 3*e)
                planes.update(parts)
                formats[name] = q/4
            elif codec == MXFP4:
                planes.update(packed(name, n, k, code))
                formats[name] = MXFP4
                weight = torch.zeros(k, n)
                weight[0::32], weight[1::32] = {"w1": (.5, 1), "w3": (2, -1.5), "w2": (1.5, 3)}[role]
                weight[:, 1::2] *= .5
                weight[32:, ::2] *= .5
            else:
                raw = payload(name, k, n, 2, seed=1 + i)
                urtq.update(raw)
                weight = _native.matrix(*(tensors(raw)[f"{name}.{s}"] for s in ("ext.trellis", "su", "sv")))
            ref[e, role] = weight.chunk(tp, int(role != "w2"))[rank]
    extra = ["split_gate_up_k", *extras] + (["per_expert_mixed_k"] if len(codecs) > 1 else [])
    stored = artifact(root, planes, formats, token=token or (PARTIAL if tp == 2 else REFERENCE), urtq=urtq, extra=extra)
    cfg = config(runtime, root)
    layer, method = bind(runtime, cfg, stored, FFN, len(codecs), h=h, tp=tp, rank=rank, ep=ep, topk=topk)
    cfg.verify_complete_consumption(require_writes=True)
    return layer, method, ref, cfg


def request(rows, count, h=32):
    """Each row takes every expert in turn. Some rows have an empty slot, a zero weight, an ID past the last expert, or one
    expert two times. A repeated expert has equal weights, because the router sort gives equal IDs no fixed order."""
    x = (torch.arange(h*rows).reshape(h, rows).T % 9 - 4).to(BF)
    ids = (torch.arange(rows)[:, None] + torch.arange(count)) % count
    weights = torch.tensor([.317, .473, .751, .205])[:count].repeat(rows, 1)
    if count > 1:
        ids[1::7, 1], weights[1::7, 1] = ids[1::7, 0], weights[1::7, 0]
    ids[3::7, 0], weights[2::7, -1], ids[5::7, 0] = -1, 0, count
    return x, weights, ids


def reference(x, weights, ids, ref, rounding, codecs=MIXED):
    y = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(len(ref)//3):
        rows, slots = ((ids == expert) & (weights != 0)).nonzero(as_tuple=True)
        if rows.numel():
            gate, up, down = [ref[expert, role] for role in ROLES]
            g = (x[rows].float() @ gate).bfloat16().float().clamp(max=10)
            u = (x[rows].float() @ up).bfloat16().float().clamp(-10, 10)
            act = (torch.nn.functional.silu(g) * u * weights[rows, slots, None]).bfloat16()
            # The CPU URTQ1 stand-in contracts one routed vector at a time. Preserve its FP32 sum order.
            term = torch.stack([row @ down for row in act.float()]) if codecs[expert] == "urtq1" else act.float() @ down
            y.index_put_((rows,), term.bfloat16().float() if rounding else term, accumulate=True)  # A row can have this expert two times.
    return y


@pytest.mark.parametrize("tp,rank,size,metadata", [
    (1, 0, 6928, ((5, 1), (5, 1), (5, 1))),
    (2, 0, 6916, ((4, 1), (4, 1), (4, 1))),
    (2, 1, 6864, ((2, 0), (2, 0), (3, 1))),
])
def test_mixed_moe_tp_oracle(cpu, tmp_path, tp, rank, size, metadata):
    layer, method, ref, _ = routed(cpu, tmp_path, tp, rank)
    x = (torch.arange(32*7).reshape(32, 7).T % 9 - 4).to(BF)
    ids = torch.tensor([[2, 0, 1], [2, -1, 1], [0, 1, -1], [2, 0, -1], [0, -1, -1], [-1]*3, [0, 1, 2]])
    weights = torch.tensor([[.317, .473, .751]]).expand_as(ids)
    codecs = ("urtq1", MXFP4, MXL1)
    assert ops.urtq1_route_census(layer) == {c: dict(native=3, plain=0, fallback=0) for c in codecs}
    assert ops.urtq1_dispatch_counts(layer) == {}
    got = method.apply(layer, x, weights, ids)
    assert torch.equal(got, reference(x, weights, ids, ref, tp == 1))
    assert got.dtype == torch.float32 and got.stride() == (32, 1)
    assert ops.urtq1_dispatch_counts(layer) == {c: dict(native=1, plain=0, fallback=0) for c in codecs}
    # MXFP4 and URTQ1 each take three 768-byte slots. The three maps and the two tables take 412 bytes.
    local = sum(mxl1_leaf_bytes(32, 32, q/4, span=s, exceptions=r, routed=True)
                for q, (s, r) in zip((10, 13, 15), metadata))
    assert 4608 + dsv41_moe_table_bytes(1, 1, 3, mxl1=1) + local == size
    assert ops.resident_bytes_by_device(layer) == {"cpu": size}
    owners = [layer._pqx_moe_slab_0, layer._pqx_moe_mx_offsets, *layer._pqx_mxl1_plans[0].plan.resident_tensors(),
              *layer._pqx_urtq1_plans[0].plan.resident_tensors()]
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in owners}
    assert sum(storages.values()) == size
    assert set(storages) == {t.untyped_storage().data_ptr() for t in ops.resident_tensors(layer)}


@pytest.mark.parametrize("codecs", LAYERS)
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 1)])
@pytest.mark.parametrize("h,slots", [(32, {"urtq1": 2304, MXFP4: 2304}), (64, {"urtq1": 3072, MXFP4: 3840})])
def test_resident_bytes_equal_the_price(cpu, tmp_path, monkeypatch, codecs, tp, rank, h, slots):
    if MXFP4 not in codecs:  # Other CUDA targets and ROCm have no MX kernel. Such a layer must not import one.
        for name in ("triton", "vllm_pqx.mx", "vllm.model_executor.layers.fused_moe.moe_align_block_size"):
            monkeypatch.setitem(sys.modules, name, None)
    layer, method, ref, cfg = routed(cpu, tmp_path, tp, rank, codecs, h=h)
    count, lattice = len(codecs), codecs.count(MXL1)
    group, = layer._pqx_mxl1_plans
    assert (group.plan.H, group.plan.I) == (h, 32)
    *_, g2l, table = group.resident_tensors()
    assert [t.untyped_storage().nbytes() for t in (g2l, table)] == [8*count, 192*lattice]
    assert g2l.tolist() == [group.experts.index(e) if c == MXL1 else -1 for e, c in enumerate(codecs)]
    price = dsv41_moe_table_bytes(codecs.count("urtq1"), codecs.count(MXFP4), count, mxl1=lattice) + sum(slots.get(c, 0) for c in codecs)
    ledger = cfg.rank_ledger()
    for e, role in itertools.product(group.experts, ROLES):
        leaf = cfg.checkpoint.leaves[f"{FFN}.{e}.{role}"]
        k, n, span, rare = ledger[leaf.name+".mxl1_plane"][3:7] or (leaf.plan.k, leaf.plan.n, leaf.plan.span, leaf.plan.exceptions)
        price += mxl1_leaf_bytes(k, n, leaf.bits_per_weight, span=span, exceptions=rare, routed=True)
    assert ops.resident_bytes_by_device(layer) == {"cpu": price}
    x, weights, ids = request(7, count, h)
    assert torch.equal(method.apply(layer, x, weights, ids), reference(x, weights, ids, ref, tp == 1, codecs))
    assert ops.resident_bytes_by_device(layer) == {"cpu": price}


def test_contract_and_table_prices():
    moe = MXL1_RUNTIME_CONTRACT["moe"]
    assert set(MXL1_RUNTIME_CONTRACT["targets"]) == URTQ1_CUDA_TARGETS | URTQ1_ROCM_TARGETS
    assert DSV41_NATIVE_CONTRACT["targets"] == ("sm_121a",)  # MXFP4 and MXFP8 have no other kernel.
    assert (moe["plan"], moe["cuda_graph"]) == ("Mxfp4MoePlan", True)
    for local, total in ((1, 1), (3, 7), (384, 384)):
        size = moe["table_bytes_per_expert"]*local + moe["g2l_bytes_per_global_expert"]*total
        assert mxl1_moe_table_bytes(local, total) == size == 192*local + 8*total
    assert mxl1_moe_table_bytes(0, 384) == 0 and dsv41_moe_table_bytes(0, 0, 384, mxl1=384) == 76800
    assert dsv41_moe_table_bytes(1, 1, 3, mxl1=1) == (148 + 24) + 24 + (192 + 24)
    for bad in ((2, 1), (-1, 3), (1., 3)):
        with pytest.raises(ValueError, match="byte inventory"):
            mxl1_moe_table_bytes(*bad)
    assert _mxl1.contract_digest() == _mxl1.CONTRACT_SHA256


def test_sparse_pass_boundary_and_empty(cpu, tmp_path):
    layer, method, ref, _ = routed(cpu, tmp_path, 1, 0, (MXL1,))
    x = (torch.arange(2051*32).reshape(32, -1).T % 3).to(BF)
    ids, w = torch.zeros(2051, 1, dtype=torch.int32), torch.ones(2051, 1)
    ids[7], w[2049] = -1, 0.
    actual = method.apply(layer, x, w, ids)
    assert torch.equal(actual, reference(x, w, ids, ref, True))
    assert layer._pqx_mxl1_plans[0].plan.calls[-2:] == [2048, 3]
    assert ops.urtq1_dispatch_counts(layer) == {MXL1: dict(native=2, plain=0, fallback=0)}
    empty = method.apply(layer, x[:0], w[:0], ids[:0])
    assert empty.shape == (0, 32) and empty.stride() == (32, 1)
    assert ops.resident_bytes_by_device(layer) == {"cpu": 2108}


@pytest.mark.parametrize("codecs", LAYERS)
@pytest.mark.parametrize("bound,rows", [(7, 7), (7, 8), (2051, 2051), (2051, 2052)])
def test_capture_keeps_the_declared_row_bound(cpu, tmp_path, monkeypatch, codecs, bound, rows):
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1,), bound))
    layer, method, _, cfg = routed(cpu, tmp_path, 1, 0, codecs)
    h, = layer._pqx_mxl1_plans
    batch = request(rows, len(codecs))
    eager, kept = method.apply(layer, *batch), cfg._urtq_pool.workspace_bytes()
    assert eager.any() and kept == h.plan.workspace_bytes(min(bound, 2048))
    h.plan.calls.clear()
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    if rows <= bound:
        assert torch.equal(method.apply(layer, *batch), eager)
        assert h.plan.calls == ([2048, 3] if rows > 2048 else [rows])
    else:
        with pytest.raises(ValueError, match="MXL1 request exceeds the declared capture bounds"):
            method.apply(layer, *batch)
        assert not h.plan.calls
    assert cfg._urtq_pool.workspace_bytes() == kept


def test_one_workspace_serves_every_layer_and_codec(cpu, tmp_path, monkeypatch):
    """The second layer has more routes and raises the bound. A graph leases the exact size of its own call."""
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), 16))
    monkeypatch.setattr(_native.MoePlan, "workspace_bytes", lambda self, rows: 64*rows)
    prefixes, planes, formats, urtq = (FFN, "layers.1.ffn.experts"), {}, {}, {}
    for prefix, role in itertools.product(prefixes, ROLES):
        planes.update(_mxl1.source(f"{prefix}.0.{role}", 32, 32, 12)[0])
        urtq.update(payload(f"{prefix}.1.{role}", 32, 32, 2))
        formats[f"{prefix}.0.{role}"] = 3
    stored = artifact(tmp_path, planes, formats, urtq=urtq, extra=["per_expert_mixed_k"])
    cfg = config(cpu, tmp_path)
    cfg._claim(cfg.checkpoint.leaves)
    layers = [bind(cpu, cfg, stored, prefix, 2, topk=topk)[0] for prefix, topk in zip(prefixes, (1, 2))]
    cfg.verify_complete_consumption(require_writes=True)
    lattice, peers = ([getattr(layer, name)[0] for layer in layers] for name in ("_pqx_mxl1_plans", "_pqx_urtq1_plans"))
    small, large = (h.plan.workspace_bytes(16) for h in lattice)
    x = torch.ones(17, 32, dtype=BF)
    shared, = {h.work(x[:m]).data_ptr() for h in lattice + peers for m in (1, 16)}
    assert small < large == cfg._urtq_pool.workspace_bytes()
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    leases = [h.work(x[:m]) for h in lattice for m in (1, 16)]
    assert [t.numel() for t in leases] == [h.plan.workspace_bytes(m) for h in lattice for m in (1, 16)]
    assert shared not in {t.data_ptr() for t in leases} and large == cfg._urtq_pool.workspace_bytes()
    with pytest.raises(ValueError, match="capture bounds"):
        lattice[0].work(x)


@pytest.fixture
def launched(monkeypatch):
    """The plan object of each native routed call, in order."""
    plans = []
    for cls in (_native.MoePlan, _mxl1.MoePlan):
        def run_into(self, *args, run=cls.run_into):
            plans.append(self)
            return run(self, *args)
        monkeypatch.setattr(cls, "run_into", run_into)
    return plans


def copies(runtime, root, monkeypatch, codecs):
    """Load one checkpoint two times. The copies have equal plan IDs, and capture bounds of 7 and 16 rows."""
    out = []
    for rows in (7, 16):
        monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), rows))
        layer, method, _, _ = routed(runtime, root, 1, 0, codecs)
        out.append((layer, method, [*layer._pqx_urtq1_plans, *layer._pqx_mxl1_plans]))
    (_, _, first), (_, _, second) = out
    assert [h.plan_id for h in first] == [h.plan_id for h in second]
    return out


COPIED = (MXL1,), (MXL1, "urtq1"), (*MIXED, MXL1)


def same(plans, handles):
    return [*map(id, plans)] == [id(h.plan) for h in handles]


@pytest.mark.parametrize("codecs", COPIED)
def test_each_copy_of_a_layer_runs_its_own_plans(cpu, tmp_path, monkeypatch, launched, codecs):
    """A graph keeps the pointers of its plans after the other copy is gone. The older copy must thus never get a newer plan."""
    (old, a, handles), (new, b, others) = copies(cpu, tmp_path, monkeypatch, codecs)
    batch, results = request(7, len(codecs)), []
    for capturing in (False, True):
        monkeypatch.setattr(ops, "_capturing", lambda x: capturing)
        for layer, method, own in ((old, a, handles), (new, b, others)):
            launched.clear()
            results.append(method.apply(layer, *batch))
            assert same(launched, own)
    dead = [weakref.ref(h) for h in others]
    del new, b, others, layer, method, own
    gc.collect()
    assert all(ref() is None for ref in dead)
    launched.clear()
    results.append(a.apply(old, *batch))
    assert same(launched, handles)
    assert results[0].any() and all(torch.equal(got, results[0]) for got in results)
    assert {h.owner for h in handles} == {ops._storage_key(old._pqx_moe_slab_0)}


@pytest.mark.parametrize("codecs", COPIED)
def test_each_copy_of_a_layer_keeps_its_own_capture_bound(cpu, tmp_path, monkeypatch, launched, codecs):
    (old, a, _), (new, b, others) = copies(cpu, tmp_path, monkeypatch, codecs)
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    launched.clear()
    b.apply(new, *request(8, len(codecs)))
    assert same(launched, others)
    launched.clear()
    with pytest.raises(ValueError, match="capture bounds"):  # 16 rows are the bound of the newer copy only.
        a.apply(old, *request(8, len(codecs)))
    assert not launched


@pytest.mark.parametrize("codecs", COPIED)
def test_a_slab_without_a_live_plan_is_refused(cpu, tmp_path, monkeypatch, launched, codecs):
    """The older copy is live and has the same plan IDs, but its plans do not belong to the slab of the call."""
    (old, a, handles), (new, b, others) = copies(cpu, tmp_path, monkeypatch, codecs)
    x, weights, ids = request(7, len(codecs))
    call = dict(x=x, ids=ids, weights=weights, slab=new._pqx_moe_slab_0, offsets=b._mx_offsets.clone(), width=32, round_expert=True,
                plan_id=b._urtq_handle.plan_id if b._urtq_handle else "", mxl1_id=b._mxl1_id)
    launched.clear()
    ops.pqx_mxfp4_moe_fwd(**call)
    assert same(launched, others)
    del new, b, others
    gc.collect()
    launched.clear()
    for slab in (call["slab"], old._pqx_moe_slab_0.clone()):
        with pytest.raises(ValueError, match="invalid MXL1 group"):
            ops.pqx_mxfp4_moe_fwd(**(call | dict(slab=slab)))
    assert not launched
    ops.pqx_mxfp4_moe_fwd(**(call | dict(slab=old._pqx_moe_slab_0)))
    assert same(launched, handles)


@pytest.mark.parametrize("codecs", COPIED)
def test_a_compiled_call_finds_the_plans_of_its_own_copy(cpu, vllm_ops, tmp_path, monkeypatch, launched, codecs):
    """A compiled graph holds the plan IDs as constants. Only the slab argument names the copy."""
    (old, a, handles), _second = copies(cpu, tmp_path, monkeypatch, codecs)
    fn = torch.compile(lambda *batch: a.apply(old, *batch), backend="eager", fullgraph=True)
    launched.clear()
    fn(*request(7, len(codecs)))
    assert same(launched, handles)


def test_a_group_serves_only_its_own_geometry(cpu, tmp_path):
    layer, method, _, _ = routed(cpu, tmp_path, 1, 0, (MXL1, MXL1))
    x, weights, ids = request(7, 2)
    good = dict(x=x, ids=ids, weights=weights, slab=layer._pqx_moe_slab_0, offsets=method._mx_offsets, width=32, round_expert=True,
                plan_id="", mxl1_id=method._mxl1_id)
    assert ops.pqx_mxfp4_moe_fwd(**good).any()
    for change in (dict(round_expert=False), dict(ids=ids[:, :1], weights=weights[:, :1]), dict(width=64), dict(mxl1_id="mxl1:0")):
        with pytest.raises(ValueError, match="invalid MXL1 group"):
            ops.pqx_mxfp4_moe_fwd(**(good | change))


def test_plan_ids_cover_the_geometry_of_a_group(cpu):
    """A plan ID is a content key. Equal weights with another map, route count, clamp or rounding are another plan."""
    pairs = [tuple(_mxl1.source(role, 32, 32, 12)[0].values()) for role in ROLES]
    base = dict(experts=(0,), global_num_experts=2, topk=2, act_limit=10., round_expert=True)
    changes = {}, dict(experts=(1,)), dict(global_num_experts=3), dict(topk=1), dict(act_limit=0.), dict(round_expert=False)
    variants = [base | change for change in changes]
    handles = [ops.Mxl1Handle(torch.nn.Module(), FFN, pairs, pool=ops.Urtq1WorkspacePool(), rows=1, **v) for v in (*variants, base)]
    assert len({h.plan_id for h in handles}) == len(variants) and handles[0].plan_id == handles[-1].plan_id


@pytest.mark.parametrize("fault,error,match", [
    ("capture", RuntimeError, "during graph capture"), ("copied trellis", ValueError, "disagree with the ABI"),
    ("padded table", ValueError, "disagree with the ABI")])
def test_bind_refuses_a_capture_and_hidden_bytes(cpu, monkeypatch, fault, error, match):
    class Faulty(_mxl1.MoePlan):
        def resident_tensors(self):
            *pairs, table = super().resident_tensors()
            return [*map(torch.clone, pairs), table] if fault == "copied trellis" else [*pairs, torch.cat((table, table))]

    if fault == "capture":
        monkeypatch.setattr(ops, "_capturing", lambda x: True)
    else:
        monkeypatch.setattr(ops, "require_mxl1_moe", lambda device: Faulty)
    pairs = [tuple(_mxl1.source(role, 32, 32, 12)[0].values()) for role in ROLES]
    layer = torch.nn.Module()
    with pytest.raises(error, match=match):
        ops.Mxl1Handle(layer, FFN, pairs, (0,), global_num_experts=1, topk=1, act_limit=10., pool=ops.Urtq1WorkspacePool(), rows=1)
    assert not hasattr(layer, "_pqx_mxl1_plans")


@pytest.mark.parametrize("limit,rounding", [(10., True), (10., False), (0., False)])
def test_routed_stand_in_keeps_the_frozen_contract(limit, rounding):
    """Only an active slot of a local expert changes. The tests above rely on this stand-in for the native plan."""
    parts = [_mxl1.source(role, 32, 32, 12, seed=i) for i, role in enumerate(ROLES)]
    trellises, planes = (list(t) for t in zip(*(p.values() for p, _ in parts)))
    plan = _mxl1.MoePlan(trellises, planes, torch.tensor([-1, 0, -1]), 32, 32, 3, limit, rounding)
    assert plan.workspace_bytes(2048) == plan.workspace_bytes(5000) > plan.workspace_bytes(1) > 0
    assert all(plan.workspace_bytes(m) % 256 == 0 for m in (1, 7, 2048))
    x = (torch.arange(64).view(2, 32) % 7 * 8).to(BF)
    ids, weights = torch.tensor([[1, 0, 1], [-1, 3, 1]]), torch.tensor([[.5, .5, 0.], [.5, .5, .25]])
    terms, want, active = torch.full((6, 32), -7.), torch.full((6, 32), -7.), [0, 5]
    plan.run_into(x, ids, weights, terms, torch.empty(plan.workspace_bytes(2), dtype=torch.uint8))
    w1, w3, w2 = (w for _, w in parts)
    gate, up = ((x.float() @ w).bfloat16().float() for w in (w1, w3))
    if limit:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    down = (torch.nn.functional.silu(gate)*up*weights.flatten()[active, None]).bfloat16().float() @ w2
    want[active] = down.bfloat16().float() if rounding else down
    assert torch.equal(terms, want)


def test_ep_boundary_and_engine(cpu, tmp_path):
    from test_dsv41_model import UMA, engine
    from vllm_pqx.dsv41_model import check_engine

    with pytest.raises(ValueError, match="EP=1"):
        routed(cpu, tmp_path, 1, 0, (MXL1,), ep=2)
    with pytest.raises(ValueError, match="rounds complete"):
        routed(cpu, tmp_path, 2, 1, (MXL1,), token=REFERENCE)
    with pytest.raises(ValueError, match="EP=1"):
        dsv41_moe_table_bytes(0, 0, 1, mxl1=1, ep_size=2)
    cfg = engine(graphs="FULL", eager=False)
    cfg.quant_config.checkpoint.leaves = spec.load_and_validate_checkpoint(tmp_path).leaves
    with pytest.raises(ValueError, match="reads rows from files"):
        check_engine(cfg, UMA)
    cfg.parallel_config.enable_expert_parallel, cfg.parallel_config.tensor_parallel_size = True, 2
    with pytest.raises(ValueError, match="EP=1"):
        check_engine(cfg, UMA)


@pytest.mark.parametrize("mode", ["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
@pytest.mark.parametrize("breakable", [False, True, None])
@pytest.mark.parametrize("eager", [False, True])
def test_graph_mode_matrix(cpu, monkeypatch, mode, breakable, eager):
    """Routed experts follow the rule of each other leaf. Only the files that the host reads in each step forbid a full graph."""
    from test_dsv41_model import DISCRETE, UMA, engine
    from vllm_pqx import uva_gather
    from vllm_pqx.dsv41_model import check_engine

    cfg = engine(eager=eager, breakable=breakable)
    cfg.compilation_config.cudagraph_mode = SimpleNamespace(name=mode, has_full_cudagraphs=lambda: mode.startswith("FULL"))
    for name in (NAME, SHARED, FFN+".0.w1"):
        cfg.quant_config.checkpoint.leaves = {name: SimpleNamespace(name=name, quant_format=MXL1)}
        if eager or mode == "NONE" or mode == "PIECEWISE" and breakable:
            check_engine(cfg, UMA)
        else:
            with pytest.raises(ValueError, match="reads rows from files"):
                check_engine(cfg, UMA)
    monkeypatch.setenv(uva_gather.ENGRAM_UVA_POLICY_ENV, "pinned_host_uva")
    check_engine(cfg, DISCRETE)


def test_engine_checks_the_target_and_plans_before_binding(runtime, extension, monkeypatch):
    from test_dsv41_model import UMA, engine
    from vllm_pqx.dsv41_model import check_engine

    cfg = engine(eager=False, graphs="PIECEWISE", breakable=True)
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cuda:0"))

    def check(name):
        cfg.quant_config.checkpoint.leaves = {name: SimpleNamespace(name=name, quant_format=MXL1)}
        check_engine(cfg, UMA)

    names = NAME, FFN+".0.w1"
    for name in names:
        check(name)
    del extension.Mxfp4MoePlan
    check(NAME)
    with pytest.raises(ValueError, match="requires pqx_ext.Mxfp4MoePlan"):
        check(FFN+".0.w1")
    extension.urtq1_target = lambda index: "sm_75"
    for name in names:
        with pytest.raises(ValueError, match="target for cuda:0"):
            check(name)


@pytest.mark.parametrize("rank", [0, 1])
def test_grouped_linear_mixed(cpu, forbid_plan_lookup, tmp_path, rank):
    planes, formats, urtq, refs = {}, {}, {}, []
    for g in range(8):
        name = f"{WO_A}.g{g}"
        if g % 4 == 0:
            data, mat = _mxl1.source(name, 32, 32, 13, seed=g)
            formats[name] = 3.25
            planes.update(data)
        elif g % 4 == 1:
            formats[name] = MXFP8
            planes.update(dense(name, torch.eye(32)))
            mat = torch.eye(32)/4
        elif g % 4 == 2:
            raw = payload(name, 32, 32, 2)
            urtq.update(raw)
            mat = _native.matrix(*(tensors(raw)[f"{name}.{s}"] for s in ("ext.trellis", "su", "sv")))
        else:
            formats[name] = "bf16"
            mat = torch.eye(32)
            planes[name+".weight"] = mat.to(BF)
        refs.append(mat)
    data = artifact(tmp_path, planes, formats, urtq=urtq)
    cfg = config(cpu, tmp_path)
    layer = grouped_layer(cpu, 2, rank)
    method = cfg.get_quant_method(layer, WO_A)
    method.create_weights(layer, 32, [128], 32, 256, BF)
    params = dict(layer.named_parameters())
    for key, t in cfg.get_checkpoint_weight_mapper().apply(data.items()):
        param = params[key.removeprefix(WO_A+".")]
        param.weight_loader(param, t)
    method.process_weights_after_loading(layer)
    forbid_plan_lookup()
    x = torch.eye(32, dtype=BF)[:, None].expand(-1, 4, -1)
    assert torch.equal(method.project(layer, x), torch.stack(refs[rank*4:rank*4+4], dim=1).to(BF))
    assert ops.resident_bytes_by_device(layer) == {"cpu": 540+1025+384+2048}
    assert ops.urtq1_route_census(layer) == {c: dict(native=int(c != "bf16"), plain=int(c == "bf16"), fallback=0)
                                            for c in (MXL1, "urtq1", MXFP8, "bf16")}
    assert stacked_launch_structure((MXL1, "urtq1", MXFP8, "bf16"))["admitted"]


def test_compiled_linear_and_experts(cpu, tmp_path, vllm_ops):
    data, ref = _mxl1.source(NAME, 32, 32, 10)
    artifact(tmp_path, data, {NAME: 2.5})
    layer = cpu.linear.ColumnParallelLinear()
    method = linear(config(cpu, tmp_path), layer, NAME, data, 32, 32)
    compiled, graphs = compile_apply(method, layer)
    for m in (3, 2051):
        x = torch.eye(32, dtype=BF).repeat(65, 1)[:m]
        got = compiled(x, None)
        assert got.stride() == (32, 1) and torch.equal(got, (x.float() @ ref).to(BF))
    assert len(graphs) == 1 and "pqx_mxl1_linear_fwd" in called(graphs[0])
    assert ops.urtq1_dispatch_counts(layer) == {}
    moe, method, matrices, _ = routed(cpu, tmp_path, 2, 1)
    fn = torch.compile(lambda x, w, ids: method.apply(moe, x, w, ids), backend="eager", fullgraph=True)
    x = torch.eye(32, dtype=BF)[:7]
    weights = torch.tensor([[.25, .5, .125]]).expand(7, 3)
    for row in ([2, 1, 0], [-1, 0, 1]):
        ids = torch.tensor([row]).expand(7, 3)
        result = fn(x, weights, ids)
        assert result.stride() == (32, 1) and torch.equal(result, reference(x, weights, ids, matrices, False))
    assert ops.urtq1_dispatch_counts(moe) == {}
    assert ops.urtq1_route_census(moe)[MXL1] == dict(native=3, fallback=0, plain=0)
    assert torch.equal(method.apply(moe, x, weights, ids), result)
    assert ops.urtq1_dispatch_counts(moe) == {c: dict(native=1, fallback=0, plain=0) for c in (MXL1, MXFP4, "urtq1")}


def test_solver_inventory_and_slab_rounding():
    # Dense leaves admit N=16. The smallest routed q=10 trellis takes 320 bytes in a 512-byte slot.
    assert mxl1_leaf_bytes(32, 16, 2.5, span=1, exceptions=0, wire=True) == 252
    assert mxl1_leaf_bytes(32, 32, 2.5, span=1, exceptions=0, routed=True) == 604
    with pytest.raises(ValueError, match="routed widths"):
        mxl1_leaf_bytes(32, 16, 2.5, span=1, exceptions=0, routed=True)
    for args in ((32, 16, 2.75, 1, 0), (16, 16, 3, 1, 0), (32, 16, 3, 2, 1), (32, 16, 3, 28, 0)):
        k, n, rate, span, exceptions = args
        with pytest.raises(ValueError):
            mxl1_leaf_bytes(k, n, rate, span=span, exceptions=exceptions)


def test_routed_span_alignment(cpu, tmp_path):
    _, _, _, cfg = routed(cpu, tmp_path, 1, 0, (MXL1,))
    header, length = tp_spans.read_safetensors_header(tmp_path/MODEL)
    with pytest.raises(ValueError, match="align=32"):
        tp_spans.plan_leaf_spans(cfg.checkpoint.leaves[FFN+".0.w1"], header, length, axis="col", tp_rank=0, tp_size=2)


def test_incomplete_expert_and_rotation_defaults(tmp_path):
    name = FFN+".0.w1"
    data, _ = _mxl1.source(name, 32, 32, 10)
    artifact(tmp_path, data, {name: 2.5})
    with pytest.raises(ValueError, match="complete expert"):
        spec.load_and_validate_checkpoint(tmp_path)
    data, _ = _mxl1.source(NAME, 32, 32, 10)
    artifact(tmp_path, data, {NAME: 2.5})
    for path in (tmp_path/QCFG, tmp_path/"config.json"):
        obj = json.loads(path.read_text())
        obj.get("quantization_config", obj)["rotation_defaults"] = {"trellis": {"kind": "hadamard"}}
        path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="MXL1 rotation"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_compact_inherited_rate_and_boundaries(tmp_path):
    data, _ = _mxl1.source(NAME, 32, 32, 13)
    artifact(tmp_path, data, {NAME: 3.25})
    path = tmp_path/QCFG
    q = json.loads(path.read_text())
    desc = q.pop("tensor_storage")[NAME]
    q.update(leaf_defaults=dict(quant_format=MXL1, bits_per_weight=3.5),
             leaf_overrides={NAME: {"bits_per_weight": 3.25}})
    SCHEMA.validate(q)
    path.write_text(json.dumps(q))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].bits_per_weight == 3.25
    inherited = q | dict(leaf_defaults=dict(quant_format=MXL1, bits_per_weight=3.25),
                         leaf_overrides={NAME: dict(quant_format=MXL1)})
    SCHEMA.validate(inherited)
    path.write_text(json.dumps(inherited))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].bits_per_weight == 3.25
    for invalid in [
        dict(leaf_defaults=dict(quant_format="bf16"), leaf_overrides={NAME: dict(quant_format=MXL1)}),
        dict(leaf_defaults=dict(quant_format=MXL1)),
        dict(leaf_defaults=dict(quant_format="bf16", bits_per_weight=3.25)),
        dict(leaf_defaults=dict(quant_format="bf16")),
        dict(leaf_overrides={NAME: dict(quant_format="bf16", bits_per_weight=3.25)}),
        dict(leaf_overrides={NAME: dict(bits_per_weight=2.75)}),
        dict(must_understand=[MXL1_TOKEN]),
        dict(must_understand=[MXL1_TOKEN, PARTIAL, REFERENCE]),
        dict(rotation_defaults={}),
    ]:
        assert not SCHEMA.is_valid(q | invalid)
        with pytest.raises(ValueError):
            spec.validate_raw_quant_config(q | invalid)
    del desc["bits_per_weight"]
    artifact(tmp_path, data, {NAME: 3.25}, edit=lambda storage: storage.update({NAME: desc}))
    assert not SCHEMA.is_valid(json.loads(path.read_text()))
    (tmp_path/MODEL).unlink()
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_duplicate_routes_keep_one_term_each(cpu, tmp_path):
    layer, method, ref, _ = routed(cpu, tmp_path, 1, 0, (MXL1,), topk=2)
    x = torch.eye(32, dtype=BF).repeat(33, 1)
    ids = torch.zeros(len(x), 2, dtype=torch.int32)
    w = torch.ones_like(ids, dtype=torch.float32)
    got = method.apply(layer, x, w, ids)
    assert torch.equal(got, 2*reference(x, w[:, :1], ids[:, :1], ref, True))


@pytest.fixture
def sm121(cpu, reference_boundary_v2, vllm_ops, monkeypatch):
    import check_dsv41_mxl1_sm121 as gate

    def zero_plane(scales, weights):
        assert not weights.any()
        return _mxl1.pack(scales.numpy(), {e: 3.53125*2.**(e-127) for e in scales.unique().tolist()})

    def capture(fn):
        """A capture runs no kernel, so its output is garbage. A replay reads the inputs again and calls no plugin code."""
        def run(patch):
            patch.setattr(ops, "_capturing", lambda x: True)
            return fn()

        def replay():
            with monkeypatch.context() as patch:
                for name in ("record", "record_many"):
                    patch.setattr(ops.Urtq1WorkspacePool, name, lambda *args: None)
                out.copy_(run(patch))

        with monkeypatch.context() as patch:
            out = run(patch).fill_(float("nan"))
        return replay, out

    monkeypatch.setattr(reference_boundary_v2, "mxfp4_plane", zero_plane, raising=False)
    monkeypatch.setattr(gate, "capture", capture)
    # The device script has no vLLM config, so its bound is one row. Calls of 37 and 2,051 rows exceed that bound.
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), 1))
    monkeypatch.setattr(reference_boundary_v2.Urtq1MoePlanV2, "workspace_bytes", lambda self, rows: 512*rows)
    return gate


@pytest.mark.parametrize("xplat", [False, True])
def test_device_gates_on_cpu(sm121, tmp_path, xplat):
    from check_mxl1_xplat import LAYERS

    with torch.inference_mode():
        sm121.check(tmp_path, "cpu", LAYERS if xplat else (sm121.MIXED,), rows=(1, 37))


def test_device_gate_with_two_passes_on_cpu(sm121, tmp_path):
    with torch.inference_mode():
        sm121.routed(tmp_path, 2, 1, "cpu", rows=(2051,))
        sm121.graphs(tmp_path, 2, 1, "cpu", rows=(2051,))


def test_sm121_detects_role_swap(sm121, tmp_path, monkeypatch):
    class Swapped(_mxl1.MoePlan):
        def expert(self, e):
            gate, up, down = super().expert(e)
            return up, gate, down

    monkeypatch.setattr(ops, "require_mxl1_moe", lambda device: Swapped)
    with torch.inference_mode(), pytest.raises(AssertionError, match="mixed MXL1 output"):
        sm121.routed(tmp_path, 1, 0, "cpu", rows=(1,))


@pytest.mark.parametrize("dense", [False, True])
def test_gate_detects_a_graph_with_old_inputs(sm121, tmp_path, monkeypatch, dense):
    monkeypatch.setattr(sm121, "capture", lambda fn: (lambda: None, fn()))
    with torch.inference_mode(), pytest.raises(AssertionError, match="graph replay"):
        sm121.dense_gate(tmp_path, 10, "cpu") if dense else sm121.graphs(tmp_path, 1, 0, "cpu", rows=(1,))


@pytest.mark.parametrize("role", ["w1", "w2"])
def test_sm121_detects_wrong_tp_trellis(sm121, tmp_path, monkeypatch, role):
    load = sm121.artifact

    def wrong_rank(*args, **kwargs):
        cfg, tensors = load(*args, **kwargs)
        key = f"{FFN}.0.{role}.mxl1_trellis"
        axis = int(role != "w2")
        first, second = tensors[key].chunk(2, axis)
        assert not torch.equal(first, second)
        tensors[key] = torch.cat((second, first), axis)
        return cfg, tensors

    monkeypatch.setattr(sm121, "artifact", wrong_rank)
    with torch.inference_mode(), pytest.raises(AssertionError, match="mixed MXL1 output"):
        sm121.routed(tmp_path, 2, 1, "cpu", rows=(1,))


def test_sm121_allocator_and_activation_rejections(cpu, tmp_path, monkeypatch):
    import check_dsv41_mxl1_sm121 as gate

    # One byte more or less is an error. The blocks of these tensors take 3,072 bytes.
    sample = dict(before=12, sizes=[46, 960], workspace=513, live=1531, allocated=3072, reserved=4096,
                  peak_allocated=4096, peak_reserved=8192)
    gate.verify_memory(**sample)
    for change in (dict(live=1532), dict(live=1530), dict(workspace=0), dict(allocated=1024), dict(reserved=gate.CACHE_LIMIT+3584),
                   dict(peak_allocated=gate.ALLOCATED_LIMIT+512), dict(peak_reserved=gate.CACHE_LIMIT+8192)):
        with pytest.raises(AssertionError):
            gate.verify_memory(**(sample | change))
    layer, _, _, _ = routed(cpu, tmp_path, 2, 1)
    for bad in ({}, {f"{FFN}.1.{r}": ("bf16", "int8" if r == "w2" else "bf16") for r in ROLES}):
        monkeypatch.setattr(ops, "urtq1_activation_census", lambda *a, **kw: bad)
        with pytest.raises(AssertionError, match="activation census"):
            gate.verify_layer(layer, None, 2, 1, 2051, MIXED)


def test_gate_detects_an_eager_call_that_writes_the_graph_output(sm121, monkeypatch):
    """Equal inputs would hide this fault, so the eager call between two replays takes the next request."""
    out, captured = torch.empty(2, 4), []

    def call(x):
        y = 2*x
        if captured:
            out.copy_(y)
        return y

    def capture(fn):
        captured.append(fn)
        return fn, out

    monkeypatch.setattr(sm121, "capture", capture)
    with pytest.raises(AssertionError, match="an eager call changed the output of the graph"):
        sm121.replays(call, [(torch.full((2, 4), float(i)),) for i in (1, 2, 3)], [], "cpu")


@pytest.fixture
def stub_cuda(monkeypatch, extension):
    """Each torch.cuda function that only the device gates call. The current device is cuda:1."""
    import check_dsv41_mxl1_sm121 as gate

    stats = dict.fromkeys(gate.COUNTERS, 5)
    for name, value in dict(synchronize=None, empty_cache=None, reset_peak_memory_stats=None, memory_stats=stats, memory_allocated=1 << 20,
                            memory_reserved=1 << 20, max_memory_allocated=1 << 20, max_memory_reserved=1 << 20, current_device=1,
                            get_allocator_backend="native", get_device_name="test").items():
        monkeypatch.setattr(torch.cuda, name, lambda *args, value=value: value)
    extension.info, extension.__file__ = dict, "pqx_ext"
    return gate, stats, torch.device("cuda", 1)


def test_gate_counts_exact_device_bytes(cpu, stub_cuda, tmp_path):
    gate, stats, device = stub_cuda
    layer, _, _, _ = routed(cpu, tmp_path, 1, 0)
    before = gate.baseline(device)
    assert before == 5
    stats["requested_bytes.all.current"] += sum(ops.resident_bytes_by_device(layer).values()) + layer._pqx_urtq1_workspace.workspace_bytes()
    gate.verify_layer(layer, before, rows=7, codecs=MIXED)
    stats["requested_bytes.all.current"] += 1
    with pytest.raises(AssertionError, match="unexpected CUDA bytes"):
        gate.verify_layer(layer, before, rows=7, codecs=MIXED)


def test_gate_detects_an_allocation_in_a_replay(runtime, stub_cuda, monkeypatch):
    """A temporary allocation moves only the counters of past allocations. Any one of them is enough."""
    gate, stats, device = stub_cuda
    gate.run_graph(lambda: None, device)
    for key in gate.COUNTERS:
        with pytest.raises(AssertionError, match="a replay allocated memory"):
            gate.run_graph(lambda: stats.update({key: stats[key] + 1}), device)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay="replay"))
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: contextlib.nullcontext())
    assert gate.capture(lambda: "out") == ("replay", "out")


def test_gate_pins_and_entry_point(cpu, stub_cuda, extension, tmp_path, monkeypatch, capsys):
    gate, _, device = stub_cuda
    gate.provenance()
    facts = dict(line.split(" ", 1) for line in capsys.readouterr().out.splitlines()[:2])
    for name, commit in (("PQX_PIN_PLUGIN", "commit"), ("PQX_PIN_EXT", "source_commit")):
        pin, path = json.loads(facts[name]), tmp_path/name
        assert pin.pop("commit") is None
        monkeypatch.setenv(name, str(path))
        for key in pin:
            path.write_text(json.dumps(pin | {key: "other"}))
            with pytest.raises(AssertionError, match=name):
                gate.provenance()
        path.write_text(json.dumps(pin | {commit: "abc123"}))
    calls, script = [], str(Path(__file__).with_name("check_mxl1_xplat.py"))
    monkeypatch.setattr(gate, "check", lambda *args: calls.append(args))
    extension.urtq1_target = {1: "gfx1201"}.get
    capsys.readouterr()
    runpy.run_path(script, run_name="__main__")
    out = capsys.readouterr().out
    assert out.count("abc123") == 2 and "cuda:1 gfx1201 test" in out and out.endswith("PASS gfx1201 MXL1\n")
    (_, used, layers), = calls
    assert used == device and not any(MXFP4 in codecs for codecs in layers)
    extension.urtq1_target = {1: "sm_75", 0: "sm_86"}.get
    with pytest.raises(AssertionError, match="sm_75"):
        runpy.run_path(script, run_name="__main__")


def test_sm121_refuses_a_workspace_above_the_bound(cpu, tmp_path):
    import check_dsv41_mxl1_sm121 as gate

    layer, method, _, cfg = routed(cpu, tmp_path, 1, 0)
    gate.verify_layer(layer, None, rows=7, codecs=MIXED)
    cfg._urtq_pool.reserve(torch.device("cpu"), 1 << 20)
    method.apply(layer, *request(1, 3))
    with pytest.raises(AssertionError, match="shared workspace"):
        gate.verify_layer(layer, None, rows=7, codecs=MIXED)
