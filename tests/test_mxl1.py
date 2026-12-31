"""MXL1 admission, rank slicing, native MMA calls and live storage."""

import json
import struct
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
from vllm_pqx.runtime_contract import dsv41_moe_table_bytes, mxl1_leaf_bytes, stacked_launch_structure
from vllm_pqx.spec_ext import MX_TOKEN, MXFP4, MXFP8, MXL1, MXL1_TOKEN

NAME = "layers.0.attn.wq_a"
SCHEMA = Draft202012Validator(json.loads((Path(__file__).parents[1]/"docs/pqx_config.schema.json").read_text()))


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
    assert {t.data_ptr() for t in ops.resident_tensors(layer)} == {h.plans[0].tr.data_ptr(), h.plans[0].plane.data_ptr()}
    assert ops.resident_bytes_by_device(layer) == {"cpu": 32*q + 124}
    assert ops.urtq1_route_census(layer) == ops.urtq1_dispatch_counts(layer) == {MXL1: dict(native=1, fallback=0, plain=0)}
    cfg.verify_complete_consumption(require_writes=True)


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


def test_device_and_extension_before_weights(native, monkeypatch, tmp_path):
    planes, _ = _mxl1.source(NAME, 32, 32, 13)
    artifact(tmp_path, planes, {NAME: 3.25})
    layer = native.linear.ColumnParallelLinear()
    method = config(native, tmp_path).get_quant_method(layer, NAME)
    with pytest.raises(ValueError, match="SM121"):
        method.create_weights(layer, 32, [32], 32, 32, BF)
    assert not list(layer.parameters())
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    with pytest.raises(ValueError, match="SM121"):
        ops.require_mxl1(device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 1))
    for target, cls in [("sm_120", _mxl1.Plan), ("sm_121a", None)]:
        monkeypatch.setattr(ops, "get_urtq_ext", lambda dev: SimpleNamespace(urtq1_target=lambda i: target, Mxfp4LatticePlan=cls))
        with pytest.raises(ValueError, match="sm_121a"):
            ops.require_mxl1(device)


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
        assert raw[name+".mxl1_trellis"] == h.plans[0].tr.numpy().tobytes()
        assert raw[name+".mxl1_plane"] == data[name+".mxl1_plane"].numpy().tobytes()
        ranks.append(((0, rank, 0), cfg.rank_ledger()))
        entry = ranks[-1][1][name+".mxl1_plane"]
        assert entry[:3] == ("held", h.planes[0].numel(), data[name+".mxl1_plane"].numel())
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
    ranks = [((0, rank, 0), routed(cpu, tmp_path, 2, rank, mixed=False)[3].rank_ledger()) for rank in (0, 1)]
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


def routed(runtime, root, tp, rank, *, mixed=True, ep=1, token=None, extras=(), topk=None):
    count = 3 if mixed else 1
    planes, formats, urtq, ref = {}, {}, {}, {}
    token = token or (PARTIAL if tp == 2 else REFERENCE)
    for role, q, seed, code in zip(ROLES, (10, 13, 15), (1, 2, 3), (0x21, 0xB4, 0x53)):
        k, n = (32*tp, 32) if role == "w2" else (32, 32*tp)
        name = f"{FFN}.0.{role}"
        parts, weight = _mxl1.source(name, k, n, q, seed)
        planes.update(parts)
        formats[name] = q/4
        ref[0, role] = weight.chunk(tp, int(role != "w2"))[rank]
        if mixed:
            name = f"{FFN}.1.{role}"
            urtq.update(payload(name, k, n, 2, seed=seed))
            name = f"{FFN}.2.{role}"
            planes.update(packed(name, n, k, code))
            formats[name] = MXFP4
            w = torch.zeros(k, n)
            w[0::32], w[1::32] = {"w1": (.5, 1), "w3": (2, -1.5), "w2": (1.5, 3)}[role]
            w[:, 1::2] *= .5
            w[32:, ::2] *= .5
            ref[2, role] = w.chunk(tp, int(role != "w2"))[rank]
    extra = ["split_gate_up_k", *extras] + (["per_expert_mixed_k"] if mixed else [])
    stored = artifact(root, planes, formats, token=token, urtq=urtq, extra=extra)
    if mixed:
        for role in ROLES:
            raw = _native.matrix(*(stored[f"{FFN}.1.{role}.{s}"] for s in ("ext.trellis", "su", "sv")))
            ref[1, role] = raw.chunk(tp, int(role != "w2"))[rank]
    cfg = config(runtime, root)
    layer = runtime.experts(num_experts=count, topk=topk or count, expert_map=[2, 0, 1] if mixed else None)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = ROLES
    layer.swiglu_limit = 10.
    layer.moe_config.tp_rank, layer.moe_config.tp_size, layer.moe_config.ep_size = rank, tp, ep
    layer.load_weights = lambda weights: pytest.fail(f"stock route {next(iter(weights))[0]}")
    method = cfg.get_quant_method(layer, FFN)
    method.create_weights(layer, count, 32, 32, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(stored.items()))
    list(layer.load_weights((key.removeprefix(FFN+"."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    cfg.verify_complete_consumption(require_writes=True)
    return layer, method, ref, cfg


def reference(x, weights, ids, ref, rounding):
    y = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(len(ref)//3):
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        if rows.numel():
            gate, up, down = [ref[expert, role] for role in ROLES]
            g = (x[rows].float() @ gate).bfloat16().float().clamp(max=10)
            u = (x[rows].float() @ up).bfloat16().float().clamp(-10, 10)
            act = (torch.nn.functional.silu(g) * u * weights[rows, slots, None]).bfloat16()
            # The CPU URTQ1 stand-in contracts one routed vector at a time. Preserve its FP32 sum order.
            term = torch.stack([row @ down for row in act.float()]) if expert == 1 else act.float() @ down
            y[rows] += term.bfloat16().float() if rounding else term
    return y


@pytest.mark.parametrize("tp,rank,size,metadata", [
    (1, 0, 6712, ((5, 1), (5, 1), (5, 1))),
    (2, 0, 6700, ((4, 1), (4, 1), (4, 1))),
    (2, 1, 6648, ((2, 0), (2, 0), (3, 1))),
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
    # MXFP4 and URTQ1 each take three 768-byte slots. Their maps and URTQ1 tables take 196 bytes.
    local = sum(mxl1_leaf_bytes(32, 32, q/4, span=s, exceptions=r, routed=True)
                for q, (s, r) in zip((10, 13, 15), metadata))
    assert 4608 + dsv41_moe_table_bytes(1, 1, 3, mxl1=1) + local == size
    assert ops.resident_bytes_by_device(layer) == {"cpu": size}
    planes = layer._pqx_mxl1_plans[0].plans
    owners = [layer._pqx_moe_slab_0, layer._pqx_moe_mx_offsets, *(p.plane for p in planes),
              *layer._pqx_urtq1_plans[0].plan.resident_tensors()]
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in owners}
    assert sum(storages.values()) == size
    assert set(storages) == {t.untyped_storage().data_ptr() for t in ops.resident_tensors(layer)}


def test_sparse_pass_boundary_and_empty(cpu, tmp_path):
    layer, method, ref, _ = routed(cpu, tmp_path, 1, 0, mixed=False)
    x = (torch.arange(2051*32).reshape(32, -1).T % 3).to(BF)
    ids, w = torch.zeros(2051, 1, dtype=torch.int32), torch.ones(2051, 1)
    ids[7], w[2049] = -1, 0.
    actual = method.apply(layer, x, w, ids)
    assert torch.equal(actual, reference(x, w, ids, ref, True))
    for plan in layer._pqx_mxl1_plans[0].plans:
        assert plan.calls[-2:] == [2047, 2]
    assert ops.urtq1_dispatch_counts(layer) == {MXL1: dict(native=2, plain=0, fallback=0)}
    empty = method.apply(layer, x[:0], w[:0], ids[:0])
    assert empty.shape == (0, 32) and empty.stride() == (32, 1)
    assert ops.resident_bytes_by_device(layer) == {"cpu": 1908}


def test_ep_boundary_and_engine(cpu, tmp_path):
    from test_dsv41_model import UMA, engine
    from vllm_pqx.dsv41_model import check_engine

    with pytest.raises(ValueError, match="EP=1"):
        routed(cpu, tmp_path, 1, 0, mixed=False, ep=2)
    with pytest.raises(ValueError, match="rounds complete"):
        routed(cpu, tmp_path, 2, 1, mixed=False, token=REFERENCE)
    with pytest.raises(ValueError, match="EP=1"):
        dsv41_moe_table_bytes(0, 0, 1, mxl1=1, ep_size=2)
    cfg = engine(graphs="FULL", eager=False)
    cfg.quant_config.checkpoint.leaves = spec.load_and_validate_checkpoint(tmp_path).leaves
    with pytest.raises(ValueError, match="grouping"):
        check_engine(cfg, UMA)
    cfg.parallel_config.enable_expert_parallel, cfg.parallel_config.tensor_parallel_size = True, 2
    with pytest.raises(ValueError, match="EP=1"):
        check_engine(cfg, UMA)


@pytest.mark.parametrize("mode", ["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"])
@pytest.mark.parametrize("breakable", [False, True, None])
@pytest.mark.parametrize("eager", [False, True])
def test_graph_refusal_matrix(cpu, mode, breakable, eager):
    from test_dsv41_model import UMA, engine
    from vllm_pqx.dsv41_model import check_engine

    cfg = engine(eager=eager, breakable=breakable)
    cfg.compilation_config.cudagraph_mode = SimpleNamespace(name=mode, has_full_cudagraphs=lambda: mode.startswith("FULL"))
    for name in (NAME, SHARED, FFN+".0.w1"):
        cfg.quant_config.checkpoint.leaves = {name: SimpleNamespace(name=name, quant_format=MXL1)}
        if eager or mode == "NONE":
            check_engine(cfg, UMA)
        elif name.startswith(FFN):
            with pytest.raises(ValueError, match="MXL1 expert grouping"):
                check_engine(cfg, UMA)
        elif mode == "PIECEWISE" and breakable:
            check_engine(cfg, UMA)
        else:
            with pytest.raises(ValueError, match="reads rows from files"):
                check_engine(cfg, UMA)


def test_engine_requires_sm121_before_binding(native, monkeypatch):
    from test_dsv41_model import UMA, engine
    from vllm_pqx.dsv41_model import check_engine

    cfg = engine()
    cfg.quant_config.checkpoint.leaves = {NAME: SimpleNamespace(name=NAME, quant_format=MXL1)}
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    with pytest.raises(ValueError, match="MXL1 requires SM121"):
        check_engine(cfg, UMA)


def test_capture_guard_at_run_time(monkeypatch):
    monkeypatch.setattr(ops, "_capturing", lambda x: True)
    with pytest.raises(ValueError, match="CUDA graph capture"):
        ops._group_mxl1(torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 1), SimpleNamespace(experts=(0,)))


@pytest.mark.parametrize("rank", [0, 1])
def test_grouped_linear_mixed(cpu, tmp_path, rank):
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
    _, _, _, cfg = routed(cpu, tmp_path, 1, 0, mixed=False)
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


def test_grouping_caps_duplicate_routes(cpu, tmp_path):
    layer, method, ref, _ = routed(cpu, tmp_path, 1, 0, mixed=False, topk=2)
    x = torch.eye(32, dtype=BF).repeat(33, 1)
    ids = torch.zeros(len(x), 2, dtype=torch.int32)
    w = torch.ones_like(ids, dtype=torch.float32)
    got = method.apply(layer, x, w, ids)
    assert torch.equal(got, 2*reference(x, w[:, :1], ids[:, :1], ref, True))
    for plan in layer._pqx_mxl1_plans[0].plans:
        assert plan.calls[-2:] == [2048, 64]


@pytest.fixture
def sm121(cpu, reference_boundary_v2, vllm_ops, monkeypatch):
    import check_dsv41_mxl1_sm121 as gate

    def zero_plane(scales, weights):
        assert not weights.any()
        return _mxl1.pack(scales.numpy(), {e: 3.53125*2.**(e-127) for e in scales.unique().tolist()})

    monkeypatch.setattr(reference_boundary_v2, "mxfp4_plane", zero_plane, raising=False)
    # The device script has no vLLM config, so its bound is one row. Calls of 37 and 2,051 rows exceed that bound.
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((), 1))
    monkeypatch.setattr(reference_boundary_v2.Urtq1MoePlanV2, "workspace_bytes", lambda self, rows: 512*rows)
    return gate


def test_mxl1_sm121_artifacts_on_cpu(sm121, tmp_path):
    with torch.inference_mode():
        for q in _mxl1.WIDTHS:
            sm121.dense_gate(tmp_path, q, "cpu")
        for tp, rank in ((1, 0), (2, 0), (2, 1)):
            sm121.routed(tmp_path, tp, rank, "cpu")


def test_sm121_detects_role_swap(sm121, tmp_path, monkeypatch):
    terms = ops._mxl1_terms

    def swapped(h, *args):
        h.plans[0], h.plans[1] = h.plans[1], h.plans[0]
        try:
            return terms(h, *args)
        finally:
            h.plans[0], h.plans[1] = h.plans[1], h.plans[0]

    monkeypatch.setattr(ops, "_mxl1_terms", swapped)
    with torch.inference_mode(), pytest.raises(AssertionError, match="mixed MXL1 output"):
        sm121.routed(tmp_path, 1, 0, "cpu", rows=(1,))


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

    # Two live storages round separately to 512 and 1024 bytes. Workspace takes another 1024.
    sample = dict(before=512, sizes=[46, 960], workspace=513, allocated=3072, reserved=4096,
                  peak_allocated=4096, peak_reserved=8192)
    gate.verify_memory(**sample)
    for change in (dict(allocated=3584), dict(workspace=0), dict(reserved=gate.CACHE_LIMIT+3584),
                   dict(peak_allocated=gate.ALLOCATED_LIMIT+512), dict(peak_reserved=gate.CACHE_LIMIT+8192)):
        with pytest.raises(AssertionError):
            gate.verify_memory(**(sample | change))
    layer, _, _, _ = routed(cpu, tmp_path, 2, 1)
    for bad in ({}, {f"{FFN}.1.{r}": ("bf16", "int8" if r == "w2" else "bf16") for r in ROLES}):
        monkeypatch.setattr(ops, "urtq1_activation_census", lambda *a, **kw: bad)
        with pytest.raises(AssertionError, match="activation census"):
            gate.verify_layer(layer, None, 2, 1, 2051, 3)
