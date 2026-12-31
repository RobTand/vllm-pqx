"""DeepSeek-V4.1: grouped output projection, fixed tensors, artifact names, routed boundaries and tiered Engram rows."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import _native
from _checkpoint import configured, ple_table, shard
from _urtq1 import checkpoint, descriptor, payload, tensors, weight
from test_universal_mixed_native import _make_fp8_channel, _make_fp8_rotated
from test_urtq1_runtime import ReferenceLinear
from vllm_pqx import dsv41, ops, spec

GROUPS, HEADS, K, N = 8, 8, 32, 16                                     # 8 groups of one 32-wide head, rank 16
WO_A = "layers.0.attn.wo_a"
TEXT = dict(hc_mult=2, hidden_size=16, num_hidden_layers=1, num_attention_heads=HEADS, engram_layer_ids=[0], tie_word_embeddings=False)
RATES = (1, 1.5, 2, 2.5, 3, 4, 5, 6)                                    # a rate for each group


def floats(name, *shape, tag="BF16"):
    count = torch.Size(shape).numel()
    return {name: (tag, list(shape), bytes(count * (4 if tag == "F32" else 2)))}


def fixed():
    data = {}
    for part in ("attn", "ffn"):
        data |= floats(f"layers.0.hc_{part}_fn", 8, 32, tag="F32") | floats(f"layers.0.hc_{part}_base", 8, tag="F32")
        data |= floats(f"layers.0.hc_{part}_scale", 3, tag="F32")
    data |= floats("layers.0.attn.attn_sink", HEADS, tag="F32")
    return data | floats("layers.0.engram.q_weight", 2, 16) | floats("layers.0.engram.k_weight", 2, 16)


def groups():
    return {k: v for g, rate in enumerate(RATES) for k, v in payload(f"{WO_A}.g{g}", K, N, rate, seed=g).items()}


def artifact(root, data=None, leaves=None, *, text=TEXT, config=None, **kwargs):
    data = groups() | fixed() if data is None else data
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)} if leaves is None else leaves
    return checkpoint(root, data, leaves, config=dict(model_type="deepseek_v41", text_config=text, tie_word_embeddings=False, **(config or {})), **kwargs)


@pytest.mark.parametrize("make,rotated", [(_make_fp8_channel, False), (_make_fp8_rotated, True)])
def test_the_model_type_alone_refuses_a_rotated_leaf(tmp_path, make, rotated):
    peer = "layers.0.attn.wq_b"
    data, meta, _ = make(peer, 128, 128)
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)} | {peer: meta}
    artifact(tmp_path, groups() | fixed() | data, leaves, tokens=["native_fp8_fp4"])
    if rotated:
        with pytest.raises(ValueError, match="no Hadamard transform"):
            spec.load_and_validate_checkpoint(tmp_path)
    else:
        assert not spec.load_and_validate_checkpoint(tmp_path).leaves[peer].plan.is_rotated


class GroupedLinear(ReferenceLinear):
    """The grouped plan of pqx_ext: leaf i reads columns [i K, (i + 1) K) of x."""

    def __init__(self, *args, grouped=False):
        super().__init__(*args)
        assert grouped and 1 <= len(self.views) <= 4 and set(self.act) == {"bf16"}

    def result(self, x):
        return torch.cat([((part.float() * u.float()) @ code) * v.float()
                          for part, (_, u, v), code in zip(x.chunk(len(self.views), 1), self.views, self.codes)], dim=1)


@pytest.fixture
def ext(monkeypatch):
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: _native.extension(linear=GroupedLinear))
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))


def grouped_layer(runtime, size=1, rank=0):
    class DeepseekV4GroupedWoA(runtime.linear.ColumnParallelLinear):
        tp_size, tp_rank, n_local_groups = size, rank, GROUPS // size

        def grouped_input(self, o, positions, cos_sin_cache, *, n_groups, **_):
            return o.reshape(o.shape[0], n_groups, -1)

    return DeepseekV4GroupedWoA()


def bind(cfg, layer, data):
    method = cfg.get_quant_method(layer, WO_A)
    local = GROUPS * N // layer.tp_size
    method.create_weights(layer, K, [local], K, GROUPS * N, torch.bfloat16)
    params = dict(layer.named_parameters())
    for key, value in tensors(data).items():
        name = key.removeprefix(WO_A + ".").replace("ext.trellis", "urtq1_trellis")
        params[name].weight_loader(params[name], value)
    method.process_weights_after_loading(layer)
    return method


def reference(data, o):
    """model.py: einsum("bsgd,grd->bsgr") with the weight of each group."""
    t = tensors(data)
    w = torch.stack([weight(*(t[f"{WO_A}.g{g}.{s}"] for s in ("ext.trellis", "su", "sv")), int(2 * rate)).float() for g, rate in enumerate(RATES)])
    return torch.einsum("tgd,gdr->tgr", o.view(o.shape[0], GROUPS, K).float(), w)


@pytest.mark.parametrize("rows", [1, 3])
def test_each_group_reads_its_own_heads(runtime, ext, tmp_path, rows):
    data = groups()
    o = torch.randint(-3, 4, (rows, HEADS, K)).to(torch.bfloat16)
    want = reference(data, o)
    parts = []
    for size, rank in ((1, 0), (2, 0), (2, 1)):
        cfg, layer = configured(runtime, artifact(tmp_path)), grouped_layer(runtime, size, rank)
        method = bind(cfg, layer, data)
        heads = HEADS // size
        got = layer.grouped_forward(o[:, rank * heads:(rank + 1) * heads], None, None, n_groups=GROUPS // size, heads_per_group=1, nope_dim=0,
                                    rope_dim=K, o_lora_rank=N, einsum_recipe=None, tma_aligned_scales=None)
        assert got.shape == (rows, GROUPS // size, N) and got.dtype == torch.bfloat16
        parts.append(got)
        # A rank checks the groups of the other rank and drops them. They are never its own writes.
        assert cfg.written_keys.keys() | cfg.discarded_keys.keys() == data.keys() and not cfg.written_keys.keys() & cfg.discarded_keys.keys()
        assert {int(k.split(".g")[1][0]) for k in cfg.written_keys} == set(range(rank * heads, (rank + 1) * heads))
        held = {g for g in range(GROUPS) if any(True for _ in getattr(layer, f"g{g}").buffers())}
        assert held == set(range(rank * heads, (rank + 1) * heads)) and len(layer._pqx_urtq1_plans) == GROUPS // size // 4
        with pytest.raises(RuntimeError, match="one input per group"):
            method.apply(layer, o[:, 0])
    assert torch.equal(parts[0], want.to(torch.bfloat16)) and torch.equal(torch.cat(parts[1:], 1), parts[0])


def test_group_isolation(runtime, ext, tmp_path):
    layer = grouped_layer(runtime)
    method = bind(configured(runtime, artifact(tmp_path)), layer, groups())
    for g in range(GROUPS):
        x = torch.zeros(2, GROUPS, K, dtype=torch.bfloat16)
        x[:, g] = 1
        assert set(torch.nonzero(method.project(layer, x).abs().sum((0, 2))).flatten().tolist()) == {g}


@pytest.mark.parametrize("case", ["whole", "missing", "bias"])
def test_grouped_leaf_errors(runtime, tmp_path, case):
    data, leaves = groups() | fixed(), {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)}
    if case == "whole":                                              # one [K, 8 N] leaf has one input for eight groups
        data = payload(WO_A, K, GROUPS * N, 2) | fixed()
        leaves = {WO_A: descriptor(2)}
    elif case == "missing":
        data = {k: v for k, v in data.items() if ".g3." not in k}
        del leaves[f"{WO_A}.g3"]
    else:
        data |= floats(f"{WO_A}.g3.bias", N, tag="F16")
    try:
        cfg = configured(runtime, artifact(tmp_path, data, leaves))
    except ValueError as error:
        assert case == "bias" and "g3" in str(error)
        return
    with pytest.raises(ValueError, match={"whole": "one leaf per group", "missing": "missing group leaves", "bias": "without bias"}[case]):
        cfg.get_quant_method(grouped_layer(runtime), WO_A)


def test_wrong_rank_layout(runtime, ext, tmp_path):
    layer = grouped_layer(runtime, 2, 1)
    layer.n_local_groups = GROUPS                                    # a second split, or none, of the local groups
    with pytest.raises(ValueError, match="local groups"):
        bind(configured(runtime, artifact(tmp_path)), layer, groups())


@pytest.mark.parametrize("drop", ["layers.0.hc_ffn_scale", "layers.0.attn.attn_sink", "layers.0.engram.k_weight"])
def test_fixed_tensors_are_required(tmp_path, drop):
    ck = spec.load_and_validate_checkpoint(artifact(tmp_path))
    assert {"layers.0", "layers.0.attn", "layers.0.engram"} <= ck.leaves.keys()
    data = groups() | fixed()
    del data[drop]
    with pytest.raises(ValueError, match="auxiliary"):
        spec.load_and_validate_checkpoint(artifact(tmp_path, data))


def test_released_geometry():
    text = dict(hc_mult=4, hidden_size=5120, num_hidden_layers=40, num_attention_heads=64, engram_layer_ids=[1, 14])
    found = {g.owner: g.tensors for g in dsv41.auxiliary_groups(text)}
    assert len(found) == 82 and found["layers.39"]["hc_ffn_fn"].shape == (24, 20480) and found["layers.0.attn"]["attn_sink"].shape == (64,)


def test_two_engram_tables_and_components(runtime, tmp_path):
    names = ["layers.0.engram.table_a", "layers.0.engram.table_b"]
    tables = [ple_table(name) for name in names]
    data = groups() | fixed()
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)}
    files = ["engram/L1.safetensors", "engram/L14.safetensors"]
    root = artifact(tmp_path, data, leaves, index=True, changes=dict(ngram_sidecars=files, excluded_components=["mtp", "vision"]))
    (root / "engram").mkdir()
    q = json.loads((root / "quantization_config.json").read_text())
    from _checkpoint import descriptors
    for file, (table, meta) in zip(files, tables):
        shard(root / file, table, lambda h, meta=meta: h.update(__metadata__=meta))
        q["tensor_storage"] |= descriptors(table)
    (root / "quantization_config.json").write_text(json.dumps(q))
    cfg = runtime.config.from_config(json.loads((root / "config.json").read_text())["quantization_config"])
    from vllm_pqx.config import SidecarBinding
    cfg.set_sidecar_binding([SidecarBinding(name, frozenset(table)) for name, (table, _) in zip(names, tables)])
    cfg.maybe_update_config(str(root))
    assert [t.prefix for t in cfg.checkpoint.sidecar_specs] == names and cfg.sidecar_bindings.keys() == set(names)
    cfg.set_sidecar_binding([SidecarBinding(names[0], frozenset(tables[0][0]))])
    with pytest.raises(NotImplementedError, match="explicit embedding binding"):
        cfg.maybe_update_config(str(root))


@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("missing", [True, False])
def test_head_needs_an_explicit_untied_config(tmp_path, bf16, nested, missing):
    data = groups() | fixed() | floats("embed.weight", 32, 16)
    data |= floats("lm_head.weight", 32, 16) if bf16 else payload("lm_head", 16, 32, 6)
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)}
    leaves["lm_head"] = dict(quant_format="bf16") if bf16 else descriptor(6)
    root = artifact(tmp_path, data, leaves)
    spec.load_and_validate_checkpoint(root)
    cfg = json.loads((root / "config.json").read_text())
    scope = cfg["text_config"] if nested else cfg
    if missing:
        del scope["tie_word_embeddings"]
    else:
        scope["tie_word_embeddings"] = True
    (root / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="explicitly false"):
        spec.load_and_validate_checkpoint(root)


def test_vision_router_bias(tmp_path):
    gate = "layers.0.ffn.gate."
    data = groups() | fixed() | floats(gate + "weight", 4, 16) | floats(gate + "e_score_correction_bias", 4, tag="F32") | floats(gate + "bias_vl", 4, tag="F32")
    assert "layers.0.ffn.gate" in spec.load_and_validate_checkpoint(artifact(tmp_path, data)).leaves


@pytest.mark.parametrize("group", [0, 3, 4, 7])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("declared", [dict(activation_bits=8), dict(activation_bits=4), dict(activation_bits=8, activation_format="int8")])
def test_a_low_bit_group_is_refused_on_every_rank(runtime, ext, tmp_path, group, rank, declared):
    """Also a rank that would only drop the group refuses it, and no leaf is claimed before that."""
    leaves = {f"{WO_A}.g{g}": descriptor(rate) | (declared if g == group else {}) for g, rate in enumerate(RATES)}
    cfg = configured(runtime, artifact(tmp_path, leaves=leaves, tokens=("per_leaf_activation_precision_v2",)))
    with pytest.raises(ValueError, match=rf"grouped projections run A16 activations, but {WO_A}.g{group} declares"):
        cfg.get_quant_method(grouped_layer(runtime, 2, rank), WO_A)
    assert not cfg._claimed_leaves


def test_the_census_reports_the_declared_group_activations(runtime, ext, tmp_path):
    leaves = {f"{WO_A}.g{g}": descriptor(rate) | (dict(activation_bits=16, activation_format="bf16") if g % 2 else {}) for g, rate in enumerate(RATES)}
    layer = grouped_layer(runtime)
    bind(configured(runtime, artifact(tmp_path, leaves=leaves)), layer, groups())
    assert [h.plan.act for h in layer._pqx_urtq1_plans] == [["bf16"] * 4] * 2
    for rows in (-1, 1, 257, 4096):                                  # long calls are where a low-bit plan would leave A16
        assert ops.urtq1_activation_census(layer, rows) == {f"{WO_A}.g{g}": ("bf16", "bf16") for g in range(GROUPS)}
    with pytest.raises(ValueError, match="grouped plan needs A16"):  # the plan builder does not trust its caller
        planes = [[getattr(layer.g0, f"_pqx_{p}_0")] for p in ("trellis", "suh", "svh")]
        ops.prepare_urtq1_linear(*planes, [2], ["int8"], ops.Urtq1WorkspacePool(), rows=1, grouped=True)


def test_an_older_extension_is_refused_before_the_load(runtime, ext, tmp_path, monkeypatch):
    old = SimpleNamespace(Urtq1LinearPlan=ReferenceLinear, __version__="0.4.0")
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: old)
    layer = grouped_layer(runtime)
    method = configured(runtime, artifact(tmp_path)).get_quant_method(layer, WO_A)
    with pytest.raises(ImportError, match=r"pqx_ext 0.4.0 Urtq1LinearPlan has no grouped; install pqx-ext>=0.4.1"):
        method.create_weights(layer, K, [GROUPS * N], K, GROUPS * N, torch.bfloat16)

    class Bound:                                                     # a pybind11 class shows its signature only in the docstring
        def __init__(self):
            """__init__(self: m.Urtq1MoePlan, limit: float, reference: bool = False) -> None"""

    monkeypatch.setattr("inspect.signature", lambda cls: (_ for _ in ()).throw(ValueError("no signature")))
    with pytest.raises(ImportError, match="Urtq1MoePlan has no round_expert_bf16;"):
        ops.require_keywords(SimpleNamespace(Urtq1MoePlan=Bound), "Urtq1MoePlan")
    Bound.__init__.__doc__ = "__init__(self: m.Urtq1MoePlan, limit: float, reference: bool = False, round_expert_bf16: bool = True) -> None"
    ops.require_keywords(SimpleNamespace(Urtq1MoePlan=Bound), "Urtq1MoePlan")


FFN, ROLES, REFERENCE, PARTIAL = "layers.0.ffn.experts", ("w1", "w3", "w2"), "moe_reference_boundaries", "moe_tp_fp32_partial"


@pytest.fixture
def moe(runtime, monkeypatch, tmp_path):
    """routed(token) -> (config, layer, method, tensors) of three URTQ1 experts with different rates."""
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: _native.extension(linear=GroupedLinear))
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))

    def routed(token, *, plain=(), expert_map=None, limit=10.0, joins=True, **moe_config):
        names = {f"{FFN}.{e}.{r}": 1 + e / 2 for e in range(3) for r in ROLES}
        data = groups() | fixed()
        for i, (n, rate) in enumerate(names.items()):
            data |= floats(f"{n}.weight", 128, 128) if n in plain else payload(n, 128, 128, rate, seed=i)
        leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)} | {n: descriptor(r) for n, r in names.items() if n not in plain}
        cfg = configured(runtime, artifact(tmp_path, data, leaves, tokens=("per_expert_mixed_k", *((token,) if token else ()))))
        cfg.joins_moe_fp32, layer = joins, runtime.experts(num_experts=3, topk=3, expert_map=expert_map)
        layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = ROLES
        layer.swiglu_limit = limit
        vars(layer.moe_config).update(moe_config)
        return cfg, layer, tensors({k: v for k, v in data.items() if k.startswith(FFN)})

    return routed


def fill(cfg, layer, stored, width=128, local=3):
    method = cfg.get_quant_method(layer, FFN)
    method.create_weights(layer, local, 128, width, torch.bfloat16)
    for key, value in stored.items():
        e, role, kind = key.removeprefix(FFN + ".").split(".", 2)
        name = ("w2_" if role == "w2" else "w13_") + kind.replace("ext.trellis", "urtq1_trellis")
        param = getattr(layer, name)
        param.weight_loader(param=param, loaded_weight=value, weight_name=name, shard_id=role, expert_id=int(e))
    cfg.get_quant_method(grouped_layer(SimpleNamespace(linear=sys.modules["vllm.model_executor.layers.linear"])), WO_A)
    method.process_weights_after_loading(layer)
    return method


def expert_sum(stored, x, ids, weights, token):
    """model.py, MoE.forward: complete experts in the order of their IDs. w is applied before w2 and never after it."""
    matrix = lambda e, r: _native.matrix(*(stored[f"{FFN}.{e}.{r}.{s}"] for s in ("ext.trellis", "su", "sv")))
    cast = lambda t: t.to(torch.bfloat16).float()
    out = torch.zeros(x.shape)
    for t, row in enumerate(x):
        for e, w in sorted(zip(ids[t].tolist(), weights[t].tolist())):
            gate, up = cast(row.float() @ matrix(e, "w1")).clamp(max=10), cast(row.float() @ matrix(e, "w3")).clamp(-10, 10)
            y = cast(w * (torch.nn.functional.silu(gate) * up)) @ matrix(e, "w2")
            out[t] += cast(y) if token == REFERENCE else y
    return out


@pytest.mark.parametrize("token", [None, REFERENCE, PARTIAL])
def test_mixed_rate_experts_keep_the_declared_boundaries(moe, token):
    cfg, layer, stored = moe(token)
    method = fill(cfg, layer, stored)
    plan = method._urtq_handle.plan
    assert (plan.reference, plan.rounds) == {None: (False, True), REFERENCE: (True, True), PARTIAL: (True, False)}[token]
    x = (torch.randn(4, 128, generator=torch.Generator().manual_seed(3)) * 3).to(torch.bfloat16)
    ids = torch.tensor([[2, 0, 1], [1, 2, 0], [0, 1, 2], [2, 1, 0]])
    weights = torch.tensor([[0.7, 0.5, 0.3], [0.9, 0.2, 0.4], [0.5, 0.5, 0.5], [1.1, 0.3, 0.1]])
    got = method.apply(layer, x, weights, ids)
    if token is None:
        assert got.dtype == torch.bfloat16
        return
    assert got.dtype == torch.float32 and torch.equal(got, expert_sum(stored, x, ids, weights, token))
    for change in (lambda: (x.half(), weights, ids), lambda: (x.float(), weights, ids)):
        with pytest.raises(ValueError, match="expected BF16 input"):
            method.apply(layer, *change())


def test_terms_are_added_in_the_order_of_the_expert_ids(moe, monkeypatch):
    """2^24, 1 and -2^24 add to 0 in this order and to 1 in the order of the routes."""
    cfg, layer, stored = moe(REFERENCE)
    method = fill(cfg, layer, stored)
    terms = {0: 2.0 ** 24, 1: 1.0, 2: -2.0 ** 24}
    monkeypatch.setattr(method._urtq_handle.plan, "expert", lambda x, local, w: torch.full((128,), terms[local]))
    x, share = torch.ones(1, 128, dtype=torch.bfloat16), torch.ones(1, 3)
    assert not method.apply(layer, x, share, torch.tensor([[2, 0, 1]])).any() and not method.apply(layer, x, share, torch.tensor([[1, 2, 0]])).any()


@pytest.mark.parametrize("case, match", [
    (dict(limit=None), "needs gated silu with a limit of 10"), (dict(limit=8.0), "needs gated silu with a limit of 10"),
    (dict(activation="gelu_tanh", limit=None), "needs gated silu"), (dict(in_dtype=torch.float16), "needs BF16 inputs"),
    (dict(joins=False), "needs a model that adds the expert sums in FP32"),
    (dict(plain={f"{FFN}.1.{r}" for r in ROLES}), "only URTQ1 experts have these BF16 boundaries"),
    (dict(plain={f"{FFN}.1.w2"}), "only URTQ1 experts have these BF16 boundaries"),
    (dict(plain={f"{FFN}.{e}.{r}" for e in range(3) for r in ROLES}), "only URTQ1 experts have these BF16 boundaries")])
@pytest.mark.parametrize("token", [REFERENCE, PARTIAL])
def test_a_boundary_that_a_method_cannot_keep_is_refused_before_a_claim(moe, case, match, token):
    cfg, layer, _ = moe(token, **case)
    with pytest.raises(ValueError, match=match):
        cfg.get_quant_method(layer, FFN)
    assert not cfg._claimed_leaves


def test_a_split_expert_has_no_reference_boundary(moe):
    cfg, layer, _ = moe(REFERENCE, tp_size=2, intermediate_size_per_partition=64)
    with pytest.raises(ValueError, match="rounds complete expert outputs, and a TP rank holds a part of each"):
        cfg.get_quant_method(layer, FFN)
    assert not cfg._claimed_leaves


def test_partial_sums_of_two_tensor_ranks_add_up(moe):
    x = (torch.randn(3, 128, generator=torch.Generator().manual_seed(4)) * 3).to(torch.bfloat16)
    ids, weights = torch.tensor([[2, 0, 1]] * 3), torch.tensor([[0.7, 0.5, 0.3]] * 3)
    parts = []
    for rank in range(2):
        cfg, layer, stored = moe(PARTIAL, tp_size=2, tp_rank=rank, intermediate_size_per_partition=64)
        parts.append(fill(cfg, layer, stored, width=64).apply(layer, x, weights, ids))
    assert all(p.dtype == torch.float32 for p in parts)
    assert torch.allclose(sum(parts), expert_sum(stored, x, ids, weights, PARTIAL), rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="partial sums need an FP32 output"):
        ops.pqx_urtq1_moe_fwd(x, ids, weights, layer._pqx_urtq1_plans[0].plan_id)


def test_an_expert_rank_keeps_its_own_experts_only(moe):
    cfg, layer, stored = moe(REFERENCE, expert_map=[-1, 0, 1])
    method = fill(cfg, layer, stored, local=2)
    remote = {k for k in stored if k.startswith(f"{FFN}.0.")}
    assert cfg._remote_keys.keys() == remote and not remote & cfg.written_keys.keys()
    with pytest.raises(ValueError, match="which another expert rank keeps"):
        cfg.record_write(next(iter(remote)), "elsewhere")
    x, ids, weights = torch.ones(1, 128, dtype=torch.bfloat16), torch.tensor([[2, 0, 1]]), torch.tensor([[0.7, 0.5, 0.3]])
    here = [[2, 1]], [[0.7, 0.3]]
    assert torch.equal(method.apply(layer, x, weights, ids), expert_sum(stored, x, *map(torch.tensor, here), REFERENCE))
    empty = moe(REFERENCE, expert_map=[-1, -1, -1])
    out = fill(*empty, local=0).apply(empty[1], x, weights, ids)
    assert out.dtype == torch.float32 and not out.any()


class Source:
    """A table that keeps one read, as RowTable does, and gives each row its own ID."""

    owner, rows, dim = "layers.0.engram.embed_tokens", 100, 4

    def __init__(self):
        self.open, self.ended, self.broken = None, [], False

    def start(self, row_ids, first_head=0):
        assert self.open is None, "the slabs still belong to an older read"
        self.heads, self.open = (first_head, row_ids.size(1)), row_ids.clone()
        return self.open

    def finish(self, ticket, out):
        assert ticket is self.open
        self.open = None
        out.copy_(ticket[..., None].expand_as(out))

    def cancel(self, ticket):
        assert ticket is self.open
        self.open = None
        self.ended.append(ticket)
        if self.broken:
            raise OSError("the read had failed")


@pytest.fixture
def engram(monkeypatch):
    """layer(tp, rank) -> (layer, source, steps) on a minimal copy of vLLM's Engram layer."""
    def layer(tp=1, rank=0, prefix="language_model.model.layers.0.engram", rows=100):
        for name, attrs in {"vllm": {}, "vllm.compilation": {}, "vllm.distributed": {
                "get_tensor_model_parallel_world_size": lambda: tp, "get_tensor_model_parallel_rank": lambda: rank},
                "vllm.compilation.breakable_cudagraph": {"eager_break_during_capture": lambda fn: breaks.append(fn.__name__) or fn,
                                                         "BreakableCUDAGraphCapture": SimpleNamespace(is_active=lambda: layer.capturing)}}.items():
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
            vars(sys.modules[name]).update(attrs)

        class Engram(torch.nn.Module):
            def __init__(self, layout, index, *, prefix):
                super().__init__()
                self.embed_tokens = self._create_embedding(layout, index)
                self.staged_rows = torch.zeros(8, self.embed_tokens.part_n_hash_cols, 4)

            def embed(self, hash_ids):
                return self._ready_rows(hash_ids.shape[0])

        source, steps, breaks[:] = Source(), dsv41.Steps(), []
        layout = SimpleNamespace(num_embeddings=(rows,), head_dim=4, max_ngram_size=4, n_heads=2)
        return dsv41.tiered_engram(Engram, {source.owner: source}, steps)(layout, 0, prefix=prefix), source, steps

    breaks, layer.capturing = [], False
    layer.breaks = breaks
    return layer


@pytest.mark.parametrize("prefix", ["layers.0.engram", "model.layers.0.engram", "language_model.model.layers.0.engram"])
@pytest.mark.parametrize("tp, rank", [(1, 0), (2, 0), (2, 1)])
def test_tiered_engram(engram, tp, rank, prefix):
    layer, source, steps = engram(tp, rank, prefix)
    assert not list(layer.parameters()) and steps.layers == [layer]
    ids, part = torch.randint(0, 100, (3, 6)), 6 // tp
    steps.begin()
    layer.prepare_embeddings(ids)
    assert torch.equal(layer.embed(ids)[..., 0], ids[:, rank * part:(rank + 1) * part].float())
    assert source.heads == (rank * part, part) and engram.breaks == ["prepare_embeddings", "_publish"]


def test_a_graph_capture_reads_no_hash_id(engram):
    """The GPU has only recorded the hash kernel then, so the IDs are what the memory held before. The replay runs it."""
    layer, source, steps = engram(2, 1)
    ids = torch.full((3, 6), 2 ** 62)
    steps.begin()
    engram.capturing = True
    layer.prepare_embeddings(ids)
    assert (layer.embed(ids) == -1).all() and source.heads == (3, 3)
    engram.capturing = False
    ids.random_(0, 100)
    steps.begin()
    layer.prepare_embeddings(ids)
    assert torch.equal(layer.embed(ids)[..., 0], ids[:, 3:].float())


def test_tiered_engram_refuses_another_table(engram):
    with pytest.raises(ValueError, match="6 hash heads for 4 ranks"):
        engram(4, 3)
    with pytest.raises(ValueError, match="no Engram source"):
        engram(prefix="model.layers.7.engram")
    with pytest.raises(ValueError, match="rows and width"):
        engram(rows=99)


def test_a_dead_step_leaves_nothing_for_the_next_one(engram):
    """The next step has as many tokens as the dead one, so a count alone could not tell their rows apart."""
    layer, source, steps = engram()
    old, new = torch.zeros(3, 6, dtype=torch.long), torch.randint(1, 100, (3, 6))
    steps.begin()
    layer.prepare_embeddings(old)                                    # the step dies before the layer reads its rows
    steps.begin()
    assert source.open is None and len(source.ended) == 1
    with pytest.raises(ValueError, match="no request for 3 tokens of step 2, only 0 of step None"):
        layer.embed(old)
    layer.prepare_embeddings(new)
    assert torch.equal(layer.embed(new)[..., 0], new.float())
    layer.prepare_embeddings(old)                                    # a second start in one step also ends the first read
    layer.prepare_embeddings(new)
    assert torch.equal(layer.embed(new)[..., 0], new.float()) and len(source.ended) == 2


@pytest.mark.parametrize("change, match", [("tokens", "no request for 2 tokens of step 1, only 3 of step 1"),
                                           ("step", "no request for 3 tokens of step 2, only 3 of step 1")])
def test_rows_of_another_request_are_ended_and_refused(engram, change, match):
    layer, source, steps = engram()
    ids = torch.randint(0, 100, (3, 6))
    steps.begin()
    layer.prepare_embeddings(ids)
    if change == "step":
        steps.number += 1                                            # a replay whose start was lost
    source.broken = True                                             # the reads have ended, so their error blocks nothing
    with pytest.raises(ValueError, match=match):
        layer.embed(ids[:2] if change == "tokens" else ids)
    assert source.open is None and layer._ticket is None
    layer.prepare_embeddings(ids)
    assert torch.equal(layer.embed(ids)[..., 0], ids.float())


def test_the_model_state_opens_each_step():
    calls, steps = [], dsv41.Steps()

    class State:
        def prepare_inputs(self, batch, requests):
            return calls.append(("inputs", steps.number)) or {"x": batch}

        def prepare_dummy_inputs(self, num_reqs, num_tokens):
            return calls.append(("dummy", steps.number)) or {}

    state = dsv41.step_state(State, steps)()
    assert state.prepare_inputs(1, 2) == {"x": 1} and state.prepare_dummy_inputs(1, num_tokens=2) == {} and state.prepare_inputs(1, 2)
    assert calls == [("inputs", 1), ("dummy", 2), ("inputs", 3)]     # the step is open before vLLM prepares its inputs
