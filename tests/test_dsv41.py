"""DeepSeek-V4.1: grouped output projection, fixed tensors, artifact names, routed boundaries and tiered Engram rows."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from _checkpoint import configured, ple_table, shard
from _urtq1 import checkpoint, descriptor, payload, tensors, weight
from test_urtq1_runtime import ReferenceLinear, ReferenceMoe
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


class GroupedLinear(ReferenceLinear):
    """The grouped plan of pqx_ext: leaf i reads columns [i K, (i + 1) K) of x."""

    def __init__(self, *args, grouped=False):
        super().__init__(*args)
        assert grouped and 1 <= len(self.views) <= 4

    def result(self, x):
        return torch.cat([((part.float() * u.float()) @ code) * v.float()
                          for part, (_, u, v), code in zip(x.chunk(len(self.views), 1), self.views, self.codes)], dim=1)


@pytest.fixture
def ext(monkeypatch):
    made = SimpleNamespace(moe=[])

    def moe(*args, **kwargs):
        made.moe.append(kwargs)
        return ReferenceMoe(*args)

    module = SimpleNamespace(URTQ1_ABI_VERSION=1, Urtq1LinearPlan=GroupedLinear, Urtq1MoePlan=moe)
    monkeypatch.setattr(ops, "get_urtq_ext", lambda device: module)
    monkeypatch.setattr(ops, "urtq1_capture_bounds", lambda: ((1, 2), 8))
    return made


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
        assert {k for k in cfg.written_keys} == data.keys()          # a rank reads and checks the groups that it discards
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


# The Phase 3 gaps G1 to G13 against this tree
def test_two_engram_tables_and_components(runtime, tmp_path):        # G1 G2 G3 G4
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


def test_head_needs_an_explicit_untied_config(tmp_path):              # G6: the artifact names the head lm_head
    data = groups() | fixed() | payload("lm_head", 16, 32, 6) | floats("embed.weight", 32, 16)
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)} | {"lm_head": descriptor(6)}
    spec.load_and_validate_checkpoint(artifact(tmp_path, data, leaves))
    root = artifact(tmp_path, data, leaves)
    cfg = json.loads((root / "config.json").read_text())
    del cfg["tie_word_embeddings"]
    (root / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="explicitly false"):
        spec.load_and_validate_checkpoint(root)


def test_vision_router_bias(tmp_path):                               # G9
    gate = "layers.0.ffn.gate."
    data = groups() | fixed() | floats(gate + "weight", 4, 16) | floats(gate + "e_score_correction_bias", 4, tag="F32") | floats(gate + "bias_vl", 4, tag="F32")
    assert "layers.0.ffn.gate" in spec.load_and_validate_checkpoint(artifact(tmp_path, data)).leaves


@pytest.mark.parametrize("token", [False, True])
def test_routed_boundaries(runtime, ext, tmp_path, token):           # G13 and the audit item A2
    ffn, roles = "layers.0.ffn.experts", ("w1", "w3", "w2")
    names = [f"{ffn}.{e}.{r}" for e in range(2) for r in roles]
    data = groups() | fixed() | {k: v for i, n in enumerate(names) for k, v in payload(n, 128, 128, 2, seed=i).items()}
    leaves = {f"{WO_A}.g{g}": descriptor(rate) for g, rate in enumerate(RATES)} | {n: descriptor(2) for n in names}
    cfg = configured(runtime, artifact(tmp_path, data, leaves, tokens=("moe_reference_boundaries",) if token else ()))
    layer = runtime.experts()
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = roles
    if token:
        with pytest.raises(ValueError, match="needs clamped silu"):
            cfg.get_quant_method(layer, ffn)
    layer.swiglu_limit = 10.0
    method = cfg.get_quant_method(layer, ffn)
    c = layer.moe_config
    method.create_weights(layer, 2, 128, 128, torch.bfloat16)
    for key, value in tensors({k: v for k, v in data.items() if k.startswith(ffn)}).items():
        e, role, kind = key.removeprefix(ffn + ".").split(".", 2)
        name = ("w2_" if role == "w2" else "w13_") + kind.replace("ext.trellis", "urtq1_trellis")
        param = getattr(layer, name)
        param.weight_loader(param=param, loaded_weight=value, weight_name=name, shard_id=role, expert_id=int(e))
    cfg.get_quant_method(grouped_layer(runtime), WO_A)               # claims the other quantized leaves
    method.process_weights_after_loading(layer)
    assert ext.moe[-1] == ({"reference": True} if token else {}) and method.act_limit == 10.0 and c.activation == "silu"


class Source:
    owner, rows, dim = "layers.0.engram.embed_tokens", 100, 4

    def start(self, row_ids, first_head=0):
        self.heads = first_head, row_ids.size(1)
        return row_ids.clone()

    def finish(self, ticket, out):
        out.copy_(ticket[..., None].expand_as(out))


@pytest.mark.parametrize("tp, rank", [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_tiered_engram(monkeypatch, tp, rank):
    breaks = []
    for name, attrs in {"vllm": {}, "vllm.compilation": {}, "vllm.distributed": {
            "get_tensor_model_parallel_world_size": lambda: tp, "get_tensor_model_parallel_rank": lambda: rank},
            "vllm.compilation.breakable_cudagraph": {"eager_break_during_capture": lambda fn: breaks.append(fn.__name__) or fn}}.items():
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
        vars(sys.modules[name]).update(attrs)

    class Engram(torch.nn.Module):
        def __init__(self, layout, index, *, prefix):
            super().__init__()
            self.embed_tokens = self._create_embedding(layout, index)
            self.staged_rows = torch.zeros(8, self.embed_tokens.part_n_hash_cols, 4)

        def embed(self, hash_ids):
            return self._ready_rows(hash_ids.shape[0])

    layout = SimpleNamespace(num_embeddings=(100,), head_dim=4, max_ngram_size=4, n_heads=2)
    module = SimpleNamespace(Engram=Engram)
    source = Source()
    with dsv41.tiered_engram_layers(module, {source.owner: source}):
        if tp == 4:
            with pytest.raises(ValueError, match="6 hash heads for 4 ranks"):
                module.Engram(layout, 0, prefix="model.layers.0.engram")
            return
        layer = module.Engram(layout, 0, prefix="model.layers.0.engram")
        with pytest.raises(ValueError, match="no Engram source"):
            module.Engram(layout, 0, prefix="model.layers.7.engram")
        with pytest.raises(ValueError, match="rows and width"):
            module.Engram(SimpleNamespace(**{**vars(layout), "num_embeddings": (99,)}), 0, prefix="model.layers.0.engram")
    assert module.Engram is Engram and not list(layer.parameters())
    ids = torch.randint(0, 100, (3, 6))
    with pytest.raises(ValueError, match="no request"):
        layer.embed(ids)
    layer.prepare_embeddings(ids)
    with pytest.raises(ValueError, match="unread request"):
        layer.prepare_embeddings(ids)
    part = 6 // tp
    assert torch.equal(layer.embed(ids)[..., 0], ids[:, rank * part:(rank + 1) * part].float())
    assert source.heads == (rank * part, part) and breaks == ["prepare_embeddings", "_publish"]
    layer.prepare_embeddings(ids)
    with pytest.raises(ValueError, match="no request for 2"):
        layer.embed(ids[:2])
