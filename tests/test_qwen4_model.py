"""CPU unit tests for clean-room Qwen4 registration, ROCm aliasing, and native pqx-1.0 model loading."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from _checkpoint import MODEL
from _qwen4 import SMALL_TEXT_CONFIG, fake_ngram_ext, write_native_qwen4_checkpoint
import vllm_pqx
from test_release import seal
from vllm_pqx import qwen4_model as qm, qwen4_ple as ple, release, tiering, spec, stacked_linear

GB = 1 << 30


def _read_shard_weights(path):
    from safetensors.torch import load_file
    return list(load_file(str(path)).items())


def _install_fake_qwen4_backend(runtime, *, backend="nvidia", amd_seven_arg=False,
                                fused_ple_kv=True, use_amd_ops=False):
    """Build faithful minimal upstream vllm.models.qwen4_exp.{backend}.{model,ple_layer} stubs."""
    class FakeLinear(runtime.linear.ColumnParallelLinear):
        def __init__(self, in_f, out_f, *, quant_config=None, prefix=""):
            super().__init__()
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                for name in ("urtq1_trellis", "su", "sv"):
                    self.register_parameter(name, nn.Parameter(torch.zeros(1), requires_grad=False))
            else:
                self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.bfloat16))
            self.loaded_shard_ids = {}

    class FakeMerged(runtime.linear.MergedColumnParallelLinear):
        def __init__(self, in_f, out_f, *, quant_config=None, prefix=""):
            super().__init__()
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            self.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.bfloat16))
            self.loaded_shard_ids = {}

    class FakeVocab(runtime.embedding):
        def __init__(self, num_embeddings, embedding_dim, *, quant_config=None, prefix="", **_kw):
            super().__init__()
            self.embedding_dim = embedding_dim
            self.weight = nn.Parameter(torch.zeros(num_embeddings, embedding_dim, dtype=torch.bfloat16))
            if quant_config is not None:
                self.quant_method = quant_config.get_quant_method(self, prefix)

        def forward(self, input_ids):
            return torch.nn.functional.embedding(input_ids, self.weight)

    class FakeHead(runtime.head):
        def __init__(self, num_embeddings, embedding_dim, *args, quant_config=None, prefix="", **_kw):
            super().__init__()
            self.org_vocab_size = self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.received_quant_config = quant_config
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                for name in ("urtq1_trellis", "su", "sv"):
                    self.register_parameter(name, nn.Parameter(torch.zeros(1), requires_grad=False))
            else:
                self.weight = nn.Parameter(torch.zeros(num_embeddings, embedding_dim, dtype=torch.bfloat16))

    class FakeNGram(nn.Module):
        if backend == "nvidia":
            def compute_ngram_ids(self, input_ids, query_start_loc, ngram_context, output=None):
                ids = self.ngram_embedding.ngram_ids_cpu(
                    input_ids.cpu(), query_start_loc.cpu(), ngram_context.cpu(), eos_token=self.eos_token_id
                ).to(input_ids.device)
                if output is not None:
                    output.copy_(ids)
                    return output
                return ids

    ple_mod = runtime.module(f"vllm.models.qwen4_exp.{backend}.ple_layer", Qwen4ExpNGramEmbedding=FakeNGram)

    class FakeRegistry:
        @staticmethod
        def register_processor(*_a, **_kw):
            return lambda cls: cls

    class BaseCausalLM(nn.Module):
        hf_to_vllm_mapper = runtime.mapper({"model.language_model.": "model."})

        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            qcfg = vllm_config.quant_config
            p = f"{prefix}." if prefix else ""
            self.model = nn.Module()
            self.model.embed_tokens = model_mod.VocabParallelEmbedding(
                cfg.vocab_size, cfg.hidden_size, quant_config=None, prefix=f"{p}model.embed_tokens",
            )
            self.model.layers = nn.ModuleList([nn.Module(), nn.Module(), nn.Module()])

            # Layer 0: GDN auxiliary tensors + in_proj_ba + HC stacked raw.
            l0 = self.model.layers[0]
            l0.linear_attn = nn.Module()
            l0.linear_attn.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
            l0.linear_attn.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
            l0.linear_attn.in_proj_ba = FakeMerged(
                cfg.hidden_size, 2 * cfg.linear_num_value_heads,
                quant_config=qcfg, prefix=f"{p}model.layers.0.linear_attn.in_proj_ba",
            )
            l0.attn_hyper_connection = nn.Module()
            l0.attn_hyper_connection.input_mix_weight_down_block_inject = FakeMerged(
                cfg.hidden_size * cfg.hc_count, cfg.hc_lowrank + cfg.hc_count,
                quant_config=None, prefix=f"{p}model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
            )

            # Layer 1: GDN auxiliary tensors + PLE layer.
            l1 = self.model.layers[1]
            l1.linear_attn = nn.Module()
            l1.linear_attn.A_log = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
            l1.linear_attn.dt_bias = nn.Parameter(torch.zeros(cfg.linear_num_value_heads, dtype=torch.bfloat16))
            l1.ple = nn.Module()
            if fused_ple_kv:
                l1.ple.kv_proj = FakeMerged(
                    cfg.ple_embed_dim, 2 * cfg.hidden_size,
                    quant_config=qcfg, prefix=f"{p}model.layers.1.ple.kv_proj",
                )
            else:
                l1.ple.key_proj = FakeLinear(
                    cfg.ple_embed_dim, cfg.hidden_size,
                    quant_config=qcfg, prefix=f"{p}model.layers.1.ple.key_proj",
                )
                l1.ple.value_proj = FakeLinear(
                    cfg.ple_embed_dim, cfg.hidden_size,
                    quant_config=qcfg, prefix=f"{p}model.layers.1.ple.value_proj",
                )
            ple_prefix = f"{p}model.layers.1.ple.ple_embedding"
            if backend == "amd" and amd_seven_arg:
                l1.ple.ple_embedding = ple_mod.Qwen4ExpNGramEmbedding(
                    cfg, cfg.ple_embed_dim, 0, 64, 8, ple_prefix, "ple_layer_0",
                )
            elif backend == "amd":
                l1.ple.ple_embedding = ple_mod.Qwen4ExpNGramEmbedding(
                    cfg, cfg.ple_embed_dim, 0, 64, ple_prefix, "ple_layer_0",
                )
            else:
                l1.ple.ple_embedding = ple_mod.Qwen4ExpNGramEmbedding(
                    cfg, cfg.ple_embed_dim, 0, 64, prefix=ple_prefix, quant_config=qcfg,
                )

            # Layer 2: quantized dense linear.
            l2 = self.model.layers[2]
            l2.self_attn = nn.Module()
            l2.self_attn.q_proj = FakeLinear(
                128, 128, quant_config=qcfg, prefix=f"{p}model.layers.2.self_attn.q_proj",
            )

            # LM head: intentionally omit quant_config on AMD to test injection.
            if backend == "amd":
                self.lm_head = model_mod.ParallelLMHead(128, 128, prefix=f"{p}lm_head")
            else:
                self.lm_head = model_mod.ParallelLMHead(128, 128, quant_config=qcfg, prefix=f"{p}lm_head")

            self._qcfg = qcfg
            self._prefix = p

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            emb = self.model.embed_tokens(input_ids)
            ple_mod_inst = self.model.layers[1].ple.ple_embedding
            qsl, ctx = kwargs["query_start_loc"], kwargs["ngram_context"]
            ple_out = ple_mod_inst(input_ids, qsl, ctx)
            return emb, ple_out

        def load_weights(self, weights):
            loaded = set()
            qcfg = self._qcfg
            p = self._prefix
            for key, tensor in weights:
                leaf_name, suffix = spec.split_tensor_key(key)
                leaf = qcfg._raw_leaves[leaf_name]
                if leaf.quant_format == "urtq1":
                    dest_suffix = "urtq1_trellis" if suffix in ("ext.trellis", "trellis") else suffix
                    qcfg.record_write(key, f"{leaf.name}.{dest_suffix}")
                    loaded.add(f"{leaf.name}.{dest_suffix}")
                elif leaf_name.endswith(".in_proj_b"):
                    mod = self.get_submodule("model.layers.0.linear_attn.in_proj_ba")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(0)
                    loaded.add(f"{p}model.layers.0.linear_attn.in_proj_ba.weight")
                elif leaf_name.endswith(".in_proj_a"):
                    mod = self.get_submodule("model.layers.0.linear_attn.in_proj_ba")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(1)
                    loaded.add(f"{p}model.layers.0.linear_attn.in_proj_ba.weight")
                elif leaf_name.endswith(".input_mix_weight_down"):
                    mod = self.get_submodule("model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(0)
                    loaded.add(f"{p}model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight")
                elif leaf_name.endswith(".block_inject_weight"):
                    mod = self.get_submodule("model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(1)
                    loaded.add(f"{p}model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight")
                elif leaf_name.endswith(".key_proj") and fused_ple_kv:
                    mod = self.get_submodule("model.layers.1.ple.kv_proj")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(0)
                    loaded.add(f"{p}model.layers.1.ple.kv_proj.weight")
                elif leaf_name.endswith(".value_proj") and fused_ple_kv:
                    mod = self.get_submodule("model.layers.1.ple.kv_proj")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(1)
                    loaded.add(f"{p}model.layers.1.ple.kv_proj.weight")
                else:
                    dest = leaf.name + key[len(leaf.raw_name):]
                    mod_path, _, param_name = dest.rpartition(".")
                    mod = self.get_submodule(mod_path.removeprefix(p)) if mod_path.removeprefix(p) else self
                    getattr(mod, param_name).data.copy_(tensor)
                    loaded.add(dest)
            return loaded

    class BaseCondGen(nn.Module):
        hf_to_vllm_mapper = runtime.mapper({
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        })

        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.language_model = BaseCausalLM(vllm_config=vllm_config, prefix="language_model")

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

        def load_weights(self, weights):
            return self.language_model.load_weights(weights)

    model_mod = runtime.module(
        f"vllm.models.qwen4_exp.{backend}.model",
        VocabParallelEmbedding=FakeVocab,
        ParallelLMHead=FakeHead,
        Qwen4ExpForCausalLM=BaseCausalLM,
        Qwen4ExpForConditionalGeneration=BaseCondGen,
        MULTIMODAL_REGISTRY=FakeRegistry,
        Qwen3VLMultiModalProcessor=object,
        Qwen4ExpProcessingInfo=object,
        Qwen3VLDummyInputsBuilder=object,
    )
    if use_amd_ops:
        assert backend == "amd"
    return model_mod, ple_mod


def test_cold_import_is_torch_and_vllm_free():
    code = """
import sys
import vllm_pqx
assert callable(vllm_pqx.register)
blocked = {"torch", "vllm", "pqx_ext", "numpy", "safetensors"}
assert not blocked & set(sys.modules), blocked & set(sys.modules)
"""
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-B", "-S", "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(src)})


def test_register_wires_qwen4_cuda_and_rocm_aliases(runtime, monkeypatch):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})

    # Simulate stock vllm-rocm with qwen4_exp registered but qwen4_moe missing.
    class FakeQwen4ExpConfig:
        model_type = "qwen4_exp"

    class FakeQwen4ExpTextConfig:
        model_type = "qwen4_exp_text"

    cfg_registry = {"qwen4_exp": FakeQwen4ExpConfig, "qwen4_exp_text": FakeQwen4ExpTextConfig}
    registered_auto = {}

    class FakeAutoConfig:
        @staticmethod
        def register(model_type, cls, exist_ok=False):
            assert exist_ok is True and cls.model_type == model_type
            registered_auto[model_type] = cls

    runtime.module("vllm.transformers_utils.config", _CONFIG_REGISTRY=cfg_registry)
    runtime.module("vllm.transformers_utils.configs.qwen4_exp",
                   Qwen4ExpConfig=FakeQwen4ExpConfig, Qwen4ExpTextConfig=FakeQwen4ExpTextConfig)
    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(CONFIG_MAPPING={}, AutoConfig=FakeAutoConfig))

    registered_models = []
    sys.modules["vllm"].ModelRegistry = SimpleNamespace(
        register_model=lambda arch, target: registered_models.append((arch, target))
    )
    runtime.module(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_rocm=lambda: True, is_cuda=lambda: False, is_cuda_alike=lambda: True),
    )

    vllm_pqx.register()
    vllm_pqx.register()  # Idempotent.

    assert runtime.registered == [("pqx", runtime.config)]
    assert len(spec._AUXILIARY_GROUPS) == 30
    assert "model.language_model.layers.0.linear_attn" in spec._AUXILIARY_GROUPS
    assert "model.language_model.layers.3.linear_attn" not in spec._AUXILIARY_GROUPS
    assert stacked_linear._REGISTRY[qm.QSA] == qm.make_qsa_stacked_spec()
    assert cfg_registry["qwen4_moe"] is FakeQwen4ExpConfig
    assert cfg_registry["qwen4_moe_text"] is FakeQwen4ExpTextConfig
    assert set(registered_auto) == {"qwen4_moe", "qwen4_moe_text"}
    assert registered_models == [
        ("Qwen4MoeForConditionalGeneration", "vllm_pqx.qwen4_model:PqxQwen4ExpForConditionalGeneration"),
        ("Qwen4ExpForConditionalGeneration", "vllm_pqx.qwen4_model:PqxQwen4ExpForConditionalGeneration"),
        ("Qwen4ExpForCausalLM", "vllm_pqx.qwen4_model:PqxQwen4ExpForCausalLM"),
        ("Qwen4ExpMTP", "vllm_pqx.qwen4_model:PqxQwen4ExpMTP"),
        ("DeepseekV41ForCausalLM", "vllm_pqx.dsv41_model:PqxDeepseekV41ForCausalLM"),
        ("DeepseekV41ForConditionalGeneration", "vllm_pqx.dsv41_model:PqxDeepseekV41ForCausalLM"),
    ]


def test_backend_selection_and_fail_closed(runtime, monkeypatch):
    qm.build_qwen4_model_classes.cache_clear()
    for flags, expected in (
        (dict(is_rocm=lambda: True, is_xpu=lambda: False, is_tpu=lambda: False), "amd"),
        (dict(is_rocm=lambda: False, is_xpu=lambda: False, is_tpu=lambda: False), "nvidia"),
    ):
        runtime.module("vllm.platforms", current_platform=SimpleNamespace(**flags))
        assert qm._qwen4_backend() == expected

    for bad in (dict(is_xpu=lambda: True), dict(is_tpu=lambda: True)):
        runtime.module("vllm.platforms", current_platform=SimpleNamespace(**bad))
        with pytest.raises(NotImplementedError, match="CUDA and ROCm only"):
            qm._qwen4_backend()

    # ROCm never falls back to nvidia when amd backend module is absent.
    with pytest.raises(RuntimeError, match="ROCm"):
        qm._qwen4_modules("amd")


def test_qsa_four_way_stacked_linear_registration(runtime, tmp_path, monkeypatch):
    from _checkpoint import dense, write

    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_stacked_linears()  # Idempotent.

    class Qwen4ExpQSAQKVIndexerLinear(runtime.linear.QKVParallelLinear):
        num_kv_head_replicas = 1

    parent = "model.layers.3.self_attn"
    bf16 = ("BF16", [128, 128], bytes(128 * 128 * 2))
    data = (
        dense(f"{parent}.q_proj", k=3)
        | dense(f"{parent}.k_proj", k=3)
        | dense(f"{parent}.v_proj", k=3)
        | {f"{parent}.indexer.index_qk_proj.weight": bf16}
    )
    write(tmp_path, data)
    cfg = runtime.config.from_config(json.loads((tmp_path / "config.json").read_text())["quantization_config"])
    cfg.maybe_update_config(str(tmp_path))
    method = cfg.get_quant_method(Qwen4ExpQSAQKVIndexerLinear(), f"{parent}.qkv_proj")
    assert isinstance(method, runtime.method)
    assert [leaf.name for leaf in method.leaf_specs] == [
        f"{parent}.q_proj", f"{parent}.k_proj", f"{parent}.v_proj", f"{parent}.indexer.index_qk_proj",
    ]
    assert method.partition_modes == ("column", "kv", "kv", "replicated")
    cfg.verify_complete_consumption()


@pytest.mark.parametrize("backend,amd_seven_arg,fused_ple_kv", [
    ("nvidia", False, True),
    ("amd", False, True),
    ("amd", True, False),
])
def test_native_qwen4_end_to_end_uma_and_discrete(runtime, tmp_path, monkeypatch, backend, amd_seven_arg, fused_ple_kv):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=SMALL_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()
    _install_fake_qwen4_backend(runtime, backend=backend, amd_seven_arg=amd_seven_arg, fused_ple_kv=fused_ple_kv)
    runtime.module(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_rocm=lambda: backend == "amd", is_cuda=lambda: backend == "nvidia"),
    )

    ckpt = tmp_path / "ckpt_native_pqx"
    write_native_qwen4_checkpoint(ckpt, text_config=SMALL_TEXT_CONFIG, include_visual=True, include_mtp=True)
    assert not (ckpt / "derived_manifest_provenance.json").exists()

    def load_model(*, topology, enforce_eager, kv_bytes=None, util=0.9, language_model_only=True,
                   include_visual=True, ckpt_dir=ckpt):
        qcfg = runtime.config.from_config(json.loads((ckpt_dir / "config.json").read_text())["quantization_config"])
        qcfg.packed_modules_mapping.update({
            "in_proj_ba": ["in_proj_b", "in_proj_a"],
            "kv_proj": ["key_proj", "value_proj"],
        })
        qcfg.maybe_update_config(str(ckpt_dir))
        cond_cls, _ = qm.build_qwen4_model_classes()
        qcfg.apply_vllm_mapper(cond_cls.hf_to_vllm_mapper)
        mc = SimpleNamespace(
            model=str(ckpt_dir),
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(**SMALL_TEXT_CONFIG),
            enforce_eager=enforce_eager,
            max_model_len=2048,
            multimodal_config=SimpleNamespace(language_model_only=language_model_only),
        )
        vllm_cfg = SimpleNamespace(
            quant_config=qcfg,
            model_config=mc,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, pipeline_parallel_size=1,
                enable_expert_parallel=False, use_sequence_parallel_moe=False,
            ),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_bytes, gpu_memory_utilization=util),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
        )
        model = cond_cls(vllm_config=vllm_cfg)
        model._pqx_ple_topology = topology
        model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.ext = fake_ngram_ext()
        model.load_weights(_read_shard_weights(ckpt_dir / MODEL))
        return model, qcfg

    # 1. UMA 128 GB (Spark / Strix Halo) with enforce_eager=False & kv_bytes=None -> auto resident + CUDA graphs OK!
    uma_128 = tiering.HostTopology(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    m_uma, qcfg_uma = load_model(topology=uma_128, enforce_eager=False)
    assert m_uma._pqx_ple_decision.mode == "resident"
    assert m_uma._pqx_embed_decision.mode == "resident"
    if backend == "amd":
        assert m_uma.language_model.lm_head.received_quant_config is qcfg_uma
    qcfg_uma.verify_complete_consumption(m_uma, require_writes=True)

    tokens = torch.tensor([4, 5, 1, 7, 8], dtype=torch.long)
    qsl = torch.tensor([0, 3, 5], dtype=torch.long)
    ctx = torch.tensor([[2, 3], [6, 7]], dtype=torch.long)
    emb_uma, ple_uma = m_uma(tokens, torch.arange(5), query_start_loc=qsl, ngram_context=ctx)
    m_uma.close()

    # 2. Discrete 16 GB (RX 9070 XT) with enforce_eager=True & kv_bytes=None -> auto pinned_host PLE + host_ram embed!
    rx_16 = tiering.HostTopology(False, 3 * GB, 42 * GB, device_total_bytes=16 * GB)
    m_rx, qcfg_rx = load_model(topology=rx_16, enforce_eager=True)
    assert m_rx._pqx_ple_decision.mode == "streaming"
    assert m_rx._pqx_ple_decision.active_transport == "pinned_host"
    assert m_rx._pqx_embed_decision.mode == "host_ram"
    qcfg_rx.verify_complete_consumption(m_rx, require_writes=True)
    emb_rx, ple_rx = m_rx(tokens, torch.arange(5), query_start_loc=qsl, ngram_context=ctx,
                          input_ids_cpu=tokens, query_start_loc_cpu=qsl, ngram_context_cpu=ctx)
    assert torch.equal(emb_rx, emb_uma) and torch.equal(ple_rx, ple_uma)
    m_rx.close()

    # 3. Discrete 16 GB without enforce_eager must fail closed before graph capture.
    with pytest.raises(ValueError, match="CUDA graph capture needs resident PLE"):
        load_model(topology=rx_16, enforce_eager=False)

    # 4. Explicit PQX_EMBED_MODE=resident override respected on 16 GB discrete GPU.
    monkeypatch.setenv("PQX_EMBED_MODE", "resident")
    m_res_embed, _ = load_model(topology=rx_16, enforce_eager=True)
    assert m_res_embed._pqx_embed_decision.mode == "resident"
    m_res_embed.close()
    monkeypatch.delenv("PQX_EMBED_MODE")

    # 5. Text-only checkpoint (no visual weights) refuses language_model_only=False with clear guidance.
    text_only = tmp_path / "ckpt_text_only"
    write_native_qwen4_checkpoint(text_only, text_config=SMALL_TEXT_CONFIG, include_visual=False, include_mtp=False)
    with pytest.raises(ValueError, match="--language-model-only"):
        load_model(topology=uma_128, enforce_eager=False, language_model_only=False, ckpt_dir=text_only)

    # 6. PQX_ALLOW_CUDAGRAPH=0 with enforce_eager=False refuses startup.
    monkeypatch.setenv("PQX_ALLOW_CUDAGRAPH", "0")
    with pytest.raises(ValueError, match="PQX_ALLOW_CUDAGRAPH=0 requires enforce_eager"):
        load_model(topology=uma_128, enforce_eager=False)
    monkeypatch.delenv("PQX_ALLOW_CUDAGRAPH")

    # 7. Partial or stale CPU prefetch tuples fail closed.
    m_stream, _ = load_model(topology=rx_16, enforce_eager=True)
    with pytest.raises(ValueError, match="partial CPU prefetch tuple"):
        m_stream(tokens, torch.arange(5), query_start_loc=qsl, ngram_context=ctx, input_ids_cpu=tokens)
    stale_tokens = tokens.clone()
    stale_tokens[0] += 1
    with pytest.raises(ValueError, match="stale CPU prefetch input"):
        m_stream(tokens, torch.arange(5), query_start_loc=qsl, ngram_context=ctx,
                 input_ids_cpu=stale_tokens, query_start_loc_cpu=qsl, ngram_context_cpu=ctx)
    m_stream.close()

    # 8. On AMD 7-arg build, buffered PyTorch n-gram ID fallback matches CPU hash bit-for-bit.
    if backend == "amd" and amd_seven_arg:
        m_buf, _ = load_model(topology=uma_128, enforce_eager=True)
        ple_mod = m_buf.language_model.model.layers[1].ple.ple_embedding
        out = torch.empty((tokens.numel(), ple_mod.ngram_heads), dtype=torch.int64)
        got_ids = ple_mod._compute_ngram_ids_buffered(tokens, qsl, ctx, out)
        want_ids = ple_mod.ngram_embedding.ngram_ids_cpu(tokens, qsl, ctx, eos_token=ple_mod.eos_token_id)
        assert torch.equal(got_ids, want_ids)
        m_buf.close()

    # 9. Low gpu_memory_utilization (e.g. 0.30 on a 120 GB UMA Spark with 100 GB pre-load free) must not
    # subtract OS/other-process memory from vLLM's requested budget (matches vLLM unrequested = init_free - requested).
    vllm_cfg_low_util = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(**SMALL_TEXT_CONFIG), max_model_len=256),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.30),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    spark_post = tiering.HostTopology(True, 87 * GB, 87 * GB, device_total_bytes=120 * GB)
    kv_est = qm._estimate_kv_bytes(vllm_cfg_low_util, spark_post, pre_load_free=100 * GB)
    # requested = 36 GB, pre_load_free = 100 GB -> unrequested = 64 GB -> headroom = 87 - 64 - 1 (min_kv) - 1 (margin) = 21 GB >= 10 GB PLE!
    ple_dec = tiering.select_ple_placement(spark_post, ple_bytes=10 * GB, kv_bytes=kv_est)
    assert ple_dec.mode == "resident", ple_dec
    # Tight util=0.15 (requested = 18 GB, body = 13 GB -> remaining 5 GB < 10 GB PLE) still streams safely.
    vllm_cfg_tight = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(**SMALL_TEXT_CONFIG), max_model_len=256),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.15),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    kv_tight = qm._estimate_kv_bytes(vllm_cfg_tight, spark_post, pre_load_free=100 * GB)
    assert tiering.select_ple_placement(spark_post, ple_bytes=10 * GB, kv_bytes=kv_tight).mode == "streaming"


def test_qwen4_raw_destination_uses_singleton_mapped_key(runtime, tmp_path):
    from _checkpoint import NAME, configured, dense, write

    cfg = configured(runtime, write(tmp_path, dense() | {"a.expert_bias": ("BF16", [16], bytes(32))}))
    cfg.apply_vllm_mapper(runtime.mapper({"a.expert_bias": "b.bias"}))
    leaf = cfg._raw_leaves["a"]
    assert leaf.mapped_key == "b.bias"
    assert qm._raw_destination(cfg, "a.expert_bias", leaf) == ("b.bias", None)

    mod = nn.Module()
    mod.b = nn.Module()
    mod.b.register_parameter("bias", nn.Parameter(torch.zeros(16, dtype=torch.bfloat16)))
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    for k in dense():
        cfg.record_write(k, k.replace(".ext.trellis", ".urtq1_trellis"))
    qm.record_raw_weights(cfg, ["a.expert_bias"], {"b.bias"}, model=mod)
    cfg.verify_complete_consumption(mod, require_writes=True)


def test_qwen4_host_ram_defers_uva_canary_until_post_load_and_refuses_cpu_ids_in_capture(monkeypatch):
    from vllm_pqx import ops

    dev0 = torch.device("cuda", 0)
    bind_snapshots = []

    def _spy_uva(owner, weight, target_device, *, freeze=False):
        bind_snapshots.append((weight.detach().clone(), target_device, freeze))
        return "view"

    monkeypatch.setattr(ops, "register_custom_ops", lambda: None)
    monkeypatch.setattr(ops, "ensure_host_ram_uva_view", _spy_uva)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _PinnedParam(nn.Parameter):
        def is_pinned(self, device=None):
            return True

    embed = nn.Module()
    embed.register_parameter("weight", _PinnedParam(torch.zeros((8, 16), dtype=torch.bfloat16), requires_grad=False))

    # 1. Pre-load allocation helper must NOT call ensure_host_ram_uva_view on uninitialized zeros.
    qm._allocate_host_ram_embedding(embed, copy=False, pin=True)
    assert bind_snapshots == []

    # 2. Simulate checkpoint weight loading, then post-load definitive bind: MUST run canary/bind on loaded bytes
    #    even though weight was already CPU + pinned (no pin-state early return).
    loaded = torch.arange(8 * 16, dtype=torch.bfloat16).reshape(8, 16)
    embed.weight.data.copy_(loaded)
    qm._host_ram_embedding(embed, copy=True, target_device=dev0, device_provider=lambda: dev0)
    assert len(bind_snapshots) == 1
    assert torch.equal(bind_snapshots[0][0], loaded)
    assert bind_snapshots[0][1] == dev0 and bind_snapshots[0][2] is True

    # 3. Forward refuses CPU input_ids during CUDA/HIP graph capture or real torch.compile(fullgraph=True).
    cpu_ids = torch.tensor([0, 3], dtype=torch.int64)
    monkeypatch.setattr(ops, "_capturing_device", lambda d: True)
    with pytest.raises(RuntimeError, match="refuses CPU input_ids"):
        embed(cpu_ids)
    monkeypatch.setattr(ops, "_capturing_device", lambda d: False)
    # Restore real torch.cuda.is_available so TorchDynamo does not probe CUDA on CPU-only torch builds.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        compiled_embed = torch.compile(lambda x: embed(x), backend="eager", fullgraph=True)
        with pytest.raises(Exception, match="refuses CPU input_ids"):
            compiled_embed(cpu_ids)
    finally:
        torch._dynamo.reset()


def test_qwen4_uva_ple_graph_gates_amd_bypass_and_trusted_input_validation(runtime, monkeypatch, tmp_path):
    from vllm_pqx import ops, qwen4_ple as ple, tiering

    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=SMALL_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()

    ckpt_dir = tmp_path / "ckpt_uva_gates"
    write_native_qwen4_checkpoint(ckpt_dir, text_config=SMALL_TEXT_CONFIG, include_visual=False, include_mtp=False)

    ext = fake_ngram_ext()
    _install_fake_qwen4_backend(runtime, backend="amd", amd_seven_arg=True, fused_ple_kv=True)
    runtime.module("vllm.platforms", current_platform=SimpleNamespace(
        is_rocm=lambda: True, is_cuda=lambda: False, is_cuda_alike=lambda: True,
    ))
    cond_cls, _ = qm.build_qwen4_model_classes()

    def _make_vllm_cfg(enforce_eager=False):
        qcfg = runtime.config.from_config(json.loads((ckpt_dir / "config.json").read_text())["quantization_config"])
        qcfg.packed_modules_mapping.update({
            "in_proj_ba": ["in_proj_b", "in_proj_a"],
            "kv_proj": ["key_proj", "value_proj"],
        })
        qcfg.maybe_update_config(str(ckpt_dir))
        qcfg.apply_vllm_mapper(cond_cls.hf_to_vllm_mapper)
        hf_text = SimpleNamespace(**SMALL_TEXT_CONFIG)
        return qcfg, SimpleNamespace(
            quant_config=qcfg,
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1,
                                            enable_expert_parallel=False, use_sequence_parallel_moe=False),
            model_config=SimpleNamespace(model=str(ckpt_dir), enforce_eager=enforce_eager,
                                         hf_config=SimpleNamespace(), hf_text_config=hf_text, max_model_len=256,
                                         multimodal_config=SimpleNamespace(language_model_only=True)),
            cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.9),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            lora_config=None,
            speculative_config=None,
        )

    # 1. Gate 1: PQX_PLE_SOURCE=file / rdma still refuse enforce_eager=False; UMA streaming refuses enforce_eager=False.
    for bad_src in ("file", "rdma"):
        monkeypatch.setenv("PQX_PLE_SOURCE", bad_src)
        _, vcfg = _make_vllm_cfg(enforce_eager=False)
        with pytest.raises(ValueError, match="cannot run under CUDA graphs"):
            cond_cls(vllm_config=vcfg)
    monkeypatch.delenv("PQX_PLE_SOURCE")

    uma_topo = tiering.HostTopology(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    rx_topo = tiering.HostTopology(False, 3 * GB, 42 * GB, device_total_bytes=16 * GB)
    monkeypatch.setattr(qm, "detect_host_topology", lambda **kw: uma_topo)
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for env_k, env_v in (("PQX_PLE_MODE", "streaming"), ("PQX_PLE_SOURCE", "pinned_ram")):
        monkeypatch.setenv(env_k, env_v)
        _, vcfg = _make_vllm_cfg(enforce_eager=False)
        with pytest.raises(ValueError, match="unified/unknown memory"):
            cond_cls(vllm_config=vcfg)
        monkeypatch.delenv(env_k)
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 2. Gate 1 + Gate 2 + Gate 3 positive admission: discrete GPU (is_uma=False) with enforce_eager=False
    #    admits pinned_host UVA PLE when table binds UVA on CUDA (supports_cuda_graph == True), and fails closed
    #    post-bind if resolved table does NOT support CUDA graphs!
    def _run_discrete_graph_load(*, ple_mode_override=None, bind_supports_graph=True):
        _, vcfg = _make_vllm_cfg(enforce_eager=False)
        m = cond_cls(vllm_config=vcfg)
        m._pqx_ple_topology = rx_topo
        if ple_mode_override is not None:
            m._pqx_ple_mode = ple_mode_override
        tbl = m.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
        tbl.ext = ext
        # Simulate CUDA execution device on head_bias without needing a real GPU on CPU tests.
        orig_head_bias = tbl.head_bias

        def _fake_bind(sidecar_path, *, config=None, mapped_owner=None, ple_embedding=None, placement=None, **kw):
            assert placement is not None and placement.active_transport == "pinned_host"
            if config is not None:
                config.mark_sidecar_bound(mapped_owner, tbl.layout.tensor_keys)
            tbl._bind_companions(ple_embedding, torch.device("cpu"))
            tbl._bound = True
            tbl._closed = False
            if bind_supports_graph:
                tbl._uva_view = torch.empty((1, 1), dtype=torch.int16)
                tbl._fd = None
            else:
                tbl._uva_view = None
                tbl._fd = 999  # Simulate non-UVA fallback -> supports_cuda_graph=False!

        monkeypatch.setattr(tbl, "bind_streaming_sidecar", _fake_bind)
        monkeypatch.setattr(qm, "_host_ram_embedding", lambda embed, **kw: None)
        # Expose device.type == "cuda" for Gate 3 pre-bind check while keeping real Tensor for _bind_companions.
        orig_load = m.load_weights
        del orig_load
        # Patch head_bias property just on this table's attribute before load_weights runs Gate 3.
        tbl._buffers["head_bias"] = SimpleNamespace(
            device=torch.device("cuda", 0), is_meta=False, shape=orig_head_bias.shape,
            dtype=orig_head_bias.dtype, copy_=lambda src: None,
        )
        m.load_weights(_read_shard_weights(ckpt_dir / MODEL))
        tbl._buffers["head_bias"] = orig_head_bias
        tbl._fd = None
        return m

    m_ok = _run_discrete_graph_load(ple_mode_override="streaming", bind_supports_graph=True)
    assert m_ok._pqx_ple_decision.mode == "streaming"
    assert m_ok._pqx_ple_decision.active_transport == "pinned_host"
    m_ok.close()

    with pytest.raises(ValueError, match="resolved transport"):
        _run_discrete_graph_load(ple_mode_override="streaming", bind_supports_graph=False)

    # 3. AMD StreamingNGramMixin.forward routes UVA pinned PLE to table.forward_trusted (NEVER _amd_embed_op!)
    #    and validates malformed context / query_start_loc / tampered companions fail-closed before gathering!
    layout = ple.read_and_validate_ple_companions(ckpt_dir / "ngram_embedding.safetensors", SMALL_TEXT_CONFIG)
    resident = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    resident.load_from_sidecar(ckpt_dir / "ngram_embedding.safetensors", text_config=SMALL_TEXT_CONFIG)

    _, vcfg = _make_vllm_cfg(enforce_eager=True)
    model = cond_cls(vllm_config=vcfg)
    model._pqx_ple_topology = uma_topo
    ple_mod = model.language_model.model.layers[1].ple.ple_embedding
    ple_mod.ngram_embedding.ext = ext
    model.load_weights(_read_shard_weights(ckpt_dir / MODEL))
    table = ple_mod.ngram_embedding

    # Switch table into simulated UVA pinned-host state on CPU and install a canary spy on _amd_embed_op.
    amd_embed_calls = []
    ple_mod._amd_embed_op = lambda *a, **kw: amd_embed_calls.append(a)
    table._uva_view = resident.packed.clone()
    table._uva_table = resident.packed
    table._uva_binding_id = ""
    table.packed = torch.empty((0, layout.row_bytes // 2), dtype=torch.int16)
    orig_uva_op = ops.pqx_uva_embedding
    monkeypatch.setattr(
        ops,
        "pqx_uva_embedding",
        lambda ids, w, bid="", weight=None: w.index_select(0, ids.reshape(-1).long()).reshape(*ids.shape, w.shape[1]),
    )

    tokens = torch.tensor([4, 5, 1, 7, 8], dtype=torch.long)
    qsl = torch.tensor([0, 3, 5], dtype=torch.long)
    ctx = torch.tensor([[2, 3], [6, 7]], dtype=torch.long)
    want = resident(table.ngram_ids_cpu(tokens, qsl, ctx, eos_token=ple_mod.eos_token_id)).flatten(-2)
    got = ple_mod(tokens, qsl, ctx)
    assert torch.equal(got, want)
    assert amd_embed_calls == [], "AMD _amd_embed_op must NOT be called for UVA pinned-host PLE"

    # Malformed context width, too-few context rows, empty qsl for non-empty tokens, invalid qsl values,
    # lazy-neg inputs, replaced companion buffers, and in-place mutated companion values must ALL fail closed!
    with pytest.raises(ValueError, match="invalid ngram_context shape"):
        ple_mod(tokens, qsl, torch.zeros((2, 1), dtype=torch.long))
    with pytest.raises(ValueError, match="invalid ngram_context shape"):
        ple_mod(tokens, qsl, torch.zeros((1, 2), dtype=torch.long))
    with pytest.raises(ValueError, match="invalid query_start_loc"):
        ple_mod(tokens, torch.tensor([0], dtype=torch.long), ctx)
    for bad_qsl in (
        torch.tensor([1, 3, 5], dtype=torch.long),
        torch.tensor([0, 4, 2, 5], dtype=torch.long),
        torch.tensor([0, 3, 4], dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="invalid query_start_loc values"):
            ple_mod(tokens, bad_qsl, torch.zeros((bad_qsl.numel() - 1, 2), dtype=torch.long))
    with pytest.raises(ValueError, match="lazy-negative"):
        ple_mod(torch._neg_view(-tokens), qsl, ctx)
    orig_offsets = ple_mod.ngram_heads_offsets
    ple_mod.ngram_heads_offsets = orig_offsets.clone()
    with pytest.raises(ValueError, match="companion buffers changed"):
        ple_mod(tokens, qsl, ctx)
    ple_mod.ngram_heads_offsets = orig_offsets
    # In-place mutation of public companion buffer MUST fail closed on eager forward!
    ple_mod.ngram_heads_offsets.add_(table.spec.rows)
    try:
        with pytest.raises(ValueError, match="companion buffer values mutated"):
            ple_mod(tokens, qsl, ctx)
    finally:
        ple_mod.ngram_heads_offsets.sub_(table.spec.rows)

    # Real torch.compile(fullgraph=True) on StreamingNGramMixin.forward with UVA pinned PLE produces 0 graph breaks
    # AND uses private frozen _trusted_companions so mutating public ngram_heads_offsets cannot inject OOB/zero rows!
    from vllm_pqx import ring

    lib = torch.library.Library("vllm", "FRAGMENT")

    def _cpu_uva(ids, w_uva, binding_id="", weight=None):
        return w_uva.index_select(0, ids.reshape(-1).long()).reshape(*ids.shape, w_uva.shape[1])

    def _cpu_dec(packed, head_bias, k, row_dim, out_dtype):
        return ring._decode(packed, k, None, head_bias, row_dim, False, out_dtype, ext.ngram_dequant,
                            validate_heads=False)

    def _reg_op(name, fn, mutates_args, fake_impl):
        lib.define(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
        impl = _cpu_uva if name == "pqx_uva_embedding" else (_cpu_dec if name == "pqx_ple_decode" else fn)
        lib.impl(name, impl, "CPU")
        lib._register_fake(name, fake_impl)

    monkeypatch.setattr(ops, "pqx_uva_embedding", orig_uva_op)
    monkeypatch.setattr(ops, "_REGISTERED", False)
    runtime.module("vllm.utils.torch_utils", direct_register_custom_op=_reg_op)
    ops.register_custom_ops()
    saved_ext = table.ext
    table.ext = None
    try:
        graphs = []

        def _cap_backend(gm, inputs):
            graphs.append(gm.graph)
            return gm.forward

        compiled_ple = torch.compile(lambda a, b, c: ple_mod(a, b, c), backend=_cap_backend, fullgraph=True)
        got_c = compiled_ple(tokens, qsl, ctx)
        assert torch.equal(got_c, want)
        assert len(graphs) == 1
        assert amd_embed_calls == []
        # Even if public ngram_heads_offsets is mutated in-place after compile, private frozen _trusted_companions
        # keeps compiled hashing strictly in-bounds and exact!
        ple_mod.ngram_heads_offsets.add_(table.spec.rows)
        try:
            assert torch.equal(compiled_ple(tokens, qsl, ctx), want)
        finally:
            ple_mod.ngram_heads_offsets.sub_(table.spec.rows)
    finally:
        table.ext = saved_ext
        torch._dynamo.reset()
        lib._destroy()

    model.close()


def test_streaming_ngram_upstream_ids_opaque_custom_op_compile_and_companion_immunity(runtime, monkeypatch, tmp_path):
    """Upstream NVIDIA ple_ngram_ids routed through Dynamo-opaque torch.ops.vllm.pqx_ple_ngram_ids compiles
    with 0 graph breaks (even when the underlying kernel calls @functools.cache) and uses frozen _trusted_companions."""
    import functools
    from vllm_pqx import ops, ring

    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=SMALL_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()

    ckpt_dir = tmp_path / "ckpt_nvidia_opaque"
    write_native_qwen4_checkpoint(ckpt_dir, text_config=SMALL_TEXT_CONFIG, include_visual=False, include_mtp=False)

    ext = fake_ngram_ext()
    _install_fake_qwen4_backend(runtime, backend="nvidia", fused_ple_kv=True)
    runtime.module("vllm.platforms", current_platform=SimpleNamespace(
        is_rocm=lambda: False, is_cuda=lambda: True, is_cuda_alike=lambda: True,
    ))
    cond_cls, _ = qm.build_qwen4_model_classes()

    qcfg = runtime.config.from_config(json.loads((ckpt_dir / "config.json").read_text())["quantization_config"])
    qcfg.packed_modules_mapping.update({
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "kv_proj": ["key_proj", "value_proj"],
    })
    qcfg.maybe_update_config(str(ckpt_dir))
    qcfg.apply_vllm_mapper(cond_cls.hf_to_vllm_mapper)
    vcfg = SimpleNamespace(
        quant_config=qcfg,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1,
                                        enable_expert_parallel=False, use_sequence_parallel_moe=False),
        model_config=SimpleNamespace(model=str(ckpt_dir), enforce_eager=True,
                                     hf_config=SimpleNamespace(),
                                     hf_text_config=SimpleNamespace(**SMALL_TEXT_CONFIG), max_model_len=256,
                                     multimodal_config=SimpleNamespace(language_model_only=True)),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.9),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        lora_config=None,
        speculative_config=None,
    )

    layout = ple.read_and_validate_ple_companions(ckpt_dir / "ngram_embedding.safetensors", SMALL_TEXT_CONFIG)
    resident = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    resident.load_from_sidecar(ckpt_dir / "ngram_embedding.safetensors", text_config=SMALL_TEXT_CONFIG)

    @functools.cache
    def _untraceable_pdl_probe() -> bool:
        return True

    received_offsets = []

    def _fake_upstream_ple_ngram_ids(*, input_ids, query_start_loc, ngram_context, layer_multipliers,
                                     ngram_heads_vocab_sizes, ngram_heads_offsets, eos_token_id,
                                     heads_per_ngram, output):
        # Mirrors upstream vllm.models.qwen4_exp.common.ops.ple._ple_ngram_ids calling @functools.cache
        # current_platform.is_arch_support_pdl(), which crashes TorchDynamo unless isolated behind pqx_ple_ngram_ids.
        assert _untraceable_pdl_probe() is True
        received_offsets.append(ngram_heads_offsets)
        # Compute n-gram IDs strictly from the supplied companion tensors (proving mutated public buffers are ignored).
        base_ids = resident.ngram_ids_cpu(input_ids, query_start_loc, ngram_context, eos_token=eos_token_id)
        # Apply delta between supplied offsets and resident canonical offsets so any mutation would visibly corrupt IDs.
        canonical_offsets = torch.as_tensor(layout.adapter.head_offsets, dtype=torch.int64)
        output.copy_(base_ids + (ngram_heads_offsets - canonical_offsets))
        return output

    monkeypatch.setattr(ops, "_VLLM_PLE_NGRAM_IDS", _fake_upstream_ple_ngram_ids)

    model = cond_cls(vllm_config=vcfg)
    model._pqx_ple_topology = tiering.HostTopology(True, 96 * GB, 96 * GB, device_total_bytes=128 * GB)
    ple_mod = model.language_model.model.layers[1].ple.ple_embedding
    assert ple_mod._upstream_ids is True and ple_mod._has_vllm_ple_ngram_ids is True
    ple_mod.ngram_embedding.ext = ext
    model.load_weights(_read_shard_weights(ckpt_dir / MODEL))
    table = ple_mod.ngram_embedding

    # Switch table into simulated UVA pinned-host state on CPU and route _compute_ngram_ids through the opaque path.
    table._uva_view = resident.packed.clone()
    table._uva_table = resident.packed
    table._uva_binding_id = ""
    table.packed = torch.empty((0, layout.row_bytes // 2), dtype=torch.int16)
    monkeypatch.setattr(
        ple_mod, "_compute_ngram_ids",
        lambda input_ids, qsl, ctx, output=None: ple_mod._call_opaque_ple_ngram_ids(
            input_ids.reshape(-1), qsl, ctx, output=output,
        ),
    )

    tokens = torch.tensor([4, 5, 1, 7, 8], dtype=torch.long)
    qsl = torch.tensor([0, 3, 5], dtype=torch.long)
    ctx = torch.tensor([[2, 3], [6, 7]], dtype=torch.long)
    want = resident(table.ngram_ids_cpu(tokens, qsl, ctx, eos_token=ple_mod.eos_token_id)).flatten(-2)

    lib = torch.library.Library("vllm", "FRAGMENT")

    def _cpu_uva(ids, w_uva, binding_id="", weight=None):
        return w_uva.index_select(0, ids.reshape(-1).long()).reshape(*ids.shape, w_uva.shape[1])

    def _cpu_dec(packed, head_bias, k, row_dim, out_dtype):
        return ring._decode(packed, k, None, head_bias, row_dim, False, out_dtype, ext.ngram_dequant,
                            validate_heads=False)

    def _reg_op(name, fn, mutates_args, fake_impl):
        lib.define(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
        if name == "pqx_uva_embedding":
            impl = _cpu_uva
        elif name == "pqx_ple_decode":
            impl = _cpu_dec
        else:
            impl = fn
        lib.impl(name, impl, "CPU")
        lib._register_fake(name, fake_impl)

    monkeypatch.setattr(ops, "_REGISTERED", False)
    runtime.module("vllm.utils.torch_utils", direct_register_custom_op=_reg_op)
    ops.register_custom_ops()

    # Eager call via opaque helper + UVA path matches resident exactly and passes private _trusted_companions.
    monkeypatch.setattr(ops, "pqx_uva_embedding", _cpu_uva)
    assert torch.equal(ple_mod(tokens, qsl, ctx), want)
    assert received_offsets[-1] is table._trusted_companions[0]

    saved_ext = table.ext
    table.ext = None
    try:
        graphs = []

        def _cap_backend(gm, inputs):
            graphs.append(gm.graph)
            return gm.forward

        compiled_ple = torch.compile(lambda a, b, c: ple_mod(a, b, c), backend=_cap_backend, fullgraph=True)
        got_c = compiled_ple(tokens, qsl, ctx)
        assert torch.equal(got_c, want)
        assert len(graphs) == 1
        op_names = {str(n.target) for n in graphs[0].nodes if n.op == "call_function"}
        assert any("pqx_ple_ngram_ids" in name for name in op_names), op_names
        assert any("pqx_uva_embedding" in name for name in op_names), op_names
        assert any("pqx_ple_decode" in name for name in op_names), op_names

        # Mutate public ngram_heads_offsets in-place: eager fails closed, compiled stays bit-exact via private snapshot!
        ple_mod.ngram_heads_offsets.add_(table.spec.rows)
        try:
            with pytest.raises(ValueError, match="companion buffer values mutated"):
                ple_mod(tokens, qsl, ctx)
            received_offsets.clear()
            got_after_mut = compiled_ple(tokens, qsl, ctx)
            assert torch.equal(got_after_mut, want)
            assert len(received_offsets) == 1 and received_offsets[0] is table._trusted_companions[0]
        finally:
            ple_mod.ngram_heads_offsets.sub_(table.spec.rows)
    finally:
        table.ext = saved_ext
        torch._dynamo.reset()
        lib._destroy()

    model.close()


def test_an_rdma_mirror_is_the_sidecar_of_the_pinned_release(runtime, tmp_path, monkeypatch):
    """A mirror with one other trellis word has the same layout and companions, and PQX_RDMA_SHA256 can name its bytes."""
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    monkeypatch.setattr(tiering, "require_tier", lambda *a: None)
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=SMALL_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()
    _install_fake_qwen4_backend(runtime)
    runtime.module("vllm.platforms", current_platform=SimpleNamespace(is_rocm=lambda: False))
    runtime.module("vllm.config", get_current_vllm_config=lambda: SimpleNamespace(load_config=SimpleNamespace(load_format="pqx")))
    root, mount = tmp_path / "release", tmp_path / "mount"
    mount.mkdir()
    write_native_qwen4_checkpoint(root, text_config=SMALL_TEXT_CONFIG)
    monkeypatch.setenv(release.RELEASE_ENV, seal(root))
    monkeypatch.setenv(tiering.RDMA_ROOT_ENV, str(mount))
    monkeypatch.setenv(tiering.PLE_SOURCE_ENV, "rdma")
    good = (root / spec.SIDECAR_NGRAM).read_bytes()
    with open(root / spec.SIDECAR_NGRAM, "rb") as file:
        _, tensors, at = spec.read_header(file)
    for name, desc in tensors.items():
        if name.endswith(".trellis"):
            break
        at += desc["n_bytes"]
    other = bytearray(good)
    other[at + 2] ^= 1  # The first code word of row 0.
    other = bytes(other)

    def serve(mirror, digest):
        (mount / spec.SIDECAR_NGRAM).write_bytes(mirror)
        monkeypatch.setenv(tiering.RDMA_SHA256_ENV, digest) if digest else monkeypatch.delenv(tiering.RDMA_SHA256_ENV, raising=False)
        cfg = runtime.config.from_config(json.loads((root / "config.json").read_text())["quantization_config"])
        cfg.packed_modules_mapping.update({"in_proj_ba": ["in_proj_b", "in_proj_a"], "kv_proj": ["key_proj", "value_proj"]})
        cfg.maybe_update_config(str(root))
        cls, _ = qm.build_qwen4_model_classes()
        cfg.apply_vllm_mapper(cls.hf_to_vllm_mapper)
        engine = SimpleNamespace(
            quant_config=cfg, cache_config=SimpleNamespace(kv_cache_memory_bytes=1 << 20, gpu_memory_utilization=0.9),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=False,
                                            use_sequence_parallel_moe=False),
            model_config=SimpleNamespace(model=str(root), hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(**SMALL_TEXT_CONFIG),
                                         enforce_eager=True, max_model_len=2048, multimodal_config=SimpleNamespace(language_model_only=True)))
        model = cls(vllm_config=engine)
        model._pqx_ple_topology = tiering.HostTopology(True, GB, GB, rdma_store=tiering.probe_configured_rdma())
        table = model.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
        table.ext = fake_ngram_ext()
        model.load_weights(_read_shard_weights(root / MODEL))
        assert table.active_transport == "rdma"
        model.close()

    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="PQX_RDMA_SHA256 names another file than the pinned release"):
        serve(other, sha(other))
    with pytest.raises(ValueError, match="mirror sha256 mismatch"):
        serve(other, None)
    with pytest.raises(ValueError, match="mirror sha256 mismatch"):
        serve(other, sha(good))
    serve(good, None)
    serve(good, sha(good).upper())
