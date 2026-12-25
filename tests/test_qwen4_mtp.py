"""Unit tests for clean-room Qwen4ExpMTP (BF16 + URTQ1 + mixed) speculative decoding support."""

import json
import struct
from types import SimpleNamespace

import pytest
import safetensors
import torch
from torch import nn

from _checkpoint import INDEX, MODEL, QCFG, dense, descriptors, shard
from _qwen4 import SMALL_TEXT_CONFIG, fake_ngram_ext, write_native_qwen4_checkpoint
from test_qwen4_model import _install_fake_qwen4_backend
from vllm_pqx import qwen4_model as qm
from vllm_pqx import qwen4_tiering as tiering
from vllm_pqx import spec, stacked_linear
from vllm_pqx.spec_ext import URTQ1_WEIGHT

GB = 1 << 30
MTP_D = 128
MTP_N_Q = 128
MTP_N_KV = 128
MTP_N_IDX = 128
MTP_INTER = 128
MTP_EXPERTS = 2
MTP_HC_COUNT = 4
MTP_HC_LOWRANK = 8

MTP_TEXT_CONFIG = dict(
    SMALL_TEXT_CONFIG,
    hidden_size=MTP_D,
    num_hidden_layers=3,
    mtp_num_hidden_layers=1,
    hc_count=MTP_HC_COUNT,
    hc_lowrank=MTP_HC_LOWRANK,
    num_experts=MTP_EXPERTS,
    moe_intermediate_size=MTP_INTER,
    shared_expert_intermediate_size=MTP_INTER,
)


def _bf16(shape, fill=0.125):
    t = torch.full(shape, fill, dtype=torch.bfloat16)
    return ("BF16", list(shape), bytes(t.contiguous().view(torch.uint8).numpy()))


def _read_shard_weights(path):
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        return [(key, f.get_tensor(key)) for key in f.keys()]


def _mtp_bf16_tensors(*, num_layers=1, packed_experts=True):
    """Build realistic BF16 mtp.* tensors matching Qwen4-35B-A3B layout."""
    d = MTP_D
    hc_h = d * MTP_HC_COUNT
    data = {
        "mtp.fc_embedding.weight": _bf16((d, d), 0.1),
        "mtp.fc_hidden.weight": _bf16((d, d), 0.2),
        "mtp.pre_fc_norm_embedding.weight": _bf16((d,), 1.0),
        "mtp.pre_fc_norm_hidden.weight": _bf16((hc_h,), 1.0),
        # Final HC mixer has use_combine=False (NO block_inject_weight).
        "mtp.hyper_connection_mixer.hc_norm.weight": _bf16((hc_h,), 1.0),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": _bf16((MTP_HC_LOWRANK, hc_h), 0.05),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": _bf16((hc_h, MTP_HC_LOWRANK), 0.05),
    }
    for i in range(num_layers):
        p = f"mtp.layers.{i}"
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            data[f"{p}.{hc}.hc_norm.weight"] = _bf16((hc_h,), 1.0)
            data[f"{p}.{hc}.input_mix_weight_down.weight"] = _bf16((MTP_HC_LOWRANK, hc_h), 0.1)
            data[f"{p}.{hc}.block_inject_weight.weight"] = _bf16((MTP_HC_COUNT, hc_h), 0.2)
            data[f"{p}.{hc}.input_mix_weight_up.weight"] = _bf16((hc_h, MTP_HC_LOWRANK), 0.1)
        data[f"{p}.self_attn.q_proj.weight"] = _bf16((MTP_N_Q, d), 0.1)
        data[f"{p}.self_attn.k_proj.weight"] = _bf16((MTP_N_KV, d), 0.1)
        data[f"{p}.self_attn.v_proj.weight"] = _bf16((MTP_N_KV, d), 0.1)
        data[f"{p}.self_attn.o_proj.weight"] = _bf16((d, MTP_N_Q), 0.1)
        data[f"{p}.self_attn.q_norm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.self_attn.k_norm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.self_attn.indexer.index_qk_proj.weight"] = _bf16((MTP_N_IDX, d), 0.1)
        data[f"{p}.self_attn.indexer.q_layernorm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.self_attn.indexer.k_layernorm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.mlp.gate.weight"] = _bf16((MTP_EXPERTS, d), 0.1)
        data[f"{p}.mlp.shared_expert_gate.weight"] = _bf16((1, d), 0.1)
        data[f"{p}.mlp.shared_expert.gate_proj.weight"] = _bf16((MTP_INTER, d), 0.1)
        data[f"{p}.mlp.shared_expert.up_proj.weight"] = _bf16((MTP_INTER, d), 0.1)
        data[f"{p}.mlp.shared_expert.down_proj.weight"] = _bf16((d, MTP_INTER), 0.1)
        if packed_experts:
            data[f"{p}.mlp.experts.gate_up_proj"] = _bf16((MTP_EXPERTS, 2 * MTP_INTER, d), 0.1)
            data[f"{p}.mlp.experts.down_proj"] = _bf16((MTP_EXPERTS, d, MTP_INTER), 0.1)
        else:
            for e in range(MTP_EXPERTS):
                data[f"{p}.mlp.experts.{e}.gate_proj.weight"] = _bf16((MTP_INTER, d), 0.1)
                data[f"{p}.mlp.experts.{e}.up_proj.weight"] = _bf16((MTP_INTER, d), 0.1)
                data[f"{p}.mlp.experts.{e}.down_proj.weight"] = _bf16((d, MTP_INTER), 0.1)
    return data


def _mtp_urtq1_tensors(*, num_layers=1, quantize_indexer=True):
    """Build URTQ1-quantized mtp.* tensors (all linears + routed experts URTQ1; optional BF16 indexer)."""
    d = MTP_D
    hc_h = d * MTP_HC_COUNT
    data = {
        "mtp.pre_fc_norm_embedding.weight": _bf16((d,), 1.0),
        "mtp.pre_fc_norm_hidden.weight": _bf16((hc_h,), 1.0),
        "mtp.hyper_connection_mixer.hc_norm.weight": _bf16((hc_h,), 1.0),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": _bf16((MTP_HC_LOWRANK, hc_h), 0.05),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": _bf16((hc_h, MTP_HC_LOWRANK), 0.05),
    }
    data |= dense("mtp.fc_embedding", k=3, d=d, n=d)
    data |= dense("mtp.fc_hidden", k=3, d=d, n=d)
    for i in range(num_layers):
        p = f"mtp.layers.{i}"
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            data[f"{p}.{hc}.hc_norm.weight"] = _bf16((hc_h,), 1.0)
            data[f"{p}.{hc}.input_mix_weight_down.weight"] = _bf16((MTP_HC_LOWRANK, hc_h), 0.1)
            data[f"{p}.{hc}.block_inject_weight.weight"] = _bf16((MTP_HC_COUNT, hc_h), 0.2)
            data[f"{p}.{hc}.input_mix_weight_up.weight"] = _bf16((hc_h, MTP_HC_LOWRANK), 0.1)
        data |= dense(f"{p}.self_attn.q_proj", k=3, d=d, n=MTP_N_Q)
        data |= dense(f"{p}.self_attn.k_proj", k=3, d=d, n=MTP_N_KV)
        data |= dense(f"{p}.self_attn.v_proj", k=3, d=d, n=MTP_N_KV)
        data |= dense(f"{p}.self_attn.o_proj", k=3, d=MTP_N_Q, n=d)
        data[f"{p}.self_attn.q_norm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.self_attn.k_norm.weight"] = _bf16((16,), 1.0)
        if quantize_indexer:
            data |= dense(f"{p}.self_attn.indexer.index_qk_proj", k=3, d=d, n=MTP_N_IDX)
        else:
            data[f"{p}.self_attn.indexer.index_qk_proj.weight"] = _bf16((MTP_N_IDX, d), 0.1)
        data[f"{p}.self_attn.indexer.q_layernorm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.self_attn.indexer.k_layernorm.weight"] = _bf16((16,), 1.0)
        data[f"{p}.mlp.gate.weight"] = _bf16((MTP_EXPERTS, d), 0.1)
        data[f"{p}.mlp.shared_expert_gate.weight"] = _bf16((1, d), 0.1)
        data |= dense(f"{p}.mlp.shared_expert.gate_proj", k=3, d=d, n=MTP_INTER)
        data |= dense(f"{p}.mlp.shared_expert.up_proj", k=3, d=d, n=MTP_INTER)
        data |= dense(f"{p}.mlp.shared_expert.down_proj", k=3, d=MTP_INTER, n=d)
        for e in range(MTP_EXPERTS):
            data |= dense(f"{p}.mlp.experts.{e}.gate_proj", k=3, d=d, n=MTP_INTER)
            data |= dense(f"{p}.mlp.experts.{e}.up_proj", k=3, d=d, n=MTP_INTER)
            data |= dense(f"{p}.mlp.experts.{e}.down_proj", k=3, d=MTP_INTER, n=d)
    return data


def _install_fake_qwen4_mtp_backend(runtime, *, backend):
    """Install synthetic vllm.models.qwen4_exp.{backend}.mtp mirroring stock vLLM 0.36 Qwen4ExpMTP."""
    # Ensure UnquantizedFusedMoEMethod exists for packed BF16 experts.
    class FakeUnquantizedFusedMoEMethod:
        def __init__(self, moe_config):
            self.moe = moe_config

    runtime.module(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
        UnquantizedFusedMoEMethod=FakeUnquantizedFusedMoEMethod,
    )

    class FakeLinear(runtime.linear.ColumnParallelLinear):
        def __init__(self, d, n, quant_config=None, prefix=""):
            super().__init__()
            self.prefix = prefix
            self.input_size, self.output_size = d, n
            self.has_bias = False
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                self.quant_method.create_weights(self, d, [n], d, n, torch.bfloat16)
            else:
                self.weight = nn.Parameter(torch.empty(n, d, dtype=torch.bfloat16))

        def load_shard(self, suffix, tensor, shard_id=None):
            if isinstance(self.quant_method, runtime.method):
                p = getattr(self, suffix)
                p.weight_loader(p, tensor, shard_id)
            else:
                self.weight.data.copy_(tensor)

        def forward(self, x):
            if isinstance(self.quant_method, runtime.method):
                # Synthetic forward returns shape-preserving tensor without CUDA kernels.
                return torch.zeros((*x.shape[:-1], self.output_size), dtype=x.dtype, device=x.device)
            return torch.nn.functional.linear(x, self.weight)

    class FakeQKV(runtime.linear.QKVParallelLinear):
        def __init__(self, d, q_n, kv_n, quant_config=None, prefix=""):
            super().__init__()
            self.prefix = prefix
            self.input_size, self.output_sizes = d, [q_n, kv_n, kv_n]
            self.has_bias = False
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                self.quant_method.create_weights(self, d, [q_n, kv_n, kv_n], d, q_n + 2 * kv_n, torch.bfloat16)
            else:
                self.weight = nn.Parameter(torch.empty(q_n + 2 * kv_n, d, dtype=torch.bfloat16))

    class Qwen4ExpQSAQKVIndexerLinear(runtime.linear.MergedColumnParallelLinear):
        num_kv_head_replicas = 1

        def __init__(self, qkv_proj, index_size, quant_config):
            super().__init__()
            self.prefix = qkv_proj.prefix
            self.input_size = qkv_proj.input_size
            self.output_sizes = [*qkv_proj.output_sizes, index_size]
            self.has_bias = False
            self.quant_method = quant_config.get_quant_method(self, self.prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                self.quant_method.create_weights(
                    self, self.input_size, self.output_sizes,
                    self.input_size, sum(self.output_sizes), torch.bfloat16,
                )
            else:
                self.weight = nn.Parameter(torch.empty(sum(self.output_sizes), self.input_size, dtype=torch.bfloat16))

    class FakeMerged(runtime.linear.MergedColumnParallelLinear):
        def __init__(self, d, sizes, quant_config=None, prefix=""):
            super().__init__()
            self.prefix = prefix
            self.input_size, self.output_sizes = d, list(sizes)
            self.has_bias = False
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, runtime.method):
                self.quant_method.create_weights(self, d, list(sizes), d, sum(sizes), torch.bfloat16)
            else:
                self.weight = nn.Parameter(torch.empty(sum(sizes), d, dtype=torch.bfloat16))

    class FakeHC(nn.Module):
        def __init__(self, hc_lowrank, hc_count, hc_h, use_combine=True):
            super().__init__()
            self.use_combine = use_combine
            self.hc_norm = nn.Module()
            self.hc_norm.weight = nn.Parameter(torch.empty(hc_h, dtype=torch.bfloat16))
            if use_combine:
                self.input_mix_weight_down_block_inject = FakeMerged(hc_h, [hc_lowrank, hc_count])
            else:
                self.input_mix_weight_down = FakeLinear(hc_h, hc_lowrank)
            self.input_mix_weight_up = FakeLinear(hc_lowrank, hc_h)

    class FakeIndexer(nn.Module):
        def __init__(self, d, idx_n, quant_config, prefix):
            super().__init__()
            self.index_qk_proj = FakeLinear(d, idx_n, quant_config=quant_config, prefix=f"{prefix}.index_qk_proj")
            self.q_layernorm = nn.Module()
            self.q_layernorm.weight = nn.Parameter(torch.empty(16, dtype=torch.bfloat16))
            self.k_layernorm = nn.Module()
            self.k_layernorm.weight = nn.Parameter(torch.empty(16, dtype=torch.bfloat16))

    class FakeQSAAttn(nn.Module):
        def __init__(self, d, quant_config, prefix):
            super().__init__()
            self.qkv_proj = FakeQKV(d, MTP_N_Q, MTP_N_KV, quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
            self.o_proj = FakeLinear(MTP_N_Q, d, quant_config=quant_config, prefix=f"{prefix}.o_proj")
            self.q_norm = nn.Module()
            self.q_norm.weight = nn.Parameter(torch.empty(16, dtype=torch.bfloat16))
            self.k_norm = nn.Module()
            self.k_norm.weight = nn.Parameter(torch.empty(16, dtype=torch.bfloat16))
            self.indexer = FakeIndexer(d, MTP_N_IDX, quant_config=quant_config, prefix=f"{prefix}.indexer")
            # Mirror stock vLLM 0.36: NVIDIA fuses indexer into 4-way qkv_proj when quant methods match; AMD never fuses.
            self.fuse_indexer_projection = (
                backend == "nvidia"
                and type(self.qkv_proj.quant_method) is type(self.indexer.index_qk_proj.quant_method)
            )
            if self.fuse_indexer_projection:
                self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(self.qkv_proj, MTP_N_IDX, quant_config)
                del self.indexer.index_qk_proj

    class FakeRoutedExperts(runtime.experts):
        def __init__(self, quant_config, prefix):
            super().__init__(num_experts=MTP_EXPERTS, topk=2)
            from vllm_pqx.moe import PqxMoEMethod
            self.layer_name = prefix
            self.quant_method = quant_config.get_quant_method(self, prefix) if quant_config else None
            if isinstance(self.quant_method, PqxMoEMethod):
                self.quant_method.create_weights(self, MTP_EXPERTS, MTP_D, MTP_INTER, torch.bfloat16)
            else:
                self.w13_weight = nn.Parameter(torch.empty(MTP_EXPERTS, 2 * MTP_INTER, MTP_D, dtype=torch.bfloat16))
                self.w2_weight = nn.Parameter(torch.empty(MTP_EXPERTS, MTP_D, MTP_INTER, dtype=torch.bfloat16))

        def load_weights(self, weights):
            for name, tensor in weights:
                if name == "gate_up_proj":
                    self.w13_weight.data.copy_(tensor)
                    yield "w13_weight"
                elif name == "down_proj":
                    self.w2_weight.data.copy_(tensor)
                    yield "w2_weight"
                else:
                    parts = name.split(".")
                    if len(parts) == 3 and parts[0].isdigit() and parts[2] == "weight":
                        e, proj = int(parts[0]), parts[1]
                        if proj == "down_proj":
                            self.w2_weight.data[e].copy_(tensor)
                            yield "w2_weight"
                        elif proj == "gate_proj":
                            self.w13_weight.data[e, :MTP_INTER].copy_(tensor)
                            yield "w13_weight"
                        elif proj == "up_proj":
                            self.w13_weight.data[e, MTP_INTER:].copy_(tensor)
                            yield "w13_weight"

    class FakeMoERunner(nn.Module):
        def __init__(self, quant_config, prefix):
            super().__init__()
            self.routed_experts = FakeRoutedExperts(quant_config, prefix)

        def load_weights(self, weights):
            for name in self.routed_experts.load_weights(weights):
                yield f"routed_experts.{name}"

    class FakeSharedExpert(nn.Module):
        def __init__(self, d, inter, quant_config, prefix):
            super().__init__()
            self.gate_up_proj = FakeMerged(d, [inter, inter], quant_config=quant_config, prefix=f"{prefix}.gate_up_proj")
            self.down_proj = FakeLinear(inter, d, quant_config=quant_config, prefix=f"{prefix}.down_proj")

    class FakeMoeBlock(nn.Module):
        def __init__(self, d, inter, quant_config, prefix):
            super().__init__()
            self.gate = FakeLinear(d, MTP_EXPERTS, quant_config=None, prefix=f"{prefix}.gate")
            self.shared_expert_gate = FakeLinear(d, 1, quant_config=None, prefix=f"{prefix}.shared_expert_gate")
            self.shared_expert = FakeSharedExpert(d, inter, quant_config=quant_config, prefix=f"{prefix}.shared_expert")
            self.experts = FakeMoERunner(quant_config, prefix=f"{prefix}.experts")

    class FakeDecoderLayer(nn.Module):
        def __init__(self, draft_vllm_config, prefix):
            super().__init__()
            qc = draft_vllm_config.quant_config
            cfg = draft_vllm_config.model_config.hf_text_config
            hc_h = cfg.hidden_size * cfg.hc_count
            self.attn_hyper_connection = FakeHC(cfg.hc_lowrank, cfg.hc_count, hc_h, use_combine=True)
            self.mlp_hyper_connection = FakeHC(cfg.hc_lowrank, cfg.hc_count, hc_h, use_combine=True)
            self.self_attn = FakeQSAAttn(cfg.hidden_size, qc, prefix=f"{prefix}.self_attn")
            self.mlp = FakeMoeBlock(cfg.hidden_size, cfg.moe_intermediate_size, qc, prefix=f"{prefix}.mlp")

    def _remap_mtp_weight_name(name):
        for p in ("model.language_model.", "language_model."):
            if name.startswith(p):
                name = name.removeprefix(p)
                break
        if name.startswith("mtp."):
            return name.replace("mtp.", "model.", 1)
        if name.startswith(("model.embed_tokens.", "lm_head.")):
            return name
        return None

    def _make_draft_vllm_config(vllm_config, mtp_start_layer_idx, num_mtp_layers):
        spec_cfg = vllm_config.speculative_config
        assert spec_cfg is not None and spec_cfg.draft_model_config is not None
        draft_mc = spec_cfg.draft_model_config
        from pathlib import Path
        raw = json.loads((Path(draft_mc.model) / "config.json").read_text())["quantization_config"]
        draft_qcfg = runtime.config.from_config(raw)
        draft_qcfg.packed_modules_mapping = dict(FakeQwen4ExpMTP.packed_modules_mapping)
        return SimpleNamespace(
            quant_config=draft_qcfg,
            model_config=draft_mc,
            parallel_config=vllm_config.parallel_config,
            speculative_config=spec_cfg,
            lora_config=getattr(vllm_config, "lora_config", None),
        )

    class FakePredictor(nn.Module):
        def __init__(self, *, vllm_config, prefix="mtp"):
            super().__init__()
            cfg = vllm_config.model_config.hf_text_config
            self.config = cfg
            self.hidden_size = cfg.hidden_size
            self.hc_count = cfg.hc_count
            self.mtp_start_layer_idx = cfg.num_hidden_layers
            self.num_mtp_layers = getattr(cfg, "mtp_num_hidden_layers", 1)
            self.embed_tokens = None
            draft_vllm_config = mtp_mod._make_draft_vllm_config(
                vllm_config, self.mtp_start_layer_idx, self.num_mtp_layers,
            )
            qc = draft_vllm_config.quant_config
            self.fc_embedding = FakeLinear(self.hidden_size, self.hidden_size, quant_config=qc,
                                           prefix=f"{prefix}.fc_embedding")
            self.fc_hidden = FakeLinear(self.hidden_size, self.hidden_size, quant_config=qc,
                                        prefix=f"{prefix}.fc_hidden")
            self.layers = nn.ModuleList([
                FakeDecoderLayer(draft_vllm_config, prefix=f"{prefix}.layers.{self.mtp_start_layer_idx + i}")
                for i in range(self.num_mtp_layers)
            ])
            self.pre_fc_norm_embedding = nn.Module()
            self.pre_fc_norm_embedding.weight = nn.Parameter(torch.empty(self.hidden_size, dtype=torch.bfloat16))
            self.pre_fc_norm_hidden = nn.Module()
            self.pre_fc_norm_hidden.weight = nn.Parameter(
                torch.empty(self.hidden_size * self.hc_count, dtype=torch.bfloat16)
            )
            self.hyper_connection_mixer = FakeHC(cfg.hc_lowrank, cfg.hc_count,
                                                 self.hidden_size * self.hc_count, use_combine=False)

        def embed_input_ids(self, input_ids):
            assert self.embed_tokens is not None
            return self.embed_tokens(input_ids)

        def forward(self, input_ids, positions, hidden_states, **kwargs):
            emb = self.embed_input_ids(input_ids)
            emb_proj = self.fc_embedding(emb)
            t = hidden_states.shape[0]
            # Mirror stock Qwen4ExpMultiTokenPredictor: 3D [T, hc_count, H] into fc_hidden!
            hs = self.fc_hidden(hidden_states.view(t, self.hc_count, self.hidden_size)).flatten(-2)
            return emb_proj, hs

    class FakeQwen4ExpMTP(nn.Module):
        packed_modules_mapping = {
            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
            "gate_up_proj": ["gate_proj", "up_proj"],
            "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
            "in_proj_ba": ["in_proj_b", "in_proj_a"],
            "input_mix_weight_down_block_inject": [
                "input_mix_weight_down", "block_inject_weight", "_input_mix_padding",
            ],
        }

        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            self.vllm_config = vllm_config
            self.quant_config = vllm_config.quant_config
            self.config = vllm_config.model_config.hf_text_config
            self.model = FakePredictor(vllm_config=vllm_config, prefix=f"{prefix}.mtp" if prefix else "mtp")
            self.lm_head = None

        @classmethod
        def is_unused_checkpoint_weight(cls, name):
            remapped = _remap_mtp_weight_name(name)
            return remapped is None or remapped.startswith(("lm_head.", "model.embed_tokens."))

        def embed_input_ids(self, input_ids):
            return self.model.embed_input_ids(input_ids)

        def forward(self, input_ids, positions, hidden_states, **kwargs):
            return self.model(input_ids, positions, hidden_states, **kwargs)

        def compute_logits(self, hidden_states, spec_step_idx=0):
            assert self.lm_head is not None
            return torch.nn.functional.linear(hidden_states, self.lm_head.weight) if hasattr(self.lm_head, "weight") \
                else torch.zeros((hidden_states.shape[0], self.config.vocab_size), dtype=hidden_states.dtype)

        def load_weights(self, weights):
            # Simulate stock AutoWeightsLoader: remap mtp.* -> model.*, run self.quant_config's checkpoint mapper
            # (second invocation tests idempotent _accept_remapped_urtq1!), then load into submodules.
            remapped = ((_remap_mtp_weight_name(k), v) for k, v in weights if not self.is_unused_checkpoint_weight(k))
            if self.quant_config is not None:
                remapped = self.quant_config.get_checkpoint_weight_mapper().apply(remapped)

            loaded = set()
            expert_streams = {}
            for key, tensor in remapped:
                # Route experts to MoERunner.load_weights.
                if ".mlp.experts." in key:
                    exp_prefix, _, rest = key.partition(".mlp.experts.")
                    expert_streams.setdefault(f"{exp_prefix}.mlp.experts", []).append((rest, tensor))
                    continue
                mod_path, _, suffix = key.rpartition(".")
                # Stacked HC down/inject -> input_mix_weight_down_block_inject.
                if mod_path.endswith((".attn_hyper_connection.input_mix_weight_down",
                                      ".mlp_hyper_connection.input_mix_weight_down")):
                    hc_parent = mod_path.rsplit(".", 1)[0]
                    mod = self.get_submodule(f"{hc_parent}.input_mix_weight_down_block_inject")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(0)
                    loaded.add(f"{hc_parent}.input_mix_weight_down_block_inject.weight")
                elif mod_path.endswith((".attn_hyper_connection.block_inject_weight",
                                        ".mlp_hyper_connection.block_inject_weight")):
                    hc_parent = mod_path.rsplit(".", 1)[0]
                    mod = self.get_submodule(f"{hc_parent}.input_mix_weight_down_block_inject")
                    mod.loaded_shard_ids.setdefault("weight", set()).add(1)
                    loaded.add(f"{hc_parent}.input_mix_weight_down_block_inject.weight")
                # Stacked self_attn qkv_proj (+ optional fused indexer).
                elif mod_path.endswith((".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj")):
                    attn_path, _, proj = mod_path.rpartition(".")
                    attn = self.get_submodule(attn_path)
                    qkv = attn.qkv_proj
                    sid = ({"q_proj": 0, "k_proj": 1, "v_proj": 2}[proj]
                           if attn.fuse_indexer_projection
                           else {"q_proj": "q", "k_proj": "k", "v_proj": "v"}[proj])
                    if isinstance(qkv.quant_method, runtime.method):
                        p = getattr(qkv, suffix)
                        p.weight_loader(p, tensor, sid)
                    else:
                        qkv.loaded_shard_ids.setdefault("weight", set()).add(sid)
                    loaded.add(f"{attn_path}.qkv_proj.{suffix}")
                elif mod_path.endswith(".self_attn.indexer.index_qk_proj"):
                    attn_path = mod_path.removesuffix(".indexer.index_qk_proj")
                    attn = self.get_submodule(attn_path)
                    if attn.fuse_indexer_projection:
                        qkv = attn.qkv_proj
                        if isinstance(qkv.quant_method, runtime.method):
                            p = getattr(qkv, suffix)
                            p.weight_loader(p, tensor, 3)
                        else:
                            qkv.loaded_shard_ids.setdefault("weight", set()).add(3)
                        loaded.add(f"{attn_path}.qkv_proj.{suffix}")
                    else:
                        mod = self.get_submodule(mod_path)
                        mod.load_shard(suffix, tensor)
                        loaded.add(key)
                # Stacked shared_expert gate_up_proj.
                elif mod_path.endswith((".shared_expert.gate_proj", ".shared_expert.up_proj")):
                    se_path, _, proj = mod_path.rpartition(".")
                    gu = self.get_submodule(f"{se_path}.gate_up_proj")
                    sid = 0 if proj == "gate_proj" else 1
                    if isinstance(gu.quant_method, runtime.method):
                        p = getattr(gu, suffix)
                        p.weight_loader(p, tensor, sid)
                    else:
                        gu.loaded_shard_ids.setdefault("weight", set()).add(sid)
                    loaded.add(f"{se_path}.gate_up_proj.{suffix}")
                else:
                    mod = self.get_submodule(mod_path)
                    if hasattr(mod, "load_shard"):
                        mod.load_shard(suffix, tensor)
                    else:
                        getattr(mod, suffix).data.copy_(tensor)
                    loaded.add(key)

            for exp_path, stream in expert_streams.items():
                runner = self.get_submodule(exp_path)
                for loaded_param in runner.load_weights(stream):
                    loaded.add(f"{exp_path}.{loaded_param}")
            return loaded

    mtp_mod = runtime.module(
        f"vllm.models.qwen4_exp.{backend}.mtp",
        _make_draft_vllm_config=_make_draft_vllm_config,
        _remap_mtp_weight_name=_remap_mtp_weight_name,
        Qwen4ExpMTP=FakeQwen4ExpMTP,
    )
    return mtp_mod


def _make_target_vllm_config(runtime, ckpt_dir, text_cfg, *, enforce_eager=False, speculative_config=None,
                             kv_bytes=None, util=0.9):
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
        hf_config=SimpleNamespace(tie_word_embeddings=False),
        hf_text_config=SimpleNamespace(**text_cfg),
        enforce_eager=enforce_eager,
        max_model_len=2048,
        multimodal_config=SimpleNamespace(language_model_only=True),
    )
    return cond_cls, qcfg, SimpleNamespace(
        quant_config=qcfg,
        model_config=mc,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=False, use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_bytes, gpu_memory_utilization=util),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=speculative_config,
    )


def _make_mtp_spec_cfg(ckpt_dir, text_cfg, *, method="mtp", num_speculative_tokens=1):
    draft_hf = SimpleNamespace(
        model_type="qwen4_exp_mtp",
        architectures=["Qwen4ExpMTP"],
        tie_word_embeddings=False,
        hc_mult=text_cfg["hc_count"],
        n_predict=text_cfg.get("mtp_num_hidden_layers", 1),
    )
    draft_mc = SimpleNamespace(
        model=str(ckpt_dir),
        hf_config=draft_hf,
        hf_text_config=SimpleNamespace(**text_cfg),
    )
    return SimpleNamespace(
        method=method,
        num_speculative_tokens=num_speculative_tokens,
        draft_model_config=draft_mc,
    )


def test_packed_bf16_experts_spec_validation_and_fail_closed(runtime, tmp_path):
    # Valid packed [E, 2*I, H] + [E, H, I] and transposed [E, H, 2*I] + [E, I, H] pass.
    for idx, (gu_shape, dn_shape) in enumerate((
        ((4, 32, 16), (4, 16, 16)),
        ((4, 16, 32), (4, 16, 16)),
    )):
        d = tmp_path / f"ok_{idx}"
        d.mkdir()
        body = {
            "mtp.layers.0.mlp.experts.gate_up_proj": _bf16(gu_shape),
            "mtp.layers.0.mlp.experts.down_proj": _bf16(dn_shape),
        }
        summary = {"quant_method": "pqx", "format_version": "1.0", "compat_profile": "pqx-1.0", "codebook": "none",
                   "bits": 16, "must_understand": []}
        (d / "config.json").write_text(json.dumps({"quantization_config": summary}))
        qcfg_doc = dict(summary, tensor_storage=descriptors(body))
        (d / QCFG).write_text(json.dumps(qcfg_doc))
        size = shard(d / MODEL, body)
        (d / INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": dict.fromkeys(body, MODEL)}))
        ck = spec.load_and_validate_checkpoint(d)
        assert "mtp.layers.0.mlp.experts" in ck.leaves
        from pathlib import Path
        from jsonschema import Draft202012Validator
        schema = json.loads((Path(__file__).resolve().parents[1] / "docs" / "pqx_config.schema.json").read_text())
        Draft202012Validator(schema).validate(qcfg_doc)

    # Bad geometry, bad dtype mismatch, and non-experts leaf fail closed.
    for idx, body in enumerate((
        {"mtp.layers.0.mlp.experts.gate_up_proj": _bf16((4, 30, 16)),
         "mtp.layers.0.mlp.experts.down_proj": _bf16((4, 16, 16))},
        {"mtp.layers.0.mlp.experts.gate_up_proj": _bf16((4, 32, 16)),
         "mtp.layers.0.mlp.experts.down_proj": ("F16", [4, 16, 16], bytes(4 * 16 * 16 * 2))},
        {"mtp.layers.0.mlp.other.gate_up_proj": _bf16((4, 32, 16)),
         "mtp.layers.0.mlp.other.down_proj": _bf16((4, 16, 16))},
    )):
        d = tmp_path / f"bad_{idx}"
        d.mkdir()
        summary = {"quant_method": "pqx", "format_version": "1.0", "compat_profile": "pqx-1.0", "codebook": "none"}
        (d / "config.json").write_text(json.dumps({"quantization_config": summary}))
        (d / QCFG).write_text(json.dumps(dict(summary, tensor_storage=descriptors(body))))
        size = shard(d / MODEL, body)
        (d / INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": dict.fromkeys(body, MODEL)}))
        with pytest.raises(ValueError):
            spec.load_and_validate_checkpoint(d)


def test_mtp_disabled_zero_overhead_and_missing_mtp_fails_closed(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=MTP_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()
    _install_fake_qwen4_backend(runtime, backend="nvidia")
    _install_fake_qwen4_mtp_backend(runtime, backend="nvidia")
    runtime.module("vllm.platforms", current_platform=SimpleNamespace(is_rocm=lambda: False, is_cuda=lambda: True))

    # 1. Checkpoint WITH mtp.* served with speculative_config=None -> mtp.* excluded (0 B overhead).
    ckpt_with = tmp_path / "with_mtp"
    write_native_qwen4_checkpoint(ckpt_with, text_config=MTP_TEXT_CONFIG, extra_tensors=_mtp_bf16_tensors())
    cond_cls, qcfg, vllm_cfg = _make_target_vllm_config(runtime, ckpt_with, MTP_TEXT_CONFIG, speculative_config=None)
    target = cond_cls(vllm_config=vllm_cfg)
    assert target._pqx_source[-1] == 0  # mtp_bytes == 0
    assert all(qcfg._excluded_leaves[n] == "mtp_excluded" for n in qcfg.checkpoint.leaves if n.startswith("mtp."))
    target._pqx_ple_topology = tiering.HostTopology(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    target.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.ext = fake_ngram_ext()
    target.load_weights(_read_shard_weights(ckpt_with / MODEL))
    qcfg.verify_complete_consumption(target, require_writes=True)
    target.close()

    # 2. Checkpoint WITHOUT mtp.* + speculative_config=MTP -> fails closed on BOTH target and draft!
    ckpt_no_mtp = tmp_path / "no_mtp"
    write_native_qwen4_checkpoint(ckpt_no_mtp, text_config=MTP_TEXT_CONFIG, include_mtp=False)
    spec_cfg = _make_mtp_spec_cfg(ckpt_no_mtp, MTP_TEXT_CONFIG)
    cond_cls, _, vllm_cfg_no = _make_target_vllm_config(runtime, ckpt_no_mtp, MTP_TEXT_CONFIG,
                                                        speculative_config=spec_cfg)
    with pytest.raises(ValueError, match="no active mtp\\.\\* weights"):
        cond_cls(vllm_config=vllm_cfg_no)
    mtp_cls = qm.build_qwen4_mtp_class()
    with pytest.raises(ValueError, match="no active mtp\\.\\* weights"):
        mtp_cls(vllm_config=vllm_cfg_no)

    # 3. Checkpoint with excluded_components=["mtp"] + speculative_config=MTP -> also fails closed!
    ckpt_excl = tmp_path / "excl_mtp"
    write_native_qwen4_checkpoint(ckpt_excl, text_config=MTP_TEXT_CONFIG, extra_tensors=_mtp_bf16_tensors(),
                                  excluded_components=("mtp",))
    spec_excl = _make_mtp_spec_cfg(ckpt_excl, MTP_TEXT_CONFIG)
    cond_cls, _, vllm_cfg_excl = _make_target_vllm_config(runtime, ckpt_excl, MTP_TEXT_CONFIG,
                                                          speculative_config=spec_excl)
    with pytest.raises(ValueError, match="no active mtp\\.\\* weights"):
        cond_cls(vllm_config=vllm_cfg_excl)

    # 4. Non-MTP speculative method refused cleanly on resident PLE.
    non_mtp = SimpleNamespace(method="ngram", draft_model_config=None)
    cond_cls, _, vllm_cfg_ngram = _make_target_vllm_config(runtime, ckpt_with, MTP_TEXT_CONFIG,
                                                           speculative_config=non_mtp)
    with pytest.raises(ValueError, match="Qwen4 MTP"):
        cond_cls(vllm_config=vllm_cfg_ngram)


@pytest.mark.parametrize("backend", ["nvidia", "amd"])
@pytest.mark.parametrize("mtp_mode", ["bf16_packed", "bf16_unpacked", "urtq1_full", "urtq1_mixed_indexer"])
def test_qwen4_mtp_end_to_end_bf16_and_urtq1(runtime, tmp_path, monkeypatch, backend, mtp_mode):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    qm.register_gdn_auxiliary_groups(text_config=MTP_TEXT_CONFIG)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()
    _install_fake_qwen4_backend(runtime, backend=backend)
    _install_fake_qwen4_mtp_backend(runtime, backend=backend)
    runtime.module(
        "vllm.platforms",
        current_platform=SimpleNamespace(is_rocm=lambda: backend == "amd", is_cuda=lambda: backend == "nvidia"),
    )

    if mtp_mode == "bf16_packed":
        mtp_tensors = _mtp_bf16_tensors(packed_experts=True)
    elif mtp_mode == "bf16_unpacked":
        mtp_tensors = _mtp_bf16_tensors(packed_experts=False)
    elif mtp_mode == "urtq1_full":
        mtp_tensors = _mtp_urtq1_tensors(quantize_indexer=True)
    else:
        mtp_tensors = _mtp_urtq1_tensors(quantize_indexer=False)

    ckpt = tmp_path / f"ckpt_{backend}_{mtp_mode}"
    write_native_qwen4_checkpoint(ckpt, text_config=MTP_TEXT_CONFIG, extra_tensors=mtp_tensors)
    spec_cfg = _make_mtp_spec_cfg(ckpt, MTP_TEXT_CONFIG, num_speculative_tokens=3)

    # Target loads with mtp.* accounted in mtp_bytes and excluded on target cfg.
    cond_cls, target_qcfg, vllm_cfg = _make_target_vllm_config(runtime, ckpt, MTP_TEXT_CONFIG,
                                                               enforce_eager=False, speculative_config=spec_cfg)
    target = cond_cls(vllm_config=vllm_cfg)
    expected_mtp_bytes = sum(len(raw) for _, _, raw in mtp_tensors.values())
    assert target._pqx_source[-1] == expected_mtp_bytes
    assert all(target_qcfg._excluded_leaves[n] == "mtp_loaded_by_draft"
               for n in target_qcfg.checkpoint.leaves if n.startswith("mtp."))
    target._pqx_ple_topology = tiering.HostTopology(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    target.language_model.model.layers[1].ple.ple_embedding.ngram_embedding.ext = fake_ngram_ext()
    all_weights = _read_shard_weights(ckpt / MODEL)
    target.load_weights(all_weights)
    target_qcfg.verify_complete_consumption(target, require_writes=True)

    # Draft instantiates through PqxQwen4ExpMTP with independent draft PqxConfig!
    mtp_cls = getattr(qm, "PqxQwen4ExpMTP")
    assert mtp_cls._pqx_backend == backend
    draft = mtp_cls(vllm_config=vllm_cfg)
    draft_cfg = draft._pqx_draft_cfg
    assert draft.quant_config is draft_cfg
    assert draft_cfg is not target_qcfg
    assert draft_cfg.sidecar_bindings == {}  # Target PLE sidecar released cleanly on draft.
    # Verify quant methods bound properly for BF16 vs URTQ1 vs mixed indexer.
    from vllm_pqx.moe import PqxMoEMethod
    layer0 = draft.model.layers[0]
    if mtp_mode.startswith("urtq1"):
        assert isinstance(draft.model.fc_embedding.quant_method, runtime.method)
        assert isinstance(draft.model.fc_hidden.quant_method, runtime.method)
        assert isinstance(layer0.self_attn.qkv_proj.quant_method, runtime.method)
        assert isinstance(layer0.mlp.experts.routed_experts.quant_method, PqxMoEMethod)
        if backend == "nvidia" and mtp_mode == "urtq1_full":
            assert layer0.self_attn.fuse_indexer_projection is True
            assert len(layer0.self_attn.qkv_proj.quant_method.leaf_specs) == 4
        else:
            assert layer0.self_attn.fuse_indexer_projection is False
            assert len(layer0.self_attn.qkv_proj.quant_method.leaf_specs) == 3
    else:
        assert not isinstance(draft.model.fc_embedding.quant_method, runtime.method)
        assert not isinstance(layer0.mlp.experts.routed_experts.quant_method, PqxMoEMethod)
        assert layer0.self_attn.fuse_indexer_projection is (backend == "nvidia")

    # Load weights into draft (passing full shard stream — non-mtp.* cleanly filtered!).
    loaded = draft.load_weights(all_weights)
    assert loaded
    draft_cfg.verify_complete_consumption(draft, require_writes=True)

    # Share target embed_tokens and lm_head onto draft (exact load_eagle_model contract) and run forward + logits.
    draft.model.embed_tokens = target.language_model.model.embed_tokens
    draft.lm_head = target.language_model.lm_head
    ids = torch.tensor([1, 2, 3], dtype=torch.long)
    hs = torch.randn(3, MTP_HC_COUNT * MTP_D, dtype=torch.bfloat16)
    sample_hs, multi_hs = draft(ids, torch.arange(3), hs)
    assert sample_hs.shape == (3, MTP_D)
    assert multi_hs.shape == (3, MTP_HC_COUNT * MTP_D)
    logits = draft.compute_logits(sample_hs)
    assert logits.shape == (3, MTP_TEXT_CONFIG["vocab_size"])
    target.close()


def test_qwen4_mtp_multi_layer_and_tiering_reservation(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    monkeypatch.setattr(stacked_linear, "_REGISTRY", {})
    qm.build_qwen4_model_classes.cache_clear()
    # Test non-cascading layer index remap when start=1 < num_mtp_layers=2!
    multi_cfg = dict(MTP_TEXT_CONFIG, num_hidden_layers=1, mtp_num_hidden_layers=2)
    qm.register_gdn_auxiliary_groups(text_config=multi_cfg)
    qm.register_qwen4_stacked_linears()
    qm.register_qwen4_sidecar()
    _install_fake_qwen4_backend(runtime, backend="nvidia")
    _install_fake_qwen4_mtp_backend(runtime, backend="nvidia")
    runtime.module("vllm.platforms", current_platform=SimpleNamespace(is_rocm=lambda: False, is_cuda=lambda: True))

    ckpt = tmp_path / "multi_mtp"
    write_native_qwen4_checkpoint(ckpt, text_config=multi_cfg, extra_tensors=_mtp_bf16_tensors(num_layers=2))
    spec_cfg = _make_mtp_spec_cfg(ckpt, multi_cfg, num_speculative_tokens=2)
    _, _, vllm_cfg = _make_target_vllm_config(runtime, ckpt, multi_cfg, enforce_eager=True,
                                              speculative_config=spec_cfg)
    draft = qm.build_qwen4_mtp_class()(vllm_config=vllm_cfg)
    draft.load_weights(_read_shard_weights(ckpt / MODEL))
    draft._pqx_draft_cfg.verify_complete_consumption(draft, require_writes=True)
    assert len(draft.model.layers) == 2

    # Verify _estimate_kv_bytes adds mtp_num_hidden_layers full-attention KV layers when MTP is active.
    qwen4_sized = dict(
        MTP_TEXT_CONFIG,
        hidden_size=2048,
        head_dim=256,
        num_key_value_heads=2,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention"] * 30 + ["full_attention"] * 10,
        mtp_num_hidden_layers=1,
    )
    topo = tiering.HostTopology(False, 8 * GB, 32 * GB, device_total_bytes=16 * GB)
    base_vllm = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(**qwen4_sized), max_model_len=4096),
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.9),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=None,
    )
    mtp_vllm = SimpleNamespace(**vars(base_vllm))
    mtp_vllm.speculative_config = spec_cfg
    kv_no_mtp = qm._estimate_kv_bytes(base_vllm, topo)
    kv_with_mtp = qm._estimate_kv_bytes(mtp_vllm, topo)
    assert kv_with_mtp > kv_no_mtp
