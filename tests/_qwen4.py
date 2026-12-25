"""Synthetic strict-native PQX v1.0 Qwen4 checkpoint and PLE sidecar fixtures for CPU tests."""

import json
import struct
from types import SimpleNamespace

import torch

from _checkpoint import INDEX, MODEL, QCFG, dense, descriptors, shard
from vllm_pqx import ring
from vllm_pqx.qwen4_ple import COMPANIONS, PLE_SIDECAR_OWNER, expected_ple_layout
from vllm_pqx.spec_ext import SIDECAR_NGRAM

SMALL_TEXT_CONFIG = {
    "ngram_vocab_size_base": 17,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "vocab_size": 64,
    "make_ngram_vocab_size_divisible_by": 16,
    "ple_embed_dim": 64,
    "split_ngram_parts": 2,
    "eos_token_id": 1,
    "seed": 1234,
    "hidden_size": 16,
    "hc_count": 4,
    "hc_lowrank": 8,
    "head_dim": 16,
    "num_key_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "layer_types": ["linear_attention", "linear_attention", "full_attention"],
}


def fake_ngram_ext():
    """Deterministic CPU stand-in for pqx_ext.ngram_dequant(packed, k, heads, head_bias, out, rotate)."""
    def ngram_dequant(packed, k, heads, head_bias, out, rotate=False):
        assert isinstance(k, int) and 1 <= k <= 8
        assert isinstance(rotate, bool)
        # Deterministic reversible mapping from packed int16 words + head_bias so parity checks catch any bug.
        n = packed.shape[0]
        row_dim = head_bias.shape[1]
        if heads is None:
            head_idx = torch.arange(n, device=packed.device, dtype=torch.long) % head_bias.shape[0]
        else:
            head_idx = heads.long()
        scales = packed[:, 0].to(torch.float32).unsqueeze(-1) * (1.0 / 1024.0)
        body = packed[:, 1:].to(torch.float32)
        tiled = body.repeat(1, (row_dim + body.shape[1] - 1) // body.shape[1])[:, :row_dim]
        decoded = (tiled * (1.0 / 512.0) + scales) + head_bias[head_idx].to(torch.float32)
        out.copy_(decoded.to(out.dtype))

    return SimpleNamespace(ngram_dequant=ngram_dequant)


def write_ple_sidecar(path, text_config=SMALL_TEXT_CONFIG, *, k=4, owner=PLE_SIDECAR_OWNER,
                      fmt="pqx_ngram_trellis", head_bias=None, mutate_companions=None,
                      mutate_meta=None, mutate_header=None):
    """Write a physically valid PLE sidecar matching expected_ple_layout(text_config)."""
    layout = expected_ple_layout(text_config)
    num_heads = len(layout.head_offsets)
    row_dim = text_config["ple_embed_dim"] // num_heads
    rows = layout.padded_rows
    parts = text_config["split_ngram_parts"]
    assert rows % parts == 0
    shard_rows = rows // parts
    cols = 1 + row_dim * k // 16

    gen = torch.Generator().manual_seed(2026)
    packed = torch.randint(-300, 300, (rows, cols), dtype=torch.int16, generator=gen)
    bias = (torch.randn((num_heads, row_dim), generator=gen).half() * 0.25) if head_bias is None else head_bias.half()
    companions = {
        "head_bias": ("F16", [num_heads, row_dim], bytes(bias.contiguous().view(torch.uint8).numpy())),
        "head_offsets": ("I64", [num_heads], struct.pack(f"<{num_heads}q", *layout.head_offsets)),
        "head_vocab_sizes": ("I64", [num_heads], struct.pack(f"<{num_heads}q", *layout.head_vocab_sizes)),
        "layer_multipliers": ("I64", [len(layout.layer_multipliers)],
                              struct.pack(f"<{len(layout.layer_multipliers)}q", *layout.layer_multipliers)),
    }
    if mutate_companions:
        mutate_companions(companions)

    tensors = {}
    for i in range(parts):
        chunk = packed[i * shard_rows:(i + 1) * shard_rows].contiguous()
        tensors[f"{owner}.shard_{i}.trellis"] = ("I16", [shard_rows, cols], bytes(chunk.view(torch.uint8).numpy()))
    for suffix in COMPANIONS:
        tensors[f"{owner}.{suffix}"] = companions[suffix]

    meta = {
        "format": fmt,
        "version": "1",
        "codebook": ring.RING_CODEBOOK,
        "source": "",
        "K": str(k),
        "row_dim": str(row_dim),
        "rows": str(rows),
        "shard_rows": str(shard_rows),
    }
    if mutate_meta:
        mutate_meta(meta)

    def edit_header(header):
        header["__metadata__"] = meta
        if mutate_header:
            mutate_header(header)

    shard(path, tensors, edit=edit_header)
    return tensors, packed, bias


def write_native_qwen4_checkpoint(root, *, text_config=SMALL_TEXT_CONFIG, include_visual=False,
                                  include_mtp=False, k=4, extra_tensors=None,
                                  excluded_components=()):
    """Write a strict-native pqx-1.0 Qwen4 checkpoint (ZERO derived_manifest_provenance.json)."""
    root.mkdir(parents=True, exist_ok=True)
    ple_tensors, packed, bias = write_ple_sidecar(root / SIDECAR_NGRAM, text_config=text_config, k=k)

    vocab = text_config["vocab_size"]
    hidden = text_config["hidden_size"]
    hc_lowrank = text_config["hc_lowrank"]
    hc_count = text_config["hc_count"]
    lv_heads = text_config["linear_num_value_heads"]
    ple_dim = text_config["ple_embed_dim"]

    def bf16(shape, fill=0.25):
        t = torch.full(shape, fill, dtype=torch.bfloat16)
        return ("BF16", list(shape), bytes(t.view(torch.uint8).numpy()))

    lang = "model.language_model"
    body = {
        f"{lang}.embed_tokens.weight": bf16((vocab, hidden), 0.125),
        f"{lang}.layers.0.linear_attn.A_log": bf16((lv_heads,), 0.5),
        f"{lang}.layers.0.linear_attn.dt_bias": bf16((lv_heads,), 0.25),
        f"{lang}.layers.1.linear_attn.A_log": bf16((lv_heads,), 0.5),
        f"{lang}.layers.1.linear_attn.dt_bias": bf16((lv_heads,), 0.25),
        f"{lang}.layers.0.linear_attn.in_proj_b.weight": bf16((lv_heads, hidden), 0.1),
        f"{lang}.layers.0.linear_attn.in_proj_a.weight": bf16((lv_heads, hidden), 0.2),
        f"{lang}.layers.0.attn_hyper_connection.input_mix_weight_down.weight": bf16((hc_lowrank, hidden * hc_count), 0.1),
        f"{lang}.layers.0.attn_hyper_connection.block_inject_weight.weight": bf16((hc_count, hidden * hc_count), 0.2),
        f"{lang}.layers.1.ple.key_proj.weight": bf16((hidden, ple_dim), 0.1),
        f"{lang}.layers.1.ple.value_proj.weight": bf16((hidden, ple_dim), 0.2),
    }
    body |= dense(f"{lang}.layers.2.self_attn.q_proj", k=3, d=128, n=128)
    body |= dense("lm_head", k=3, d=128, n=128)
    if include_visual:
        body["model.visual.patch_embed.weight"] = bf16((hidden, hidden), 0.1)
    if include_mtp:
        body["mtp.norm.weight"] = bf16((hidden,), 1.0)
    if extra_tensors:
        body |= extra_tensors

    summary = {
        "quant_method": "pqx",
        "format_version": "1.0",
        "compat_profile": "pqx-1.0",
        "bits": 3.0,
        "codebook": "urtq1_cubic",
        "must_understand": ["custom_rotation", "urtq1"],
    }
    if excluded_components:
        summary["excluded_components"] = list(excluded_components)

    cfg_json = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": dict(text_config, tie_word_embeddings=False),
        "quantization_config": summary,
    }
    (root / "config.json").write_text(json.dumps(cfg_json))

    storage = descriptors(body | ple_tensors)
    storage[PLE_SIDECAR_OWNER]["quant_format"] = ring.RING_CODEBOOK + "_ring"
    (root / QCFG).write_text(json.dumps(dict(summary, tensor_storage=storage)))

    size = shard(root / MODEL, body)
    (root / INDEX).write_text(json.dumps({
        "metadata": {"total_size": size},
        "weight_map": dict.fromkeys(body, MODEL),
    }))
    return body, ple_tensors, packed, bias
