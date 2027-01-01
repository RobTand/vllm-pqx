# vllm-pqx

This out-of-tree vLLM plugin serves PQX v1.0 checkpoints on CUDA and ROCm. One
checkpoint can hold three weight formats, and each layer or expert can use its own:

| Weight format | Bits per weight | Kernels |
|---|---|---|
| **URTQ** (wire token `urtq1`), an unrotated cubic trellis codec | 1 to 7 in half steps, and 8 | `pqx_ext._urtq` |
| `fp8_e4m3`, native FP8 with channel or 128 x 128 block scales | 8 | `pqx_ext.native_fp`, or a stock vLLM method for channel scales |
| `bf16` | 16 | PyTorch, or `pqx_ext.native_fp` for a routed expert |

The plugin checks the physical tensors before it maps names or selects a kernel. See
the [wire specification](docs/PQX_SPEC_v1.0.md) and the
[configuration schema](docs/pqx_config.schema.json).

## Install and serve

Use Python >=3.10, PyTorch, and vLLM with general plugin support.

- **NVIDIA CUDA (cu130, Linux x86_64 / aarch64):**
  ```bash
  pip install vllm-pqx
  ```
- **AMD ROCm (RDNA 3 / 3.5 / 4, `rocm714`, Linux x86_64):**
  ```bash
  pip install vllm-pqx --extra-index-url https://prismaquant.org/whl/rocm714
  ```
- **From a local checkout** (with a matching `pqx-ext` already installed):
  ```bash
  pip install --no-deps .
  ```

The plugin registers the `pqx` quantization method automatically through vLLM's
`vllm.general_plugins` entry point. If you set `VLLM_PLUGINS`, include `pqx`.

```bash
vllm serve MODEL_DIRECTORY
```

The checkpoint declares `quant_method: "pqx"`, so no `--quantization` option is necessary.

## Supported layouts and limits

- **URTQ** (wire format `urtq1`) serves dense, stacked, output-head and routed-expert layers, including
  per-expert mixed rates (`per_expert_mixed_k`) and split gate/up rates
  (`split_gate_up_k`). The dimensions of each tensor-parallel shard must be multiples
  of 16. `pqx_ext` must have native URTQ (`urtq1`) code for the GPU (`sm_80`, `sm_86`, `sm_89`,
  `sm_90`, `sm_120`, `sm_121a`, `gfx1201`, `gfx1151` or `gfx1100`). A URTQ dense leaf
  can declare fewer activation bits for prefill (`per_leaf_activation_precision_v2`).
- Native FP8 E4M3 serves eager and with `torch.compile`. Decode runs A16 activations.
  Prefill can run A8 with channel scales on hardware that has FP8 matrix units, and it
  runs A16 with block scales. Stock vLLM runs block scales at A8 for all rows, so a
  block-scale leaf needs `pqx_ext` with `native_fp`.
- An output head and a routed expert always run A16 activations. A lower declaration
  stops the load. On `gfx1201`, an FP8 output head needs `pqx_ext` with `native_fp`.
- One MoE layer can mix URTQ, native FP8 and BF16 experts. The layers of a model share
  one workspace. CUDA/HIP graph capture cannot hold the prefill of native experts or
  an expert that has different formats in its roles.
- The optional `dsv41_native_mx_v1` capability admits the DeepSeek V4.1 source weights below.
  NVFP4 (`nvfp4`) and `iu4` are activation formats of URTQ prefill.
- Rotated native layers apply the Hadamard transforms on the specified sides. A DeepSeek V4.1 artifact
  permits no such layer and no ring-coded token embedding, because both need a transform in each step.
- Token embeddings support ring quantization. The reader validates n-gram (PLE)
  sidecars (`pqx_ngram_trellis`, with wire-reader compatibility for existing
  `exl3_ngram_trellis` sidecar files). `vllm_pqx:register` binds sidecars automatically for
  Qwen4 (`Qwen4Exp` / `Qwen4Moe`) and DeepSeek V4.1 (`DeepseekV41ForCausalLM`).
  Other architectures need an explicit binding. A `pqx-1.0` configuration can list
  several tables in `ngram_sidecars`.
- The plugin reports `get_min_capability() == 80`. MPS does not support `.double()`.
- Unknown `must_understand` capability tokens fail closed. Call
  `config.verify_complete_consumption(model)` after loading to check model
  parameters against the checkpoint.

## Qwen4 (`Qwen4Exp` / `Qwen4Moe`) serving

`VLLM_PLUGINS=pqx` provides built-in plug-and-play serving for strict-native `pqx-1.0`
Qwen4 (`Qwen4MoeForConditionalGeneration`, `Qwen4ExpForConditionalGeneration`, and
`Qwen4ExpForCausalLM`) checkpoints on both NVIDIA CUDA and stock unpatched AMD ROCm
builds — no external adapter package is required.

On plugin registration (`vllm_pqx:register`), `vllm-pqx` automatically wires:
- Gated DeltaNet (`linear_attn`) `A_log` / `dt_bias` auxiliary groups.
- 4-way QSA stacked linear (`Qwen4ExpQSAQKVIndexerLinear`: `q_proj`, `k_proj`,
  `v_proj`, `indexer.index_qk_proj`).
- Packed hyper-connection raw weight tracking (`input_mix_weight_down` +
  `block_inject_weight`).
- Built-in PLE sidecar binding (`ngram_embedding.safetensors`) with companion
  validation and async double-buffered gather/decode.
- Built-in `Qwen4ExpMTP` speculative decoding (`PqxQwen4ExpMTP`) supporting both
  URTQ-quantized and BF16 MTP draft weights with CUDA/HIP graphs. Checkpoints that
  bundle `mtp.*` weights incur `0 B` VRAM overhead when speculative decoding is not
  requested; enable it with:
  ```bash
  vllm serve MODEL_DIRECTORY \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
  ```
- ROCm `qwen4_moe` / `qwen4_moe_text` config aliasing on stock `vllm-rocm` builds
  that only register `qwen4_exp`.

### Hardware-aware PLE & embedding tiering

Placement is selected automatically from backend memory topology (`is_integrated`)
and live post-body headroom:

- **Unified memory (UMA, `is_integrated=True`, e.g., NVIDIA GB10 / AMD Strix Halo):**
  keeps the PLE table and `embed_tokens` resident on device when headroom fits,
  allowing CUDA/HIP graph capture (`FULL_AND_PIECEWISE`). Host spill tiers are never
  used on UMA because host and device share one physical pool.
- **Discrete VRAM (`is_integrated=False`, e.g., 16 GB GPUs such as Radeon RX 9070 XT):**
  binds the PLE table in pinned host RAM via zero-copy 64-bit UVA (`pinned_host`,
  `0 B` table VRAM, CUDA/HIP graph capturable and `torch.compile`-clean) when host
  RAM fits the power-of-2 pinned slab (`16 GiB` for K4, `32 GiB` for K8), and
  offloads `embed_tokens` to pinned host RAM via zero-copy UVA (`host_ram`) when
  VRAM headroom is tight—allowing 16 GB cards to serve quantized Qwen4-35B-A3B
  checkpoints with CUDA/HIP graphs enabled. When host RAM cannot hold the full
  pinned slab (or when `PQX_PLE_SOURCE=file|rdma` is requested), PLE falls back to
  async double-buffered streaming (`fd_pread` / `rdma`) in eager mode
  (`--enforce-eager`). Roomier discrete GPUs keep `embed_tokens` and/or PLE
  resident automatically when VRAM headroom allows.

Optional environment overrides:
- `PQX_PLE_MODE`: `auto` (default), `resident`, or `streaming`
- `PQX_PLE_SOURCE`: `auto` (default), `device`, `pinned_ram`, `rdma`, or `file`
- `PQX_EMBED_MODE`: `auto` (default), `resident`, `host_ram`, `nvme`, or `rdma`. `nvme` and `rdma` read the rows of
  a raw BF16 `embed_tokens` from its file in every step. They need a pinned release and run in eager mode or with
  breakable CUDA graphs. On unified memory, `auto` selects `nvme` when all of that is true. Qwen4 keeps its own rules.
- `PQX_NVME_ROOT`: optional directory of a local copy of the release for `nvme`
- `PQX_ALLOW_CUDAGRAPH`: `1` (default; admits resident PLE and discrete `pinned_host` UVA PLE, with resident or pinned `host_ram` UVA `embed_tokens`; `file`/`rdma`/UMA streaming require `--enforce-eager`) or `0`
- `PQX_RDMA_ROOT` / `PQX_RDMA_SHA256`: optional RDMA RAMdisk mirror directory and
  expected 64-hex SHA-256 digest for remote-RAM PLE streaming. The mount must carry NFS over RDMA. Without
  measurements, local NVMe is preferred to it.

### Pinned releases

`PQX_RELEASE_SHA256` pins the SHA-256 digest of `SHA256SUMS` in the checkpoint directory.
At load start, PQX checks each shard, each declared n-gram sidecar and all other listed files, including tokenizer files.
Only raw DeepSeek V4.1 Engram tables for configured layers without a ring sidecar wait until their pipeline stage opens them.
`OpenTable` then checks the full file on the selected storage tier against `SHA256SUMS`.
A pinned release requires `--load-format pqx`, which reads weights from the verified shard descriptors.

### KV cache files

`vllm_pqx.kv_store` keeps KV blocks of a pinned release in files on local NVMe or an NFS-over-RDMA mount. It is off by
default and is useful when many prompts share long prefixes. It needs an integrated GPU with `--kv-cache-host-pinned`.
The module docstring has the full command. `vllm_pqx.nixl_fabric` selects the RDMA port that reaches a named peer for
vLLM's `NixlConnector`.

## DeepSeek V4.1 serving

`vllm_pqx:register` replaces vLLM's `DeepseekV41ForCausalLM` for a pinned PQX release. vLLM itself is not patched, and any
other checkpoint gets vLLM's own class. The class serves the text model on CUDA:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PQX_RELEASE_SHA256="$RELEASE_DIGEST" \
  vllm serve RELEASE_DIRECTORY --load-format pqx \
  --language-model-only --enforce-eager --gpu-memory-utilization 0.85
```

Set `RELEASE_DIGEST` to the trusted SHA-256 digest of `SHA256SUMS`.
Expandable segments reduce CUDA allocator fragmentation on unified memory.
At 128K, PyTorch held 3.14 GB with this setting and 18.00 GB by default, excluding the KV cache.

- The artifact uses the names of the released checkpoint, with `lm_head` for the head, `wo_a.g0` to `wo_a.g7` for the grouped
  projection and `ffn.gate.e_score_correction_bias` for the router bias. The untied URTQ or BF16 head returns FP32 logits.
- The two Engram tables stay in files of the release: a ring sidecar in `ngram_sidecars`, or `engram/L<layer>.safetensors`
  with the planes of the source checkpoint. `SHA256SUMS` must list them. `PQX_ENGRAM_MODE` selects `nvme` (default) or
  `rdma`, and `PQX_NVME_ROOT` or `PQX_RDMA_ROOT` can name another copy of the release. The tables are never resident.
- ZFS datasets have no `/sys/class/block/<name>` entry. PQX classifies them as `disk` even on NVMe, so the default `nvme` tier refuses them.
- The rows are read in each step, so full CUDA graphs are refused. Use eager mode, or breakable graphs with
  `--compilation-config '{"cudagraph_mode": "PIECEWISE", "use_breakable_cudagraph": true}'`.
- On unified memory, `--gpu-memory-utilization` below 1.0 is required, because vLLM's KV cache can grow to all of the memory.
  `--kv-cache-memory-bytes` also sets a fixed size for the KV cache.
- `must_understand` names the function of the routed experts. `moe_reference_boundaries` is the reference model. It runs on
  one rank, with pipeline parallelism, and with expert parallelism for URTQ-only experts. It is refused when tensor parallelism splits an
  expert. `moe_tp_fp32_partial` is another function, without a cast of each expert output, and also runs with split experts.
- ROCm has no adapter for this model, so the class refuses a PQX release there.

`tests/check_stock_vllm.py` loads and runs the class on the real vLLM on a CPU, with one rank, PP2, EP2 and TP2.

### DeepSeek V4.1 source weights on SM121

This experimental path needs GPU parity and performance checks before production use.
For MX weights, add `dsv41_native_mx_v1` to `must_understand` and keep one MoE boundary.
Use the following `quant_format` values. Each shape uses the local output width N and input width K.
The full checkpoint uses the full widths. Both MX dimensions must be multiples of 32 before and after a split.

| Format | `.weight` | `.scale` | Roles |
| --- | --- | --- | --- |
| `mxfp4` | I8 [N, K/2], low nibble first | F8_E8M0 [N, K/32] | All three projections of one routed expert |
| `mxfp8_32x32` | F8_E4M3 [N, K] | F8_E8M0 [N/32, K/32] | Attention, each `wo_a.g0` to `wo_a.g7`, shared experts, `engram.wkv` |
| `bf16` | BF16 [N, K] | None | Dense and grouped projections, shared experts, untied head |

The MX loader keeps the source bytes. It rejects NaNs, bias, rotation and unsafe scale codes.
See `DSV41_NATIVE_CONTRACT` in `vllm_pqx.runtime_contract` for the scale ranges and byte functions.
Triton expands each tile for BF16 multiplication with FP32 accumulation. Activations use BF16.
Lossless weight storage does not imply identical logits to a model with quantized activations.
Mixed URTQ and MXFP4 experts need `per_expert_mixed_k`. The layer applies the route weight before
the BF16 input to the down projection and sums the terms in global expert ID order.
MXFP4 requires EP=1. A rank-local sum before an expert-parallel reduction changes this order.
Each pass handles at most 2,048 tokens. The mixed URTQ plan reserves one row per top-k slot in a pass.
PQX serves a BF16 head and BF16 shared experts, because the model adds or returns their output in FP32.
Declare `quant_format: bf16` on each of these leaves. A default alone leaves them with vLLM.
Every other dense BF16 projection, such as `attn.wq_b` and `engram.wkv`, stays with vLLM with or without a declaration.
PQX always serves the grouped `wo_a`.

### DeepSeek V4.1 MXL1

Add `dsv41_mxl1_v1` for unrotated MXFP4 lattice weights. Each projection has an I16 trellis
and a plane with E8M0 selectors, exceptions and one FP32 stretch per exponent.
Use 2.5, 3, 3.25, 3.5 or 3.75 bpw. The extension has no 2.75 bpw kernel.
MXL1 layers run on each native URTQ target of CUDA and ROCm. MXFP4 and MXFP8 peers still need SM121.
`pqx_ext` must have `Mxfp4LatticePlan`, and `Mxfp4MoePlan` for routed experts.
Use EP=1. Dense and routed MXL1 run in eager mode and in the breakable graphs above.
See the [MXL1 contract](docs/PACT_MXL1.md) for TP, memory and serving limits.

## Stacked linear layers

Set `layer.pqx_stacked_spec` or use `register_stacked_linear` from
`vllm_pqx.stacked_linear`. An adapter can instead export a
`vllm_pqx.stacked_linears` entry point named for the layer class.
Its value is a `StackedLinearSpec` or a zero-argument factory.
Give each output partition a mode (`column`, `kv`, `replicated` or `row`).
Use `shard_id_map` for custom loader IDs. For a column stack, use
`shard_groups=((0, 1, 2), (3,))` when the first leaf holds three partitions.
Pass the exact tuple for that leaf and the integer `3` for the second.
The loader can infer groups from packed module widths only if the split is unique.

## Loader contracts

Use `AuxiliaryGroupSpec` in `vllm_pqx.spec` to declare exact suffixes, dtypes
and shapes. `register_auxiliary_group` checks an owner when present.
`config.add_auxiliary_group` and `auxiliary_groups` require the owner to exist.

Use `register_sidecar_binding` in `vllm_pqx.config`, the
`vllm_pqx.sidecar_bindings` entry point group or `config.set_sidecar_binding`.
The plugin calls each resolver once for each n-gram table. For each table,
exactly one resolver must return a `SidecarBinding` with the owner and all
physical keys. The other resolvers return `None`. `config.sidecar_bindings`
maps each owner to its binding. Call `config.mark_sidecar_bound` after you
load each table.

Use `exclude_leaves` with exact names and a reason. Use `exclude_components`
to exclude each leaf at or below dotted component names. It refuses a name
that matches no leaf, unless `allow_missing=True`. A `pqx-1.0` configuration
can declare `excluded_components`, for example `vision` or `mtp`. The plugin
then excludes the leaves of these components that the checkpoint holds, exposes
the mapping via `config.excluded_leaves`, and drops excluded raw keys in
`get_checkpoint_weight_mapper()`.
Declare packed raw keys with `register_stacked_raw` and buffers with
`register_buffer_destinations`.
Call `record_write` for each physical key loaded outside the plugin. Then call
`config.verify_complete_consumption(model, require_writes=True)` to check
destinations and require one write per included key. `require_writes=True`
checks one rank. The keys of other expert ranks are not expected, and a whole
group of another tensor rank counts as checked and dropped, not as a write. A
model with pipeline stages calls `config.assign_stage(names, owner)` for the
leaves of the other stages before it builds its layers. `config.rank_ledger()`
lists what a rank did with each key, and `vllm_pqx.ledger.reconcile` checks that
the ranks together hold each tensor exactly once.

## License

MIT ([`LICENSE`](LICENSE)).
