# vllm-pqx

This out-of-tree vLLM plugin reads local PQX v1.0 checkpoints. It checks the
physical tensors before it maps names or selects a kernel. See the
[wire specification](docs/PQX_SPEC_v1.0.md) and the
[configuration schema](docs/pqx_config.schema.json).

## Install and serve

Use Python >=3.10, PyTorch, vLLM with general plugin support, and a matching
`pqx_ext` build. Install the plugin with `pip install --no-deps .`.
If you set `VLLM_PLUGINS`, include `pqx`.

For `quant_method: "pqx"`, run `vllm serve MODEL_DIRECTORY`. For a strict
`quant_method: "exl3"` checkpoint, add `--quantization pqx`.
Only `pqx` registers by default. Set `PQX_REGISTER_EXL3_ALIAS=1` to request
the `exl3` alias when no other plugin owns it.

The plugin is pure Python. Install the native extensions separately.
It tries `pqx_ext` first. Mixed-rate MoE can also use `pqx_moe_ext`.
The transitional fallbacks are `exllamav3_ext` (Python >=3.10.11) and
`optionb_moe_ext`. Set `PQX_DISABLE_LEGACY_EXT=1` to disable both.
See [third-party notices](THIRD_PARTY_NOTICES.md).

## Supported layouts and limits

- Dense layers support `mul1`, its `exl3` alias, and `rtq1` at strict rates.
  Keep tensor-parallel splits aligned to 128 elements. Trellis rotations
  other than `in_out` and the wide-range BF16 scale fallback at strict rates
  require `reconstruct_slice` in the active extension.
- Dense `rtq1` supports `extended_half_rates` (4.5, 5.5 and 6.5). Each input
  and output dimension must be in `1..32768`. Use `pqx_ext >= 0.2.0` with
  `ExtRatesPlan` support for `max_rows=0` and shared scratch per stream.
  The reconstruct-only paths (`out_only`, `none`, and the wide-range BF16
  fallback) pass `max_rows=0` and allocate no scratch. Serving plans share one
  scratch buffer per `(device, stream)`, sized for the largest plan. Before
  CUDA graph capture on a different stream, run an eager forward (or `gemv`,
  `mma`, or `PqxLinearMethod.warmup`) on the capture stream; loading calls
  `warmup` only on the load stream. Wait for all replays to finish before
  growing the buffer or freeing the last plan. Capture graphs again after
  growth. Do not replay two graphs captured on the same stream, or one of them
  and eager calls on that stream, at the same time. Fused dense decode also
  shares one `exl3_gemm` scratch buffer per `(device, stream)`, with the same
  rules. That buffer grows only outside capture and is never freed. The
  stacked BF16 decode epilogue keeps its scratch the same way and allocates
  none in capture, so warm up on the capture stream first.
  See the [source status](docs/PQX_SPEC_v1.0.md#runtime-support).
- The plugin serves native FP8 E4M3 linears, eager and with `torch.compile`.
  Stock vLLM runs block-scale FP8 with A8 activations for all rows, so a
  block-scale leaf needs `pqx_ext` with `native_fp`. Rotated layers
  apply the transforms on the specified sides. Token embeddings support `mul1_ring`.
  The reader validates n-gram sidecars. Serving requires an explicit binding.
  A `pqx-1.0` configuration can list several tables in `ngram_sidecars`.
- Expert gate and up rates must match. Mixed rates across experts require
  `per_expert_mixed_k` and a CUDA mixed-rate plan. Current builds target
  one GPU architecture each. Multi-architecture, ROCm and Metal builds
  for mixed-rate MoE are unavailable. The plugin reports
  `get_min_capability() == 80`. MPS does not support `.double()`.
  `PqxMoEMethod` supports `swiglu_limit` for normal finite positive FP16
  values (`2**-14` to `65504.0`), matching the FP16 cast in `rdna_moe` and
  prefill. Outside CUDA graph capture, when `VLLM_PQX_MOE_FUSED` is not
  `off`, `PQX_INT8_GEMV` / `EXL3_INT8_GEMV` are `0`, and `pqx_ext` exports
  `pqx_moe_swiglu_clamp` and `exl3_gemm`, clamped layers run the exact
  pre-SiLU split path (`silu(min(g, L)) * clamp(u, -L, L)`), using
  `pqx_moe_weighted_reduce_bf16` for BF16 outputs. Inside capture (under
  `auto`), with INT8 GEMV enabled (under `auto`), under `off`, or on older
  extensions, all four monolithic native MoE kernels still enforce clamping
  with a post-SiLU clamp (`min(silu(g), L) * clamp(u, -L, L)`), which matches
  pre-SiLU clamping exactly for `g <= L` and differs by at most
  `L / (1 + exp(L))` on the gate for `g > L` (`<= 4.54e-4` at `L = 10`, up to
  1 BF16 ULP in `gate * up`, larger at small `L`).
- The reader rejects `rtq2`, `period16_mask`, `arbitrary_period16_mask` and
  `split_gate_up_k` capability requests. Call
  `config.verify_complete_consumption(model)` after loading to check model
  parameters against the checkpoint.

## Runtime settings

| Variable | Effect |
|---|---|
| `PQX_BF16_INPUT_RESCALE` | Scale dense BF16 input by row (`auto`). Use `clamp` or `off` for diagnostics. |
| `VLLM_PQX_EPILOGUE` | Stacked BF16 decode epilogue (`pqx_stacked_gemv_bf16` in `pqx_ext`) for 1 to 8 rows of 1 to 4 dense `mul1` leaves with both rotation sides, 1.5 to 6 bits and input width at most 16384. `auto` (default) selects it by layer geometry on CUDA and on ROCm, `force` uses it wherever it can serve, and `off` disables it. Other values stop the load. |
| `VLLM_PQX_MOE_FUSED` | Fused MoE ops in `pqx_ext` (on ROCm, 32-lane waves only): `pqx_moe_bf16_prep` for BF16-to-FP16 clamp, 128-column pad, global-to-local expert map and FP16 routing weights; `pqx_moe_weighted_reduce_bf16` for BF16 MoE prefill reduction (and BF16 split clamped reduction); and `pqx_moe_swiglu_clamp` (with `exl3_gemm`, requiring `PQX_INT8_GEMV=0` / `EXL3_INT8_GEMV=0`) for exact pre-SiLU clamping when `swiglu_limit` is set outside CUDA graph capture. Unclamped decode stays on the monolithic kernels (`rdna_moe`, `exl3_moe_coop`, `MixedRateMoEPlan`). `auto` (default) uses each available op and falls back cleanly (preserving monolithic clamping inside capture, with INT8 GEMV enabled, or on older extensions), `force` stops the load when required ops are missing or INT8 GEMV is enabled on `swiglu_limit` layers and refuses capture on `swiglu_limit` layers, and `off` uses the PyTorch/monolithic paths. Other values stop the load. The registered ops `pqx_moe_bf16_prep_fwd`, `pqx_moe_swiglu_clamp_fwd` and `pqx_moe_weighted_reduce_bf16_fwd` read the same setting. |
| `PQX_INT8_PREFILL` | Enable available INT8 prefill with a nonzero integer (default enabled). |
| `PQX_INT8_PREFILL_MAX_K` | Maximum bits per weight for INT8 prefill, including explicit hints (default `5.0`). |
| `PQX_INT8_GEMV` | Set the legacy kernel option at import if unset (default `0`). |
| `PQX_MOE_BACKEND` | Use `auto` (default), `stock_coop` or `rdna_moe` for uniform rates, or `optionb` for mixed rates. `rdna_moe` needs an extension that exports `rdna_moe`, `rdna_moe_fits` and `rdna_moe_prewarm` (ROCm builds). It serves decode batches up to the largest size that `rdna_moe_fits` accepts (at most `64 // top_k`). `stock_coop` serves the larger decode batches. `auto` selects `rdna_moe` only when the extension recommends it and exports all three. An explicit `rdna_moe` that cannot serve a layer stops the load. |
| `EXL3_ROCM_HALF_GEMV` | Set `0` to stop `rdna_moe` for the 1.5, 2.5 and 3.5 rates (default `1`). |
| `PQX_MOE_MAX_B` | Mixed-rate decode batch limit (default `8`, maximum `min(32, 256 // top_k)`). |
| `PQX_MOE_MODE` | Mixed-rate plan mode (default `auto`). |

The legacy names use the `EXL3_` prefix and `EXL3_MOE_OPTIONB_` for MoE.
Use one execution stream per device. Keep MoE prefill outside CUDA graph capture.
Use `--enforce-eager` or limit `--max-cudagraph-capture-size` to the decode
limit. Uniform rates use `min(32, 256 // top_k)`.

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
enforces per-rank completeness for single-stage (`PP=1`), `EP=1` runs where
every included key is written on that rank.
