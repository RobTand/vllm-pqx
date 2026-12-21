# PQX Wire Format Specification (`v1.0`)

- **Container:** `PQX` (`pqx`) — `safetensors`-based quantized checkpoint wire format
- **Version:** `1.0` (`2026-12-18`) | **Status:** Draft `1.0` (frozen public-safe baseline)
- **License:** MIT (compatible with upstream `exllamav3 1.7.4`, commit `813d9d3f1337`, MIT License)
- **Companion schema:** `docs/pqx_config.schema.json` (JSON Schema Draft 2020-12)
- **Keywords:** The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**, and **MAY** are to be interpreted as described in RFC 2119.

---

## 1. Overview & Architecture

**PQX** (`pqx`) is a standalone **Layer 1** checkpoint wire format built strictly on top of standard Hugging Face `safetensors` (verified against `safetensors 0.8.0`). It defines two interoperability profiles:

1. **`"exllamav3-1.7-strict"`** — strict backward-compatible baseline using the unmodified `mul1` trellis codebook (`0x83DCD12D`), integer bitrates `1..8`, half-rates `{1.5, 2.5, 3.5}`, and `must_understand: []`. Checkpoints emitted with `quant_method: "exl3"` under this profile load unmodified in stock `exllamav3 1.7.4` and `TabbyAPI` (and in `transformers` `Exl3HfQuantizer` strictly when no `mul1_ring` token/n-gram embeddings are present).
2. **`"pqx-1.0"`** — full PQX v1.0 superset (`quant_method: "pqx"`) adding the `must_understand` fail-closed capability registry, **`.ext.trellis`** / **`.ext.weight`** / **`.ext.weight_packed`** isolation for extended and mixed-rate layouts, `rtq1` extended `mul1` trellis quantization (`4.5/5.5/6.5` half-rates, canonical `period16_mask` `1/16`-bpw rates, `R_IN_ONLY` / unrotated modes, `bf16` scales), `utq1` cubic trellis quantization, a reserved `rtq2` codebook slot, per-expert mixed-rate and split gate/up MoE, explicit alignment padding tensors, and native `fp8_e4m3`, `mxfp8_e4m3`, `mxfp8_e5m2`, `mxfp4`, and `nvfp4` leaves.

### 1.1 Zero-`exllama` Layering Diagram

PQX establishes a strict license and dependency boundary between **Layer 2** encoders and **Layer 1** inference runtimes. Layer 1 runtimes (`vllm-pqx` + `pqx_ext`) are MIT-licensed and have **zero** runtime dependency on the `exllamav3` Python package (no `import exllamav3`).

```text
+-----------------------------------------------------------------------+
|  LAYER 2 — Encoders / Producers (out-of-tree, any license)            |
|                                                                       |
|    PrismaQuant / PACT    (or any third-party PQX-compliant writer)    |
|    * Calibration, bit allocation, trellis encoding, scale refit       |
+-----------------------------------+-----------------------------------+
                                    |
        ======== STRICT WIRE BOUNDARY (no encoder internals) ========
        * Valid HF safetensors + config.json + one metadata sidecar
        * ZERO solver/allocator receipts, calibration-pipeline state,
          internal model/repo IDs, or local host paths on the wire
                                    |
                                    v
+-----------------------------------------------------------------------+
|  PQX v1.0 Wire Container (safetensors)                                |
|                                                                       |
|    [exllamav3-1.7-strict]                  [pqx-1.0]                  |
|    * quant_method: "exl3" | "pqx"          * quant_method: "pqx"      |
|    * must_understand: []                   * must_understand: [...]   |
|    * mul1 (.trellis) only                  * mul1, rtq1, rtq2*,       |
|                                              mul1_ring, fp8/mx/nvfp4  |
|                                            * .ext.trellis fail-closed |
+------------------+--------------------------------+-------------------+
                   | (optional strict interop       |
                   |  when quant_method == "exl3")  |
                   v                                v
+----------------------------------+  +---------------------------------+
|  Stock exllamav3 1.7.4 Readers   |  |  LAYER 1 — PQX Runtime (MIT)    |
|  * exllamav3 / TabbyAPI          |  |                                 |
|  * Fail closed on .ext.trellis   |  |    vllm-pqx  (Python plugin)    |
|                                  |  |       |  (lazy import only)     |
|                                  |  |       v                         |
|                                  |  |    pqx_ext   (native kernels)   |
|                                  |  |       |  CUDA / ROCm / future   |
|                                  |  |       v                         |
|                                  |  |    Zero `import exllamav3`      |
+----------------------------------+  +---------------------------------+
                                            (*rtq2 = reserved Phase-3)
```

### 1.2 Layer Boundary & Integrity Policy

- **No encoder provenance on the wire:** Writers **MUST NOT** emit solver receipts, allocator diagnostics, calibration-pipeline internals, hostnames, private IP addresses, or local filesystem paths anywhere in `config.json`, `quantization_config.json`, or `safetensors` `__metadata__`.
- **Single-pass integrity:** Internal pipelines **SHOULD** rely on atomic temp-directory publish (rename), regular-file `st_size`, and physical header validation rather than repeated per-stage rehashing. Published releases **SHOULD** emit a single `SHA256SUMS` file computed via single-pass hash-on-write covering all checkpoint files.
- **Recompilation invariant:** Any tool that repacks, merges, or recompiles a checkpoint **MUST** recompute `compat_profile`, `must_understand`, `bits`, `shard_alignment`, and `total_size` directly from the emitted tensors rather than copying stale fields.

---

## 2. Directory Layout & Metadata Files

### 2.1 Checkpoint Directory Contents

A PQX checkpoint directory contains:

1. **Weight shards:**
   - Single shard: `model.safetensors`; **or**
   - Sharded: `model-00001-of-NNNNN.safetensors` … `model-NNNNN-of-NNNNN.safetensors` plus `model.safetensors.index.json`:
     ```json
     {
       "metadata": { "total_size": 1234567890 },
       "weight_map": { "<tensor_key>": "<shard_filename>" }
     }
     ```
   - `metadata.total_size` **MUST** equal the exact sum of tensor payload bytes (`n_bytes`) across **all** tensors in all indexed shards, including any explicit `__pqx_pad__.*` (or legacy `__exl3_pad__.*`) padding tensors.
   - Writers **MAY** add `metadata.shard_sha256`. This object maps each distinct shard filename in `weight_map` to the lowercase SHA-256 digest of the full file (`^[0-9a-f]{64}$`). It **MUST** cover exactly those files and exclude `ngram_embedding.safetensors`. Loaders check the names and digest format at startup. Full-file verification is optional and can run offline (§9).
   - Because legacy readers discover shards via `glob("*.safetensors")`, writers **MUST NOT** leave stray, temporary, or unindexed `*.safetensors` files in the directory.
2. **Optional n-gram / PLE sidecar:** `ngram_embedding.safetensors`.
   - When present, it **MUST** be stored **outside** `model.safetensors.index.json` (excluded from `weight_map` and `metadata.total_size`) and **MUST** accompany a sharded index (`model.safetensors.index.json` present).
   - Its tensor keys **MUST** be disjoint from all model shards. The leaf metadata in §2.3 **MUST** cover its leaves and tensors.
   - Quantized `mul1_ring` PLE leaves with `.trellis` or `.shard_N.trellis` **MUST** reside entirely in the sidecar. Unquantized `BF16`/`F16` PLE `.weight` leaves **MUST** reside in the indexed model shards.
   - Loaders that do not explicitly bind `ngram_embedding.safetensors` **MUST** fail closed when it is present.
3. **`config.json`:** Standard Hugging Face model configuration containing `"quantization_config"` (§2.2).
   - If a separate `lm_head` tensor is emitted alongside `embed_tokens` (or when `lm_head` is quantized), writers **MUST** explicitly set `"tie_word_embeddings": false` at **both** root `config.json` and nested `config.json["text_config"]` (when present) in **both** `"exllamav3-1.7-strict"` and `"pqx-1.0"` profiles (omitting the key is rejected because some model loaders default `tie_word_embeddings` to `true`).
4. **Quantization metadata sidecar.** A v1.0 checkpoint **MUST** contain exactly one `quantization_config.json`, `quantization_config.json.zst` (Zstandard), or `quantization_config.json.gz` (gzip). Only `pqx-1.0` permits compression. Strict and legacy readers use plain JSON. Readers **MUST** reject multiple candidates, including symbolic links.
   - Writers **SHOULD** emit compact UTF-8 JSON for all three variants (§2.3). The limit for each metadata file is 256 MiB of decoded JSON. `config.json` and `model.safetensors.index.json` **MUST** remain uncompressed.
   - The sidecar copies `config.json["quantization_config"]` and adds leaf metadata (§2.3). Only the sidecar can contain `tensor_storage`, `leaf_defaults`, or `leaf_overrides`. Every other key, value, type, and nested field **MUST** match the summary exactly.
   - *Legacy read-only alias:* When reading pre-PQX checkpoints that omit `format_version`, readers **MAY** normalize `avg_bits` to `bits` (rejecting mismatched values if both appear). Compliant PQX v1.0 writers **MUST** emit `bits` and **MUST NOT** emit `avg_bits`.
5. **Tokenizer / processor files** and (for published releases) **`SHA256SUMS`**.

### 2.2 `config.json["quantization_config"]`

#### Strict profile example (`"exllamav3-1.7-strict"`)

```json
{
  "quant_method": "exl3",
  "version": "1.7.4",
  "format_version": "1.0",
  "compat_profile": "exllamav3-1.7-strict",
  "bits": 2.61,
  "head_bits": 6,
  "codebook": "mul1",
  "out_scales": "auto",
  "mtp_bits": 4,
  "rotation_defaults": {
    "exl3": { "kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16" },
    "native": { "kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "none" }
  },
  "shard_alignment": {
    "header_align_bytes": 16384,
    "tensor_ordering": "tiered_desc",
    "pad_tensors": false
  },
  "must_understand": []
}
```

#### Extended profile example (`"pqx-1.0"`)

```json
{
  "quant_method": "pqx",
  "format_version": "1.0",
  "compat_profile": "pqx-1.0",
  "bits": 3.25,
  "head_bits": 6,
  "codebook": "rtq1",
  "rotation_defaults": {
    "trellis": { "kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16" },
    "native": { "kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "none" }
  },
  "shard_alignment": {
    "header_align_bytes": 16384,
    "tensor_ordering": "tiered_desc",
    "pad_tensors": false
  },
  "compute_hint": { "prefill_activation": "auto", "decode_activation": "auto", "out_dtype": "fp16" },
  "must_understand": ["rtq1", "extended_half_rates", "per_expert_mixed_k"]
}
```

#### Field definitions

| Field | Req. | Type / Values | Notes |
|---|:-:|---|---|
| `quant_method` | Yes | `"pqx"` \| `"exl3"` | `"exllamav3-1.7-strict"` allows `"exl3"` (for stock `exllamav3`/HF interop) or `"pqx"` (strict payload, PQX-native loader). `"pqx-1.0"` **MUST** set `"pqx"`. |
| `format_version` | Yes | `"1.0"` | Wire specification version. |
| `compat_profile` | Yes | `"exllamav3-1.7-strict"` \| `"pqx-1.0"` | Profile identifier (§3). |
| `bits` | Yes | `number > 0` | Average checkpoint bits per weight (booleans forbidden). |
| `codebook` | Yes | `"mul1"` \| `"rtq1"` \| `"rtq2"` \| `"utq1_cubic"` | Default trellis codebook. **MUST** be `"mul1"` in `"exllamav3-1.7-strict"`. |
| `must_understand` | Yes | `array<string>` (unique) | Extension tokens a reader **MUST** support before loading (§3.2). **MUST** be `[]` in `"exllamav3-1.7-strict"`. |
| `version` | No | `string` | Optional upstream format interop version (e.g. `"1.7.4"` for strict checkpoints). |
| `head_bits` | No | `number` (`1..16`) | Informational `lm_head` bitrate. |
| `out_scales` | No | `string` | Informational scale mode (e.g. `"auto"`). |
| `mtp_bits` | No | `number` (`1..16`) | Informational multi-token prediction head bitrate. |
| `rotation_defaults` | No | `object` | Optional per-family defaults (`"trellis"` / `"native"` in `"pqx-1.0"`). The strict alias `"exl3"` **MUST NOT** conflict with `"trellis"`. The strict trellis default is `DEFAULT_TRELLIS_ROT` (§6). |
| `shard_alignment` | No | `object` | `header_align_bytes` (`4096` \| `16384` \| `65536`; **16384 recommended**), `tensor_ordering` (`"tiered_desc"` \| `"padded_aligned"` \| `"unspecified"`), `pad_tensors` (`boolean`), optional `tensor_align_bytes` (`128` \| `4096` \| `16384` \| `65536`, only when `pad_tensors: true`). |
| `compute_hint` | No | `object` | Optional top-level advisory defaults (§7). |
| `calibration` | No | `object` | Optional, purely informational summary (e.g. `num_samples`, `seq_len`). **MUST NOT** contain host paths, solver receipts, or internal IDs. |

Unknown top-level keys are **forbidden** by `pqx_config.schema.json` (`unevaluatedProperties: false`) so encoder-internal provenance cannot leak onto the wire.

### 2.3 Leaf metadata in the quantization sidecar

Writers **SHOULD** use compact UTF-8 JSON (`separators=(",", ":")`, no indentation or insignificant whitespace), including before compression. Reference measurements for GLM-5.3-Flash, a 37,152-leaf MoE model, show the effect on sidecar size.

| Encoding | With `stored_tensors` | Without `stored_tensors` |
|---|---:|---:|
| Pretty JSON | 37.71 MB | — |
| Compact JSON | 23.14 MB | 4.82 MB |
| Compact JSON, `.zst` | 0.28 MB | 0.06 MB (about 628× smaller than pretty JSON) |
| Compact JSON, `.gz` | — | 0.10 MB |

The sidecar **MUST** use exactly one of these two forms.

1. `tensor_storage` is a non-empty object with one descriptor for each physical leaf. This form excludes both `leaf_defaults` and `leaf_overrides`.
2. Only `pqx-1.0` permits `leaf_defaults` with optional `leaf_overrides` (default `{}`). Strict and pre-PQX checkpoints **MUST NOT** use either field. `leaf_defaults` is an object of shared descriptor fields. It **MUST NOT** contain `stored_tensors` or `logical_shape`. `leaf_overrides` is an object that maps existing physical leaf names to descriptor objects.

Readers group the non-pad tensor keys from all model shards and the optional PLE sidecar once by leaf name (§3.3). The resulting set **MUST** be non-empty. Leaf names are non-empty module paths such as `lm_head` or `model.layers.0.mlp.experts.0.up_proj`. Reject unknown names, padding keys, `ext`, and names ending in `.ext`.

For each physical leaf, copy `leaf_defaults` and replace fields supplied by its override. Merge `rotation` and `compute_hint` one field at a time when both values are objects. If an override explicitly changes `quant_format`, use the override alone. This drops all previous format fields, including `mul1_multiplier` and `bits_per_weight`. An override can set `quant_format` to `null` to select the omitted format. Apply the top-level `rotation_defaults` and `compute_hint` beneath the resulting descriptor in both cases. UTQ1 gets its complete rotation from the effective leaf descriptor.

In `exllamav3-1.7-strict` v1.0, every leaf **MUST** include `stored_tensors`. In `pqx-1.0`, any leaf **MAY** omit it. On omission, readers derive the map from that leaf's physical headers. An explicit map **MUST** be a non-empty object with exactly the same keys, normalized dtypes, shapes, and byte counts as the headers. Reject `null`, `{}`, and partial maps. Validate each resulting leaf and its cohort identically in both forms (§9).

An explicit `tensor_storage` entry can include both the physical tensor map and leaf-specific fields.

```json
"model.layers.0.mlp.experts.0.up_proj": {
  "stored_tensors": {
    "model.layers.0.mlp.experts.0.up_proj.trellis": { "shape": [128, 32, 40], "n_bytes": 327680, "dtype": "torch.int16" },
    "model.layers.0.mlp.experts.0.up_proj.suh":     { "shape": [2048],        "n_bytes": 4096,   "dtype": "torch.float16" },
    "model.layers.0.mlp.experts.0.up_proj.svh":     { "shape": [512],         "n_bytes": 1024,   "dtype": "torch.float16" },
    "model.layers.0.mlp.experts.0.up_proj.mul1":    { "shape": [],            "n_bytes": 4,      "dtype": "torch.int32" }
  },
  "quant_format": "mul1",
  "bits_per_weight": 2.5,
  "mul1_multiplier": 2212286765,
  "rotation": { "kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16" },
  "compute_hint": { "prefill_activation": "auto", "decode_activation": "auto", "out_dtype": "fp16" }
}
```

- **Dtype normalization:** Writers **MAY** emit either PyTorch dtype strings (required for strict `exllamav3 1.7.4` metadata parity) or canonical `safetensors` wire tags. Readers **MUST** normalize both to canonical wire tags:

  | PyTorch Name | Wire Tag | Width (B) | Strict Profile |
  |---|---|---:|:---:|
  | `torch.int8` | `I8` | 1 | Yes |
  | `torch.uint8` | `U8` | 1 | Yes |
  | `torch.int16` | `I16` | 2 | Yes |
  | `torch.int32` | `I32` | 4 | Yes |
  | `torch.int64` | `I64` | 8 | Yes |
  | `torch.float16` | `F16` | 2 | Yes |
  | `torch.bfloat16` | `BF16` | 2 | Yes |
  | `torch.float32` | `F32` | 4 | Yes |
  | `torch.float8_e4m3fn` | `F8_E4M3` | 1 | No (`pqx-1.0`) |
  | `torch.float8_e5m2` | `F8_E5M2` | 1 | No (`pqx-1.0`) |

  *(Note: `BOOL`, `F64`, and `F8_E8M0` are forbidden in `"exllamav3-1.7-strict"`. `F8_E8M0` is not used by `mxfp8`/`mxfp4` in v1.0; those store E8M0 exponents as `U8`.)*

- **`bits_per_weight`:** JSON integer when whole, else exact JSON float (booleans forbidden). For trellis formats, `16 * bits_per_weight` **MUST** equal `tile_words` (an exact integer in `16..128`).
- **`logical_shape`:** When `in_f` or `out_f` is not divisible by `128`, writers **SHOULD** emit `"logical_shape": [in_f, out_f]` recording unpadded linear dimensions (`in_pad - 128 < in_f <= in_pad`, `out_pad - 128 < out_f <= out_pad`).
- **`mul1` constant:** `0x83DCD12D` (`2212286765` as unsigned 32-bit integer; stored in `.mul1` as a little-endian `I32` scalar with shape `[]`, `n_bytes = 4`, raw bytes `2D D1 DC 83`, signed value `-2082680531`).
- **`n_bytes` invariant:** For every entry in `stored_tensors`, `n_bytes` **MUST** equal `prod(shape) * width(dtype)` and **MUST** match the physical `safetensors` header `data_offsets[1] - data_offsets[0]`.

---

## 3. Compatibility Profiles & `must_understand` Registry

### 3.1 Profile Comparison

| Requirement | `"exllamav3-1.7-strict"` | `"pqx-1.0"` |
|---|---|---|
| `quant_method` | `"exl3"` *(stock interop)* or `"pqx"` | `"pqx"` only |
| `must_understand` | **MUST** be `[]` | Unique tokens from §3.2 |
| `codebook` | `"mul1"` only | `"mul1"`, `"rtq1"`, `"rtq2"`, or `"utq1_cubic"` |
| Permitted leaf `quant_format` | `"exl3"`, `"mul1"` *(alias when `quant_method=="pqx"`)*, or omitted | `"mul1"`, `"exl3"` *(read-only alias)*, `"rtq1"`, `"rtq2"`, `"utq1"`, `"mul1_ring"`, `"fp8_e4m3"`, `"mxfp8_e4m3"`, `"mxfp8_e5m2"`, `"mxfp4"`, `"nvfp4"`, `"fp16"`, `"bf16"`, or omitted |
| Trellis tensor suffix | `.trellis` only (`.ext.*` forbidden) | `.trellis` for unmodified `mul1` outside mixed-`K` cohorts; **`.ext.trellis` REQUIRED** for `rtq1`, `rtq2`, `utq1`, any leaf in a `per_expert_mixed_k` cohort, or any non-strict rate/mask/rotation/scale |
| Native weight suffix | *(not allowed)* | `.weight` (`fp8`/`mxfp8`) or `.weight_packed` (`mxfp4`/`nvfp4`) when unrotated; **`.ext.weight`** / **`.ext.weight_packed`** **REQUIRED** when rotated |
| Allowed `mul1` rates `K` | `{1..8} ∪ {1.5, 2.5, 3.5}` | Strict `mul1` + `rtq1` (`{4.5, 5.5, 6.5}` & `period16_mask`) |
| Trellis rotation | `hadamard`, `block_size=128`, `sides="in_out"`, `scale_dtype="fp16"` only | Any valid rotation (§6) with `custom_rotation` / `bf16_scales` |
| MoE rates | Uniform `K` per `(layer, projection)` AND `K_gate == K_up` | Mixed per-expert `K` and/or `K_gate != K_up` (with tokens) |
| Explicit pad tensors | Forbidden (`pad_tensors: false`) | Allowed (`__pqx_pad__.*`, `pad_tensors: true` + token) |
| Wire dtypes | Strict 8 dtypes (`I8..I64`, `F16`, `BF16`, `F32`) | Strict 8 + `F8_E4M3`, `F8_E5M2` |

### 3.2 Normative `must_understand` Registry

Every compliant PQX reader **MUST** perform a `must_understand` preflight **before** allocating or reading weight payloads. Any unknown or unsupported token **MUST** cause the loader to fail closed.

| Token | Trigger Condition (writer **MUST** include when true) |
|---|---|
| `"per_expert_mixed_k"` | Experts in any MoE `(layer, projection)` cohort do not all share the same `bits_per_weight`. Every trellis leaf in a mixed-`K` cohort **MUST** also use `.ext.trellis` (§3.3). |
| `"split_gate_up_k"` | Any gated MoE expert has `K_gate != K_up`. |
| `"rtq1"` | Any leaf has `quant_format == "rtq1"`. *(Writers **MUST** also include every applicable granular token below so partial-`rtq1` runtimes fail closed accurately.)* |
| `"extended_half_rates"` | Any leaf uses `K ∈ {4.5, 5.5, 6.5}` with canonical mask `0xAAAA`. |
| `"period16_mask"` | Any leaf uses a nonzero mask except `0xAAAA` at `K ∈ {1.5, 2.5, 3.5, 4.5, 5.5, 6.5}`. This includes `K = 7.5` and every non-canonical mask. |
| `"arbitrary_period16_mask"` | Any explicit descriptor, default, or override has a mask different from the canonical mask for its popcount (§5.2). Writers **MUST** also declare `"period16_mask"`. |
| `"custom_rotation"` | Any leaf's effective `rotation` differs from its group default (`DEFAULT_TRELLIS_ROT` for trellis; `DEFAULT_NATIVE_ROT` for native), including `R_IN_ONLY` (`"in_only"`), `"out_only"`, `"none"`, non-128 `block_size`, or future `kind`. |
| `"bf16_scales"` | Any leaf sets `scale_dtype == "bf16"` or stores `suh`/`svh` in `BF16`. |
| `"native_fp8_fp4"` | Any leaf has `quant_format` in `{"fp8_e4m3", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "nvfp4"}`. |
| `"pad_tensors"` | Any shard contains explicit padding tensors (`__pqx_pad__.*`, legacy `__exl3_pad__.*`) or `shard_alignment.pad_tensors == true`. |
| `"utq1"` | Any leaf has `quant_format: "utq1"`. See §5.2.1 for rates, storage, and required tokens. |
| `"rtq2"` | **Reserved Phase-3 slot.** Any leaf has `quant_format == "rtq2"` (or `codebook == "rtq2"`). PQX v1.0 readers without a finalized `rtq2` decoder **MUST** reject. |

#### Runtime support

| Token | `pqx_ext` v0.1 | `pqx_ext` v0.2 *(source)* | `vllm-pqx` 0.1.0 | Status / Notes |
|---|---|---|---|---|
| `pad_tensors` | N/A (loader) | N/A (loader) | Supported | The loader skips pads. |
| `per_expert_mixed_k` | CUDA only (`OptionBMoePlan`) | CUDA + ROCm wave32 (`OptionBMoePlan`) | Supported | Decode and single-sort prefill. |
| `split_gate_up_k` | No | No | Rejected | Planned. |
| `rtq1` | Partial, strict-rate `in_out` only, no `reconstruct_slice` | Partial, adds `reconstruct_slice` and `ExtRatesPlan`, no `period16_mask` | Dense linear at strict rates and `4.5/5.5/6.5` | At strict rates, rotations other than `in_out` and the wide-range `bf16` fallback require `reconstruct_slice`. |
| `extended_half_rates` | No | `ExtRatesPlan` on CUDA and ROCm wave32 | Dense linear only, `4.5/5.5/6.5` with `pqx_ext >= 0.2.0` | Input and output features must be in `1..32768`. For `in_out` and `in_only`, use `gemv` up to 8 rows within the plan limit, then chunked `mma` on CUDA with `has_mma == 1`. Use `reconstruct` and `hgemm_recon` into FP32 output for prefill without MMA and for `out_only` and `none` calls, and `reconstruct` with FP32 matrix multiplication for wide-range `bf16` calls. |
| `period16_mask` | No | No | Rejected | Planned for the 15 nonzero canonical masks, including `K=7.5`. |
| `arbitrary_period16_mask` | No | No | Rejected | Reserved for future support. |
| `custom_rotation` | Partial, native FP8/FP4 via wrapper, no `reconstruct_slice` for trellis | Yes, `reconstruct_slice` and `ExtRatesPlan` | Supported | The plugin uses a native wrapper, `reconstruct_slice` at strict rates or `ExtRatesPlan` at extended half rates. See §6.1 for `in_only`. |
| `bf16_scales` | Partial, plugin factors in-range scales, no `reconstruct_slice` | Yes, both reconstruction methods support wide ranges | Supported | The plugin factors scales. Wide ranges use `reconstruct_slice` at strict rates or `ExtRatesPlan.reconstruct` at extended half rates. |
| `native_fp8_fp4` | N/A (delegated) | N/A (delegated) | Supported | `fp8_e4m3`, `mxfp8_e4m3`, `mxfp4`, `nvfp4`. The plugin rejects `mxfp8_e5m2` and stacked or merged native projections. |
| `utq1` | No | Yes, ABI 1 | Supported on CUDA (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, `sm_121a`) and ROCm (`gfx1201`, `gfx1151`, `gfx1100`) with a matching native build | See §5.2.1. |
| `rtq2` | No | No | Rejected | Reserved for Phase 3. |

Source only: the `pqx_ext` v0.2 column reflects staged kernel source, with no wheel build, ROCm compile, or device run yet. The extension repository tracks builds and verification.

### 3.3 Fail-Closed Isolation & Deterministic Validation

Stock `exllamav3 1.7.4` ignores `quantization_config.json` at load time, `transformers` `Exl3HfQuantizer` scans only keys ending in `.trellis`, and generic `transformers` loaders may skip unknown `quant_method` values — risking silent weight re-initialization or unscaled casts. Furthermore, stock `exllamav3 1.7.4` checks uniform MoE `K` only via a Python `assert` (stripped under `python -O`, `modules/multilinear.py:26`), its x86 CPU MoE offload probes expert 0 only (`modules/block_sparse_mlp_cpu.py:834-845`), and its FP16/FP8 loader loads any `.weight` tensor while ignoring `.suh`/`.svh` (`modules/linear.py:214,287-299`).

The protection depends on the reader.

1. **Method selection.** Every `"pqx-1.0"` checkpoint **MUST** set `"quant_method": "pqx"`. This prevents automatic selection of `Exl3HfQuantizer`. It does not protect generic `transformers` loaders that ignore an unknown method.
2. **Suffix isolation.** The stock `exllamav3 1.7.4` core fails closed on `<leaf>.ext.*`. The `.ext.trellis` check in `Exl3HfQuantizer` applies only when selected, for example on an `"exl3"` checkpoint.
   - **Trellis leaves → `<leaf>.ext.trellis`:** Every `"rtq1"`, `"rtq2"`, or `"utq1"` leaf, every trellis leaf belonging to a `per_expert_mixed_k` MoE `(layer, projection)` cohort (including experts whose `K` happens to equal expert 0), and any trellis leaf with a rate or mask outside the strict set, `rotation != DEFAULT_TRELLIS_ROT`, or `BF16` `suh`/`svh` **MUST** store its packed trellis under **`<leaf>.ext.trellis`** (never `.trellis` or `.trellis_ext`).
     - *Why `.ext.trellis` instead of `.trellis_ext`:* Stock `exllamav3 1.7.4` core looks for `<leaf>.trellis` (`modules/linear.py:536-540`), fails to find it, and raises `ValueError` (`:595`). When selected, `Exl3HfQuantizer` (`integration/transformers.py:278-302`) scans only keys ending in `.trellis` — it would silently skip `.trellis_ext` and leave `nn.Linear` randomly initialized, whereas for `<leaf>.ext.trellis` it strips `.trellis` to get `<leaf>.ext`, finds no matching `nn.Linear` or expert projection, appends `<leaf>.ext` to `skipped`, and raises `ValueError` (`:299-302`).
     - Unmodified `mul1` leaves **outside** any `per_expert_mixed_k` cohort (including uniform-per-projection `split_gate_up_k`, which stock `exllamav3 1.7.4` guards with a non-strippable `TORCH_CHECK` at `blocksparse_mlp.cpp:493`) **MUST** use `<leaf>.trellis`.
     - PQX parsers **MUST** extract suffixes by matching `<leaf>.` prefixes and known multi-dot suffixes (`.ext.trellis`, `.ext.weight`, `.ext.weight_packed`, `.shard_N.trellis`), **never** via naive `key.rpartition(".")`. Model modules in PQX checkpoints **MUST NOT** have a leaf literally named `ext`.
   - **Rotated native leaves → `<leaf>.ext.weight` / `<leaf>.ext.weight_packed`:** Any native `fp8_e4m3`, `mxfp8_e4m3`, or `mxfp8_e5m2` leaf with `rotation != DEFAULT_NATIVE_ROT` **MUST** store its weight under **`<leaf>.ext.weight`** (never `.weight`), and any rotated `mxfp4` or `nvfp4` leaf **MUST** store its packed weight under **`<leaf>.ext.weight_packed`** (never `.weight_packed`), so stock loaders cannot silently serve rotated weights without applying `.suh`/`.svh`. Unrotated native leaves **MUST** use `.weight` / `.weight_packed`.
3. **Physical verification:** Validators **MUST** inspect physical `safetensors` headers and marker bytes, never trusting JSON alone. Specifically:
   - Reject duplicate JSON keys, `NaN`/`Infinity`, duplicate tensor keys across shards, and stray `*.safetensors` files.
   - Verify strict `safetensors 0.8.0` contiguity (start offset `0`, no interior gaps, no trailing bytes) and `header_len <= 100_000_000` B.
   - Verify **every** `.mul1` scalar's 4 physical bytes equal `0x83DCD12D` (little-endian `2D D1 DC 83`), not just the first `.mul1` in each file.
   - Verify no `mxfp8_*` or `mxfp4` `.weight_scale` (E8M0 `U8`) tensor contains reserved byte `255` (`0xFF`, NaN).
   - Verify exact bijection between physical non-pad tensors across the shards and sidecar, materialized leaf descriptors, and model parameters (**complete tensor consumption** — zero silently ignored scales, zero uninitialized model weights).
   - Malformed artifacts **MUST** be rejected outright and **MUST NOT** be silently downgraded from `"exllamav3-1.7-strict"` to `"pqx-1.0"`.

---

## 4. `safetensors` Alignment & Shard Ordering

### 4.1 Header Padding & Limits

Hugging Face `safetensors 0.8.0` rejects non-zero start offsets, interior gaps, and trailing bytes, and enforces `header_len <= 100,000,000` B (decimal 100 MB, strictly less than 100 MiB). Trailing ASCII space (`0x20`) bytes inside the JSON header are valid and accepted by `safetensors 0.8.0` and `exllamav3 1.7.4`.

Let `A = shard_alignment.header_align_bytes`:
- **`A = 16384` (16 KiB) — RECOMMENDED default** for cross-platform `mmap` compatibility (Apple Silicon 16 KiB VM pages, Linux ARM64 4/16 KiB, Linux x86-64 4 KiB, `O_DIRECT` 512 B / 4 KiB, NVMe, and RDMA page registration). Because `16384` is an exact multiple of `4096`, `512`, `256`, `128`, and `16`, every 16 KiB-aligned offset automatically satisfies 4 KiB and SIMD/tensor-core alignment.
- **`A = 4096` (4 KiB) — MINIMUM** for strict `O_DIRECT` and legacy interoperability.
- **`A = 65536` (64 KiB) — OPTIONAL** for 64 KiB-page hosts.

Writers pad the UTF-8 JSON header with trailing `0x20` bytes so that:

```text
data_start = 8 + header_len  ≡  0  (mod A),     header_len <= 100,000,000
```

*(Note: when a shard's unpadded header is within `A - 1` bytes of `100,000,000`, split tensors across an additional shard rather than exceeding `100,000,000`.)*

### 4.2 Tiered Descending Alignment (`"tiered_desc"`, Default)

Placing 4-byte `.mul1` scalars before `.trellis` tensors misaligns every subsequent matrix. To preserve alignment with **zero pad bytes and zero dummy keys** (valid in **both** `"exllamav3-1.7-strict"` and `"pqx-1.0"`), writers pack each shard in five contiguous descending-alignment tiers:

1. **Tier 1 — `n_bytes % 16384 == 0`:** Every tensor remains 16 KiB-aligned (when `A >= 16384`). For a trellis tensor with `r = in_pad / 128`, `c = out_pad / 128`, and `w = tile_words`, `n_bytes = 128 * r * c * w`, so it lands in Tier 1 iff `r * c * w % 128 == 0` (equivalently, for half-rates, `r * c * round(2 * K) % 16 == 0`). Also holds large `embed_tokens` and PLE tables.
2. **Tier 2 — `n_bytes % 4096 == 0` (and not `% 16384`):** Preserves 4 KiB alignment (trellis predicate: `r * c * w % 32 == 0`, or `r * c * round(2 * K) % 4 == 0`).
3. **Tier 3 — `n_bytes % 128 == 0`:** All `suh`/`svh` vectors (`256 B` multiples) and small trellis tiles.
4. **Tier 4 — Remaining multi-byte tensors** (norms, biases, `I64` tables), sorted descending by `n_bytes & -n_bytes` (largest power-of-two factor).
5. **Tier 5 — Tail scalars:** 4-byte scalars (`.mul1`, `.weight_global_scale`, `.input_global_scale`) and 1-byte tensors.

*For `O_DIRECT` reads, bounce-read only the final unaligned `< 4 KiB` (or `< 16 KiB`) tail slice into an aligned buffer.*

### 4.3 Explicit Pad Tensors (`"pqx-1.0"` Only)

When strict per-tensor `tensor_align_bytes` alignment (default `header_align_bytes`, recommended `16384`) **and** `file_size % header_align_bytes == 0` are required (e.g., direct zero-copy `mmap` of every individual tensor or aligned DMA without tail bounce):

- Set `pad_tensors: true` (and optionally `tensor_ordering: "padded_aligned"`, `tensor_align_bytes: 16384` or `4096`) and add `"pad_tensors"` to `must_understand`.
- Insert zero-filled `U8` 1-D tensors named `__pqx_pad__.000000`, `__pqx_pad__.000001`, … *(Transitional readers **MAY** also skip legacy `__exl3_pad__.*` tensors when `"pad_tensors"` is declared.)*
- Pad tensors **MUST** contain all `0x00` bytes (validators reject nonzero pad bytes).
- Pad tensors **MUST** be listed in `model.safetensors.index.json["weight_map"]` and counted in `metadata.total_size` (therefore `pad_tensors: true` requires a sharded index), and **MUST** be omitted from `tensor_storage`.
- Pad tensors **MUST NOT** be placed in `ngram_embedding.safetensors` and **MUST NOT** be interleaved between contiguous PLE `.shard_N.trellis` tensors.
- Forbidden in `"exllamav3-1.7-strict"`.

---

## 5. Supported Codebooks & Tensor Formats

Let logical linear dimensions be `(in_f, out_f)` with `in_pad = ceil(in_f / 128) * 128` and `out_pad = ceil(out_f / 128) * 128`.

### 5.1 Format Table

| `quant_format` | Profile | Bitrate / Divisibility | Exact Tensor Suffixes, Wire Dtype & Shape | Normative Decode / Notes |
|---|---|---|---|---|
| `mul1` *(alias `exl3`)* | Strict & `pqx-1.0` | `K ∈ {1..8} ∪ {1.5, 2.5, 3.5}` | `.trellis` *(or `.ext.trellis` inside a `per_expert_mixed_k` cohort)* `I16` `[in_pad/16, out_pad/16, 16*K]`; `.suh` `F16` `[in_pad]` *(legacy `.su` `I16` `[in_pad/16]`)*; `.svh` `F16` `[out_pad]` *(legacy `.sv` `I16` `[out_pad/16]`)*; `.mul1` `I32` `[]` (`0x83DCD12D`); opt `.bias` `F16` `[out_pad]` or `[out_f]` | Unmodified `exllamav3 1.7.4` `mul1` baseline. Stored `[in, out]`, `q256 = 256*K`. Exactly one scale per side (`suh XOR su`, `svh XOR sv`); no `.scale` or `.mcg`. New writers **SHOULD** emit `.suh`/`.svh` (legacy `.su`/`.sv` break some CPU offload paths). |
| `rtq1` | `pqx-1.0` | `K ∈ {1..8}`, `{1.5..6.5}` half, or `period16_mask` `1/16`-bpw (`16 <= tile_words <= 128`) | **`.ext.trellis`** `I16` `[in_pad/16, out_pad/16, tile_words]`; `.suh` `F16`\|`BF16` `[in_pad]`; `.svh` `F16`\|`BF16` `[out_pad]`; `.mul1` `I32` `[]` (`0x83DCD12D`); opt `.bias` `F16`\|`BF16` `[out_pad]` or `[out_f]` | Extended `mul1` trellis with `4.5/5.5/6.5`, `period16_mask` (§5.2), `R_IN_ONLY` / `"out_only"` / `"none"` rotation (§6), and `BF16` scales. Always uses `.ext.trellis` and declares `"rtq1"` plus each applicable token. |
| `utq1` | `pqx-1.0` | 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8 bpw | `.ext.trellis` I16, `.utq1` I32, `.su` and `.sv` F16 or BF16, optional `.bias` | Cubic codebook and 16-aligned dimensions (§5.2.1). |
| `rtq2` | `pqx-1.0` *(reserved Phase 3)* | Defined by future `rtq2` spec | **`.ext.trellis`** `I16` `[in_pad/16, out_pad/16, tile_words]`; **`.rtq2`** `I32` `[]` *(not `.mul1`)*; scales/bias per future spec | Reserved slot for a future codebook family distinct from `mul1`. **MUST** declare `"rtq2"` in `must_understand`. No `rtq2` decode math is finalized in v1.0; v1.0 readers **MUST** fail closed. |
| `mul1_ring` *(embed)* | Strict *(omitted `quant_format`)* & `pqx-1.0` | `K ∈ {1..8}` int | `.trellis` `I16` `[vocab, G * (1 + 16 * K)]` where `G = ceil(H / 256)`; `.signs` `F16` `[G, 256]` | Per 256-dim group `g`: first `I16` is the `F16` group scale; `group = signs[g] * H_256(mul1_decode(states) * scale)`. Not supported by `transformers` `Exl3HfQuantizer`. |
| `mul1_ring` *(PLE / n-gram)* | Strict *(omitted `quant_format`)* & `pqx-1.0` | `K ∈ {1..8}` int; `0 < dim <= 256`, `dim % 16 == 0` | `.trellis` *(or physically adjacent `.shard_N.trellis`)* `I16` `[rows, 1 + dim * K / 16]`; `.head_bias` `F16` `[H_n, dim]`; `.head_offsets` `I64` `[H_n]`; `.head_vocab_sizes` `I64` `[H_n]`; `.layer_multipliers` `I64` `[L_n]` | Stored in `ngram_embedding.safetensors` (§2.1; selected by `.trellis` suffix — plain `BF16` PLE uses `.weight`). Word 0 of each row is the `F16` row scale. Sidecar `__metadata__` (§5.3). |
| `fp8_e4m3` | `pqx-1.0` | 8 bpw | `.weight` *(or **`.ext.weight`** if rotated)* `F8_E4M3` `[out_f, in_f]`; **channel:** `.weight_scale` `F32` `[out_f, 1]`; **block (`128×128`):** **`.weight_scale_inv` ONLY** `F32` `[ceil(out_f/128), ceil(in_f/128)]`; opt `.bias` | **MULTIPLY:** `w = w_fp8 * scale` (§5.4). `.weight_scale` is **FORBIDDEN** for block scales (stock `exllamav3` `linear.py:155-165` pads smaller 2D `.weight_scale` with ones, leaving blocks unscaled). Set `scale_strategy`: `"channel"` or `"block"` (+ `block_structure: [128, 128]`). |
| `mxfp8_e4m3` / `mxfp8_e5m2` | `pqx-1.0` | 8 bpw; `in_f % 32 == 0` | `.weight` *(or **`.ext.weight`** if rotated)* `F8_E4M3`\|`F8_E5M2` `[out_f, in_f]`; `.weight_scale` `U8` `[out_f, in_f/32]`; opt `.bias` | **MULTIPLY:** `w = w_fp8 * 2^(byte - 127)` (OCP MX E8M0 `U8`, bias 127; `byte == 255` NaN forbidden). Set `scale_strategy: "group"`, `group_size: 32`. |
| `mxfp4` | `pqx-1.0` | 4 bpw; `in_f % 32 == 0` | `.weight_packed` *(or **`.ext.weight_packed`** if rotated)* `U8` `[out_f, in_f/2]`; `.weight_scale` `U8` `[out_f, in_f/32]`; opt `.bias` | **MULTIPLY:** `w = E2M1(code) * 2^(byte - 127)` (§5.4). Set `scale_strategy: "group"`, `group_size: 32`. |
| `nvfp4` | `pqx-1.0` | 4 bpw; `in_f % 16 == 0` | `.weight_packed` *(or **`.ext.weight_packed`** if rotated)* `U8` `[out_f, in_f/2]`; `.weight_scale` `F8_E4M3` `[out_f, in_f/16]`; `.weight_global_scale` `F32` `[1]`; req. for W4A4: `.input_global_scale` `F32` `[1]`; opt `.bias` | **MULTIPLY then DIVIDE:** `w = E2M1(code) * weight_scale / weight_global_scale` (**divisor!**; §5.4). Set `scale_strategy: "tensor_group"`, `group_size: 16`. |
| `fp16` / `bf16` *(or omitted)* | Strict *(omitted)* & `pqx-1.0` | 16 bpw *(or 32 bpw for retained `F32` norms/routers)* | `.weight` `F16`\|`BF16`\|`F32` `[out_f, in_f]` *(or `[d]`, etc.)*, optional `.bias` / `.e_score_correction_bias` / standalone `.expert_bias` | Unquantized native passthrough with no scale tensor. Omit `quant_format` for retained `F32` tensors and in the strict profile. |

**Scale granularity.** `mul1`/`rtq1` use rank-1 factors `(suh, svh)`, `fp8_e4m3` uses a scalar per channel or `128×128` block, `mxfp8`/`mxfp4` use E8M0 per group of 32, `nvfp4` uses a scale per group of 16 plus a global divisor, and `fp16`/`bf16` use no scale tensor.

*Note on `exl3` alias:* When targeting stock `exllamav3 1.7.4` under `"exllamav3-1.7-strict"` with `quant_method: "exl3"`, writers **MUST** emit `"quant_format": "exl3"` for `mul1` leaves. Under `"pqx-1.0"` (or strict with `quant_method: "pqx"`), writers **SHOULD** emit `"quant_format": "mul1"`, and PQX readers **MUST** accept `"exl3"` as a read-only alias when all strict `mul1` invariants hold.

*Note on optional rotation of native leaves:* When a native `fp8`/`mxfp8`/`mxfp4`/`nvfp4` leaf includes `rotation != DEFAULT_NATIVE_ROT`, it **MUST** use `.ext.weight` (or `.ext.weight_packed`), enforce `in_f % block_size == 0` with `.suh` (`[in_f]`, `F16`\|`BF16`) iff `sides ∈ {"in_only", "in_out"}`, enforce `out_f % block_size == 0` with `.svh` (`[out_f]`, `F16`\|`BF16`) iff `sides ∈ {"out_only", "in_out"}`, and declare `"custom_rotation"` (plus `"bf16_scales"` if `BF16`) in `must_understand` (§6.2).

### 5.2 `rtq1` `period16_mask` & `1/16`-bpw Granularity

Each `16×16` trellis tile (256 weights) is partitioned into 16 sub-slots (period 16):

- `ka`: integer base bitrate (`1 <= ka <= 8`).
- `period16_mask`: unsigned 16-bit integer (`0 <= mask <= 65534`; `0xFFFF` is **forbidden** so `(ka, mask)` is canonical — encode `ka` + `0xFFFF` as `ka + 1` + `0x0000`). Bit `b` (`0..15`, LSB = slot 0) selects `ka + 1` bits when `1`, and `ka` bits when `0`. When `ka == 8`, `period16_mask` **MUST** be `0x0000`.
- `tile_words = 16 * ka + popcount(period16_mask)` (`16 <= tile_words <= 128`), matching `ext.trellis` `shape[2]`.
- `bits_per_weight = tile_words / 16 = ka + popcount(period16_mask) / 16` (exact dyadic rational in IEEE-754 binary64).

For `p = popcount(period16_mask)`, the canonical Bresenham spread fixes the slot positions as well as the rate. Bit 0 is the rightmost bit in the table.

```python
def mask(p):
    return sum(1 << i for i in range(16) if ((i + 1) * p) // 16 > (i * p) // 16)
```

| `p` | `frac` (bpw) | Hex | Decimal | Binary (15…0) |
|---:|---:|---:|---:|---:|
| 0 | 0/16 | `0x0000` | 0 | `0000000000000000` |
| 1 | 1/16 | `0x8000` | 32768 | `1000000000000000` |
| 2 | 2/16 | `0x8080` | 32896 | `1000000010000000` |
| 3 | 3/16 | `0x8420` | 33824 | `1000010000100000` |
| 4 | 4/16 | `0x8888` | 34952 | `1000100010001000` |
| 5 | 5/16 | `0x9248` | 37448 | `1001001001001000` |
| 6 | 6/16 | `0xA4A4` | 42148 | `1010010010100100` |
| 7 | 7/16 | `0xAA54` | 43604 | `1010101001010100` |
| 8 | 8/16 | `0xAAAA` | 43690 | `1010101010101010` |
| 9 | 9/16 | `0xD5AA` | 54698 | `1101010110101010` |
| 10 | 10/16 | `0xDADA` | 56026 | `1101101011011010` |
| 11 | 11/16 | `0xEDB6` | 60854 | `1110110110110110` |
| 12 | 12/16 | `0xEEEE` | 61166 | `1110111011101110` |
| 13 | 13/16 | `0xFBDE` | 64478 | `1111101111011110` |
| 14 | 14/16 | `0xFEFE` | 65278 | `1111111011111110` |
| 15 | 15/16 | `0xFFFE` | 65534 | `1111111111111110` |

Writers **MUST** use `mask(p)` unless they declare both `period16_mask` and `arbitrary_period16_mask`. Readers **MUST** reject unsupported masks even when the tile width matches. At `K=2.25`, `0x8888` is canonical and `0x1111` requires both tokens. At `K=2.5`, `0x5555` also requires both tokens.

| Rate class | `ka` | `period16_mask` | `tile_words` | Suffix | Required `must_understand` |
|---|---:|---:|---:|---|---|
| Integer `1..8` | `K` | `0x0000` *(may omit)* | `16 * K` | `.trellis` *(`mul1` uniform)* / `.ext.trellis` *(`rtq1` or mixed-`K`)* | *(none for strict `mul1`)* |
| Strict half `{1.5, 2.5, 3.5}` | `floor(K)` | `0xAAAA` *(may omit)* | `16 * K` (`24, 40, 56`) | `.trellis` *(`mul1` uniform)* / `.ext.trellis` *(`rtq1` or mixed-`K`)* | *(none for strict `mul1`)* |
| Extended half `{4.5, 5.5, 6.5}` | `floor(K)` | `0xAAAA` | `72, 88, 104` | `.ext.trellis` | `"rtq1"`, `"extended_half_rates"` |
| Other canonical fractions (including `7.5`) | `1..7` | `mask(p)` | `16*ka + p` | `.ext.trellis` | `"rtq1"`, `"period16_mask"` |
| Non-canonical spread | `1..7` | `m != mask(popcount(m))` | `16*ka + popcount(m)` | `.ext.trellis` | `"rtq1"`, `"period16_mask"`, `"arbitrary_period16_mask"` |

For dense `rtq1`, the plugin uses `ExtRatesPlan` only for `k2 = 2 * K` in `{9, 11, 13}`, `period16_mask == 0xAAAA` and input and output dimensions in `1..32768`. It rejects `K = 7.5` and other extended masks.

### 5.2.1 UTQ1 cubic trellis

Use `quant_method: "pqx"`, `format_version: "1.0"`, and
`compat_profile: "pqx-1.0"`. Use summary `codebook: "utq1_cubic"`
when all trellis leaves use UTQ1. Use `"mul1"` in a hybrid with legacy
trellis leaves. Each UTQ1 leaf has this effective descriptor.

```json
{"quant_format":"utq1","codebook":"utq1_cubic","bits_per_weight":6.5,"rotation":{"kind":"none","block_size":0,"sides":"none","scale_dtype":"fp16"}}
```

Declare `utq1` and `custom_rotation` in `must_understand`. Add
`bf16_scales` for BF16 scales. Add `per_expert_mixed_k` for different
rates in one expert projection cohort, and `split_gate_up_k` for
different gate and up rates in a UTQ1 MoE layer. The `utq1` token
covers all twelve rates. Legacy tokens still apply to legacy leaves.
Publish compressed release metadata in `quantization_config.json.zst`.
Omit calibration and encoder provenance from this metadata.

Let `K` be input features, `N` output features, `k2 = 2*bits_per_weight`,
and `T = 8*k2`. Both dimensions must be positive multiples of 16 on each
physical TP shard. If supplied, `logical_shape` must equal `[K,N]` and
`tile_words` must equal `T`.

| Leaf suffix | Dtype | Shape |
| --- | --- | --- |
| `.ext.trellis` | I16 | `[K/16,N/16,T]` |
| `.utq1` | I32 | Scalar `0x31515455`, bytes `55 54 51 31` |
| `.su` | F16 or BF16 | `[K]` |
| `.sv` | Same as `.su` | `[N]` |
| `.bias` (optional) | F16, BF16, or F32 | `[N]` |

Validate `quant_format` before interpreting the two scale tensors. Each
scale retains its signed finite value and stored bits. Apply §6.3 scale
balancing before the FP16 cast. If no feasible balance exists, store both
scales in BF16. A UTQ1 leaf cannot have `.mul1`, `.trellis`, `.suh`, or
`.svh`. Legacy multiplier and period-mask fields are invalid on this leaf.

For each tile, read each 32-bit little-endian word from its most significant
bit to its least significant bit. For input row `i` and output column `j`
within a tile, compute `p = 32*(j%8) + 8*((i%8)//2) + 4*(j//8) + 2*(i//8) + i%2`.
The state is the circular 16-bit window ending just before bit
`(p+1)*k2//2` in the `128*k2`-bit tile stream.

```text
h = (state * 0x83DCD12D) mod 2^32
z = sum of the four unsigned bytes of h
t = FMA16(halfbits(0x6400 + z), halfbits(0x16EE), halfbits(0xC131))
C = RN16(t * FMA16(t, t, 1.0))
```

The logical weight is `diag(su) * C * diag(sv)`. Tile decode returns
unscaled FP16 values. GEMV and selective columns scale the activation
and accumulate in FP32. The batched FP16 MMA path uses FP32 accumulation
and a per-row power-of-two exponent after multiplying by `su`. It restores
the exponent after applying `sv`. The path has no data-dependent FP64
subnormal fallback. The plugin uses native `pqx_ext` UTQ1 ABI 1 to serve
this format.

Payload bytes are `K*N*k2/16 + 2*(K+N) + 4`, plus any bias. Resident
leaf bytes omit the marker. For Qwen3.8-27B `in_proj_a` and `in_proj_b`,
`K=5120` and `N=48`; TP1 and column TP3 are valid. Column TP2 splits
at 24 and fails. At 6 bpw the TP1 required payload is 194,660 bytes.
The module `vllm_pqx.runtime_contract` publishes machine-readable byte
rules for leaves, expert plans, and aligned slabs. The plugin reports
bind-time static route counts through `vllm_pqx.ops.utq1_route_census`,
eager-only forward dispatch counts (excluding warmup) through
`vllm_pqx.ops.utq1_dispatch_counts`, and owning resident storage through
`vllm_pqx.ops.resident_tensors`.

### 5.3 PLE / N-gram Sidecar `__metadata__`

When `ngram_embedding.safetensors` is present, its `safetensors` `__metadata__` map (all string values) **MUST** include:

- `format`: `"exl3_ngram_trellis"` (required for strict 1.7.4 interop) or `"pqx_ngram_trellis"` (allowed in `"pqx-1.0"`).
- `version`: `"1"`.
- `K`: decimal integer string in `"1".."8"`.
- `codebook`: `"mul1"`.
- `row_dim`, `rows`, `shard_rows`: positive decimal integer strings (`0 < row_dim <= 256`, `row_dim % 16 == 0`).
- `source`: **`""`** (empty string — **MUST NOT** contain a local host path or URI).

### 5.4 Explicit Native Scale Semantics (Multiply vs. Divide) & FP4 Packing

Because `fp8_e4m3`, `mxfp*`, and `nvfp4` use **opposite** scale conventions across industry tooling, PQX v1.0 specifies the exact dequantization operator for every scale tensor:

| Format | Scale Tensor | Shape & Wire Dtype | Operation on Dequant | Normative Dequant Equation |
|---|---|---|---|---|
| `fp8_e4m3` (channel) | `.weight_scale` | `[out_f, 1]` `F32` | **MULTIPLY** | `w = w_fp8 * weight_scale` |
| `fp8_e4m3` (block) | `.weight_scale_inv` | `[ceil(out_f/128), ceil(in_f/128)]` `F32` | **MULTIPLY** *(despite `_inv` name!)* | `w = w_fp8 * weight_scale_inv` |
| `mxfp8_e4m3` / `e5m2` | `.weight_scale` | `[out_f, in_f/32]` `U8` (E8M0) | **MULTIPLY** | `w = w_fp8 * 2^(byte - 127)` |
| `mxfp4` | `.weight_scale` | `[out_f, in_f/32]` `U8` (E8M0) | **MULTIPLY** | `w = E2M1(code) * 2^(byte - 127)` |
| `nvfp4` (block) | `.weight_scale` | `[out_f, in_f/16]` `F8_E4M3` | **MULTIPLY** | `w = E2M1(code) * weight_scale / weight_global_scale` |
| `nvfp4` (global weight) | `.weight_global_scale` | `[1]` `F32` (finite, `> 0`) | **DIVIDE (divisor)** | `w = E2M1(code) * weight_scale / weight_global_scale` |
| `nvfp4` (global input, W4A4) | `.input_global_scale` | `[1]` `F32` (finite, `> 0`) | **DIVIDE (divisor)** | `x = E2M1(x_code) * x_scale / input_global_scale` |

> **Critical `nvfp4` invariant:** Both `.weight_global_scale` and `.input_global_scale` are stored in the **quantization-side domain** (`amax_fp4 * amax_fp8 / amax_tensor`) and are therefore **divisors** during dequantization (and multipliers during activation quantization). Conversely, `.weight_scale_inv` in `fp8_e4m3` block quantization stores `1 / quant_scale` and is a **multiplier** during dequantization. Inverting either convention silently corrupts every output.

**FP4 E2M1 nibble packing (`mxfp4` and `nvfp4`):** Each `U8` byte in `.weight_packed` (`[out_f, in_f/2]`) packs two consecutive elements along `in_f`: low nibble (`byte & 0x0F`) = even column `2j`, high nibble (`(byte >> 4) & 0x0F`) = odd column `2j + 1`. The 4-bit OCP MX E2M1 value table (`code = 0..15`, bit 3 = sign, bits 2..1 = biased exponent, bit 0 = mantissa) is:

`[+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]`.

---

## 6. Rotation Metadata & Sign-Folding Contract

### 6.1 `rotation` Object

Each leaf inherits `rotation_defaults["trellis"]` (or legacy `"exl3"`) for `mul1`/`rtq1`/`rtq2`, or `rotation_defaults["native"]` for native `fp8`/`mxfp8`/`mxfp4`/`nvfp4` leaves, unless overridden by a leaf-level `"rotation"` object:

```json
{ "kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16" }
```

Group defaults (when omitted):
- `DEFAULT_TRELLIS_ROT = {"kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16"}`
- `DEFAULT_NATIVE_ROT  = {"kind": "none",     "block_size": 0,   "sides": "none",   "scale_dtype": "none"}`

Field values:
- `kind`:
  - `"hadamard"` — orthonormal block-diagonal Walsh-Hadamard transform (Sylvester construction) scaled by `block_size ** -0.5` (identical mathematical basis for matrix-multiply and butterfly evaluations; only FP rounding order may differ).
  - `"none"` — identity (no rotation). Requires `block_size == 0` and `sides == "none"`.
  - Reserved for future minor versions: `"orthogonal"`, `"dct"`.
- `block_size`: `128` (standard trellis; `256` for `mul1_ring` `embed` groups); `0` when `kind == "none"`; reserved: `64`, `256`, `512`. Must be `> 0` when `kind != "none"`.
- `sides` (wire token / symbolic shorthand):
  - `"in_out"` (`R_IN_OUT`) — both input and output rotations active (default for `mul1`).
  - `"in_only"` (`R_IN_ONLY`) — input rotation active only (`H_out = I`). This `rtq1` mode removes the output Hadamard transform during decode. In 4B tests, `in_only` showed degradation (`1/114` vs. `in_out`). The metric and prompt set are outside this wire spec. We discourage `in_only` for trellis leaves.
  - `"out_only"` (`R_OUT_ONLY`) — output rotation active only (`H_in = I`).
  - `"none"` (`R_NONE`) — no rotation (`H_in = H_out = I`; requires `kind == "none"`, `block_size == 0`).
- `scale_dtype`: `"fp16"` | `"bf16"` (requires `"bf16_scales"`) | `"none"` (no `suh`/`svh` tensors; valid for unrotated native leaves, forbidden for trellis leaves that carry `suh`/`svh`). Note that an unrotated `rtq1` leaf keeping diagonal `F16` scales uses `{"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"}`.

### 6.2 Reconstruction Equations & Orientation

- **Trellis leaves (`mul1`, `rtq1`), stored `[in_pad, out_pad]`:**
  ```text
  W_PQX = diag(suh) @ H_in @ W_inner @ H_out @ diag(svh)
  W_pt  = W_PQX.T[:out_f, :in_f]
  ```
  Substitute `H_in = I` when `sides ∈ {"out_only", "none"}`, and `H_out = I` when `sides ∈ {"in_only", "none"}`. Note that `suh` (`[in_pad]`) and `svh` (`[out_pad]`) remain present even when `H_in = I` or `H_out = I` (representing pure per-channel scales; set to `±1.0` or `1.0` if unscaled).
- **Rotated native leaves (`fp8`/`mxfp8`/`mxfp4`/`nvfp4`), stored `[out_f, in_f]`:**
  ```text
  W_pt = diag(svh) @ H_out @ W_native @ H_in @ diag(suh)
  ```
  where `svh` (`[out_f]`) scales rows and `suh` (`[in_f]`) scales columns (with `H_in = I` / `H_out = I` / `diag = I` when a side is omitted).

### 6.3 Sign Folding & FP16 Overflow/Underflow Guard

- **Signed scales:** `suh` and `svh` are **signed** vectors folding `±1` Rademacher signs into positive per-channel scales. (In legacy bitfield-packed `.su`/`.sv` `I16`, bit `i` of `uint16` decodes to `1.0 - 2.0 * bit`.) Zero entries are permitted only on verified dead or padded channels. Post-pack tools **MUST** preserve signs and **MUST NOT** assert `suh > 0` or `svh > 0`.
- **Feasible-interval `α`-balancing (`F16` → `BF16` promotion):** Exploiting `(suh, svh) → (α · suh, svh / α)` invariance for `α > 0`, let `L = 2^-14`, `U = 65504.0`, and let `u_min, u_max, v_min, v_max` be the nonzero absolute extrema of `suh` and `svh` (preserving verified zero channels; if either side is identically zero, skip balancing and store zeros directly). Compute:
  ```text
  lo = max(L / u_min, v_max / U)
  hi = min(U / u_max, v_min / L)
  raw = math.sqrt(v_max) / math.sqrt(u_max)
  if lo <= hi and math.isfinite(raw) and math.isfinite(lo) and math.isfinite(hi):
      α = clamp(raw, lo, hi)
  else:
      α = math.nan
  ```
  Take the two square roots separately to avoid overflow in the ratio of the extrema. Only if `math.isfinite(α)` and `α > 0`, cast `(α · suh, svh / α)` to `F16`. Check that each originally nonzero entry keeps its sign and has finite magnitude in `[L, U]`. If `lo > hi`, `α` is non-finite or non-positive, or any cast check fails, writers **MUST** emit the leaf as `rtq1` with `scale_dtype: "bf16"` (`BF16` `suh`/`svh`, `.ext.trellis`, and `"bf16_scales"` + `"custom_rotation"` + `"rtq1"` in `must_understand`).
- **Pre-cast precision requirement:** Encoders emitting `BF16` scales (or performing `α`-balancing range recovery) **MUST** retain and balance `suh` and `svh` in `FP32` or `FP64` **before** any `F16` cast. Upstream quantizers that cast scales to `F16` prior to returning (such as stock `exllamav3 1.7.4`) permanently destroy overflowed entries (`±inf`) and live-channel underflows (`0.0`); those **MUST** be rejected rather than promoted, and promoting an already-`F16` subnormal to `BF16` yields only 8 significant bits instead of 11.

---

## 7. Optional Runtime Compute Hints (Zero Wire Bytes)

Advisory per-leaf (or top-level default) object inside `quantization_config.json` — **never** stored as tensor bytes and **never** listed in `must_understand`:

```json
{ "prefill_activation": "auto", "prefill_activation_terms": "auto", "decode_activation": "auto", "out_dtype": "fp16" }
```

- `prefill_activation`: `"auto"` | `"int8"` | `"fp16"` | `"fp8"` | `"bf16"` (e.g. `"fp16"` for outlier-sensitive leaves or `mul1` `K >= 6`, where fixed 256-level INT8 activation quantization floors precision; `"int8"` is typically eligible for `mul1` `K <= 5`).
- `prefill_activation_terms` accepts `"auto"` (default), `1`, or `2`. This optional hint selects one activation term (`T=1`) or an additional quantized residual (`T=2`) for future prefill kernels. It adds zero tensor bytes and **MUST NOT** appear in `must_understand`. Readers that lack this option ignore it. Boolean values are invalid.
- `decode_activation`: `"auto"` | `"int8"` | `"fp16"`.
- `out_dtype`: `"auto"` | `"fp16"` | `"bf16"` | `"fp32"` (advisory accumulator/output precision hint).
- Readers **MUST** safely ignore unknown hint keys or unsupported hint values (falling back to runtime defaults) so hints never break forward compatibility.

---

## 8. Mixture-of-Experts (MoE) Layout

- **Independent expert leaves & projection detection:** Each routed expert projection is stored as an independent leaf (e.g. `...experts.{e}.{gate_proj,up_proj,down_proj}.*` or `...experts.{e}.{w1,w3,w2}.*`). Validators **MUST** resolve `(layer_group, expert_id, role)` via model architecture metadata — or, when validating metadata standalone, support **both** `{gate_proj, up_proj, down_proj}` and `{w1, w3, w2}` (never a `{gate,up,down}_proj`-only regex!) and reject any unrecognized projection name under `experts.{e}.*`.
- **Profile placement & fail-closed suffix:** Uniform `K` per `(layer, projection)` and `K_gate == K_up` are constraints of `"exllamav3-1.7-strict"` **only**, not of the wire container. In `"pqx-1.0"`:
  - Mixed `K` across experts in a `(layer, projection)` cohort requires `"per_expert_mixed_k"` **and** requires every trellis leaf in that cohort to use **`.ext.trellis`** (§3.3) so stock `exllamav3 1.7.4` cannot silently load the cohort under `python -O` or x86 CPU offload using expert 0's `K`.
  - `K_gate != K_up` within any gated expert requires `"split_gate_up_k"` (when each projection cohort is otherwise uniform across experts, `.trellis` remains valid because stock `exllamav3 1.7.4` enforces `K_gate == K_up` via `TORCH_CHECK`).
- **Offload & parallelism safety:**
  - Expert-parallel (EP) placement **SHOULD** balance memory by exact summed tensor bytes per expert, not expert count.
  - Tensor-parallel (TP) splits across rotated trellis axes **MUST** preserve 128-element block alignment (`offset % 128 == 0` and `width % 128 == 0`).
  - Runtimes supporting CPU MoE offload **MUST** inspect **all** local experts before enabling offload and refuse mixed-`K` groups unless per-expert byte strides are supported.

### 8.1 Tensor-Parallel Byte-Span Planning

`vllm_pqx.tp_spans` uses no tensor runtime. `read_safetensors_header(path)` reads only
the header and returns `(header, header_len)`. For a leaf in that shard,
`plan_leaf_spans` returns `ByteSpan(tensor_key, offset_bytes, length_bytes)` records
in file order. Each absolute offset is `8 + header_len + data_offsets[0] + rel_off`,
where `rel_off` is the byte offset within the tensor. `assemble_span_bytes` reads
these spans from a path or binary stream and joins the bytes for each key in order.

Use `row` to split inputs and `col` to split outputs. Supply a rank and TP size,
an offset and width, or a list of segments. The default `replicated` reads all
tensors. A full logical slice includes the stored padding. For a trellis matrix
in `[in_pad, out_pad]` order, one `row` slice needs one span. A strict `col`
sub-slice needs `in_pad // 16` spans. A full-width slice needs one. Native
weights use `[out_f, in_f]` order, so a `col` slice is contiguous. Only the
scales and bias on the split axis are sliced. Global scales and markers stay whole.

For a partial slice, the offset **MUST** be a multiple of the largest applicable
unit. The width **MUST** also be a multiple of that unit unless the trellis
slice ends at the logical dimension `dim`. For every such final slice, even
one with an aligned width, `plan_leaf_spans` reads to the stored 128-padded
boundary. A `bias` stored at `[dim]` still ends at `dim`. Use 128 for a rotated axis or
block-scaled `fp8_e4m3`, 16 for an unrotated trellis axis, 32 for `mxfp8` and
`mxfp4` inputs, and 16 for `nvfp4` inputs. Other native axes use one element.

For fused QKV or gate/up leaves, `partition_segments` takes the full checkpoint
widths. KV replicas share a slice. `coalesce_segments` joins adjacent slices,
including fully replicated K and V. Before loading a trellis layer, every rank
checks the same `block_size=128` rule on the base and local width of each split
segment. Only the final range may include tail padding. The loader removes that
padding from the output. For mixed-rate experts, plan each projection with its
own tile width.

---

## 9. Reference Validation Checklist

`docs/pqx_config.schema.json` is the normative JSON Schema Draft 2020-12 schema for writers, offline validation, and CI. At startup, the plugin uses a single-pass native Python scan of leaf metadata. It checks the effective descriptors against physical headers and then resolves cohort requirements. It never imports `jsonschema` or runs a schema traversal over a large `tensor_storage` map. The package is optional at runtime.

Validators **MUST** reject errors without downgrading profiles.

1. **Strict JSON.** Apply the file selection and size limits in §2.1. Limit decompressed bytes during streaming. Parse the summary, sidecar, optional shard index, and all shard headers. Reject duplicate keys, `NaN`, and `Infinity`.
2. **Schema and parity.** Check the summary and decoded sidecar against `quantizationConfigSummary` and `quantizationConfigFile` respectively. When using `leaf_defaults` and `leaf_overrides`, offline validators **MUST** also check each merged per-leaf descriptor against `$defs/leafDescriptor` (strict `tensor_storage` entries use `$defs/strictLeafDescriptor`). Exclude only `tensor_storage`, `leaf_defaults`, and `leaf_overrides` from the sidecar for exact comparison with the summary. Check inherited native `rotation_defaults` when enforcing `.ext.*`.
3. **Preflight `must_understand`:** Reject any token not in the reader's supported subset of §3.2 (and in particular reject `"rtq2"` unless an `rtq2` extension is implemented).
4. **Physical shards.** Verify no stray `*.safetensors`, no duplicate keys across shards, `header_len <= 100_000_000`, strict byte contiguity, alignment `(8 + header_len) % header_align_bytes == 0` (when declared), `weight_map` + `total_size` exactness (including pad tensors), zero-filled `U8` pad tensors not interleaved between PLE `.shard_N.trellis`, and disjoint `ngram_embedding.safetensors` excluded from `weight_map` with `source == ""`. If `metadata.shard_sha256` is present, check exact shard membership and 64 lowercase hexadecimal digits per digest at load time. Validators **MAY** hash full files offline to avoid delaying startup.
5. **Marker bytes:** Verify every `.mul1` scalar is `I32`, shape `[]`, `n_bytes == 4`, with little-endian bytes `2D D1 DC 83` (`0x83DCD12D`).
6. **Leaf invariants and bijection.** Materialize each descriptor as specified in §2.3. Verify every `stored_tensors` entry against its header (`dtype`, `shape`, `n_bytes`). The union of all maps **MUST** equal the exact set of non-pad keys across all shards and the optional sidecar. Check every §5.3 metadata key against its required value, the trellis width, and the physical row counts. Require all quantized PLE tensors in the sidecar and plain PLE `.weight` tensors in the indexed shards. Enforce `.trellis` vs `.ext.trellis` (including `per_expert_mixed_k` cohorts), `.weight`/`.weight_packed` vs `.ext.weight`/`.ext.weight_packed` (rotated native leaves + `dim % block_size == 0` and side-matched scales), `.weight_scale_inv`-only for block `fp8_e4m3`, `period16_mask` canonicity, `logical_shape` bounds, native divisibility & E8M0 `byte != 255`, MoE role detection across both `{gate_proj,up_proj,down_proj}` and `{w1,w3,w2}`, and explicit `tie_word_embeddings == false` (root + `text_config`) in **both** profiles whenever a separate `lm_head` is present.
7. **Derived capability coverage:** Recompute the required `must_understand` set from the physical leaves and reject if `required - declared != ∅`.
8. **Complete consumption:** After model construction, verify every non-pad physical tensor is bound to a module and zero non-empty model parameters remain uninitialized.
