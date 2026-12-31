# PQX Wire Format Specification (`v1.0`)

- **Container:** `PQX` (`pqx`) — `safetensors`-based quantized checkpoint wire format
- **Version:** `1.0` (`2026-12-22`) | **Status:** `1.0` (clean-room PQX v1.0 baseline)
- **License:** MIT ([`LICENSE`](../LICENSE)).
- **Companion schema:** `docs/pqx_config.schema.json` (JSON Schema Draft 2020-12)
- **Keywords:** The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, **SHOULD NOT**, and **MAY** are to be interpreted as described in RFC 2119.

---

## 1. Overview & Architecture

**PQX** (`pqx`) is a standalone **Layer 1** checkpoint wire format built strictly on top of standard Hugging Face `safetensors` (verified against `safetensors 0.8.0`). One checkpoint can assign a different weight format to each layer or expert.

The PQX v1.0 formats are:

- **`urtq1`** (§5.2) — a cubic trellis codec with fourteen rates from 1 to 8 bits per weight.
- **`fp8_e4m3`** (§5.4) — native FP8 E4M3 with channel or `128×128` block scales, with optional Hadamard rotation.
- **`mxfp4` / `mxfp8_32x32`** — optional DeepSeek V4.1 source weights with UE8M0 scales.
- **`bf16` / `fp16`** — unquantized native passthrough.
- **`mul1_ring`** (§5.1, §5.3) — ring-coded token embeddings and n-gram (PLE) sidecar tables.

`nvfp4` and `iu4` are runtime activation formats for URTQ1 prefill.

PQX v1.0 uses a single profile: **`"pqx-1.0"`** (`quant_method: "pqx"`, `format_version: "1.0"`), with the fail-closed `must_understand` capability registry and **`.ext.trellis`** / **`.ext.weight`** suffix isolation so generic loaders cannot misread quantized payloads as plain tensors.

### 1.1 Layering Diagram

PQX establishes a strict license and dependency boundary between **Layer 2** encoders and **Layer 1** inference runtimes. Layer 1 runtimes (`vllm-pqx` + `pqx_ext`) are MIT-licensed and import no encoder package.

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
|  PQX v1.0 Wire Container (safetensors, profile "pqx-1.0")             |
|                                                                       |
|    * quant_method: "pqx", format_version: "1.0"                       |
|    * must_understand: [...] (fail-closed)                             |
|    * urtq1 (.ext.trellis + .urtq1 + .su/.sv), fp8_e4m3, bf16/fp16,    |
|      mul1_ring (token embeddings & n-gram PLE sidecars)               |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  LAYER 1 — PQX Runtime (MIT)                                          |
|                                                                       |
|    vllm-pqx  (Python vLLM plugin)                                     |
|       |  (lazy import only)                                           |
|       v                                                               |
|    pqx_ext   (native CUDA / ROCm kernels: _urtq, native_fp, _ring)    |
+-----------------------------------------------------------------------+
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
   - `metadata.total_size` **MUST** equal the exact sum of tensor payload bytes (`n_bytes`) across **all** tensors in all indexed shards, including any explicit `__pqx_pad__.*` padding tensors.
   - Writers **MAY** add `metadata.shard_sha256`. This object maps each distinct shard filename in `weight_map` to the lowercase SHA-256 digest of the full file (`^[0-9a-f]{64}$`). It **MUST** cover exactly those files and exclude n-gram sidecar files. Loaders check the names and digest format at startup. Full-file verification is optional and can run offline (§9).
   - Writers **MUST NOT** leave stray, temporary, or unindexed `*.safetensors` files in the directory.
2. **Optional n-gram / PLE sidecar(s):** `ngram_embedding.safetensors` (or paths declared in `ngram_sidecars`).
   - When present, each sidecar **MUST** be stored **outside** `model.safetensors.index.json` (excluded from `weight_map` and `metadata.total_size`) and **MUST** accompany a sharded index (`model.safetensors.index.json` present).
   - Its tensor keys **MUST** be disjoint from all model shards and other sidecars. The leaf metadata in §2.3 **MUST** cover its leaves and tensors.
   - Quantized `mul1_ring` PLE leaves with `.trellis` or `.shard_N.trellis` **MUST** reside entirely in a sidecar. Unquantized `BF16`/`F16` PLE `.weight` leaves **MUST** reside in the indexed model shards.
   - Loaders that do not explicitly bind each present sidecar **MUST** fail closed.
3. **`config.json`:** Standard Hugging Face model configuration containing `"quantization_config"` (§2.2).
   - If a separate `lm_head` tensor is emitted alongside `embed_tokens` (or when `lm_head` is quantized), writers **MUST** explicitly set `"tie_word_embeddings": false` at **both** root `config.json` and nested `config.json["text_config"]` (when present) — omitting the key is rejected because some model loaders default `tie_word_embeddings` to `true`.
4. **Quantization metadata sidecar:** A v1.0 checkpoint **MUST** contain exactly one of `quantization_config.json`, `quantization_config.json.zst` (Zstandard), or `quantization_config.json.gz` (gzip). Readers **MUST** reject multiple candidates, including symbolic links.
   - Writers **SHOULD** emit compact UTF-8 JSON for all three variants (§2.3). The limit for each metadata file is 256 MiB of decoded JSON. `config.json` and `model.safetensors.index.json` **MUST** remain uncompressed.
   - The sidecar copies `config.json["quantization_config"]` and adds leaf metadata (§2.3). Only the sidecar can contain `tensor_storage`, `leaf_defaults`, or `leaf_overrides`. Every other key, value, type, and nested field **MUST** match the summary exactly.
   - Writers **MUST** emit `bits` and **MUST NOT** emit `avg_bits`.
5. **Tokenizer / processor files** and (for published releases) **`SHA256SUMS`**.

### 2.2 `config.json["quantization_config"]`

#### `"pqx-1.0"` example: URTQ1 with native FP8 E4M3

```json
{
  "quant_method": "pqx",
  "format_version": "1.0",
  "compat_profile": "pqx-1.0",
  "bits": 4.12,
  "head_bits": 8,
  "codebook": "urtq1_cubic",
  "shard_alignment": {
    "header_align_bytes": 16384,
    "tensor_ordering": "tiered_desc",
    "pad_tensors": false
  },
  "must_understand": ["urtq1", "custom_rotation", "native_fp8_fp4", "per_expert_mixed_k"]
}
```

#### Field definitions

| Field | Req. | Type / Values | Notes |
|---|:-:|---|---|
| `quant_method` | Yes | `"pqx"` | Required for all PQX v1.0 checkpoints. |
| `format_version` | Yes | `"1.0"` | Wire specification version. |
| `compat_profile` | Yes | `"pqx-1.0"` | Profile identifier (§3). |
| `bits` | Yes | `number > 0` | Average checkpoint bits per weight (booleans forbidden). |
| `codebook` | Yes | `"urtq1_cubic"` \| `"none"` | Summary trellis codebook. **MUST** be `"urtq1_cubic"` when any `urtq1` leaf is present, or `"none"` when the checkpoint contains no `urtq1` leaves. |
| `must_understand` | Yes | `array<string>` (unique) | Extension tokens a reader **MUST** support before loading (§3.1). |
| `version` | No | `string` | Optional metadata version string. |
| `head_bits` | No | `number` (`1..16`) | Informational `lm_head` bitrate. |
| `out_scales` | No | `string` | Informational scale mode. |
| `mtp_bits` | No | `number` (`1..16`) | Informational multi-token prediction head bitrate. |
| `rotation_defaults` | No | `object` | Optional per-family defaults (`"trellis"` / `"native"`). |
| `shard_alignment` | No | `object` | `header_align_bytes` (`4096` \| `16384` \| `65536`; **16384 recommended**), `tensor_ordering` (`"tiered_desc"` \| `"padded_aligned"` \| `"unspecified"`), `pad_tensors` (`boolean`), optional `tensor_align_bytes` (`128` \| `4096` \| `16384` \| `65536`, only when `pad_tensors: true`). |
| `compute_hint` | No | `object` | Optional top-level advisory defaults (§7). |
| `ngram_sidecars` | No | `array<string>` | Relative POSIX paths of n-gram table `.safetensors` files (replaces default `ngram_embedding.safetensors`). |
| `excluded_components` | No | `array<string>` | Dotted component names (e.g. `"vision"`, `"mtp"`) whose leaves the served model excludes. |
| `calibration` | No | `object` | Optional informational summary for non-URTQ1 checkpoints (forbidden when `urtq1` is in `must_understand`). **MUST NOT** contain host paths, solver receipts, or internal IDs. |

Unknown top-level keys are **forbidden** by `pqx_config.schema.json` (`unevaluatedProperties: false`) so encoder-internal provenance cannot leak onto the wire.

### 2.3 Leaf metadata in the quantization sidecar

Writers **SHOULD** use compact UTF-8 JSON (`separators=(",", ":")`, no indentation or insignificant whitespace), including before compression.

The sidecar **MUST** use exactly one of these two forms:

1. `tensor_storage` is a non-empty object with one descriptor for each physical leaf. This form excludes both `leaf_defaults` and `leaf_overrides`.
2. `leaf_defaults` with optional `leaf_overrides` (default `{}`). `leaf_defaults` is an object of shared descriptor fields and **MUST NOT** contain `stored_tensors` or `logical_shape`. `leaf_overrides` is an object that maps existing physical leaf names to descriptor objects.

Readers group the non-pad tensor keys from all model shards and optional n-gram sidecars once by leaf name (§3.2). The resulting set **MUST** be non-empty. Leaf names are non-empty module paths such as `lm_head` or `model.layers.0.mlp.experts.0.up_proj`. Reject unknown names, padding keys, `ext`, and names ending in `.ext`.

For each physical leaf, copy `leaf_defaults` and replace fields supplied by its override. Merge `rotation` and `compute_hint` one field at a time when both values are objects. If an override explicitly changes `quant_format`, use the override alone. An override can set `quant_format` to `null` to select the omitted format. Apply the top-level `rotation_defaults` and `compute_hint` beneath the resulting descriptor in both cases. URTQ1 gets its complete rotation from the effective leaf descriptor.

Any leaf **MAY** omit `stored_tensors`; on omission, readers derive the map from that leaf's physical headers. An explicit map **MUST** be a non-empty object with exactly the same keys, normalized dtypes, shapes, and byte counts as the headers. Reject `null`, `{}`, and partial maps. Validate each resulting leaf and its cohort identically in both forms (§9).

- **Dtype normalization:** Writers **MAY** emit either PyTorch dtype strings or canonical `safetensors` wire tags. Readers **MUST** normalize both to canonical wire tags:

  | PyTorch Name | Wire Tag | Width (B) |
  |---|---|---:|
  | `torch.int8` | `I8` | 1 |
  | `torch.uint8` | `U8` | 1 |
  | `torch.int16` | `I16` | 2 |
  | `torch.int32` | `I32` | 4 |
  | `torch.int64` | `I64` | 8 |
  | `torch.float16` | `F16` | 2 |
  | `torch.bfloat16` | `BF16` | 2 |
  | `torch.float32` | `F32` | 4 |
  | `torch.float8_e4m3fn` | `F8_E4M3` | 1 |
  | `torch.float8_e5m2` | `F8_E5M2` | 1 |

- **`bits_per_weight`:** JSON integer when whole, else exact JSON float (booleans forbidden). For URTQ1 leaves, `16 * bits_per_weight` **MUST** equal `tile_words`.
- **`n_bytes` invariant:** For every entry in `stored_tensors`, `n_bytes` **MUST** equal `prod(shape) * width(dtype)` and **MUST** match the physical `safetensors` header `data_offsets[1] - data_offsets[0]`.

---

## 3. Capability Registry (`must_understand`) & Fail-Closed Isolation

### 3.1 Normative `must_understand` Registry

Every compliant PQX reader **MUST** perform a `must_understand` preflight **before** allocating or reading weight payloads. Any unknown or unsupported token **MUST** cause the loader to fail closed.

| Token | Trigger Condition (writer **MUST** include when true) |
|---|---|
| `"urtq1"` | Any leaf has `quant_format: "urtq1"`. See §5.2 for rates, storage, and required tokens. |
| `"custom_rotation"` | Any leaf's effective `rotation` differs from its group default (`DEFAULT_TRELLIS_ROT` for trellis, including every `urtq1` leaf whose `kind` is `"none"`; `DEFAULT_NATIVE_ROT` for native). |
| `"bf16_scales"` | Any leaf sets `scale_dtype == "bf16"` or stores `su`/`sv`/`suh`/`svh` in `BF16`. |
| `"native_fp8_fp4"` | Any leaf has `quant_format: "fp8_e4m3"`. |
| `"dsv41_native_mx_v1"` | An effective leaf uses `mxfp4` or `mxfp8_32x32`. This token requires exactly one MoE boundary token. |
| `"moe_reference_boundaries"` | Routed experts keep the BF16 boundaries of the reference model. The input, gate and up outputs are BF16. The down role reads `BF16(w * (silu(min(gate, 10)) * clamp(up, -10, 10)))`, and `w` is not applied again. Each **complete** expert output is cast to BF16. The outputs of a token are added in FP32 in the order of the expert IDs, then the BF16 output of the shared expert is added, and the sum is cast to BF16 one time. A reader **MUST** refuse this token when a rank holds only a part of an expert. |
| `"moe_tp_fp32_partial"` | Another function than `"moe_reference_boundaries"`, for experts that are split over tensor-parallel ranks. The down role reads the same BF16 input. No expert output is cast to BF16: all partial sums, also of the shared expert, stay in FP32 through one all-reduce, and the sum is cast to BF16 one time. A checkpoint **MUST NOT** declare both tokens, and a reader **MUST NOT** use one for the other. |
| `"per_expert_mixed_k"` | Experts in any MoE `(layer, projection)` cohort do not all share the same `bits_per_weight`. |
| `"split_gate_up_k"` | Any gated URTQ1 MoE expert has `K_gate != K_up`. |
| `"pad_tensors"` | Any shard contains explicit padding tensors (`__pqx_pad__.*`) or `shard_alignment.pad_tensors == true`. |
| `"per_leaf_activation_precision"` | A non-`urtq1` leaf declares `activation_bits` below 16 (§5.4). The token puts each native leaf under the contract: a native leaf without a declaration then runs A16. |
| `"per_leaf_activation_precision_v2"` | A `urtq1` leaf declares `activation_bits` below 16 (§5.2). The token covers `urtq1` leaves only. It changes no leaf of another format. |

### 3.2 Fail-Closed Isolation & Deterministic Validation

1. **Method selection:** Every checkpoint **MUST** set `"quant_method": "pqx"`, `"format_version": "1.0"`, and `"compat_profile": "pqx-1.0"`.
2. **Suffix isolation:**
   - **URTQ1 leaves → `<leaf>.ext.trellis`:** Every `"urtq1"` leaf stores its packed trellis under **`<leaf>.ext.trellis`** alongside `.urtq1`, `.su`, `.sv` (and optional `.bias`).
   - **Rotated native leaves → `<leaf>.ext.weight`:** Any native `fp8_e4m3` leaf with `rotation != DEFAULT_NATIVE_ROT` **MUST** store its weight under **`<leaf>.ext.weight`** (never `.weight`), so stock loaders cannot silently serve rotated weights without applying `.suh`/`.svh`. Unrotated native leaves **MUST** use `.weight`.
   - PQX parsers **MUST** extract suffixes by matching `<leaf>.` prefixes and known multi-dot suffixes (`.ext.trellis`, `.ext.weight`, `.shard_N.trellis`), **never** via naive `key.rpartition(".")`. Model modules in PQX checkpoints **MUST NOT** have a leaf literally named `ext`.
3. **Physical verification:** Validators **MUST** inspect physical `safetensors` headers and marker bytes, never trusting JSON alone:
   - Reject duplicate JSON keys, `NaN`/`Infinity`, duplicate tensor keys across shards, and stray `*.safetensors` files.
   - Verify strict `safetensors 0.8.0` contiguity (start offset `0`, no interior gaps, no trailing bytes) and `header_len <= 100_000_000` B.
   - Verify **every** `.urtq1` scalar's 4 physical bytes equal `0x31515455` (little-endian `55 54 51 31`).
   - Verify exact bijection between physical non-pad tensors across the shards and sidecars, materialized leaf descriptors, and model parameters (**complete tensor consumption** — zero silently ignored scales, zero uninitialized model weights).

---

## 4. `safetensors` Alignment & Shard Ordering

### 4.1 Header Padding & Limits

Hugging Face `safetensors 0.8.0` rejects non-zero start offsets, interior gaps, and trailing bytes, and enforces `header_len <= 100,000,000` B. Trailing ASCII space (`0x20`) bytes inside the JSON header are valid.

Let `A = shard_alignment.header_align_bytes`:
- **`A = 16384` (16 KiB) — RECOMMENDED default** for cross-platform `mmap` compatibility (Apple Silicon 16 KiB VM pages, Linux ARM64 4/16 KiB, Linux x86-64 4 KiB, `O_DIRECT` 512 B / 4 KiB, NVMe, and RDMA page registration).
- **`A = 4096` (4 KiB) — MINIMUM** for strict `O_DIRECT`.
- **`A = 65536` (64 KiB) — OPTIONAL** for 64 KiB-page hosts.

Writers pad the UTF-8 JSON header with trailing `0x20` bytes so that:

```text
data_start = 8 + header_len  ≡  0  (mod A),     header_len <= 100,000,000
```

### 4.2 Tiered Descending Alignment (`"tiered_desc"`, Default)

Placing 4-byte `.urtq1` scalars before `.ext.trellis` tensors misaligns subsequent matrices. To preserve alignment with **zero pad bytes and zero dummy keys**, writers pack each shard in five contiguous descending-alignment tiers:

1. **Tier 1 — `n_bytes % 16384 == 0`**
2. **Tier 2 — `n_bytes % 4096 == 0` (and not `% 16384`)**
3. **Tier 3 — `n_bytes % 128 == 0`**
4. **Tier 4 — Remaining multi-byte tensors**, sorted descending by `n_bytes & -n_bytes`
5. **Tier 5 — Tail scalars:** 4-byte scalars (`.urtq1`) and 1-byte tensors.

### 4.3 Explicit Pad Tensors

When strict per-tensor `tensor_align_bytes` alignment (default `header_align_bytes`, recommended `16384`) **and** `file_size % header_align_bytes == 0` are required:

- Set `pad_tensors: true` (and optionally `tensor_ordering: "padded_aligned"`, `tensor_align_bytes: 16384` or `4096`) and add `"pad_tensors"` to `must_understand`.
- Insert zero-filled `U8` 1-D tensors named `__pqx_pad__.000000`, `__pqx_pad__.000001`, …
- Pad tensors **MUST** contain all `0x00` bytes (validators reject nonzero pad bytes).
- Pad tensors **MUST** be listed in `model.safetensors.index.json["weight_map"]` and counted in `metadata.total_size` (therefore `pad_tensors: true` requires a sharded index), and **MUST** be omitted from `tensor_storage`.
- Pad tensors **MUST NOT** be placed in n-gram sidecar files and **MUST NOT** be interleaved between contiguous PLE `.shard_N.trellis` tensors.

---

## 5. Supported Codebooks & Tensor Formats

### 5.1 Format Table

| `quant_format` | Bitrate / Divisibility | Exact Tensor Suffixes, Wire Dtype & Shape | Normative Decode / Notes |
|---|---|---|---|
| `urtq1` | 1 to 7 bpw in half steps, and 8 bpw (§5.2) | `.ext.trellis` `I16` `[K/16, N/16, 8*k2]`, `.urtq1` `I32` `[]`, `.su` `F16`\|`BF16` `[K]`, `.sv` `F16`\|`BF16` `[N]`, optional `.bias` | Cubic codebook and 16-aligned dimensions (§5.2). |
| `fp8_e4m3` | 8 bpw | `.weight` *(or **`.ext.weight`** if rotated)* `F8_E4M3` `[out_f, in_f]`; **channel:** `.weight_scale` `F32` `[out_f, 1]`; **block (`128×128`):** **`.weight_scale_inv` ONLY** `F32` `[ceil(out_f/128), ceil(in_f/128)]`; opt `.bias` | **MULTIPLY:** `w = w_fp8 * scale` (§5.4). `.weight_scale` is **FORBIDDEN** for block scales. Set `scale_strategy`: `"channel"` or `"block"` (+ `block_structure: [128, 128]`). |
| `mxfp4` | 4.25 bpw | `.weight` I8 [out_f, in_f/2] and `.scale` F8_E8M0 [out_f, in_f/32] | Use the low E2M1 nibble first. Multiply each group of 32 by its scale. |
| `mxfp8_32x32` | 8.0078125 bpw | `.weight` F8_E4M3 [out_f, in_f] and `.scale` F8_E8M0 [out_f/32, in_f/32] | Multiply each 32 by 32 block by its scale. |
| `fp16` / `bf16` *(or omitted)* | 16 bpw *(or 32 bpw for retained `F32` norms/routers)* | `.weight` `F16`\|`BF16`\|`F32` `[out_f, in_f]` *(or `[d]`, etc.)*, optional `.bias` / `.e_score_correction_bias` / standalone `.expert_bias` | Unquantized native passthrough with no scale tensor. Omit `quant_format` for retained `F32` tensors. |
| `mul1_ring` *(embed)* | `K ∈ {1..8}` int | `.trellis` `I16` `[vocab, G * (1 + 16 * K)]` where `G = ceil(H / 256)`; `.signs` `F16` `[G, 256]` | Per 256-dim group `g`: first `I16` is the `F16` group scale; `group = signs[g] * H_256(ring_decode(states) * scale)`. |
| `mul1_ring` *(PLE / n-gram)* | `K ∈ {1..8}` int; `0 < dim <= 256`, `dim % 16 == 0` | `.trellis` *(or physically adjacent `.shard_N.trellis`)* `I16` `[rows, 1 + dim * K / 16]`; `.head_bias` `F16` `[H_n, dim]`; `.head_offsets` `I64` `[H_n]`; `.head_vocab_sizes` `I64` `[H_n]`; `.layer_multipliers` `I64` `[L_n]` | Stored in n-gram sidecar(s) (§2.1; selected by `.trellis` suffix — plain `BF16` PLE uses `.weight`). Word 0 of each row is the `F16` row scale. Sidecar `__metadata__` (§5.3). |

*Note on optional rotation of native leaves:* When a native `fp8_e4m3` leaf includes `rotation != DEFAULT_NATIVE_ROT`, it **MUST** use `.ext.weight`, enforce `in_f % block_size == 0` with `.suh` (`[in_f]`, `F16`\|`BF16`) iff `sides ∈ {"in_only", "in_out"}`, enforce `out_f % block_size == 0` with `.svh` (`[out_f]`, `F16`\|`BF16`) iff `sides ∈ {"out_only", "in_out"}`, and declare `"custom_rotation"` (plus `"bf16_scales"` if `BF16`) in `must_understand` (§6.2).

*Note on DeepSeek V4.1:* A checkpoint that declares `"moe_reference_boundaries"` or `"moe_tp_fp32_partial"` **MUST NOT** contain a leaf with an effective `rotation.kind` other than `"none"` or a `mul1_ring` token embedding, and a reader **MUST** refuse it. Both need a Hadamard transform in each serving step.

### 5.2 URTQ1 Cubic Trellis

URTQ1 is trellis-coded quantization (Marcellin and Fischer, IEEE Trans. Commun. 38(1), 1990)
on a bitshift trellis (Tseng et al., arXiv:2406.11235). An integer hash and one cubic
polynomial map each 16-bit state to its codeword, so a reader needs no codebook table and no
rotation.

Use `quant_method: "pqx"`, `format_version: "1.0"`, `compat_profile: "pqx-1.0"`, and
summary `codebook: "urtq1_cubic"`. Each URTQ1 leaf has this effective descriptor:

```json
{"quant_format":"urtq1","codebook":"urtq1_cubic","bits_per_weight":6.5,"rotation":{"kind":"none","block_size":0,"sides":"none","scale_dtype":"fp16"}}
```

Declare `urtq1` and `custom_rotation` in `must_understand`. Add `bf16_scales` for BF16 scales.
Add `per_expert_mixed_k` for different rates in one expert projection cohort, and
`split_gate_up_k` for different gate and up rates in a URTQ1 MoE layer. The `urtq1` token covers
all fourteen rates: 1 to 7 bits in half steps, and 8.

A dense URTQ1 leaf can declare its prefill activation precision with `activation_bits` (4, 8 or
16) and `activation_format` (`bf16` or `fp16` for 16, `fp8_e4m3` or `int8` for 8, `nvfp4` or
`iu4` for 4). A leaf without a declaration is A16. A declaration below 16 bits requires
`per_leaf_activation_precision_v2`. A reader **MUST NOT** run fewer bits than the declaration.
Decode is A16. An output head or a routed expert **MUST NOT** declare fewer than 16 bits.

Publish compressed release metadata in `quantization_config.json.zst`. Omit calibration and
encoder provenance from this metadata.

Let `K` be input features, `N` output features, `k2 = 2*bits_per_weight`, and `T = 8*k2`. Both
dimensions must be positive multiples of 16 on each physical TP shard. If supplied,
`logical_shape` must equal `[K, N]` and `tile_words` must equal `T`.

| Leaf suffix | Dtype | Shape |
| --- | --- | --- |
| `.ext.trellis` | `I16` | `[K/16, N/16, T]` |
| `.urtq1` | `I32` | Scalar `0x31515455`, bytes `55 54 51 31` |
| `.su` | `F16` or `BF16` | `[K]` |
| `.sv` | Same as `.su` | `[N]` |
| `.bias` (optional) | `F16`, `BF16`, or `F32` | `[N]` |

Each scale retains its signed finite value and stored bits. Apply §6.3 scale balancing before
the FP16 cast; if no feasible balance exists, store both scales in BF16.

For each tile, read each 32-bit little-endian word from its most significant bit to its least
significant bit. For input row `i` and output column `j` within a tile, compute
`p = 32*(j%8) + 8*((i%8)//2) + 4*(j//8) + 2*(i//8) + i%2`. The state is the circular 16-bit
window ending just before bit `(p+1)*k2//2` in the `128*k2`-bit tile stream.

```text
h = (state * 0x83DCD12D) mod 2^32
z = sum of the four unsigned bytes of h
t = FMA16(halfbits(0x6400 + z), halfbits(0x16EE), halfbits(0xC131))
C = RN16(t * FMA16(t, t, 1.0))
```

The logical weight is `diag(su) * C * diag(sv)`. Tile decode returns unscaled FP16 values. GEMV
and selective columns scale the activation and accumulate in FP32. The batched FP16 MMA path
uses FP32 accumulation and a per-row power-of-two exponent after multiplying by `su`, restoring
the exponent after applying `sv`. The plugin uses native `pqx_ext` URTQ1 ABI 1 to serve this
format.

Payload bytes are `K*N*k2/16 + 2*(K+N) + 4`, plus any bias. Resident leaf bytes omit the
marker. The module `vllm_pqx.runtime_contract` publishes machine-readable byte rules for
leaves, expert plans, and aligned slabs. The plugin reports bind-time static route counts
through `vllm_pqx.ops.urtq1_route_census`, eager-only forward dispatch counts (excluding warmup)
through `vllm_pqx.ops.urtq1_dispatch_counts`, and owning resident storage through
`vllm_pqx.ops.resident_tensors`.

### 5.3 PLE / N-gram Sidecar `__metadata__`

When an n-gram sidecar (`ngram_embedding.safetensors` or a path in `ngram_sidecars`) is present, its `safetensors` `__metadata__` map (all string values) **MUST** include:

- `format`: `"pqx_ngram_trellis"` (preferred for new PQX v1.0 writers) or `"exl3_ngram_trellis"` (wire-reader compatibility for existing sidecars).
- `version`: `"1"`.
- `K`: decimal integer string in `"1".."8"`.
- `codebook`: `"mul1"`.
- `row_dim`, `rows`, `shard_rows`: positive decimal integer strings (`0 < row_dim <= 256`, `row_dim % 16 == 0`).
- `source`: **`""`** (empty string — **MUST NOT** contain a local host path or URI).

### 5.4 Explicit Native Scale Semantics (Multiply vs. Divide)

FP8 scale conventions differ across industry tooling, so PQX v1.0 specifies the exact dequantization operator for every scale tensor:

| Format | Scale Tensor | Shape & Wire Dtype | Operation on Dequant | Normative Dequant Equation |
|---|---|---|---|---|
| `fp8_e4m3` (channel) | `.weight_scale` | `[out_f, 1]` `F32` | **MULTIPLY** | `w = w_fp8 * weight_scale` |
| `fp8_e4m3` (block) | `.weight_scale_inv` | `[ceil(out_f/128), ceil(in_f/128)]` `F32` | **MULTIPLY** *(despite `_inv` name!)* | `w = w_fp8 * weight_scale_inv` |

> **Critical invariant:** `.weight_scale_inv` in `fp8_e4m3` block quantization stores `1 / quant_scale` and is a **multiplier** during dequantization. Inverting the convention silently corrupts every output.

**Activation precision:** The format does not quantize activations. A dense `fp8_e4m3` leaf without `activation_bits` can run A8 prefill when its scales are `channel`, and runs A16 when its scales are `block`. Decode is A16. A routed expert is A16 for all rows. `vllm_pqx.runtime_contract` publishes the two dense values as `undeclared_dense_prefill_min_activation_bits`.

---

## 6. Rotation Metadata & Sign-Folding Contract

### 6.1 `rotation` Object

Each leaf inherits `rotation_defaults["trellis"]` or `rotation_defaults["native"]` unless overridden by a leaf-level `"rotation"` object:

- `DEFAULT_TRELLIS_ROT = {"kind": "hadamard", "block_size": 128, "sides": "in_out", "scale_dtype": "fp16"}`
- `DEFAULT_NATIVE_ROT  = {"kind": "none",     "block_size": 0,   "sides": "none",   "scale_dtype": "none"}`

Field values:
- `kind`: `"hadamard"` (orthonormal block-diagonal Walsh-Hadamard transform scaled by `block_size ** -0.5`) or `"none"` (identity; requires `block_size == 0` and `sides == "none"`). Reserved: `"orthogonal"`, `"dct"`.
- `block_size`: `128` for rotated native leaves (`0` when `kind == "none"`).
- `sides`: `"in_out"`, `"in_only"`, `"out_only"`, or `"none"`.
- `scale_dtype`: `"fp16"`, `"bf16"` (requires `"bf16_scales"`), or `"none"` (unrotated native leaves).

### 6.2 Reconstruction Equations & Orientation

- **URTQ1 leaves, stored `[in_f, out_f]`:** `W_PQX = diag(su) @ C @ diag(sv)`, `W_pt = W_PQX.T`.
- **Rotated native leaves (`fp8_e4m3`), stored `[out_f, in_f]`:**
  ```text
  W_pt = diag(svh) @ H_out @ W_native @ H_in @ diag(suh)
  ```
  where `svh` (`[out_f]`) scales rows and `suh` (`[in_f]`) scales columns (with `H_in = I` / `H_out = I` / `diag = I` when a side is omitted).

### 6.3 Sign Folding & FP16 Overflow/Underflow Guard

- **Signed scales:** `su`/`sv` and `suh`/`svh` are signed vectors; zero entries are permitted only on verified dead or padded channels.
- **Feasible-interval `α`-balancing (`F16` → `BF16` promotion):** Exploiting `(su, sv) → (α · su, sv / α)` invariance for `α > 0`, let `L = 2^-14`, `U = 65504.0`, and let `u_min, u_max, v_min, v_max` be the nonzero absolute extrema of `su` and `sv`. Compute:
  ```text
  lo = max(L / u_min, v_max / U)
  hi = min(U / u_max, v_min / L)
  raw = math.sqrt(v_max) / math.sqrt(u_max)
  if lo <= hi and math.isfinite(raw) and math.isfinite(lo) and math.isfinite(hi):
      α = clamp(raw, lo, hi)
  else:
      α = math.nan
  ```
  Only if `math.isfinite(α)` and `α > 0`, cast `(α · su, sv / α)` to `F16` and verify that each originally nonzero entry keeps its sign and finite magnitude in `[L, U]`. Otherwise emit `scale_dtype: "bf16"` (`BF16` scales and `"bf16_scales"` in `must_understand`).

---

## 7. Optional Runtime Compute Hints (Zero Wire Bytes)

Advisory per-leaf (or top-level default) object inside `quantization_config.json` — **never** stored as tensor bytes and **never** listed in `must_understand`. Readers **MUST** safely ignore unknown hint keys or unsupported hint values so hints never break forward compatibility.

---

## 8. Mixture-of-Experts (MoE) Layout

- **Independent expert leaves & projection detection:** Each routed expert projection is stored as an independent leaf (e.g. `...experts.{e}.{gate_proj,up_proj,down_proj}.*` or `...experts.{e}.{w1,w3,w2}.*`). Validators support both naming conventions and reject unrecognized projection names under `experts.{e}.*`.
- **Mixed rates & formats:**
  - Mixed `K` across experts in a `(layer, projection)` cohort requires `"per_expert_mixed_k"`.
  - `K_gate != K_up` within any gated URTQ1 expert requires `"split_gate_up_k"`.
  - One MoE layer can mix `urtq1`, `fp8_e4m3`, and `bf16` experts.
  - With `dsv41_native_mx_v1`, an MXFP4 expert MUST own all of `w1`, `w3` and `w2`.
    Each other routed expert in the layer MUST use MXFP4 or URTQ1. A mix requires `per_expert_mixed_k`.
    The SM121 reader MUST refuse EP greater than one for MXFP4. Each rank must have all expert IDs
    to sum the terms in ID order. Tensor splits still require `moe_tp_fp32_partial`.
    MXFP8 accepts attention `wq_a`, `wq_b`, `wkv`, `wo_a.g0` through `wo_a.g7`, `wo_b`,
    shared expert projections and `engram.wkv`. Use whole 32-element blocks on both axes.
    MX metadata permits only `quant_format`, optional `logical_shape` and `stored_tensors`.
    BF16 inputs are required. The reader rejects non-finite values. The SM121 implementation
    accepts exponent bytes 1 through 252 for MXFP4 and 3 through 246 for MXFP8.
- **Offload & parallelism safety:**
  - Expert-parallel (EP) placement **SHOULD** balance memory by exact summed tensor bytes per expert.
  - Tensor-parallel (TP) splits must preserve 16-element alignment for URTQ1 and 128-element alignment for rotated/block-FP8 axes.

### 8.1 Tensor-Parallel Byte-Span Planning

`vllm_pqx.tp_spans` uses no tensor runtime. `read_safetensors_header(path)` reads only
the header and returns `(header, header_len)`. For a leaf in that shard,
`plan_leaf_spans` returns `ByteSpan(tensor_key, offset_bytes, length_bytes)` records
in file order. Each absolute offset is `8 + header_len + data_offsets[0] + rel_off`,
where `rel_off` is the byte offset within the tensor. `assemble_span_bytes` reads
these spans from a path or binary stream and joins the bytes for each key in order.

Use `row` to split inputs and `col` to split outputs. Supply a rank and TP size,
an offset and width, or a list of segments. The default `replicated` reads all
tensors. For a URTQ1 trellis matrix in `[in_f, out_f]` order, one `row` slice needs one
span and a strict `col` sub-slice needs `in_f // 16` spans. Native weights use
`[out_f, in_f]` order, so a `col` slice is contiguous. Only the scales and bias on the
split axis are sliced; markers stay whole.

For a partial slice, the offset **MUST** be a multiple of the largest applicable unit
(128 for a rotated native axis or block-scaled `fp8_e4m3`, 16 for a URTQ1 axis, 1 for
other native axes).

---

## 9. Reference Validation Checklist

`docs/pqx_config.schema.json` is the normative JSON Schema Draft 2020-12 schema for writers, offline validation, and CI. At startup, the plugin uses a single-pass native Python scan of leaf metadata.

1. **Strict JSON:** Apply the file selection and size limits in §2.1. Parse summary, sidecar, optional shard index, and all shard headers. Reject duplicate keys, `NaN`, and `Infinity`.
2. **Schema and parity:** Check the summary and decoded sidecar against `quantizationConfigSummary` and `quantizationConfigFile`. Exclude only `tensor_storage`, `leaf_defaults`, and `leaf_overrides` from the sidecar for exact parity comparison with the summary.
3. **Preflight `must_understand`:** Reject any token not in the reader's supported subset of §3.1.
4. **Physical shards:** Verify no stray `*.safetensors`, no duplicate keys across shards, `header_len <= 100_000_000`, strict byte contiguity, alignment `(8 + header_len) % header_align_bytes == 0` (when declared), `weight_map` + `total_size` exactness (including pad tensors), zero-filled `U8` pad tensors not interleaved between PLE `.shard_N.trellis`, and disjoint n-gram sidecars excluded from `weight_map` with `source == ""`.
5. **Marker bytes:** Verify every `.urtq1` scalar is `I32`, shape `[]`, `n_bytes == 4`, with little-endian bytes `55 54 51 31` (`0x31515455`).
6. **Leaf invariants and bijection:** Materialize each descriptor (§2.3). Verify every `stored_tensors` entry against its header (`dtype`, `shape`, `n_bytes`). The union of all maps **MUST** equal the exact set of non-pad keys across all shards and sidecars. Enforce `.ext.trellis` for URTQ1, `.weight` vs `.ext.weight` for rotated native leaves, `.weight_scale_inv`-only for block `fp8_e4m3`, MoE role detection across `{gate_proj,up_proj,down_proj}` and `{w1,w3,w2}`, and explicit `tie_word_embeddings == false` (root + `text_config`) whenever a separate `lm_head` is present.
7. **Derived capability coverage:** Recompute the required `must_understand` set from the physical leaves and reject if `required - declared != ∅`.
8. **Complete consumption:** After model construction, verify every non-pad physical tensor is bound to a module and zero non-empty model parameters remain uninitialized.
