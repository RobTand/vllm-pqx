# PQX 1.1 — Unrotated URTQ1 cubic trellises

SPDX-License-Identifier: MIT

This specification extends [PQX 1.0](PQX_SPEC_v1.0.md) only for the four rates in §1.
All other 1.0 rules apply. The words MUST, MUST NOT and MAY specify requirements and permissions.
The wire format does not grant production admission.

## 1. Version and capability negotiation

Writers MUST opt in to 0.50, 0.75, 1.25 and 1.75 bits per weight (bpw).
Use them only on unrotated URTQ1 routed expert projections or explicitly selected dense linear projections.
Exclude embeddings, output heads and multi-token prediction (MTP) projections.
Keep `head_bits` and `mtp_bits` in [1, 16]. Calculate the summary `bits` by the 1.0 average rule.
Never select a leaf rate from that average.

Resolve `tensor_storage` or apply `leaf_defaults` and `leaf_overrides` as in 1.0.
A change of codec replaces the default descriptor.
An effective new rate requires all three identifiers below. A mixed checkpoint also requires them.
If no effective leaf uses a new rate, emit `1.0`, `pqx-1.0` and no quarter-rate token.
Readers MUST reject every other combination, including an unused new default in a 1.1 checkpoint with only old effective rates.

```json
{
  "quant_method": "pqx",
  "format_version": "1.1",
  "compat_profile": "pqx-1.1",
  "bits": 0.5,
  "codebook": "urtq1_cubic",
  "must_understand": ["urtq1", "custom_rotation", "urtq1_quarter_rates_v1"]
}
```

An effective gate descriptor can use the following fields.

```json
{
  "quant_format": "urtq1",
  "codebook": "urtq1_cubic",
  "bits_per_weight": 0.5,
  "logical_shape": [2048, 512],
  "tile_words": 8,
  "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"}
}
```

Require exact agreement between embedded and sidecar summaries. Require unique supported tokens.
Require `urtq1` and `custom_rotation`. Require `bf16_scales` for BF16 diagonals.
Retain the 1.0 requirements for `per_expert_mixed_k`, `split_gate_up_k`, activation precision, padding and MoE boundaries.
Reject missing or inconsistent capabilities before allocation or payload loading.
Check every header, the complete physical inventory and every marker before binding.
Reject unknown descriptor fields, invalid dimensions, logical axis padding and inconsistent scale types.
The [schema](pqx_config.schema.json) checks declarations. The reader also checks effective rates and numeric types.

## 2. Payload and names

Use JSON integers for whole rates and exact fractional numbers otherwise.
Reject booleans, strings, nonfinite values, whole-valued floats and rates outside this table.
Never round a rate. Look up `q = k4` by exact rate. The new q set is `{2,3,5,7}`.
The other 14 rows are frozen. There is no q = 30.

| bpw | q | Widths at 0, 1, 2, 3 | I16 | uint32 | Bytes per tile |
|---:|---:|---|---:|---:|---:|
| 0.50 | 2 | 1, 0, 1, 0 | 8 | 4 | 16 |
| 0.75 | 3 | 1, 1, 1, 0 | 12 | 6 | 24 |
| 1.00 | 4 | 1, 1, 1, 1 | 16 | 8 | 32 |
| 1.25 | 5 | 2, 1, 1, 1 | 20 | 10 | 40 |
| 1.50 | 6 | 1, 2, 1, 2 | 24 | 12 | 48 |
| 1.75 | 7 | 2, 2, 2, 1 | 28 | 14 | 56 |
| 2.00 | 8 | 2, 2, 2, 2 | 32 | 16 | 64 |
| 2.50 | 10 | 2, 3, 2, 3 | 40 | 20 | 80 |
| 3.00 | 12 | 3, 3, 3, 3 | 48 | 24 | 96 |
| 3.50 | 14 | 3, 4, 3, 4 | 56 | 28 | 112 |
| 4.00 | 16 | 4, 4, 4, 4 | 64 | 32 | 128 |
| 4.50 | 18 | 4, 5, 4, 5 | 72 | 36 | 144 |
| 5.00 | 20 | 5, 5, 5, 5 | 80 | 40 | 160 |
| 5.50 | 22 | 5, 6, 5, 6 | 88 | 44 | 176 |
| 6.00 | 24 | 6, 6, 6, 6 | 96 | 48 | 192 |
| 6.50 | 26 | 6, 7, 6, 7 | 104 | 52 | 208 |
| 7.00 | 28 | 7, 7, 7, 7 | 112 | 56 | 224 |
| 8.00 | 32 | 8, 8, 8, 8 | 128 | 64 | 256 |

K and N are the physical input and output dimensions. Each MUST be a positive multiple of 16.
Store contiguous little-endian tensors. Let `tk=K/16` and `tn=N/16`.

| Suffix | Type | Shape or value |
|---|---|---|
| `.ext.trellis` | I16 | `[tk,tn,4*q]` |
| `.urtq1` | I32 scalar | `0x31515455`, bytes `55 54 51 31` |
| `.su` | F16 or BF16 | `[K]` |
| `.sv` | Same type as su | `[N]` |
| `.bias` | Optional F16, BF16 or F32 | `[N]` |

When present, `tile_words` MUST be the integer `4*q`. Each little-endian uint32 contains two adjacent I16 elements, low half first.
The uint32 view is `[tk,tn,2*q]`. A tile has `64*q` bits. Do not pad individual tiles.
Odd q gives an 8-byte remainder modulo 16. Use aligned 8-byte pairs or guarded scalar loads.
Wider loads require verified alignment and tails.

The logical matrix is `diag(su) Z diag(sv)`. The framework uses its transpose.
Render each value with `RN32(RN32(Z*su)*sv)`. Keep the signed finite scale, dead-channel, FP16 balance and joint BF16 fallback rules of 1.0.
Keep serving arithmetic unchanged for each route.

Use `URTQ1_KA{ka}_M{mask}`. Set `ka=floor(q/4)`.
Bit p of the 16-bit mask is `width[p mod 4] - ka`.
Thus `16*ka + popcount(mask) = 4*q`.

| q | Name |
|---:|---|
| 2 | `URTQ1_KA0_M5555` |
| 3 | `URTQ1_KA0_M7777` |
| 5 | `URTQ1_KA1_M1111` |
| 6 | `URTQ1_KA1_MAAAA` |
| 7 | `URTQ1_KA1_M7777` |

## 3. Exact decoder

Index rows i and columns j of one tile from zero. Use nonnegative modulo.
Append the shift bits before emission. E is the exclusive bit end.

```text
p = 32*(j%8) + 8*((i%8)//2) + 4*(j//8) + 2*(i//8) + i%2
B = 64*q
E(-1) = 0
E(p) = (p//4)*q + sum(width[0..p%4])
a(p) = E(p) - E(p-1)
bit(t) = (tile[(t mod B)//32] >> (31-(t mod B)%32)) & 1
s(p) = sum(bit(E(p)-16+t) << (15-t) for t=0..15)
```

For old rates only, `E(p)=floor((p+1)*q/4)`. Always require `E(255)=B`.
Wrap only within this tile. The first window reads the circular tail.
Pack the low `a(p)` bits of each raw state, most significant bit first.
Check this overlap even at p = 0.

```text
s(p) >> a(p) = s((p+255)%256) & ((1 << (16-a(p)))-1)
```

For a positive width use `u=s`. At a zero width reuse the raw state and use `u=ROL16(s, 5) ^ 0xA5C3`.
Here `ROL16(s, 5)=((s<<5) | (s>>11)) & 65535`.
Never feed u back into the trellis. Keep weights and activations in their original basis.

```text
h = (u * 0x83DCD12D) mod 2^32
z = (h&255) + ((h>>8)&255) + ((h>>16)&255) + (h>>24)
t = FMA16(halfbits(0x6400+z), halfbits(0x16EE), halfbits(0xC131))
Z[i,j] = RN16(t * FMA16(t,t,1))
```

`halfbits` reinterprets a binary16 pattern. Round each operation once to nearest, ties to even.
Use the same cubic for both phases. Add no table or side stream.
The SHA-256 of `BOOK_1021` for z = 0 through 1020 in little-endian binary16 is
`d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a`.

Lane L owns positions `8*L..8*L+7`.
Read rows `2r,2r+1,2r+8,2r+9` for column c and then c+8, with `r=L%4` and `c=L//4`.
For new rates the eight windows span 19, 21, 24 and 28 bits respectively.
For a group ending at P, extract the state at p with the following operations.

```text
T(j) = tile[j mod (2*q)]
F(x,y,d) = uint32(((uint64(y)<<32) | x) >> (d&31))
h = (E(P)-1)//32
d = (-E(P))&31
lo = F(T(h), T(h-1), d)
mid = F(T(h-1), T(h-2), d)
s(p) = (((uint64(mid)<<32) | lo) >> (E(P)-E(p))) & 65535
```

Use P = 8L+7 for new rates. Two circular words suffice. Omit mid.
Keep three-word extraction through legacy k2 = 13. For k2 = 14 and 16, split after lane slots 3 and 7.
For even p and P = p+1, the two raw states are `(lo>>a(P))&65535` and `lo&65535`.
Apply the phase only to the second emission when its shift is zero.
At q = 3 only the second pair repeats. At q = 7 the gaps are 2 and 1.
A wave32 fragment uses `j=L%16`, `i=8*(L//16)+2*t` for t = 0 through 3.
Keep the gfx11 half-wave exchange after decoding.
For a staged span p through p+31, read circular words `floor((E(p)-16)/32)` through `floor((E(p+31)-1)/32)`.
Use mathematical floor for negative indices. In staged GEMV and MoE, take p = 32*(L&7) in tile L>>3.
At most three words suffice for each new rate.

## 4. Reference Viterbi encoder

The decoder accepts any valid ring. Use the following deterministic two-pass encoder to reproduce §8.
Group a positive shift a with its immediately following zero shift, if present.
Let b be the next positive shift, cyclically. Enumerate all 65,536 raw states s per group.
For each destination retain the lexicographically smallest key and its candidate.

```text
predecessor = s >> a
destination = s & ((1 << (16-b))-1)
candidate   = s >> (16-b)
cost        = input_metric[predecessor]
for p in group, in increasing order:
    d    = FMA16(C(u(p)), gain[p], -target[p])
    cost = FMA16(d,d,cost)
key = (unsigned_half_bits(cost), candidate)
```

C is the cubic in §3. Use gain 1 and `RN16(x)` for normalized data.
Use zero gain and zero target on verified dead channels. Continue the transitions.
Use `RN16(RN32(x*gain))` for general gain or `RN16(x)` for an explicit affine target.
Reserve positive infinity for unreachable paths. Reject invalid inputs or gains, reachable overflow, unreachable required boundaries, bad overlaps and packing errors.
Use status bits 1, 2, 4 and 8 for input, cost, overlap and packing failures respectively.

1. Set all metrics to zero before position 128. Process 128 through 255, then 0 through 127.
2. Minimize the pair of terminal metric bits and rank. With r reversing the low five bits, use `rank(e)=(r(e>>5)<<10) | (r(e)<<5) | (e>>10)`.
3. Trace groups from 127 back to 0. Recover `s=e | (candidate<<(16-b))`, then `e=s>>a`. Call the resulting boundary h.
4. Set only h to zero and all other costs to positive infinity. Process 0 through 255 and force terminal h.
5. Trace the full second pass. Require the starting state to equal h. Assign s to every slot in its group.
6. Check all 256 overlaps. Pack, decode and compare all emissions.

The first pass selects a boundary. Only the second pass enforces closure. The search is exact for that fixed boundary.

### 4.1 Encoder storage

| q | Groups per tile | Positive shifts | Boundary metrics | History bytes per block |
|---:|---:|---|---:|---:|
| 2 | 128 | 1 | 32768 | 524288 |
| 3 | 192 | 1, 1, 1 | 32768 | 786432 |
| 5 | 256 | 2, 1, 1, 1 | 16384 or 32768 | 1048576 |
| 7 | 256 | 2, 2, 2, 1 | 16384 or 32768 | 1048576 |

Use one persistent block of 1,024 threads per active tile. Each block uses 65,536 bytes of shared memory
for the in-place FP16 metrics and 4,096 bytes of global scratch. Use wave32 on ROCm.
Shift a has `2^a` branches per predecessor. Store `b*2^(16-b)=32768` history bits per group.
Thread t stores the candidate for `e=t*(32/b)+j` at bits `[j*b,(j+1)*b)` in its history word.
Reuse the buffer in the second pass. Read predecessors before the write barrier. Synchronize again after writeback.
Compute the cubic as needed. Check compiler and device limits and require zero spills before admission.

## 5. Accounting, ABI and admission

Use checked integer arithmetic. Check native shape limits and signed 32-bit uint32 word counts before narrowing.
For each post-TP role use `T=K*N*q/32`, `S=2*(K+N)` and bias size d in {0,2,4}.
The wire payload is `T+S+d*N+4`. Use actual stored lengths for pricing.
Count file headers and optional alignment tensors only in file size.
Dedicated dense storage uses `T+S+d*N` bytes. Markers stay on disk.
The effective rate before bias, marker, slab and tables is `q/4+16*(K+N)/(K*N)`.

For one through four stacked leaves, count each full backing storage once, including actual bias storage.
Equal scale values do not prove aliasing. Dense plans have no persistent address table.
Charge plain and native siblings under their own contracts.

Let E be the local expert count, G the global count and R the role count.
Use R = 3 for gated layers and 2 otherwise. Empty ranks use 0 B for slabs and tables.
For E > 0 allocate one aligned slab per layer and rank with zero base slack.
Use local expert order, then gate, up, down, then trellis, su, sv. Omit the absent role.
Align each plane independently, including the last plane. Charge `A(T)+A(2*K)+A(2*N)` per role with `A(x)=256*ceil(x/256)`.
Count only the slab for its views. Add the following tables once.

| Table | Type and shape | Bytes |
|---|---|---:|
| Addresses | I64 [E,R,3] | 24ER |
| Role metadata | I32 [E,R,6] | 24ER |
| Cohort order | I32 [E] | 4E |
| Global to local | I64 [G] | 8G |

Total resident bytes are `slab + 48*E*R + 4*E + 8*G`.
Keep native-expert tables, transient workspace, allocator reservations and allocations separate.
Preserve the declared MoE arithmetic boundary and producer order.

### ABI 2 and runtime contract v2

| ABI symbol | Requirement |
|---|---|
| `pqx_ext.URTQ1_ABI_VERSION` | Keep the integer `1`. |
| `pqx_ext.URTQ1_ABI_VERSIONS` | Publish `(1, 2)`. Absence means ABI 1 only. |
| `Urtq1LinearPlanV2`, `Urtq1MoePlanV2` | Remove the positional k2 argument. Accept keyword-only `k4` for every leaf. Keep all other arguments in ABI 1 order. |
| `urtq_trellis_search_k4`, `urtq_trellis_search_workspace_bytes_k4`, `urtq_pack_k4` | Accept only keyword-only `k4` for the rate. Never call a k2 function with a new rate. |

Accept exactly the 18 q values in §2. Verify `trellis.shape[2] == 4 * k4` before use.
Publish `vllm_pqx.runtime_contract.URTQ1_RUNTIME_CONTRACT_V2` with exactly the following keys.

| Key | Value |
|---|---|
| `schema` | `vllm_pqx.urtq1_runtime_contract.v2` |
| `abi_version` | `2` |
| `k4` | `[2,3,4,5,6,7,8,10,12,14,16,18,20,22,24,26,28,32]` |
| `capability_token` | `urtq1_quarter_rates_v1` |
| `schedules` | Map each decimal q string to its four widths in §2. |
| `phase` | `{"rol": 5, "xor": 42435}` |
| `codebook_sha256` | The digest of BOOK_1021 in §3. |
| `marker` | The scalar marker descriptor in §2. |
| `leaf` | Integer byte units and `urtq1_leaf_bytes_k4(k, n, k4, *, bias_itemsize=0, wire=False)`. |
| `moe` | Slab, tables, boundaries and `role_meta_fields` in the order below. |
| `targets` | Native plans and activation formats by target. |

The byte function returns `K*N*k4//32 + 2*(K+N) + bias_itemsize*N + (4 if wire else 0)`.
Keep `URTQ1_RUNTIME_CONTRACT` unchanged. Its canonical SHA-256 is
`7bae4c67a6b8c90acc6b129126f4dad70ac337b71c9913b058af6fbf3db639f5`.

Use ABI 2 for every URTQ1 leaf of a layer containing a new rate, including old-rate leaves on other ranks.
Use ABI 1 for old-only layers. Translate `q` to `k2=q//2` only after checking old-set membership.
Field 0 of `UrtqMoeEntry` holds k4 for ABI 2 and k2 for ABI 1.
Field 1 always holds codec 1 for URTQ1. The six I32 fields in ABI 2 are `k4, codec, rot, kp, np, scale_bf16`.
Pin the package, commit, source tree, wheel and canonical contract SHA-256 before pricing, compilation or loading.
Use sorted compact ASCII JSON for the contract digest. Bind profile, q, schedules and phase to plan and cache identities.

Verify target, constructors, rates, activation support, role layout and byte functions.
Reject fallback routes and incomplete censuses.
Keep the bind-time route census, per-leaf activation census and post-load allocator census separate.
Require a 0 B difference between the solver ledger and same-process unique device storage on each rank.
Require byte parity, generation, calibration KL, tail, bpw, runtime and work-per-joule checks against 1.0 before admission.
Keep assignment, calibration, sequence length and cache behavior fixed. Use profiles and host telemetry for performance measurements.

## 8. Golden vectors

Hash contiguous little-endian bytes without headers. All indices start at zero.
For each q below, generate `8*q` uint32 words with `word[j]=(((j+1)*0x9E3779B9) mod 2^32) XOR 0x243F6A88`.
Reshape to `[2,2,2*q]` in input-tile, output-tile, word order.
Hash the first tile as raw bytes and its decoded [16,16] FP16 matrix in [K,N] order.
Render the full matrix with FP16 `su[i]=(-1)^i*(i+1)/32` and `sv[j]=(48-j)/32`.
Hash the [32,32] FP32 result in [N,K] order.

Encode FP32 `x[p]=(((137*p+29) mod 1021)-510)/512` in stream order with unit gain.
Hash the 256 raw U16 states, the packed wire and the decoded [K,N] FP16 tile.
The [fixture](../tests/fixtures/urtq1/v11.json) includes wire hex, scale, target and multi-tile hashes and byte counts.

| q | Array | SHA-256 |
| --- | --- | --- |
| 2 | raw | be786c19acbc9eaa17f80b2aa7dc5090a9766cda3b5ab9ba6dfce8e832409534 |
| 2 | tile_f16 | 20eeb66577a0cea5495f80e545ae89df26aebcaca7aa84ddc6e436f7d672e450 |
| 2 | multi_nk_f32 | da7805dff6c84265eab79b2c70212bc56e8d68f1ee3458be18e84fd3742587ae |
| 2 | trace_u16 | 10918ed8b626731359cf02db97013ed1fb97c74e135f48dc784abb847b81aa3e |
| 2 | encoded | b7abc1694f017907a589380c14ff4072ba3408700719516474de864143b62073 |
| 2 | roundtrip_f16 | 3f510e4857b9320d883bb90a64f8d2fe540bb7a8f63d2ef2d560090d40b609b5 |
| 3 | raw | 69a311c5373eb4cf9b01f85feb498c38cfea1c2bfd60a167e2f5eca68494d72e |
| 3 | tile_f16 | 9d1b341bd2d5f8f3a9631407de07f33119da1a9ae56e93549af718116b943a3a |
| 3 | multi_nk_f32 | c69df79f0efc78110d7cfc9f14a2cfcb6fefdb0fd587f6dba73f8381c5f7cb26 |
| 3 | trace_u16 | 62a37d01500cc04aa70958a34bd3c21de359ae26799702bb4e4e64bea2fc5eee |
| 3 | encoded | 12d4c10e96bc9e94c87b9626c932c26f67b7be4898da50b0faad2f8b61a398cc |
| 3 | roundtrip_f16 | 2a89d83be8f97cda0a005822c9a677dd931a2befa7f0554f574f7b3a42c39311 |
| 4 | raw | 06a3406f06c176efdc745252ed9c51336c259337e1b81b04b1d88761f694b848 |
| 4 | tile_f16 | 8758d86bbd592e3f17147757fd50dd874d5f31a36f6c768d2f2c5b17eac3b3b6 |
| 4 | multi_nk_f32 | 063b92a51b1dafffd1031c018b63f1480a4cc2c041587ab6c0f16bd11ee0dcb5 |
| 4 | trace_u16 | e2ef3a45d6122a411b3f324a4faa3018fc3aa341e80651642bdc496579344c93 |
| 4 | encoded | eb38e4da77187251a7df4cef2d8925a89043cd2cbda8b5bf9bbdd99cfb82896f |
| 4 | roundtrip_f16 | 9972e2e9066c1f17e8a09f9cfd5907a2a76c5ee809f8713593484d7013d3569a |
| 5 | raw | 262ee029e866d369b89cc1a55a902a5d38afc31384c8ca7dc0daed9e256eaddd |
| 5 | tile_f16 | b31cec1ba04403c08a7f49ef9f15f76f2778d65c7cd8f9260bd8748753801d27 |
| 5 | multi_nk_f32 | ba225ad321ae7ac47ec18b65a8dd5875b23de9a4dedc523aad3e3d6fe7db89e1 |
| 5 | trace_u16 | 179574542b1a3e57cd4f3dfc0da303178f649999bd1d252c2ea4269a9a823c6d |
| 5 | encoded | a76c0e1f9c80c5f8b94e3993b82a0360ad0b236d8bbec9e87d991ac282da2756 |
| 5 | roundtrip_f16 | c26c8fa5bba8b7d6dd2077c0eebe8e65db830c8b21160a66d68660396ca43671 |
| 7 | raw | 7918f40e05fe5752d71ae0709c7af4a9417ece74feb28db75f04f744ff661415 |
| 7 | tile_f16 | 2d9c767d0f21c2aafb67f124beb312370aa14c13b7591d5234d158f89b65c18f |
| 7 | multi_nk_f32 | 491e15981bb1a1cc38447fc28d1316bb0a8a461bf16fa9b402aeb1086ec4d0d8 |
| 7 | trace_u16 | 01ed649a9a137fa5a9576fc83672ae65fb9d5b067478aa58700b081b468aec66 |
| 7 | encoded | eb803585b32fc82386f0dc64cdfae8e42d68370be102aa899fcc5050edd893c4 |
| 7 | roundtrip_f16 | ebb1a274dc15d112f5d57ed0c4852b9ad1c92058641daface9180304379e4f0e |
