# MXL1 for DeepSeek V4.1

Use the experimental plugin contract `MXL1_RUNTIME_CONTRACT` and token `dsv41_mxl1_v1`.
Set `quant_format` to `mxl1`. Set `bits_per_weight` to 2.5, 3, 3.25, 3.5 or 3.75.
An override can inherit the rate if it keeps the MXL1 format. A change to MXL1 requires an explicit rate.
The optional `logical_shape` is [K, N]. Omit rotation, scale vectors, activation overrides and bias.
The plan uses unrotated BF16 activations. It decodes weights inside the MMA kernel.
No other leaf of the artifact may need a Hadamard transform. The loader refuses a rotated FP8 peer and a ring-coded token embedding.
Commit `25c7e79071e073b0469419fa036249870319bbca` of pqx-ext has no q=11 kernel.
Reject 2.75 bpw. The lattice rates do not require a URTQ1 quarter-rate token.

Use one codec per routed expert. Bind w1, w3 and w2 in that order. MXL1 rates can differ by projection.
Declare `split_gate_up_k` for unequal gate and up rates. Declare `per_expert_mixed_k` for unequal expert codecs or rates.
MXFP4 and URTQ1 experts may share this layer. Dense and grouped projections may mix MXL1, URTQ1, MXFP8 and BF16.
Keep the source MX token for source MX leaves. Use EP=1 and one DSV4.1 MoE boundary.
A split expert requires `moe_tp_fp32_partial`. It keeps the down result in FP32.
The reference boundary rounds each complete down result to BF16. Both sum in global expert ID order in FP32.

## Payload and resident weights

Let q = 4 times the rate. K is a multiple of 32. N is a multiple of 16.
For a routed triple both local widths must be multiples of 32.
Let T = KN/512, R = number of exception blocks, and L = highest exponent minus lowest plus one.

| Tensor | Shape in I16 words | Wire bytes | Resident bytes per rank |
| --- | --- | --- | --- |
| `.mxl1_trellis` | [K/16, N/16, 4q] | KNq/32 | Local KNq/32, rounded up to 256 only for a routed slot |
| `.mxl1_plane` | [8 + 2L + 36 ceil(T/32) + 8R] | 16 + 4L + 72 ceil(T/32) + 16R | Same formula with local T, L and R. No slab padding |

Use the full shape on disk. Add both wire sizes before container framing. Count the FP32 stretch table once.
The plane stores the MXL1 header, stretches, page prefixes, masks, selectors and exception rows in little-endian order.
Each used E8M0 code e is in [114, 140]. Its finite FP32 stretch S_e is in
[3.53125, float32(6 × 1.1 / 0.293886130554747)] × 2^(e−127). Unused entries have zero bits.
The two most frequent codes use ascending code order for ties. Each exception stores 16 exponents.
The loader checks the entire canonical plane and binds its digest before it accepts weights.

For TP, split N for w1 and w3. Split K for w2. Recompute the local pair, span, selectors, masks and exception rows.
Keep every used source stretch bit for bit. Use `mxl1.local_plane` on a validated plane to price a split.
A rank reads the full plane and keeps the local words. The rank ledger records both counts.
For a split plane, the entry is `("held", local_words, source_words, K, N, L, R, q, K_s, N_s, L_s, R_s)`.
K, N, L and R describe the local slice. The last four fields give the same inventory of the validated source.
Reconciliation requires one source and one rate on all ranks, an exact partition of one source axis, and both word counts
from the two inventories. A slice cannot have a larger span than its source. If R_s is 0, the source has at most two
exponents, so each slice has a span of 1 or L_s and no exceptions. Otherwise the ranks can have different exception counts.
All other entries keep the three original fields.
Use `runtime_contract.mxl1_leaf_bytes(k, n, rate, span=L, exceptions=R, routed=True)` for each routed projection.
Use `wire=True` with the full dimensions and inventory for disk bytes.

Add `runtime_contract.dsv41_moe_table_bytes(U, X, E, mxl1=A)` once per layer.
Here E = U + X + A for URTQ1, MXFP4 and MXL1 expert counts U, X and A.
The URTQ1 table takes 148U + 8E bytes if U > 0. The MXFP4 map takes 8E bytes if X > 0.
MXL1 uses host plan handles. It adds no persistent device map. Count the existing slab once.
The extension owns the only device copy of the plane. The plugin retains a view of that allocation for the census.
Require a 0 B difference between the price and unique live storage from `ops.resident_tensors` on each rank.

## Workspace and execution

`Mxfp4LatticePlan.run_into` needs **0 B of native workspace**. It writes a contiguous FP32 result.
The following temporary tensors and outputs have a separate budget. Let M be the token count, P = min(M, 2048),
S = P × top-k, H = hidden width, I = local intermediate width, and G = the largest local MXL1 expert ID plus two.
For the last pass use its actual row count. Each expert chunk has B ≤ 2048 selected slots, even with repeated IDs.

| Scope | Tensor bytes |
| --- | --- |
| Linear | FP32 output 4MN, or BF16 output 2MN with 4PN FP32 scratch. A noncontiguous or misaligned input can need 2PK for a copy |
| MoE | FP32 output 4MH. Each pass has FP32 terms 4SH and each reduction result takes 4PH |
| Routing | Sorted slot indices 8S. Masked and sorted IDs each take S times the ID size. Edge keys take G times the ID size. Boundaries take 4G on the device and 4G in pinned host memory |
| MXL1 chunk | Gathered BF16 rows 2BH, BF16 gate, up and midpoint 2BI each, FP32 gate or up buffer 4BI, each FP32 activation temporary 4BI, FP32 down result 4BH. Reference rounding uses 2BH for BF16 |
| URTQ1 peer | Repeated BF16 input 2SH. Query the bound top-k=1 plan with `workspace_bytes(S)`. The shared pool keeps one buffer per device at the largest reserved bound. The first stream and host thread own it. Another stream or thread, or a call above the bound, leases `workspace_bytes(S)` for that call |
| MXFP4 peer | BF16 gate and up 4SI together, BF16 midpoint 2SI, FP32 activation temporaries 4SI each, plus the existing vLLM alignment buffers |

The router also sorts the M × top-k IDs within each token and gathers the weights.
Tensor lifetimes overlap. The sort implementation and allocator determine the peak.
Measure allocated and reserved bytes in the serving process before setting a device limit.
Keep these values separate from the exact resident weights and the native workspace.
For the offline encoder only, reserve `min(K*N//256, 64) * 256 * (65536 >> (q//4))` bytes of 256-byte aligned U8 scratch.

Use the SM121 extension with target `sm_121a`. The frozen ABI takes one matrix per call.
The plugin groups active slots on the device and starts one copy of the boundaries per pass before the peer projections.
It waits for those counts before it calls the three plans of each active expert.
For routed MXL1 use eager mode or `torch.compile` with CUDA graphs disabled.
Check the graph mode after checkpoint validation and before model construction and device binding.
Check the static `urtq1_route_census` for zero fallback routes. Keep eager `urtq1_dispatch_counts` separate.
A routed count records a codec pass. A linear count records a call. Warmup is excluded.
Keep the release gate closed until the real SM121 checks pass.

## SM121 fixture limits

The device gate uses the native PyTorch allocator. It keeps the reference matrices on the CPU.
At bind and after each call, the increase in allocated bytes must equal the sum of the unique
resident storage sizes and the URTQ1 workspace at its reserved bound. A larger call must not keep more
workspace. Round each allocation up to 512 bytes.
For each test rank, limit peak allocated memory to 256 MiB and peak reserved memory to 384 MiB.
Limit reserved bytes minus allocated bytes to 128 MiB at each sample and for the two peak values.
These limits apply only to the synthetic gate. A full model needs its own device budget.
