# Placement of token, PLE and Engram tables

## Phase 1 scope

`src/vllm_pqx/tier_planner.py` plans a single tensor-parallel rank. It allocates no weights and starts no transfers.
The current selectors, loader, kernels and runtime contract stay unchanged.
A CPU plan predicts resource use. It cannot qualify a transport, a graph mode or a release for serving.

Call `plan_table_placement(topology, tables, constraints)` before you reserve the body and KV cache.
Use a single snapshot of free bytes for all three inputs. Exclude the planned tables from the body.
Include all other persistent tensors, runtime workspaces and page-cache allowances in the reservations.
Supply one ID per independent physical pool. Do not count aliases or shared free space twice.
Coordinate shared store reservations across ranks before each plan.

### Topology and admission

1. Device memory holds the body, KV cache, device margin and resident tables. Tied and ring token embeddings must stay here.
2. On a discrete GPU, Tier 1 is separate pinned host RAM. With UVA, the GPU reads it directly. Otherwise the host stages the rows.
3. External storage includes remote RAM and individual NVMe drives. Each endpoint or mount has its own capacity and service time.

On UMA, a host copy frees 0 B and can double memory use. An unknown memory type has the same restriction.
No host table or separate host capacity is available in either case.
The device pool pays for the shared staging budget once. The default is 16 MiB.
Reserve each override. Divide the balance in proportion to expected traffic, with at least two rows per stream.
With only fixed overrides, charge their sum. Refuse a sum above the budget or a share below two rows.

On discrete devices, reserve the full host margin before allocation. Refuse a snapshot that cannot cover the margin.
Count each pinned table and each external stream's staging allocation.
The default staging allocation is 16 MiB per table. Each allocation rounds up to a power of two with a 4 KiB minimum.
Use one allocation per stream with two views. If the binder uses separate plane allocations, price each slab before admission.
Never infer the allocation from file length alone. A 49,920,801,840 B table needs a 64 GiB pinned slab.

Use `detect_hardware_topology` for configured roots, backend memory attributes and available host memory.
Use `HardwareTopology.from_host_topology` for an existing snapshot. The bridge retains the original tier measurements.
An exact tier ID overrides a family measurement. Divide `gather_32k_mbps` in decimal MB/s by 1,000 for GB/s.
Use the median gather latency in microseconds. For an unmeasured link, multiply Gbit/s by 0.88 and divide by eight.
A 100 Gbit/s link gives an estimate of 11 GB/s. Replace estimates with measured values for qualification.
The mount probe requires a device source, a block entry in sysfs and NVMe evidence for every physical member.
Read-only mounts have no space for new copies. A mount option alone cannot prove RDMA traffic.
Retain the open-descriptor transport and release checks at bind time.

`rank_candidate_tiers` returns the eligible tiers and the exclusions. Sort by decreasing bandwidth, then increasing latency, kind and ID.
The kind order for ties is device, pinned host, RDMA, NVMe, slow storage.
A 24 GB/s host link ranks above 11 GB/s RDMA. A 3.5 GB/s host link ranks below it.
Absent and unreachable endpoints have separate exclusion codes. A 1.2 GB/s NVMe drive remains eligible in either case.
Unverified drives, disks and NFS require `allow_slow_storage`. They can satisfy only automatic or slow placements.
An explicit kind or ID restricts the search. No other kind or ID can replace it.

### Exact search and receipt

Each table has one placement. Count its full bytes against the store unless its name is in that store's `existing_tables`.
A verified existing copy still incurs transfer time and staging charges. Recheck its identity before use.
A full graph admits only `resident_device` and `uva_zero_copy`.
Use eager execution or breakable piecewise graphs for all staged reads.

For frequency `f`, rows `r`, row bytes `w`, latency `L` in µs and bandwidth `B` in GB/s, use
`cost = f × (L + r × w / (1000 × B))` µs. A short read can favor a lower latency over a higher bandwidth.
Minimize these values in order.

1. Sum of all costs per step.
2. Largest sum on one physical tier. Equal-speed drives can split independent reads.
3. Total off-device table bytes, before slab rounding.
4. Tuple of tier IDs in inventory order.

The branch-and-bound search uses rational costs. The sum of the remaining individual minima bounds the remaining time from below.
Stop with a structured error above 16 tables or 1,000,000 search states. Never return a partial answer.
`PlacementError.reason_code` identifies the refusal. Its context records the conflicting inputs.
The `vllm_pqx.tier_placement_plan.v1` receipt includes exclusions, charges, headroom, modes, costs and search size.
The effective bandwidth is the traffic-weighted harmonic mean of link rates. The time estimates also include latency.

### CPU placement vectors

The following inputs use a 1 GiB margin in each separate memory pool. GB means decimal GB. GiB means binary GiB.
Each Spark has 128 GB of free UMA in these examples. Both Spark cases reserve 8 GiB of KV per rank.
Raw Engram uses 264 B per row in two planes. K4 uses 130 B per row.
TP2 halves the token shard and the Engram reads per token. Each Engram store still holds all rows.

| DeepSeek V4.1 per rank | Body | Token table | L1 and L14, raw or K4 |
| --- | ---: | --- | --- |
| One Spark, TP1, routed 1.0 | 73,871,279,808 B | Device, 1,323,827,200 B | One table per equal NVMe drive |
| Same, only 16 MiB after reservations | Same | NVMe | NVMe |
| Two Sparks, TP2, routed 2.0 | 71,585,399,232 B | Device, 661,913,600 B | One 11 GB/s RDMA endpoint |
| Same, RDMA absent or offline | Same | Device | NVMe |
| Discrete 24 GiB, 60 or 64 GiB host, 2 GiB KV | 12 GiB | Device | RDMA, else NVMe |
| Same, 11 GiB KV | 12 GiB | Host UVA, 2 GiB slab | RDMA, else NVMe |

All these Engram reads require eager execution or a breakable graph.
A smaller KV reservation can make a K4 table resident. Do not force a spill from the model name.

| Qwen4-35B-A3B, 16 GiB device, 14 GiB body, 1 GiB KV | Token table | PLE K4 | PLE K8 |
| --- | --- | --- | --- |
| 64 GiB host, UVA, full graph | Host, 1 GiB slab | Host, 16 GiB slab | Host, 32 GiB slab |
| 26 GiB host, UVA, breakable graph | Host | Host | RDMA, else NVMe |
| 64 GiB host, no UVA, full graph | Refuse | Refuse | Refuse |

The Qwen4 planner name `model.language_model.ngram_embedding` identifies the logical table.
Bind it to the exact `spec_ext.PLE_SIDECAR_OWNER` of the release. Keep raw Engram plane names separate from ring sidecar owners.
Verify the full embedding file extent when TP ranks share a file. The inventory prices the per-rank token shard.

## Phase 2 native UVA kernels in pqx-ext

Keep the binding registry and custom operation boundary in `ops.py`.
The current `pqx_uva_embedding` uses Triton. The Qwen4 path gathers packed rows and calls the ring decoder.
Compare the following proposed CUDA and HIP operations against these implementations.

| Proposed operation | Inputs and output |
| --- | --- |
| `uva_embed_gather_fwd(ids, view, out)` | Read contiguous mapped rows by device int32 or int64 IDs. Preserve row dtype and append the row width to the ID shape. |
| `uva_mul1_ring_gather_dequant_fwd(ids, view, k, heads, head_bias, out)` | Read packed int16 rows. Apply the FP16 scale, ring decode and correct head bias in one kernel. Preserve the reference cast order. |

Use the current device stream and preallocated output. Check device, layout, storage extent and binding identity before launch.
Widen IDs, products, strides and offsets to 64 bits before address arithmetic. Mask invalid loads.
Retain TP masking and reduction. Validate external IDs before capture. Admit only a trusted internal ID producer in a graph.
For implicit heads, use the token's head column and rank offset. For explicit heads, validate the row and head pair.

Dispatch on token count `M`. For decode through 64 tokens, gather directly with contiguous lane reads.
For prefill above 64 tokens, tile the reads. Eager prefill may remove duplicate row and head pairs and restore the inverse order.
Use fixed shapes and stable addresses for `FULL_AND_PIECEWISE` CUDA or HIP graph replay.
Do not allocate, synchronize with the CPU, or compute a variable output size inside capture.

Before capture, bind and retain the pinned owner, storage, view and device. Compare raw bytes at the first, middle and last rows.
Include rows on both sides of each 4, 8 and 16 GiB boundary. Check fused outputs against the reference decoder.
Reject stale bindings and failed canaries. Stop new replays before teardown. Fence every reader stream before unregistering a view.
Release the pinned owner last. Retain the allocation if completion cannot be proved.

## Phase 2 one-sided InfiniBand and RoCE reads

Run a memory region (MR) server on the RAMdisk host `dl380g10`. Open the immutable release read-only.
Check file lengths, plane offsets, companion metadata and SHA-256 against the trusted release.
Register only the authorized extent with `ibv_reg_mr` and `IBV_ACCESS_REMOTE_READ`. Do not grant remote write or atomic access.
Keep pages and the file identity stable for the registration lifetime.

Use an authenticated control channel. Exchange protocol version, queue pair numbers, packet sequence numbers, GID or LID, port and MTU.
Bind the session to the release SHA-256, file digest, table owner, codec, plane layout, generation and MR length.
Return the session's `rkey` and `remote_vaddr` only after validation. Keep these values out of receipts.
Reject stale generations and any mismatch with the local release. A server digest alone cannot establish trust.

Implement the transport of `tiering.RdmaRowSource`. Preserve its attested sidecar identity and gather ownership.

1. In `read_rows(row_ids, dst_buf)`, validate every ID, destination span and plane extent. Check 64-bit products and sums for overflow.
2. Batch adjacent ranges into `IBV_WR_RDMA_READ` requests on a reliable connected queue pair. Respect queue depth and outstanding read limits.
3. Read into registered client staging slabs. The server NIC serves the data without per-read server CPU work.
4. Return a handle that owns the request IDs, destination and registrations. Drain a partially posted batch before raising a launch error.
5. In `wait(handle)`, check completion status and coverage for all requests. Return or raise only after all writes have stopped.
6. Overlap the next read with the current device copy and decode. Fence the copy before reusing its slab.
7. In `close()`, stop submissions, drain or flush outstanding requests and fence device work. Destroy queue pairs before releasing registrations and memory.

Adapt the plane reads of `RowTable` to this transport. Keep its duplicate restoration, scale checks and double buffering.
Keep `EngramRowSource.start/finish/cancel`, step identity, head slices and dummy masking. Publish only complete results to the current step.
Keep host work outside capture. On disconnect, fail the active step and drain its buffers.
Replan automatic placements only from a new snapshot. Never change an explicit pin.
Qualify optional GPUDirect RDMA into a registered GPU BAR separately. Require peer access, device visibility fences and the same lifetime checks.

## Phase 2 acceptance gates

CPU tests check arithmetic, admission, deterministic optimality and receipts. They do not measure GPU speed, memory residency or RDMA traffic.
Before enabling a route, run paired baseline and candidate trials on UMA and discrete hardware.

- Pin the release, runtime, device, TP rank, prompt set, seed, batch, context, KV budget and graph mode.
- Measure decode and prefill around 64 tokens. Include repeated IDs, different heads, TP shards, missing links and multi-drive reads.
- Record before and after profiles in the process and Netdata series on client and server. Measure link traffic and energy over the same interval.
- Report tokens per second and tokens per joule. Rank by tokens per joule with no throughput regression. Use power on GB10.
- Reconcile unique live storage with the plan in each rank and pool. Require a 0 B resident delta and zero host table copies on UMA.
- Require bit-exact rows and greedy token sequences, zero fallback layers and the requested transport on every rank.
- Replay CUDA and HIP graphs with new IDs at fixed addresses. Verify staged graph breaks, cancellation, teardown and stale-handle refusals.
- Reject the route if any check fails or lacks evidence. Keep measurements separate from planner estimates.
