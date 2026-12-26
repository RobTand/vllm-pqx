# Placement of token, PLE and Engram tables

## Phase 1 scope

`src/vllm_pqx/tier_planner.py` plans a single tensor-parallel rank. It allocates no weights and starts no transfers.
The Phase 1 route matrix describes the original binders. Phase 3 resolves each assignment at load time.
A CPU plan predicts resource use. It cannot qualify a transport, a graph mode or a release for serving.

Call `plan_table_placement(topology, tables, constraints)` before you reserve the body and KV cache.
Supply both `body_bytes` and `kv_bytes` explicitly. Use a single snapshot of free bytes.
Exclude the planned tables from the body. Include file headers and companion tensors in separate reservations.
Include all other persistent tensors, runtime workspaces and page-cache allowances in the reservations.
Supply one ID per independent physical pool. Do not count aliases or shared free space twice.
Coordinate shared store reservations across ranks before each plan.

### Topology and admission

1. Device memory holds the body, KV cache, device margin and resident tables. Tied and ring token embeddings must stay here.
2. On a discrete GPU, Tier 1 is separate pinned host RAM. With UVA, the GPU reads it directly. Otherwise the host stages the rows.
3. External storage includes remote RAM and individual NVMe drives. Each endpoint or mount has its own capacity and service time.

On UMA, a host copy frees 0 B and can double memory use. An unknown memory type has the same restriction.
No host table or separate host capacity is available in either case.
The device pool must have space for the full UMA budget when any staged table has no override.
The default is 16 MiB. Deduct the actual bytes of fixed overrides first.
Divide the balance by traffic. Give each stream its minimum allocation for two rows first if its proportional share is too small.
Process the largest ratio of minimum allocation to traffic first.
Select the largest whole row count per buffer that fits each share after rounding. Leave any unused bytes free.
With only fixed overrides, require space for their actual sum. Never exceed the budget.

On discrete devices, reserve the full host margin before allocation. Refuse a snapshot that cannot cover the margin.
Count each pinned table and all staging slabs, including those for `staged_host` without UVA.
The default nominal staging budget is 16 MiB per table.
Pass `staging_budget_bytes` to `RowTable` as `budget_bytes`. A table override sets this nominal value.
Each of two buffers holds `floor(budget_bytes / (2 × row_bytes))` rows, with at least one row per buffer.
Each plane uses a separate slab. On CUDA, including UMA, round each pinned slab up to a power of two with a 4 KiB minimum.
Charge their sum as `staging_bytes`. Both fields are zero for resident and UVA reads.
Set `max_inverse_rows` to the largest input count before deduplication to include pinned inverse indices in `staging_bytes`.
Each of `inverse_slabs` buffers (default two) adds eight bytes per index, rounded to a power of two with a 4 KiB minimum.
Never infer the allocation from file length alone. A 49,920,801,840 B table needs a 64 GiB pinned slab.

Use `detect_hardware_topology` for configured roots, backend memory attributes and available host memory.
If no roots are supplied, use `PQX_NVME_ROOT`, then `release_root`. An explicit empty list disables this search.
Use `HardwareTopology.from_host_topology` for an existing snapshot. The bridge retains the original tier measurements.
An exact tier ID overrides a family measurement. Divide `gather_32k_mbps` in decimal MB/s by 1,000 for GB/s.
Use the median gather latency in microseconds. Explicit device and host settings take precedence.
For `ib_verbs` only, estimate GB/s as Gbit/s × 0.88 / 8. A 100 Gbit/s link gives 11 GB/s.
Exclude an unmeasured RDMA mount with `rdma_unmeasured`. An unreachable endpoint takes precedence.
The receipt gives the `rate_source` for each eligible tier and assignment. Replace estimates with measurements before qualification.
The mount probe requires a device source, a block entry in sysfs and local NVMe evidence for every physical member.
Reject virtual namespaces and fabrics transports. A reported controller transport must be `pcie`.
Check all roots, including the RDMA mount. Refuse duplicate mount/source pairs, device IDs, backing block devices or ZFS pools.
Separately mounted btrfs subvolumes on one device and ZFS datasets in one pool share free space.
Exclude RAM filesystems and failed probes. Use slow defaults or exact measurements for disks and NFS.
Read-only mounts have no space for new copies. Supply verified names in `existing_tables_by_root` or `rdma_existing_tables`.
A mount option alone cannot prove RDMA traffic.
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
Each assignment has a `route_status` of `supported` or `planned_phase2` for the requested graph mode.
The default permits projections. Set `require_runtime_supported_routes=True` to permit only routes with a 0.3.1 binder.
Check `all_routes_runtime_supported` for the requested mode. The full graph flag also requires binder support for every table in full mode.

| Table | Resident or UVA | NVMe or measured RDMA mount |
| --- | --- | --- |
| DSV4.1 token embedding | All graph modes | Eager or breakable piecewise |
| DSV4.1 Engram | Phase 2 | Eager or breakable piecewise |
| Qwen4 token embedding | All graph modes | Phase 2 |
| Qwen4 PLE at TP1 | All graph modes | Eager only |

Staged Qwen4 PLE requires `enforce_eager` in 0.3.1. Breakable graphs cannot run this route.
One-sided IB verbs, staged host reads without UVA and slow storage are Phase 2 routes.

For frequency `f`, rows `r`, row bytes `w`, latency `L` in µs and bandwidth `B` in GB/s, use
`cost = f × (L + r × w / (1000 × B))` µs. A short read can favor a lower latency over a higher bandwidth.
Minimize these values in order.

1. Sum of all costs per step.
2. Largest sum on one physical tier. Equal-speed drives can split independent reads.
3. Total off-device table bytes, before slab rounding.
4. Tuple of tier IDs in inventory order.

The branch-and-bound search uses rational costs. The sum of the remaining individual minima bounds the remaining time from below.
Check each remaining table against free space. Bound peak load by the mean over all remaining candidate tiers.
Skip an equal store only if all remaining tables have the same costs, charges and options on both stores.
Stop with a structured error above 16 tables or 1,000,000 search states. Never return a partial answer.
`PlacementError.reason_code` identifies the refusal. Its context records the conflicting inputs.
Refuse overrides below two rows before the search. Keep memory margins, UMA restrictions and tied or ring embeddings fixed.
For an infeasible plan, test each change alone in this order.

1. Use eager execution.
2. Permit slow storage.
3. Remove placement pins from tables that can move.
4. Permit Phase 2 routes.
5. Increase the staging budget to fit the minimum allocations.

Report the first successful change and list all successful fields in `relaxations_that_succeed`.
A pin to slow storage gives consent priority if consent alone works.
If only a combination works, report `COMBINED_CONSTRAINTS_INFEASIBLE` and the first smallest set in `required_relaxations`.
Report `INSUFFICIENT_CAPACITY` if no change works.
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

These Engram file reads require eager execution or a breakable graph.
The 11 GB/s verbs example is a Phase 2 projection. Use a measured RDMA mount for 0.3.1.
A smaller KV reservation can make a K4 table fit on device. The Phase 1 matrix treats resident and UVA Engram as projections.

| Qwen4-35B-A3B, 16 GiB device, 14 GiB body, 1 GiB KV | Token table | PLE K4 | PLE K8 |
| --- | --- | --- | --- |
| 64 GiB host, UVA, full graph | Host, 1 GiB slab | Host, 16 GiB slab | Host, 32 GiB slab |
| 26 GiB host, UVA, enforce_eager | Host | Host | Measured RDMA mount or NVMe |
| 64 GiB host, no UVA, full graph | Refuse | Refuse | Refuse |

Qwen4 PLE requires TP1. Keep raw Engram plane names separate from ring sidecar owners.
Verify the full embedding file extent when TP ranks share a file. The inventory prices the per-rank token shard.

## Phase 2 native UVA kernels in pqx-ext

Keep the binding registry and custom operation boundary in `ops.py`.
The original `pqx_uva_embedding` uses Triton. The Qwen4 path gathers packed rows and calls the ring decoder.
Compare the following proposed CUDA and HIP operations against these implementations.

| Proposed operation | Inputs and output |
| --- | --- |
| `uva_embed_gather_fwd(ids, view, out)` | Read contiguous mapped rows by device int32 or int64 IDs. Preserve row dtype and append the row width to the ID shape. |
| `uva_mul1_ring_gather_dequant_fwd(ids, view, k, heads, head_bias, out)` | Read packed int16 rows. Apply the FP16 scale, ring decode and correct head bias in one kernel. Preserve the reference cast order. |

Use the current device stream and preallocated output. Check device, layout, storage extent and binding identity before launch.
Widen IDs, products, strides and offsets to 64 bits before address arithmetic. Mask invalid loads.
Retain TP masking and reduction. Validate external IDs before capture. Admit only a trusted internal ID producer in a graph.
For implicit heads, use the token's head column and rank offset. For explicit heads, validate the row and head pair.

Compare dispatch choices around `M = 64` tokens on each target.
Use direct mapped reads for decode. For larger prefills, compare tiled UVA with bulk CPU gather and asynchronous H2D copy from issue #21.
Set the crossover only after measurement. Eager prefill may remove duplicate row and head pairs and restore the inverse order.
Use fixed shapes and stable addresses for `FULL_AND_PIECEWISE` CUDA or HIP graph replay.
Do not allocate, synchronize with the CPU, or compute a variable output size inside capture.

Before capture, bind and retain the pinned owner, storage, view and device. Compare raw bytes at the first, middle and last rows.
Include rows on both sides of each 4, 8 and 16 GiB boundary. Check fused outputs against the reference decoder.
Reject stale bindings and failed canaries. Stop new replays before teardown. Fence every reader stream before unregistering a view.
Release the pinned owner last. Retain the allocation if completion cannot be proved.

## Phase 3 runtime activation

Use `detect_uva_hardware_topology` and `resolve_tier_plan_activations` to check a plan against the live device.
Qwen4 accepts an optional `_pqx_placement_plan` on the vLLM config or model before load.
Use device or pinned host UVA assignments for token and PLE tables.
A missing plan keeps the existing placement selectors.

`PQX_UVA_BACKEND=auto` selects ABI v1 of `pqx_ext.uva_gather` for discrete CUDA and HIP devices.
HIP can map host memory with unified addressing off. CUDA requires unified addressing.
An absent or incompatible extension permits the Triton mapper. A failed hardware check blocks this fallback.
`native` and `triton` require their selected backend. `staged` disables zero-copy binding.
The existing embedding operation reads raw 16-bit rows. PLE still decodes the packed rows on the device.
Use `UvaFp8RowScaleTable` for FP8 rows with FP32 row scales.
Bind before capture. The model owner must stop replay and call `model.close()`.
A failed native fence retains the pinned storage for retry.

Keep `PQX_ENGRAM_UVA_POLICY=disabled` until P2-1 closes.
The default uses the file reader with pinned staging slabs on NVMe or RDMA.
Only `pinned_host_uva` opts into native E4M3 and UE8M0 reads.
Set `PQX_ENGRAM_UVA_MAX_BYTES` to limit each table in bytes.
Use TP=1. The loader reserves 1 GiB after rounding each pinned allocation, including an explicit `host_ram` token table.
It refuses ring tables, UMA, unknown memory and scale byte 255.
A dummy hash of `-1` returns a zero row. Other invalid IDs also return zeros and increment a device counter.
After all readers finish, call `source.read_oob_count(reset=True)` outside capture to read and clear the count.

## Phase 2 one-sided InfiniBand and RoCE reads

Defer the server until paired profiles show that mount or NVMe I/O limits serving.
Require a measured benefit that justifies the server RAM and operating cost before enabling it.
Provision the RAMdisk host with 202,758,032,400 B for raw Engram or 99,842,970,500 B for K4, plus headroom.
Require `RLIMIT_MEMLOCK` to cover the full registered extent before calling `ibv_reg_mr`.

Run the memory region (MR) server on the RAMdisk host. Open the immutable release read-only.
Check file lengths, plane offsets, companion metadata and SHA-256 against the trusted release.
Register only the authorized extent with `ibv_reg_mr` and `IBV_ACCESS_REMOTE_READ`. Do not grant remote write or atomic access.
Set `IBV_ACCESS_REMOTE_READ` on the server queue pair (QP) as well as the MR.
Size server `max_dest_rd_atomic` and client `max_rd_atomic` for the outstanding reads within both devices' limits.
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

Hashed rows are rarely adjacent. A prefill of 2,048 tokens × 2 tables × 24 heads can require 98,304 scattered reads.
For large prefills, compare per-row `IBV_WR_RDMA_READ` with server-side gather and a single `RDMA_WRITE` into an authorized client buffer.
Include server CPU work and completion latency.

Adapt the plane reads of `RowTable` to this transport. Keep its duplicate restoration, scale checks and double buffering.
Keep `EngramRowSource.start/finish/cancel`, step identity, head slices and dummy masking. Publish only complete results to the current step.
Keep host work outside capture. On disconnect, fail the active step and drain its buffers.
Replan automatic placements only from a new snapshot. Never change an explicit pin.
GB10, other UMA devices and GPUs without peer BAR access require pinned host staging slabs.
Qualify GPUDirect RDMA only on discrete GPUs with peer BAR access. Require device visibility fences and the same lifetime checks.

## Phase 2 acceptance gates

CPU tests check arithmetic, admission, deterministic optimality and receipts. They do not measure GPU speed, memory residency or RDMA traffic.
Before enabling a route, run paired baseline and candidate trials on UMA and discrete hardware.

- Compare one-sided reads with both RDMA mount `pread` and local NVMe `preadv` in paired trials.
- Pin the release, runtime, device, TP rank, prompt set, seed, batch, context, KV budget and graph mode.
- Measure decode and prefill around 64 tokens. Include repeated IDs, different heads, TP shards, missing links and multi-drive reads.
- Record before and after profiles in the process and Netdata series on client and server. Measure link traffic and energy over the same interval.
- Report tokens per second and tokens per joule. Rank by tokens per joule with no throughput regression. Use power on GB10.
- Reconcile unique live storage with the plan in each rank and pool. Require a 0 B resident delta and zero host table copies on UMA.
- Require bit-exact rows and greedy token sequences, zero fallback layers and the requested transport on every rank.
- Replay CUDA and HIP graphs with new IDs at fixed addresses. Verify staged graph breaks, cancellation, teardown and stale-handle refusals.
- Reject the route if any check fails or lacks evidence. Keep measurements separate from planner estimates.
