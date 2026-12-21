"""ATGQ1 byte and dispatch accounting for checkpoint planners."""

from .spec_ext import ATGQ1_K2, TILE, require

SLAB_ALIGNMENT = 256
SHARED_SLAB_BYTES = 128 * 1024 * 1024

ATGQ1_RUNTIME_CONTRACT = {
    "schema": "vllm_pqx.atgq1_runtime_contract.v1",
    "abi_version": 1,
    "codec": "atgq1",
    "tile_size": TILE,
    "k2": ATGQ1_K2,
    "activation_contract": "fp16_unquantized",
    "activation_dtypes": ("fp16", "bf16"),
    "wire_payload_scope": "physical_tensor_payload",
    "leaf": {"trellis_bytes": "K*N*k2/16", "scale_bytes": "2*(K+N)", "marker_bytes": 4,
             "resident_marker_bytes": 0, "bias_bytes": "N*itemsize(bias_dtype)"},
    "moe": {
        "device_tables": {
            "addresses": {"dtype": "I64", "shape": ("E", "R", 3), "bytes": "24*E*R"},
            "roles": {"dtype": "I32", "shape": ("E", "R", 6), "bytes": "24*E*R"},
            "cohort_order": {"dtype": "I32", "shape": ("E",), "bytes": "4*E"},
            "g2l": {"dtype": "I64", "shape": ("E_global",), "bytes": "8*E_global"},
        },
        "slab": {"slot_alignment": SLAB_ALIGNMENT, "base_slack_per_allocation": SLAB_ALIGNMENT,
                 "shared_limit": SHARED_SLAB_BYTES,
                 "order": ("local_expert_id", "gate_up_down", "trellis_su_sv")},
        "empty_rank_bytes": 0,
    },
    "dispatch": {
        "gate_scope": "bind_time_static_route_census",
        "route_census_api": "vllm_pqx.ops.atgq1_route_census",
        "counter_scope": "eager_plugin_forward_calls_excluding_warmup",
        "fields": ("native", "fallback", "plain"),
        "counter_api": "vllm_pqx.ops.atgq1_dispatch_counts",
    },
    "workspace_scope": "separate_from_resident_weights",
}


def atgq1_leaf_bytes(k, n, k2, *, bias_itemsize=0, wire=False):
    require(type(k) is type(n) is type(k2) is int and k > 0 and n > 0 and k % TILE == n % TILE == 0
            and k2 in ATGQ1_K2 and bias_itemsize in (0, 2, 4), "invalid ATGQ1 byte inventory")
    return k * n * k2 // TILE + 2 * (k + n) + n * bias_itemsize + (
        ATGQ1_RUNTIME_CONTRACT["leaf"]["marker_bytes"] if wire else 0)


def atgq1_moe_table_bytes(e, roles, global_e):
    require(type(e) is type(roles) is type(global_e) is int and 0 <= e <= global_e and roles in (2, 3),
            "invalid ATGQ1 MoE byte inventory")
    return 48 * e * roles + 4 * e + 8 * global_e if e else 0


def aligned_slab_slot(size):
    return -(-size // SLAB_ALIGNMENT) * SLAB_ALIGNMENT


def moe_slab_capacity(remaining, need, shared_limit):
    return max(min(remaining, shared_limit), need)


def atgq1_moe_slab_bytes(plane_sizes):
    """Compute full backing storage from ordered, unaligned plane byte lengths."""
    slots = [aligned_slab_slot(size) for size in plane_sizes]
    remaining = sum(n for n in slots if n <= SHARED_SLAB_BYTES)
    total = free = 0
    for need in slots:
        if need > SHARED_SLAB_BYTES:
            total += need + SLAB_ALIGNMENT
            continue
        if need > free:
            free = moe_slab_capacity(remaining, need, SHARED_SLAB_BYTES)
            total += free + SLAB_ALIGNMENT
        free -= need
        remaining -= need
    return total
