"""URTQ1 byte and dispatch accounting for checkpoint planners (pure stdlib, zero torch)."""

from copy import deepcopy

from .spec_ext import (
    ACTIVATION_FORMAT_BITS, MOE_FP32_PARTIAL_TOKEN, MOE_REFERENCE_TOKEN, NATIVE_FORMATS, QUANT_FORMAT_URTQ1, TILE,
    QUARTER_SCHEDULES, QUARTER_TOKEN, URTQ1_ACTIVATION_PRECISION_TOKEN, URTQ1_K2, URTQ1_K4, URTQ1_MARKER,
    MX_TOKEN, MXFP4, MXFP8, MXL1, MXL1_RATES, MXL1_TOKEN, check_plan_words, require,
)

URTQ1_CUDA_TARGETS = frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_121a"))
URTQ1_ROCM_TARGETS = frozenset(("gfx1201", "gfx1151", "gfx1100"))
NATIVE_FP_ABI_VERSION = 1
DECODE_M_THRESHOLD = 8
HW_FP8_M_THRESHOLD = 32
# The lowest prefill activation bits of a dense native FP8 leaf that declares none, by scale strategy. These are the
# activations that the planner prices: W8A8 for channel scales and W8A16 for block scales. Decode is always A16.
# An output head and a routed expert have a floor of A16 for each scale strategy (heads_and_routed_experts below).
UNDECLARED_FP8_ACTIVATION_BITS = {"channel": 8, "block": 16}

# Canonical silicon capability table (published via URTQ1_RUNTIME_CONTRACT["silicon_profiles"]).
# Runtime dispatch detects hardware dynamically via driver/device properties (zero hardcoded hostnames).
SILICON_PROFILES = {
    "sm_121a": {
        "arch": "sm_121a",
        "backend": "cuda",
        "is_uma": True,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_120": {
        "arch": "sm_120",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_89": {
        "arch": "sm_89",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_86": {
        "arch": "sm_86",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "sm_80": {
        "arch": "sm_80",
        "backend": "cuda",
        "is_uma": False,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "gfx1201": {
        "arch": "gfx1201",
        "backend": "rocm",
        "is_uma": False,
        "has_hw_fp8": True,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "hw_fp8_gemm"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "gfx1151": {
        "arch": "gfx1151",
        "backend": "rocm",
        "is_uma": True,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
    "apple_metal": {
        "arch": "apple_metal",
        "backend": "metal",
        "is_uma": True,
        "has_hw_fp8": False,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": {
            "urtq1": {"decode": "urtq1_gemv", "prefill": "urtq1_mma"},
            "fp8_e4m3": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "fp8_e4m3_block": {"decode": "w8a16_gemv", "prefill": "w8a16_dequant_blas"},
            "bf16": {"decode": "bf16_dense", "prefill": "bf16_dense"},
        },
    },
}

SLAB_ALIGNMENT = 256
MAX_URTQ1_PLAN_LEAVES = 4
PQX_EXT_VERSION = "0.4.1"
# What the plan constructors of pqx_ext must accept. The reader checks the names before it loads a weight that needs them.
PLAN_KEYWORDS = {"Urtq1LinearPlan": ("grouped",), "Urtq1MoePlan": ("reference", "round_expert_bf16")}
# Where routed experts round, by the must_understand token of the artifact. native holds the constructor arguments.
_BOUNDARY = {"input_dtype": "bf16", "activation": "silu", "activation_limit": 10.0, "weight": "before_down", "routed_output": "fp32",
             "term_order": "global_expert_id", "final_cast": "bf16", "codecs": ("urtq1",)}
MOE_BOUNDARIES = {
    MOE_REFERENCE_TOKEN: _BOUNDARY | {
        "native": {"reference": True, "round_expert_bf16": True}, "expert_output": "bf16_when_complete",
        "tensor_parallel_experts": "refused", "shared_output": "bf16_when_complete",
        "all_reduce": {"dtype": "fp32", "per_layer": 1, "message": ("routed_sum", "shared_partial_sum")}},
    MOE_FP32_PARTIAL_TOKEN: _BOUNDARY | {
        "native": {"reference": True, "round_expert_bf16": False}, "expert_output": "fp32",
        "tensor_parallel_experts": "partial_sums", "shared_output": "fp32",
        "all_reduce": {"dtype": "fp32", "per_layer": 1, "message": ("routed_plus_shared_partial_sum",)}},
}
_PLAIN_CODEC_ALIASES = frozenset(("bf16",))

URTQ1_RUNTIME_CONTRACT = {
    "schema": "vllm_pqx.urtq1_runtime_contract.v1",
    "abi_version": 1,
    "codec": "urtq1",
    "tile_size": TILE,
    "k2": URTQ1_K2,
    "activation_contract": "per_leaf_prefill_activation_v2",
    "activation_dtypes": ("fp16", "bf16"),
    "activation_precision": {
        "capability_token": URTQ1_ACTIVATION_PRECISION_TOKEN,
        "capability_token_scope": "urtq1_leaves",
        "default_format": "bf16",
        "format_bits": dict(ACTIVATION_FORMAT_BITS),
        "native_targets": {
            "sm_121a": ("bf16", "fp8_e4m3", "int8", "nvfp4"),
            "gfx1201": ("bf16", "fp8_e4m3", "int8", "iu4"),
        },
        "prefill_min_rows": 257,
        "max_k": 262144,
        "short_or_unsupported_promotion": "bf16",
        "heads_and_routed_experts": "a16_only",
        "census_api": "vllm_pqx.ops.urtq1_activation_census",
    },
    "wire_payload_scope": "physical_tensor_payload",
    "leaf": {
        "trellis_bytes": "K*N*k2/16",
        "trellis_bytes_per_elem_per_k2": (1, TILE),
        "scale_bytes": "2*(K+N)",
        "scale_bytes_per_dim": 2,
        "marker_bytes": 4,
        "resident_marker_bytes": 0,
        "bias_bytes": "N*itemsize(bias_dtype)",
        "bias_itemsize_by_dtype": {"FP16": 2, "BF16": 2, "FP32": 4},
    },
    "moe": {
        "device_tables": {
            "addresses": {"dtype": "I64", "shape": ("E", "R", 3), "bytes": "24*E*R",
                          "bytes_per_local_expert_role": 24},
            "roles": {"dtype": "I32", "shape": ("E", "R", 6), "bytes": "24*E*R",
                      "bytes_per_local_expert_role": 24},
            "cohort_order": {"dtype": "I32", "shape": ("E",), "bytes": "4*E",
                             "bytes_per_local_expert": 4},
            "g2l": {"dtype": "I64", "shape": ("E_global",), "bytes": "8*E_global",
                    "bytes_per_global_expert": 8},
            "coefficients": {
                "bytes_per_local_expert_role": 48,
                "bytes_per_local_expert": 4,
                "bytes_per_global_expert": 8,
            },
        },
        "slab": {"slot_alignment": SLAB_ALIGNMENT, "base_slack_per_allocation": 0,
                 "slabs_per_layer": 1,
                 "order": ("local_expert_id", "gate_up_down", "trellis_su_sv")},
        "empty_rank_bytes": 0,
        "native_experts_admitted": True,
        "mixed_codecs_admitted": True,
        "undeclared_boundary": {"weight": "after_down", "routed_output": "input_dtype"},
        "boundaries": MOE_BOUNDARIES,
        "boundary_check": "refused_before_any_claim_when_a_method_topology_or_model_cannot_keep_it",
    },
    "pqx_ext": {"minimum_version": PQX_EXT_VERSION, "plan_keywords": PLAN_KEYWORDS, "check": "before_the_load"},
    "grouped_linear": {
        "layer_classes": ("DeepseekV4GroupedWoA",),
        "leaves": "<projection>.g<group>",
        "max_groups_per_plan": MAX_URTQ1_PLAN_LEAVES,
        "activation_formats": ("bf16",),
        "activation_check": "every_group_on_every_rank_before_any_claim",
        "tensor_parallel": "whole_groups",
        "flat_apply": "refused",
    },
    "rank_accounting": {
        "api": "vllm_pqx.config.PqxConfig.rank_ledger",
        "reconcile_api": "vllm_pqx.ledger.reconcile",
        "states": ("held", "discarded", "remote", "external", "excluded", "missing"),
    },
    "models": {
        "DeepseekV41ForCausalLM": {
            "class": "vllm_pqx.dsv41_model:PqxDeepseekV41ForCausalLM",
            "backends": ("cuda",),
            "requires": ("pinned_release", "load_format_pqx", "moe_boundary_token", "language_model_only"),
            "logits": "fp32",
            "engram_rows": ("nvme", "rdma"),
            "graphs": ("eager", "breakable_without_full"),
            "topologies": {MOE_REFERENCE_TOKEN: ("tp1", "pp", "ep"), MOE_FP32_PARTIAL_TOKEN: ("tp1", "pp", "ep", "tp")},
            "unified_memory_requires": "gpu_memory_utilization_below_1",
        },
    },
    "stacked_linear": {
        "max_urtq_leaves_per_plan": MAX_URTQ1_PLAN_LEAVES,
        "allowed_plain_sibling_dtypes": ("BF16",),
        "packed_native_admitted": True,
    },
    "resident_census": {
        "api": "vllm_pqx.ops.resident_tensors",
        "default_recurse": True,
        "deduplicates_storage": True,
    },
    "dispatch": {
        "gate_scope": "bind_time_static_route_census",
        "route_census_api": "vllm_pqx.ops.urtq1_route_census",
        "counter_scope": "eager_plugin_forward_calls_excluding_warmup",
        "fields": ("native", "fallback", "plain"),
        "counter_api": "vllm_pqx.ops.urtq1_dispatch_counts",
        "route_taxonomy": {
            "native": ("urtq1", "fp8_e4m3", "moe_native"),
            "fallback": (),
            "plain": ("bf16",),
        },
        "ring_embedding_scope": "excluded_from_route_census",
    },
    "native_dispatch": {
        "abi_version": NATIVE_FP_ABI_VERSION,
        "decode_m_threshold": DECODE_M_THRESHOLD,
        "hw_fp8_m_threshold": HW_FP8_M_THRESHOLD,
        "formats": NATIVE_FORMATS,
        "hw_fp8_formats": ("fp8_e4m3_channel",),
        "undeclared_dense_prefill_min_activation_bits": UNDECLARED_FP8_ACTIVATION_BITS,
        "dense_compile_op": "pqx_native_fp_linear_fwd",
        "bucket_b_table_bytes_per_expert": 128,
        "bucket_b_g2l_bytes_per_global_expert": 4,
        "bucket_b_decode_capture_safe": True,
        "bucket_b_prefill_capture_safe": False,
        "bucket_c_capture_safe": False,
    },
    "silicon_profiles": SILICON_PROFILES,
    "workspace_scope": "separate_from_resident_weights",
}


# This capability has its own pin. The two published URTQ1 contracts describe unchanged extension ABIs.
MX_MOE_PASS_ROWS = 2048
DSV41_NATIVE_CONTRACT = {
    "schema": "vllm_pqx.dsv41_native.v1", "capability_token": MX_TOKEN, "targets": ("sm_121a",),
    "activation": "bf16", "boundaries": tuple(MOE_BOUNDARIES), "grouped_linear": ("urtq1", MXFP8, "bf16"),
    "routes": {MXFP4: "native", MXFP8: "native", "bf16": "plain"},
    "leaf_bytes": "dsv41_native_bytes", "table_bytes": "dsv41_moe_table_bytes",
    "scale_codes": {MXFP4: (1, 252), MXFP8: (3, 246)},
    "planes": {MXFP4: ("I8[N,K/2]", "F8_E8M0[N,K/32]"), MXFP8: ("F8_E4M3[N,K]", "F8_E8M0[N/32,K/32]")},
    "moe": {"unit": ("w1", "w3", "w2"), "slot_alignment": SLAB_ALIGNMENT, "offset_bytes_per_global_expert": 8,
            "urtq1_table_scope": "local_urtq1_experts_only", "term_order": "global_expert_id",
            "ep_size": 1, "pass_rows": MX_MOE_PASS_ROWS},
}


MXL1_RUNTIME_CONTRACT = {
    "schema": "vllm_pqx.mxl1.v1", "capability_token": MXL1_TOKEN, "targets": tuple(sorted(URTQ1_CUDA_TARGETS | URTQ1_ROCM_TARGETS)),
    "quant_format": MXL1, "rates": MXL1_RATES, "activation": "bf16", "rotation": "none",
    "plan": "Mxfp4LatticePlan", "planes": ("mxl1_trellis", "mxl1_plane"), "exponents": (114, 140),
    "leaf_bytes": "mxl1_leaf_bytes", "table_bytes": "dsv41_moe_table_bytes", "workspace_bytes": 0,
    "moe": {"unit": ("w1", "w3", "w2"), "ep_size": 1, "pass_rows": MX_MOE_PASS_ROWS,
            "trellis_alignment": SLAB_ALIGNMENT, "boundaries": tuple(MOE_BOUNDARIES), "plan": "Mxfp4MoePlan",
            "table_bytes_per_expert": 192, "g2l_bytes_per_global_expert": 8, "workspace_bytes": "Mxfp4MoePlan.workspace_bytes",
            "cuda_graph": True},
}


def mxl1_leaf_bytes(k, n, rate, *, span, exceptions, routed=False, wire=False):
    """Price a full wire image or the actual rank-local plane and trellis."""
    from .mxl1 import plane_bytes

    require(type(rate) in (int, float) and rate in MXL1_RATES and type(routed) is type(wire) is bool,
            "invalid MXL1 rate or scope")
    plane = plane_bytes(k, n, span, exceptions)
    require(not routed or n % 32 == 0, "MXL1 routed widths must be multiples of 32")
    trellis = k*n*int(4*rate)//32
    return plane + (aligned_slab_slot(trellis) if routed and not wire else trellis)


def _schedule(q):
    if q in QUARTER_SCHEDULES:
        return QUARTER_SCHEDULES[q].copy()
    return [(p + 1) * q // 4 - p * q // 4 for p in range(4)]


URTQ1_RUNTIME_CONTRACT_V2 = {
    "schema": "vllm_pqx.urtq1_runtime_contract.v2",
    "abi_version": 2,
    "k4": list(URTQ1_K4),
    "capability_token": QUARTER_TOKEN,
    "schedules": {str(q): _schedule(q) for q in URTQ1_K4},
    "phase": {"rol": 5, "xor": 0xA5C3},
    "codebook_sha256": "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a",
    "marker": {"suffix": ".urtq1", "dtype": "I32", "shape": [], "value": URTQ1_MARKER},
    "leaf": {
        "byte_function": "urtq1_leaf_bytes_k4", "tile_size": TILE,
        "tile_words_i16": "4*k4", "tile_words_u32": "2*k4", "trellis_bytes": "K*N*k4/32",
        "trellis_bytes_per_elem_per_k4": [1, 32], "scale_bytes": "2*(K+N)", "scale_bytes_per_dim": 2,
        "marker_bytes": 4, "resident_marker_bytes": 0, "bias_bytes": "N*itemsize(bias_dtype)",
        "bias_itemsize_by_dtype": URTQ1_RUNTIME_CONTRACT["leaf"]["bias_itemsize_by_dtype"].copy(),
    },
    "moe": deepcopy(URTQ1_RUNTIME_CONTRACT["moe"]) | {
        "role_meta_fields": ["k4", "codec", "rot", "kp", "np", "scale_bf16"], "codec": 1,
    },
    "targets": {
        arch: {"backend": "cuda" if arch in URTQ1_CUDA_TARGETS else "rocm",
               "linear": "Urtq1LinearPlanV2", "moe": "Urtq1MoePlanV2",
               "activation_formats": URTQ1_RUNTIME_CONTRACT["activation_precision"]["native_targets"].get(arch, ("bf16",))}
        for arch in sorted(URTQ1_CUDA_TARGETS | URTQ1_ROCM_TARGETS)
    },
}


def urtq1_leaf_bytes_k4(k, n, k4, *, bias_itemsize=0, wire=False):
    require(type(k) is type(n) is type(k4) is type(bias_itemsize) is int and k > 0 and n > 0
            and k % TILE == n % TILE == 0 and k4 in URTQ1_K4 and bias_itemsize in (0, 2, 4)
            and type(wire) is bool, "invalid URTQ1 byte inventory")
    check_plan_words(k, n, k4)
    return k * n * k4 // 32 + 2 * (k + n) + bias_itemsize * n + (4 if wire else 0)


def urtq1_leaf_bytes(k, n, k2, *, bias_itemsize=0, wire=False):
    require(type(k) is type(n) is type(k2) is int and k > 0 and n > 0 and k % TILE == n % TILE == 0
            and k2 in URTQ1_K2 and bias_itemsize in (0, 2, 4), "invalid URTQ1 byte inventory")
    return k * n * k2 // TILE + 2 * (k + n) + n * bias_itemsize + (
        URTQ1_RUNTIME_CONTRACT["leaf"]["marker_bytes"] if wire else 0)


def urtq1_moe_table_bytes(e, roles, global_e):
    require(type(e) is type(roles) is type(global_e) is int and 0 <= e <= global_e and roles in (2, 3),
            "invalid URTQ1 MoE byte inventory")
    return 48 * e * roles + 4 * e + 8 * global_e if e else 0


def native_fp_moe_table_bytes(e_bucket_b, global_e):
    """Exact GPU metadata bytes of WS-16 NativeFpMoeDevicePlan (128 * E_B entry table + 4 * E_global int32 map)."""
    require(type(e_bucket_b) is type(global_e) is int and 0 <= e_bucket_b <= global_e,
            "invalid native_fp MoE byte inventory")
    return 128 * e_bucket_b + 4 * global_e if e_bucket_b else 0


def dsv41_native_bytes(fmt, k, n, *, wire=False):
    """Physical bytes of the two MX planes or a plain BF16 weight. Use local dimensions for resident bytes."""
    require(fmt in DSV41_NATIVE_CONTRACT["routes"] and type(k) is type(n) is int and min(k, n) > 0, "invalid DSV4.1 leaf")
    if fmt == "bf16":
        return 2 * k * n
    require(k % 32 == n % 32 == 0, "MX requires whole blocks")
    if fmt == MXFP8:
        return k * n + k * n // 1024
    planes = (k * n // 2, k * n // 32)
    return sum(planes) if wire else urtq1_moe_slab_bytes(planes)


def require_mx_ep(ep_size, *, complete=True):
    require(ep_size == 1 and complete, "MXFP4 or MXL1 needs EP=1 to sum in global expert ID order")


def mxl1_moe_table_bytes(e, global_e):
    """Mxfp4MoePlan keeps a 64-byte entry for each projection of its local experts and an I64 map of the global expert IDs."""
    require(type(e) is type(global_e) is int and 0 <= e <= global_e, "invalid MXL1 MoE byte inventory")
    return 192 * e + 8 * global_e if e else 0


def dsv41_moe_table_bytes(urtq, mx, global_e, *, mxl1=0, ep_size=1):
    """Each codec in the layer keeps its own map of the global expert IDs. MXL1 and URTQ1 also keep a table."""
    require(type(mx) is type(urtq) is type(mxl1) is type(global_e) is int and min(mx, mxl1) >= 0
            and mx + urtq + mxl1 <= global_e, "invalid MX expert counts")
    if mx or mxl1:
        require_mx_ep(ep_size, complete=mx + urtq + mxl1 == global_e)
    return urtq1_moe_table_bytes(urtq, 3, global_e) + (8 * global_e if mx else 0) + mxl1_moe_table_bytes(mxl1, global_e)


_NATIVE_CODEC_ALIASES = frozenset((*NATIVE_FORMATS, "fp8_e4m3_channel", "fp8_e4m3_block", MXFP8, MXL1))


def stacked_launch_structure(codecs):
    """Return runtime eligibility and launch breakdown for an ordered stacked-linear codec tuple.

    Mirrors PqxConfig.get_quant_method (config.py) and urtq1_stack_leaves (stacked_linear.py).
    """
    items = tuple(codecs)
    require(bool(items) and all(isinstance(c, str) for c in items), "stacked codecs must be non-empty strings")
    native = [c for c in items if c in _NATIVE_CODEC_ALIASES]
    urtq = [c for c in items if c == QUANT_FORMAT_URTQ1]
    plain = [c for c in items if c in _PLAIN_CODEC_ALIASES]
    unknown = [c for c in items if c not in _NATIVE_CODEC_ALIASES and c != QUANT_FORMAT_URTQ1
               and c not in _PLAIN_CODEC_ALIASES]
    if unknown:
        return {"admitted": False, "reason": f"unknown_codecs:{','.join(sorted(set(unknown)))}",
                "urtq_plans": 0, "plain_slots": 0, "native_leaves": 0}
    if set(native) & {MXFP8, MXL1} and set(native) - {MXFP8, MXL1}:
        return {"admitted": False, "reason": "mixed_fp8_layouts", "urtq_plans": 0, "plain_slots": 0, "native_leaves": 0}
    if len(urtq) > MAX_URTQ1_PLAN_LEAVES:
        return {"admitted": False, "reason": "urtq_leaves_exceed_plan_max",
                "urtq_plans": 0, "plain_slots": len(plain), "native_leaves": len(native)}
    return {
        "admitted": True,
        "reason": None,
        "urtq_plans": 1 if urtq else 0,
        "plain_slots": len(plain),
        "native_leaves": len(native),
    }


def stacked_codec_set_admitted(codecs):
    return stacked_launch_structure(codecs)["admitted"]


def aligned_slab_slot(size):
    return -(-size // SLAB_ALIGNMENT) * SLAB_ALIGNMENT


def urtq1_moe_slab_bytes(plane_sizes):
    """Compute exact single-slab backing storage from ordered, unaligned plane byte lengths."""
    return sum(aligned_slab_slot(size) for size in plane_sizes)
